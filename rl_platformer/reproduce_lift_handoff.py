"""Re-run the isolated lift imitation and the paired full-spawn evaluation."""

from argparse import ArgumentParser
from importlib.metadata import version
import json
import os
from pathlib import Path
from platform import python_version

import torch
from torch.nn import functional as F

from .artifact_io import file_sha256, save_checkpoint, source_hashes, write_json
from .cuda_simulator import CudaSimulator, WorldField
from .lift_handoff import _staggered_labels, _top_snapshots, lift_logits
from .lift_imitation import _evaluate
from .physics import Action
from .replay import REPLAY_VERSION
from .train import Trainer, _checkpoint_actor, _summary
from .training_env import TrainingEnv


FIT_SEED = 23
TRAIN_START_SEED = 30017
VALIDATION_START_SEED = 31017
VALIDATION_ACTION_SEED = 10501
REPEAT_ACTION_SEED = 10701
SPAWN_SEEDS = range(10301, 10304)
VALIDATION_UPDATES = (250, 1000, 2500, 5000)
SPAWN_BATCH = 100
SPAWN_HORIZON = 6000
LOCAL_HORIZON = 900
LEARNING_RATE = 0.0003
WEIGHT_DECAY = 0.0001
BATCH_SIZE = 1024
PHASE_WEIGHTS = {2: 0.4, 3: 0.4, 4: 0.2}
ACTION_BALANCE_POWER = 0.25
JUMP_GAP = 2


@torch.no_grad()
def _teacher_accuracy(actor, features, labels, phase) -> dict:
    chosen = torch.cat([actor(batch).argmax(-1) for batch in features.split(4096)])
    correct = chosen == labels
    jump = labels == Action.RIGHT_JUMP
    return {
        "all": float(correct.float().mean()),
        "joint_tick": float(correct.reshape(-1, 4).all(-1).float().mean()),
        "align": float(correct[phase == 2].float().mean()),
        "takeoff": float(correct[phase == 3].float().mean()),
        "jump_recall": float(correct[jump].float().mean()),
        "land": float(correct[phase == 4].float().mean()),
    }


@torch.no_grad()
def _local_rollout(trainer, worlds, observations, temperature, *, seed, repeat=1) -> dict:
    total = len(worlds) * repeat
    simulator = CudaSimulator(total, max_steps=LOCAL_HORIZON, device=trainer.device, **trainer.env_options)
    simulator.worlds.copy_(worlds.repeat(repeat, 1))
    simulator.observations.copy_(observations.repeat(repeat, 1, 1))
    result = simulator.allocate_results()
    rng = torch.Generator(device=trainer.device).manual_seed(seed)
    dismounted = simulator.world_field(WorldField.TEAM_DISMOUNTED)
    for tick in range(LOCAL_HORIZON):
        logits = trainer.actor(simulator.observations).reshape(-1, len(Action))
        if temperature == 0:
            moves = logits.argmax(-1)
        else:
            moves = torch.multinomial((logits / temperature).softmax(-1), 1, generator=rng).squeeze(-1)
        simulator.step(moves.reshape(total, -1), result, auto_reset=False)
        if (tick + 1) % 64 == 0 and dismounted.bool().all().item():
            break
    simulator.check()
    return {"successes": int(dismounted.sum()), "episodes": total}


def _fit(source: Path, checkpoint: dict, output: Path, device: torch.device) -> Path:
    torch.manual_seed(FIT_SEED)
    trainer = Trainer.from_checkpoint(source, checkpoint, device)
    train_worlds, train_observations = _top_snapshots(trainer, 160, TRAIN_START_SEED)
    validation_worlds, validation_observations = _top_snapshots(trainer, 100, VALIDATION_START_SEED)
    features, labels, phases, _, metadata = _staggered_labels(
        trainer, train_worlds, train_observations, gaps=(JUMP_GAP,),
    )
    val_features, val_labels, val_phases, _, val_metadata = _staggered_labels(
        trainer, validation_worlds, validation_observations, gaps=(JUMP_GAP,),
    )
    print(json.dumps({"event": "data", "training": metadata["verified_routes_by_jump_gap"],
                      "evaluation": val_metadata["verified_routes_by_jump_gap"]}), flush=True)

    def assess(update: int, loss: float | None = None) -> dict:
        row = {"update": update, "loss": loss,
               "held_out_imitation": _teacher_accuracy(trainer.actor, val_features, val_labels, val_phases)}
        for label, temperature in (("sampled", 1), ("greedy", 0), ("low_temperature", 0.25)):
            row[label] = _local_rollout(trainer, validation_worlds, validation_observations, temperature,
                                        seed=VALIDATION_ACTION_SEED)
        print(json.dumps({"event": "evaluation", **row}), flush=True)
        return row

    assessments = [assess(0)]
    categories = phases * len(Action) + labels
    weights = categories.bincount().clamp_min(1).float().pow(-ACTION_BALANCE_POWER)[categories]
    for phase, share in PHASE_WEIGHTS.items():
        mask = phases == phase
        weights[mask] *= share / weights[mask].sum()
    optimizer = torch.optim.AdamW(trainer.actor.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    best = (-1, -1, -1)
    selected_path = output / "diagnostic-actor.pt"
    for update in range(1, VALIDATION_UPDATES[-1] + 1):
        batch = torch.multinomial(weights, BATCH_SIZE, replacement=True)
        loss = F.cross_entropy(trainer.actor(features[batch]), labels[batch])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if update not in VALIDATION_UPDATES:
            continue
        row = assess(update, loss.item())
        assessments.append(row)
        score = tuple(row[label]["successes"] for label in ("sampled", "greedy", "low_temperature"))
        if score > best:
            best = score
            save_checkpoint(selected_path, {
                **checkpoint, "actor": trainer.actor.state_dict(), "isolated_bc_updates": update,
            })

    selected = torch.load(selected_path, map_location="cpu", weights_only=True)
    trainer.actor.load_state_dict(selected["actor"])
    repeat = {"update": selected["isolated_bc_updates"]}
    for label, temperature in (("sampled", 1), ("low_temperature", 0.25)):
        repeat[label] = _local_rollout(
            trainer, validation_worlds, validation_observations, temperature, seed=REPEAT_ACTION_SEED, repeat=3,
        )
    write_json(output / "evaluation.json", {
        "reference": str(source), "training_states": len(train_worlds), "test_states": len(validation_worlds),
        "fixed_jump_spacing_ticks": JUMP_GAP, "evaluations": assessments, "sampled_repeat": repeat,
    })
    return selected_path


def _save_replay(trainer, history, episode, seed, metadata, output: Path) -> dict | None:
    # Verify captured actions in the simulation used by the public renderer.
    env = TrainingEnv(max_steps=SPAWN_HORIZON, **trainer.env_options)
    env.reset()
    frames = []
    first_top = first_off = None
    for tick, moves in enumerate(history[:episode["length"]].tolist(), 1):
        env.step(dict(enumerate(moves)))
        frames.append(moves)
        if env.stage.lift_reached and first_top is None:
            first_top = tick
        if env.team_dismounted and first_off is None:
            first_off = tick
        if not env.agents:
            break
    if first_off is None:
        return None
    milestones = {"seed": seed, "first_top_tick": first_top, "first_dismount_tick": first_off}
    write_json(output / "spawn-handoff-replay.json", {
        **metadata, **milestones, "actions": frames,
        "episode": {**env.episode_stats(), "timeout": not (env.stage.completed or env.stage.failed)},
    })
    return milestones


@torch.inference_mode()
def _spawn_rollout(trainer, dismount, seed, *, record: bool) -> tuple[list[dict], torch.Tensor | None]:
    simulator = CudaSimulator(SPAWN_BATCH, max_steps=SPAWN_HORIZON, device=trainer.device, **trainer.env_options)
    rng = torch.Generator(device=trainer.device).manual_seed(seed)

    def select_actions(batch):
        logits = lift_logits(batch, trainer.actor, dismount)
        probabilities = logits.reshape(-1, len(Action)).softmax(-1)
        return torch.multinomial(probabilities, 1, generator=rng).reshape(batch.batch, -1)

    return simulator.rollout_episodes(select_actions, record_dtype=torch.int64 if record else None)


def _evaluate_spawn(source: Path, checkpoint: dict, actor_path: Path, output: Path, device: torch.device) -> None:
    trainer = Trainer.from_checkpoint(source, checkpoint, device)
    dismount = _checkpoint_actor(torch.load(actor_path, map_location="cpu", weights_only=True)).to(device).eval()
    replay_metadata = {
        "version": REPLAY_VERSION, "source": "checkpoint", "scenario": trainer.args.scenario,
        "reward_mode": trainer.reward_mode, "d1_failure_penalty": trainer.d1_failure_penalty,
        "team_curb": trainer.team_curb, "solo_curb": trainer.solo_curb,
        "legacy_camera_layout": trainer.legacy_camera_layout, "env_steps": checkpoint["env_steps"],
        "max_episode_steps": SPAWN_HORIZON, "pre_lift_actor": str(source), "dismount_actor": str(actor_path),
    }
    episodes, replay = [], None
    for seed in SPAWN_SEEDS:
        rows, history = _spawn_rollout(trainer, dismount, seed, record=replay is None)
        if history is not None:
            for index, episode in enumerate(rows):
                if episode["team_dismounted"]:
                    replay = _save_replay(trainer, history[:, index].cpu(), episode, seed, replay_metadata, output)
                    if replay is not None:
                        break
        episodes.extend(rows)
        print(json.dumps({"seed": seed, "hybrid": _summary(rows, goal="team_dismounted")}), flush=True)
    start = trainer.args.seed + 10_000
    baseline = _evaluate(trainer, None, range(SPAWN_SEEDS.start - start, SPAWN_SEEDS.stop - start), SPAWN_BATCH)
    write_json(output / "spawn-handoff-evaluation.json", {
        "source": str(source), "dismount_actor": str(actor_path), "seeds": list(SPAWN_SEEDS),
        "single_actor": baseline, "hybrid": _summary(episodes, goal="team_dismounted"), "example_replay": replay,
    })


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="The approach SFT actor used before lift handoff")
    parser.add_argument("output", type=Path, help="A new directory for the reproduced artifacts")
    parser.add_argument("--dismount-checkpoint", type=Path, help="Evaluate a saved dismount actor without fitting again")
    parser.add_argument("--deterministic", action="store_true", help="Use deterministic PyTorch algorithms")
    args = parser.parse_args()
    if args.deterministic:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
    if not torch.cuda.is_available():
        parser.error("This experiment requires CUDA")
    if not args.checkpoint.is_file():
        parser.error(f"Missing source checkpoint: {args.checkpoint}")
    if args.dismount_checkpoint is not None and not args.dismount_checkpoint.is_file():
        parser.error(f"Missing dismount checkpoint: {args.dismount_checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    if checkpoint["args"]["scenario"] != "team-camera" or checkpoint.get("actor_architecture") != "camera-attention":
        parser.error("Use the four-agent camera-attention approach checkpoint")
    torch.set_num_threads(2)
    device = torch.device("cuda")
    args.output.mkdir(parents=True)
    write_json(args.output / "manifest.json", {
        "source_checkpoint": str(args.checkpoint), "source_checkpoint_sha256": file_sha256(args.checkpoint),
        "source_file_sha256": source_hashes(Path(__file__).parent),
        "environment": {"python": python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                        "gpu": torch.cuda.get_device_name(device), "capability": torch.cuda.get_device_capability(device),
                        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
                        **{name: version(name) for name in ("numpy", "gymnasium", "pettingzoo")}},
        "dismount_checkpoint": None if args.dismount_checkpoint is None else {
            "path": str(args.dismount_checkpoint), "sha256": file_sha256(args.dismount_checkpoint),
        },
        "training": None if args.dismount_checkpoint is not None else {
                     "seed": FIT_SEED, "start_seed": TRAIN_START_SEED, "rollouts": 160, "jump_gap": JUMP_GAP,
                     "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY, "batch_size": BATCH_SIZE,
                     "action_balance_power": ACTION_BALANCE_POWER, "phase_weights": PHASE_WEIGHTS,
                     "validation_updates": VALIDATION_UPDATES},
        "validation": {"start_seed": VALIDATION_START_SEED, "rollouts": 100, "horizon": LOCAL_HORIZON,
                       "action_seed": VALIDATION_ACTION_SEED, "repeat_seed": REPEAT_ACTION_SEED},
        "spawn_evaluation": {"action_seeds": list(SPAWN_SEEDS), "episodes_per_seed": SPAWN_BATCH,
                             "horizon": SPAWN_HORIZON},
    })
    trained = args.dismount_checkpoint or _fit(args.checkpoint, checkpoint, args.output, device)
    _evaluate_spawn(args.checkpoint, checkpoint, trained, args.output, device)


if __name__ == "__main__":
    main()
