"""Fit a shared D2 actor with verified four-agent tower demonstrations."""

from argparse import ArgumentParser
from copy import deepcopy
from dataclasses import dataclass
import json
import os
from pathlib import Path
import signal
from time import monotonic

import torch
from torch.nn import functional as F

from .artifact_io import file_sha256, save_checkpoint, source_hashes, write_json
from .cuda_simulator import CudaSimulator, WorldField
from .d2_demonstrations import (
    d2_snapshots, launch_demonstrations, tower_demonstrations, tower_snapshots,
)
from .lift_handoff import lift_logits
from .physics import Action
from .replay import REPLAY_VERSION
from .train import _checkpoint_actor, _environment_options, _saved_actor_spec, _summary
from .training_env import TrainingEnv


TRAIN_SEED, VALIDATION_SEED, TEST_SEED = 43023, 44023, 45023
SPAWN_SEED = 10301
SPAWN_EPISODES = 100
TEMPERATURES = (1.0, 0.25, 0.0)
VALIDATION_UPDATES = (250, 1000, 2500, 5000, 8000, 12000, 16000)
CONTINUATION_VALIDATION_SEEDS = (11503, 11504)
CHECKPOINT_INTERVAL_SECONDS = 600


@dataclass
class _D2Policy:
    actor: torch.nn.Module
    device: torch.device
    env_options: dict


@torch.no_grad()
def _local(policy, worlds, observations, temperature: float, seed: int) -> dict:
    count = len(worlds)
    simulator = CudaSimulator(count, max_steps=1200, device=policy.device, **policy.env_options)
    simulator.worlds.copy_(worlds)
    simulator.observations.copy_(observations)
    result = simulator.allocate_results()
    rng = torch.Generator(device=policy.device).manual_seed(seed)
    for tick in range(1200):
        logits = policy.actor(simulator.observations).flatten(0, 1)
        if temperature:
            moves = torch.multinomial((logits / temperature).softmax(-1), 1, generator=rng)
        else:
            moves = logits.argmax(-1)
        simulator.step(moves.reshape(count, -1), result, auto_reset=False)
        if (tick + 1) % 64 == 0 and simulator.world_field(WorldField.COMPLETED).bool().all().item():
            break
    simulator.check()
    return {
        "episodes": count,
        "tower": int((simulator.world_field(WorldField.MAX_D2_TOWER_LAYERS) == 4).sum()),
        "tower_before_respawn": int(simulator.world_field(WorldField.TOWER_BEFORE_RESPAWN).sum()),
        "landed": int(simulator.world_field(WorldField.D2_LANDED).sum()),
        "switches": int(simulator.world_field(WorldField.BRIDGE).sum()),
        "clears": int(simulator.world_field(WorldField.COMPLETED).sum()),
    }


@torch.no_grad()
def _spawn(policy, approach, dismount, temperature: float, seed: int, *, record: bool, tower=None):
    simulator = CudaSimulator(SPAWN_EPISODES, max_steps=6000, device=policy.device, **policy.env_options)
    rng = torch.Generator(device=policy.device).manual_seed(seed)

    def select_actions(batch):
        observations = batch.observations
        d2 = batch.world_field(WorldField.TEAM_AT_D2).bool()
        d2_logits = policy.actor(observations)
        logits = lift_logits(batch, approach, dismount)
        if tower is not None:
            tower_actor, tower_temperature = tower
            building = d2 & (batch.world_field(WorldField.MAX_D2_TOWER_LAYERS) < 4)
            d2 &= ~building
            build_logits = tower_actor(observations)
            if tower_temperature:
                logits = torch.where(building[:, None, None], build_logits / tower_temperature, logits)
        if temperature:
            logits = torch.where(d2[:, None, None], d2_logits / temperature, logits)
        moves = torch.multinomial(logits.flatten(0, 1).softmax(-1), 1, generator=rng).reshape(batch.batch, -1)
        if not temperature:
            moves = torch.where(d2[:, None], d2_logits.argmax(-1), moves)
        if tower is not None and tower_temperature == 0:
            moves = torch.where(building[:, None], build_logits.argmax(-1), moves)
        return moves

    return simulator.rollout_episodes(select_actions, record_dtype=torch.uint8 if record else None)


def _record_example(output, policy, history, episodes, seed):
    candidates = sorted((i for i, row in enumerate(episodes) if row["d2_landed"]),
                        key=lambda i: (not episodes[i]["success"], episodes[i]["length"]))
    for index in candidates:
        env = TrainingEnv(max_steps=6000, **policy.env_options)
        env.reset()
        actions = []
        milestones = {}
        for tick, moves in enumerate(history[:episodes[index]["length"], index].tolist(), 1):
            env.step(dict(enumerate(moves)))
            actions.append(moves)
            for name, reached in (
                ("gathered", env.team_at_d2), ("tower", env.stage.max_d2_tower_layers == 4),
                ("landed", env.stage.d2_landed), ("switch", env.stage.gaps.bridge_active),
                ("clear", env.stage.completed),
            ):
                if reached:
                    milestones.setdefault(name, tick)
            if not env.agents:
                break
        if env.stage.d2_landed:
            replay_options = {
                key: policy.env_options[key] for key in (
                    "scenario", "reward_mode", "d1_failure_penalty", "team_curb", "solo_curb", "legacy_camera_layout",
                )
            }
            write_json(output / "replay.json", {
                "version": REPLAY_VERSION, "source": "checkpoint", **replay_options, "seed": seed,
                "max_episode_steps": 6000, "actions": actions, "milestones": milestones,
                "episode": {**env.episode_stats(), "timeout": not (env.stage.completed or env.stage.failed)},
            })
            return milestones
    return None


def _evaluate_spawn(policy, approach, dismount, temperature, output, tower):
    rows, history = _spawn(policy, approach, dismount, temperature, SPAWN_SEED, record=True, tower=tower)
    replay = _record_example(output, policy, history, rows, SPAWN_SEED)
    report = {"seed": SPAWN_SEED, "temperature": temperature, **_summary(rows, team_size=4), "replay": replay}
    write_json(output / "spawn-evaluation.json", report)
    print(json.dumps({"event": "spawn_test", **report}), flush=True)


def _fit_batch(policy, optimizer, data, weights, generator=None):
    batch = torch.multinomial(weights, 1024, replacement=True, generator=generator)
    loss = F.cross_entropy(policy.actor(data.observations[batch]), data.actions[batch])
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss


def _same_actor(policy, checkpoint: dict) -> bool:
    fitted, previous = policy.actor.state_dict(), checkpoint["actor"]
    return fitted.keys() == previous.keys() and all(torch.equal(fitted[name].cpu(), previous[name]) for name in fitted)


def _continue_fit(policy, optimizer, data, weights, validation, source, reference, args, started):
    update = reference["d2_sft"]["update"]
    temperature = reference["d2_sft"]["temperature"]
    generator = None
    if "d2_optimizer" in reference:
        policy.actor.load_state_dict(reference["actor"])
        optimizer.load_state_dict(reference["d2_optimizer"])
        if reference["d2_explicit_sampler"]:
            generator = torch.Generator(device=policy.device)
            generator.set_state(reference["d2_rng"])
        else:
            torch.cuda.set_rng_state(reference["d2_rng"], policy.device)
    else:
        # Historical snapshots saved only actor weights. Re-run the same batches to restore AdamW.
        for step in range(1, update + 1):
            _fit_batch(policy, optimizer, data, weights)
            if step % 4000 == 0:
                print(json.dumps({"event": "optimizer_reconstruction", "update": step}), flush=True)
        if not _same_actor(policy, reference):
            raise RuntimeError("Optimizer reconstruction did not match the starting actor")
    if args.continuation_seed is not None:
        generator = torch.Generator(device=policy.device).manual_seed(args.continuation_seed)
    print(json.dumps({"event": "continuation_start", "update": update, "weights_match": True,
                      "continuation_seed": args.continuation_seed, "elapsed_seconds": round(monotonic() - started, 1)}),
          flush=True)

    stopped = False

    def request_stop(_signal, _frame):
        nonlocal stopped
        stopped = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    deadline = started + args.wall_seconds
    best = (-1, -1, -1, -1)
    scores = []

    def save(path, row):
        rng = torch.cuda.get_rng_state(policy.device) if generator is None else generator.get_state()
        save_checkpoint(path, {**source, "actor": policy.actor.state_dict(), "d2_sft": row,
                               "d2_optimizer": optimizer.state_dict(), "d2_rng": rng,
                               "d2_explicit_sampler": generator is not None})

    def checkpoint(loss):
        nonlocal best
        samples = [_local(policy, *validation, temperature, seed) for seed in CONTINUATION_VALIDATION_SEEDS]
        totals = {key: sum(sample[key] for sample in samples) for key in samples[0]}
        row = {"update": update, "temperature": temperature, "loss": loss, **totals,
               "elapsed_seconds": round(monotonic() - started, 1)}
        scores.append(row)
        print(json.dumps({"event": "continuation_validation", **row}), flush=True)
        path = args.output / f"update-{update}.pt"
        save(path, row)
        rank = (totals["clears"], totals["landed"], totals["switches"], totals["tower_before_respawn"])
        if rank > best:
            best = rank
            save(args.output / "actor.pt", row)

    checkpoint(None)
    next_save = monotonic() + CHECKPOINT_INTERVAL_SECONDS
    next_log = monotonic() + 60
    initial_update = update
    last_loss = None
    while not stopped and monotonic() < deadline:
        update += 1
        last_loss = _fit_batch(policy, optimizer, data, weights, generator)
        now = monotonic()
        if update == initial_update + 100 or now >= next_log:
            print(json.dumps({"event": "continuation_update", "update": update,
                              "added_updates": update - initial_update, "loss": last_loss.item(),
                              "elapsed_seconds": round(now - started, 1)}), flush=True)
            next_log = now + 60
        if now >= next_save and now < deadline:
            checkpoint(last_loss.item())
            next_save = monotonic() + CHECKPOINT_INTERVAL_SECONDS
    if stopped:
        save(args.output / "latest.pt", {"update": update, "temperature": temperature})
    elif scores[-1]["update"] != update:
        checkpoint(last_loss.item())
    if not stopped:
        save(args.output / "latest.pt", scores[-1])
    write_json(args.output / "continuation-progress.json", {
        "initial_update": initial_update, "final_update": update, "stopped": stopped, "validation": scores,
    })
    return scores, stopped


def main() -> None:
    started = monotonic()
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("approach", type=Path)
    parser.add_argument("dismount", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--tower-checkpoint", type=Path,
                        help="Fit launch and crossing on towers produced by this saved D2 actor")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-to", type=Path,
                      help="Test the final update at this earlier D2 actor's evaluation temperature")
    mode.add_argument("--continue-from", type=Path, help="Continue a D2 checkpoint on the same demonstrations")
    mode.add_argument("--evaluate-checkpoint", type=Path, help="Evaluate a saved D2 checkpoint from spawn")
    parser.add_argument("--updates", type=int, default=8000)
    parser.add_argument("--wall-seconds", type=int, help="Elapsed budget before stopping timed learning")
    parser.add_argument("--continuation-seed", type=int, help="Change the batch sampler after restoring the checkpoint")
    args = parser.parse_args()
    if args.updates <= 0:
        parser.error("Expected a positive number of updates")
    if (args.continue_from is None) != (args.wall_seconds is None) or (
        args.wall_seconds is not None and args.wall_seconds <= 0
    ):
        parser.error("Timed continuation requires --continue-from and a positive --wall-seconds")
    if args.continue_from is not None and args.tower_checkpoint is not None:
        parser.error("Choose timed D2 continuation or a separate tower checkpoint")
    if args.continuation_seed is not None and (args.continue_from is None or args.continuation_seed < 0):
        parser.error("A nonnegative continuation seed requires --continue-from")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    torch.manual_seed(23)
    device = torch.device("cuda")
    source = torch.load(args.approach, map_location="cpu", weights_only=True)
    reference = None
    if args.compare_to is not None:
        reference = torch.load(args.compare_to, map_location="cpu", weights_only=True)
        if reference["d2_sft"]["update"] >= args.updates:
            parser.error("--updates must exceed the comparison checkpoint's update")
    approach = _checkpoint_actor(source).to(device).eval()
    env_options = _environment_options(source["args"], _saved_actor_spec(source), checkpoint=source)
    policy = _D2Policy(deepcopy(approach).train(), device, env_options)
    dismount = _checkpoint_actor(torch.load(args.dismount, map_location="cpu", weights_only=True)).to(device).eval()
    args.output.mkdir(parents=True)
    inputs = (args.approach, args.dismount) if args.tower_checkpoint is None else (
        args.approach, args.dismount, args.tower_checkpoint,
    )
    for path in (args.continue_from, args.evaluate_checkpoint):
        if path is not None:
            inputs = (*inputs, path)
    fitting = args.evaluate_checkpoint is None
    write_json(args.output / "manifest.json", {
        "inputs": {str(path): file_sha256(path) for path in inputs},
        "code": source_hashes(Path(__file__).parent),
        "optimizer_seed": 23 if fitting else None, "start_seeds": [TRAIN_SEED, VALIDATION_SEED, TEST_SEED] if fitting else [],
        "spawn_seeds": [SPAWN_SEED], "spawn_episodes": SPAWN_EPISODES,
        "updates": args.updates if fitting and args.continue_from is None else None, "batch_size": 1024,
        "learning_rate": 0.0003, "action_balance_power": 0.35,
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device),
        "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
        "comparison_checkpoint": str(args.compare_to) if reference is not None else None,
        "comparison_sha256": file_sha256(args.compare_to) if reference is not None else None,
        "wall_seconds": args.wall_seconds, "continuation_checkpoint": str(args.continue_from) if args.continue_from else None,
        "continuation_seed": args.continuation_seed,
        "continuation_validation_seeds": CONTINUATION_VALIDATION_SEEDS if args.continue_from is not None else None,
    })
    if args.evaluate_checkpoint is not None:
        selected = torch.load(args.evaluate_checkpoint, map_location="cpu", weights_only=True)
        policy.actor.load_state_dict(selected["actor"])
        tower = None
        if args.tower_checkpoint is not None:
            tower_checkpoint = torch.load(args.tower_checkpoint, map_location="cpu", weights_only=True)
            tower = _checkpoint_actor(tower_checkpoint).to(device).eval(), tower_checkpoint["d2_sft"]["temperature"]
        _evaluate_spawn(policy, approach, dismount, selected["d2_sft"]["temperature"], args.output, tower)
        return
    training = d2_snapshots(policy, dismount, 256, TRAIN_SEED)
    validation = d2_snapshots(policy, dismount, 100, VALIDATION_SEED)
    test = d2_snapshots(policy, dismount, 128, TEST_SEED)
    tower = None
    if args.tower_checkpoint is None:
        data = tower_demonstrations(policy, *training)
    else:
        tower_checkpoint = torch.load(args.tower_checkpoint, map_location="cpu", weights_only=True)
        tower_actor = _checkpoint_actor(tower_checkpoint).to(device).eval()
        tower_temperature = tower_checkpoint["d2_sft"]["temperature"]
        starts = [tower_snapshots(policy, training, tower_actor, tower_temperature, seed)
                  for seed in range(TRAIN_SEED + 1, TRAIN_SEED + 4)]
        training = tuple(torch.cat(parts) for parts in zip(*starts, strict=True))
        validation = tower_snapshots(policy, validation, tower_actor, tower_temperature, VALIDATION_SEED + 1)
        test = tower_snapshots(policy, test, tower_actor, tower_temperature, TEST_SEED + 1)
        data = launch_demonstrations(policy, *training)
        policy.actor.load_state_dict(tower_checkpoint["actor"])
        tower = tower_actor, tower_temperature
    print(json.dumps({"event": "demonstrations", **data.stats}), flush=True)
    write_json(args.output / "demonstrations.json", data.stats)
    if not data.stats["valid"]:
        raise ValueError("No verified demonstrations from the policy's D2 starts")

    frequency = data.phases * len(Action) + data.actions
    weights = frequency.bincount().clamp_min(1).float().pow(-0.35)[frequency]
    for phase in data.phases.unique().tolist():
        mask = data.phases == phase
        weights[mask] /= weights[mask].sum()
    optimizer = torch.optim.AdamW(policy.actor.parameters(), lr=0.0003, weight_decay=0.0001)
    scores = []
    before = _local(policy, *test, 1.0, 11803)
    best = (-1, -1, -1, -1)
    reference_matches = None
    if reference is not None:
        reference_update = reference["d2_sft"]["update"]
        reference_temperature = reference["d2_sft"]["temperature"]

    updates = range(1, args.updates + 1)
    if args.continue_from is not None:
        continuation = torch.load(args.continue_from, map_location="cpu", weights_only=True)
        scores, stopped = _continue_fit(policy, optimizer, data, weights, validation, source, continuation, args, started)
        if stopped:
            return
        updates = range(0)
    for update in updates:
        loss = _fit_batch(policy, optimizer, data, weights)
        if reference is not None and update == reference_update:
            reference_matches = _same_actor(policy, reference)
            print(json.dumps({"event": "comparison_weights", "update": update,
                              "all_equal": reference_matches}), flush=True)
        if update not in VALIDATION_UPDATES and update != args.updates:
            continue
        for temperature in TEMPERATURES:
            score = _local(policy, *validation, temperature, 11503)
            row = {"update": update, "temperature": temperature, "loss": loss.item(), **score}
            scores.append(row)
            print(json.dumps({"event": "validation", **row}), flush=True)
            rank = (score["clears"], score["landed"], score["switches"], score["tower_before_respawn"])
            if reference is None:
                select = rank > best
            else:
                select = update == args.updates and temperature == reference_temperature
            if select:
                best = rank
                save_checkpoint(args.output / "actor.pt", {**source, "actor": policy.actor.state_dict(), "d2_sft": row})

    selected = torch.load(args.output / "actor.pt", map_location="cpu", weights_only=True)
    policy.actor.load_state_dict(selected["actor"])
    temperature = selected["d2_sft"]["temperature"]
    after = _local(policy, *test, temperature, 11803)
    write_json(args.output / "local-evaluation.json", {
        "selection": selected["d2_sft"], "validation": scores, "before": before, "after": after,
        "comparison_weights_match": reference_matches,
    })
    print(json.dumps({"event": "local_test", "before": before, "after": after}), flush=True)
    _evaluate_spawn(policy, approach, dismount, temperature, args.output, tower)


if __name__ == "__main__":
    main()
