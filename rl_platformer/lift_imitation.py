"""Fit the shared actor to lift demonstrations and evaluate the transfer."""

from argparse import ArgumentParser
from copy import deepcopy
import json
from math import isfinite
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .artifact_io import save_checkpoint, write_json
from .cuda_simulator import CudaSimulator, WorldField
from .curriculum import StagedReplayCurriculum
from .elevator_stage import LIFT_TOP_Y
from .lift_approach import approach_demonstrations, waiting_stats
from .lift_handoff import handoff_demonstrations
from .physics import Action, CONTACT_EPSILON
from .train import Trainer, _array, _summary
from .training_env import TrainingEnv


def _expert_dismount(
    env: TrainingEnv, observation: dict[int, np.ndarray], edge_steps: int,
) -> tuple[list[np.ndarray], list[list[Action]]]:
    platform = env.stage.lift.platform
    agents = env.stage.world.agents
    order = sorted(range(len(agents)), key=lambda index: agents[index].bounds.x)
    width = agents[0].bounds.width
    step = env.stage.world.config.move_speed * env.stage.world.config.dt
    targets = {
        index: platform.right - edge_steps * step - (len(order) - 1 - rank) * width
        for rank, index in enumerate(order)
    }
    observations, actions = [], []
    jumped = False
    while env.agents and not env.team_dismounted:
        agents = env.stage.world.agents
        advancing = [agent.bounds.x < targets[index] - 1e-7 for index, agent in enumerate(agents)]
        if jumped:
            moves = [Action.RIGHT] * len(agents)
        elif any(advancing):
            moves = [Action.RIGHT if move else Action.IDLE for move in advancing]
        else:
            moves = [Action.RIGHT_JUMP] * len(agents)
            jumped = True
        observations.append(_array(observation))
        actions.append(moves)
        observation, *_ = env.step(dict(enumerate(moves)))
    if not env.team_dismounted or env.respawns:
        return [], []
    return observations, actions


def _demonstrations(
    plan_path: Path, env_options: dict, edge_steps: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    plan = json.loads(plan_path.read_text())
    (stage,) = plan["stages"]
    (group,) = stage["groups"]
    replays = {
        name: json.loads((plan_path.parent / file).read_text())["actions"]
        for name, file in plan["replays"].items()
    }
    observations, actions, lengths = [], [], []
    for replay, start_tick in group["train"]:
        env = TrainingEnv(max_steps=start_tick + 900, **env_options)
        observation, _ = env.reset()
        for inputs in replays[replay][:start_tick]:
            observation, *_ = env.step(dict(enumerate(inputs)))
        platform = env.stage.lift.platform
        agents = env.stage.world.agents
        if (abs(platform.y - env.stage.lift.top_y) > CONTACT_EPSILON
                or env.team_dismounted or len(env.stage.lift.riders) != len(agents)
                or any(abs(agent.bounds.bottom - platform.y) > CONTACT_EPSILON for agent in agents)):
            raise ValueError(f"{replay} tick {start_tick} must start with all four agents on the upper lift")

        start_count = len(lengths)
        for overlap in edge_steps:
            state, moves = _expert_dismount(deepcopy(env), observation, overlap)
            if moves:
                observations.extend(state)
                actions.extend(moves)
                lengths.append(len(moves))
        if len(lengths) == start_count:
            raise ValueError(f"The expert failed to dismount from {replay} tick {start_tick}")
    return np.concatenate(observations), np.asarray(actions, dtype=np.int64).ravel(), lengths


@torch.no_grad()
def _prior_examples(
    trainer: Trainer, seed: int, near_top_prior: bool, *, before_d1: bool = False,
    near_top_pixels: float = 24.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    simulator = trainer.simulator
    rng = torch.Generator(device=trainer.device).manual_seed(seed)
    result = simulator.allocate_results()
    observations, logits, masks, high_lift = [], [], [], []
    stride = (1 if near_top_pixels < 12 else 2) if near_top_prior else 8
    d1_right = TrainingEnv(**trainer.env_options).stage.gaps.d1.right if before_d1 else None
    simulator.reset()
    for tick in range(1600):
        predicted = trainer.actor(simulator.observations)
        if tick % stride == 0:
            observations.append(simulator.observations.clone())
            logits.append(predicted)
            if before_d1:
                masks.append(simulator.agent_states[..., 0] < d1_right)
            else:
                before_top = simulator.world_field(WorldField.LIFT_REACHED)[:, None] == 0
                masks.append(before_top.expand(-1, simulator.agents))
            high_lift.append(simulator.world_field(WorldField.LIFT_Y) <= LIFT_TOP_Y + near_top_pixels)
        inputs = torch.multinomial(predicted.flatten(0, 1).softmax(-1), 1, generator=rng)
        simulator.step(inputs.reshape(simulator.batch, -1), result, auto_reset=False)
    simulator.check()
    prior_states = torch.stack(masks)
    near_top = torch.stack(high_lift).unsqueeze(-1).expand_as(prior_states)[prior_states]
    weights = torch.ones(len(near_top), device=trainer.device)
    if near_top_prior:
        # Give the final ascent and the rest of the approach equal representation.
        close = int(near_top.sum())
        if 0 < close < len(weights):
            weights[near_top] = (len(weights) - close) / close
    return (torch.stack(observations)[prior_states],
            torch.stack(logits)[prior_states].log_softmax(dim=-1), weights)


def _evaluate(trainer: Trainer, worlds: torch.Tensor | None, offsets: range, episodes: int) -> dict:
    trainer.args.eval_episodes = episodes
    results = [episode for offset in offsets for episode in trainer.evaluate(worlds, seed_offset=offset)]
    return _summary(results, goal="team_dismounted")


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--prior-weight", type=float, default=1.0)
    parser.add_argument("--timing-variants", action="store_true")
    parser.add_argument("--near-top-prior", action="store_true")
    parser.add_argument("--near-top-pixels", type=float, default=24.0,
                        help="Distance below the upper stop to emphasize in the prior")
    demonstration = parser.add_mutually_exclusive_group()
    demonstration.add_argument("--from-approach", action="store_true", help="Demonstrate boarding, waiting, and dismount")
    demonstration.add_argument("--handoff-approach-data", type=Path,
                               help="Reuse boarding and ascent labels from this run and collect new handoffs")
    parser.add_argument("--updates", type=int, default=400)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--action-balance-power", type=float, default=0.75,
                        help="Exponent used to oversample rare actions within each phase")
    args = parser.parse_args()
    if args.seed < 0 or not isfinite(args.prior_weight) or args.prior_weight < 0 or args.updates <= 0:
        parser.error("Expected a nonnegative seed, finite nonnegative prior weight, and positive updates")
    if args.from_approach and args.near_top_prior:
        parser.error("Approach demonstrations preserve the prior only through D1")
    if not 0 <= args.action_balance_power <= 1:
        parser.error("Expected an action balance power between zero and one")
    if not isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Expected a positive finite learning rate")
    if not isfinite(args.near_top_pixels) or args.near_top_pixels <= 0:
        parser.error("Expected a positive finite near-top distance")
    args.output.mkdir(parents=True)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    source = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    trainer = Trainer.from_checkpoint(
        args.checkpoint, source, device, init_actor=None, simulator="cuda", envs=32, curriculum_episode_steps=None,
    )
    settings = trainer.args
    if settings.scenario != "team-camera" or trainer.actor_architecture != "camera-attention":
        raise ValueError("Lift imitation requires a team-camera attention checkpoint")
    plan = StagedReplayCurriculum(args.plan, **{
        key: trainer.env_options[key] for key in (
            "scenario", "reward_mode", "d1_failure_penalty", "solo_curb", "team_curb", "legacy_camera_layout",
        )
    })
    group = plan.current
    if len(plan.groups) != 1 or group.goal != "team_dismounted":
        raise ValueError("Use a single-group lift-dismount plan")

    edge_steps = tuple(range(1, 14, 2)) if args.timing_variants else (1,)
    phases, approach_training, approach_eval = None, None, None
    handoff_training, handoff_eval = None, None
    extra = {}
    if args.handoff_approach_data is not None:
        edge_steps = (7,)
        features, labels, phases, handoff_training, handoff_eval, extra = handoff_demonstrations(
            trainer, args.seed, args.handoff_approach_data,
        )
        lengths = extra["handoff_demo_ticks"]
    elif args.from_approach:
        edge_steps = (3, 7, 11)
        features, labels, phases, lengths, approach_training, approach_eval, extra = approach_demonstrations(
            trainer, args.seed, edge_steps, _expert_dismount,
        )
        phases = torch.from_numpy(phases).to(device)
    else:
        features, labels, lengths = _demonstrations(args.plan, trainer.env_options, edge_steps)
    features = torch.as_tensor(features, device=device)
    labels = torch.as_tensor(labels, device=device)
    prior_features, prior_log_probs, prior_sampling = _prior_examples(
        trainer, args.seed + 1, args.near_top_prior, before_d1=args.from_approach,
        near_top_pixels=args.near_top_pixels,
    )
    counts = labels.bincount(minlength=len(Action))
    sampling = counts.float().clamp_min(1.0).pow(-args.action_balance_power)[labels]
    if phases is not None:
        categories = phases * len(Action) + labels
        sampling = categories.bincount().float().clamp_min(1.0).pow(-args.action_balance_power)[categories]
        shares = (0.20, 0.25, 0.23, 0.20, 0.12) if handoff_training is not None else (1.0, 1.0, 1.0)
        for phase, share in enumerate(shares):
            mask = phases == phase
            sampling[mask] *= share / sampling[mask].sum()
        extra["phase_sampling_weights"] = shares
    metadata = {"checkpoint": str(args.checkpoint), "plan": str(args.plan), "seed": args.seed,
                "demo_ticks": lengths, "demo_action_counts": dict(zip((move.name for move in Action), counts.tolist())),
                "prior_examples": len(prior_features), "learning_rate": args.learning_rate,
                "prior_kl_weight": args.prior_weight, "edge_steps": edge_steps,
                "near_top_prior": args.near_top_prior, "near_top_pixels": args.near_top_pixels,
                "from_approach": args.from_approach,
                "action_balance_power": args.action_balance_power, **extra}
    print(json.dumps({"event": "data", **metadata}), flush=True)
    torch.save({"observations": features.cpu(), "actions": labels.cpu(), "route_ticks": lengths},
               args.output / "demonstrations.pt")
    if handoff_training is not None:
        torch.save({"phases": phases.cpu(), "train": handoff_training.cpu(), "eval": handoff_eval.cpu()},
                   args.output / "handoff.pt")
    elif approach_training is not None:
        torch.save({"phases": phases.cpu(), "train": approach_training, "eval": approach_eval},
                   args.output / "approach.pt")

    settings.curriculum_episode_steps = 900

    def assessment() -> dict:
        evaluation = group.evaluation if handoff_eval is None else handoff_eval
        results = {"local": _evaluate(trainer, evaluation, range(5), 100),
                   "spawn": _evaluate(trainer, None, range(1), 100)}
        if approach_eval is not None:
            results["approach"] = _evaluate(trainer, approach_eval, range(5), 100)
        if approach_eval is not None or handoff_eval is not None:
            results["waiting"] = waiting_stats(trainer)
        return results

    baseline = assessment()
    print(json.dumps({"event": "baseline", **baseline}), flush=True)
    optimizer = torch.optim.Adam(trainer.actor.parameters(), lr=metadata["learning_rate"])
    best = None
    selection = []
    checkpoints = (50, 100, 200, 400, 800) if args.from_approach else (50, 100, 200, 400)
    if args.near_top_prior:
        checkpoints = (10, 25, *checkpoints)
    if handoff_training is not None:
        checkpoints = (*checkpoints, 800)
    local_worlds = group.training if approach_training is None else approach_training
    if handoff_training is not None:
        local_worlds = handoff_training
    # Training layouts and a different spawn action seed are used for checkpoint selection.
    for update in range(1, args.updates + 1):
        demo = torch.multinomial(sampling, 512, replacement=True)
        if args.near_top_prior:
            prior = torch.multinomial(prior_sampling, 512, replacement=True)
        else:
            prior = torch.randint(len(prior_features), (512,), device=device)
        imitation = F.cross_entropy(trainer.actor(features[demo]), labels[demo])
        prior_kl = F.kl_div(trainer.actor(prior_features[prior]).log_softmax(dim=-1),
                            prior_log_probs[prior], reduction="batchmean", log_target=True)
        optimizer.zero_grad(set_to_none=True)
        (imitation + metadata["prior_kl_weight"] * prior_kl).backward()
        optimizer.step()
        if update not in checkpoints and update != args.updates:
            continue
        local = _evaluate(trainer, local_worlds, range(200, 201), 64)
        spawn = _evaluate(trainer, None, range(200, 201), 32)
        candidate = {"update": update, "imitation_loss": imitation.item(), "prior_kl": prior_kl.item(),
                     "local": local, "spawn": spawn}
        selection.append(candidate)
        print(json.dumps({"event": "candidate", **candidate}), flush=True)
        # Favor complete spawn-to-dismount rollouts, then preservation of upstream progress.
        rank = (spawn["teams_dismounted"], spawn["lift_top"] >= 31, local["teams_dismounted"], spawn["lift_top"])
        if handoff_training is not None:
            rank = (spawn["lift_top"] >= 29, spawn["teams_dismounted"], local["teams_dismounted"], spawn["lift_top"])
        if best is None or rank > best:
            best = rank
            result = {**source, "actor": trainer.actor.state_dict(),
                      "optimizer": {**source["optimizer"], "state": {}},
                      "lift_imitation": {**metadata, "update": update}}
            save_checkpoint(args.output / "actor.pt", result)

    checkpoint = torch.load(args.output / "actor.pt", weights_only=True, map_location="cpu")
    trainer.actor.load_state_dict(checkpoint["actor"])
    report = {**checkpoint["lift_imitation"], "candidates": selection, "before": baseline, "after": assessment()}
    write_json(args.output / "evaluation.json", report)
    print(json.dumps({"event": "evaluation", **report}), flush=True)


if __name__ == "__main__":
    main()
