"""Initialize a MAPPO actor from a successful replay's observations and actions."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .artifact_io import save_checkpoint
from .physics import Action
from .train import _array, _network
from .training_env import TrainingEnv


def _environment(config: dict) -> TrainingEnv:
    return TrainingEnv(max_steps=config["max_episode_steps"], scenario=config["scenario"],
                       reward_mode=config.get("reward_mode", "sparse"),
                       d1_failure_penalty=config.get("d1_failure_penalty", 0.0))


def _observe_route(actions: np.ndarray, env: TrainingEnv) -> np.ndarray | None:
    observation, _ = env.reset()
    examples = []
    for row in actions:
        examples.append(_array(observation))
        observation, _, _, _, _ = env.step(dict(enumerate(row.tolist())))
        if not env.agents:
            break
    return np.stack(examples) if env.stage.completed else None


def _examples(path: Path, env: TrainingEnv, count: int = 1, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    replay = json.loads(path.read_text())
    if replay.get("scenario") != env.scenario:
        raise ValueError("The demonstration must use the checkpoint's scenario")
    actions = np.asarray(replay["actions"], dtype=np.int64)
    if (actions.ndim != 2 or actions.shape[1] != len(env.possible_agents) or not actions.size
            or not ((0 <= actions) & (actions < len(Action))).all()):
        raise ValueError("Invalid actions in demonstration")
    original = _observe_route(actions, env)
    if original is None or len(original) != len(actions):
        raise ValueError("The demonstration must clear the current map")
    if count == 1:
        return original, actions

    moves = {Action.LEFT_JUMP: Action.LEFT, Action.RIGHT_JUMP: Action.RIGHT}
    shifts = []
    for tick, agent in np.argwhere(np.isin(actions, list(moves))):
        jump = actions[tick, agent]
        nearby = [other for other in range(max(0, tick - 6), min(len(actions), tick + 7))
                  if actions[other, agent] == moves[jump]]
        if nearby:
            shifts.append((tick, agent, nearby))
    rng = np.random.default_rng(seed)
    observations, targets = [original], [actions]
    attempted = {actions.tobytes()}
    for _ in range(12 * count):
        if not shifts:
            break
        variant = actions.copy()
        chosen = rng.choice(len(shifts), size=rng.integers(1, min(4, len(shifts)) + 1), replace=False)
        for index in chosen:
            tick, agent, nearby = shifts[index]
            other = rng.choice(nearby)
            variant[tick, agent], variant[other, agent] = variant[other, agent], variant[tick, agent]
        key = variant.tobytes()
        if key in attempted:
            continue
        attempted.add(key)
        # Only train on variations that still finish the full map.
        env.reset()
        for row in variant:
            env.stage.step(row)
            if env.stage.failed or env.stage.completed:
                break
        if env.stage.completed:
            example = _observe_route(variant, env)
            if example is not None:
                observations.append(example)
                targets.append(variant[:len(example)])
        if len(observations) == count:
            break
    print(json.dumps({"demonstration_routes": len(observations), "attempted_routes": len(attempted)}), flush=True)
    return np.concatenate(observations), np.concatenate(targets)


@torch.inference_mode()
def _greedy_rollout(actor: torch.nn.Module, env: TrainingEnv) -> dict:
    observation, _ = env.reset()
    max_exit = 0
    while env.agents:
        inputs = torch.from_numpy(_array(observation))
        moves = actor(inputs).argmax(dim=-1).tolist()
        observation, _, _, _, _ = env.step(dict(enumerate(moves)))
        max_exit = max(max_exit, env.stage.exit_count)
    return {**env.episode_stats(), "max_exit_agents": max_exit}


def _rank(stats: dict, accuracy: float) -> tuple:
    return (stats["success"], stats["max_exit_agents"], stats["switch"], stats["d2_landed"],
            stats["max_d2_tower_layers"], stats["lift_top"], stats["max_lift_rise_px"],
            stats["d1_agents"], stats["camera_progress_px"], accuracy)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("demonstration", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--updates", type=int, default=4000)
    parser.add_argument("--routes", type=int, default=1, help="Number of verified jump timing variants to collect")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.updates <= 0 or args.routes <= 0 or args.seed < 0:
        parser.error("Expected positive updates and routes and a nonnegative seed")
    if args.output.exists():
        parser.error("Choose a new output checkpoint")

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = source["args"]
    env = _environment(config)
    observations, actions = _examples(args.demonstration, env, args.routes, args.seed)
    actor = _network(source["obs_size"], len(Action), config["hidden_size"], 0.01).to(device)
    actor.load_state_dict(source["actor"])
    evaluator = _network(source["obs_size"], len(Action), config["hidden_size"], 0.01).eval()
    critic = _network(source["state_size"], 1, config["hidden_size"], 1.0)
    critic.load_state_dict(source["critic"])
    fresh_mappo = torch.optim.Adam([*evaluator.parameters(), *critic.parameters()], lr=config["learning_rate"], eps=1e-5)

    features = torch.from_numpy(observations.reshape(-1, observations.shape[-1])).to(device)
    labels = torch.from_numpy(actions.ravel()).to(device)
    class_weights = labels.bincount(minlength=len(Action)).clamp_min(1).float().rsqrt()
    class_weights /= class_weights.mean()
    prior = class_weights[labels] if args.routes > 1 else class_weights[labels].sqrt()
    sampling_weights = prior
    optimizer = torch.optim.Adam(actor.parameters(), lr=0.0005)
    best = None
    for update in range(1, args.updates + 1):
        batch = torch.multinomial(sampling_weights, 512, replacement=True)
        loss = F.cross_entropy(actor(features[batch]), labels[batch])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if update % 100 != 0 and update != args.updates:
            continue

        with torch.inference_mode():
            mistakes = actor(features).argmax(dim=-1) != labels
            accuracy = 1.0 - mistakes.float().mean().item()
            sampling_weights = prior + 3 * mistakes.float()
        evaluator.load_state_dict(actor.state_dict())
        stats = _greedy_rollout(evaluator, env)
        print(json.dumps({"update": update, "expert_action_accuracy": accuracy, **stats}), flush=True)
        rank = _rank(stats, accuracy)
        if best is None or rank > best:
            best = rank
            result = {**source, "actor": evaluator.state_dict(), "optimizer": fresh_mappo.state_dict(),
                      "demonstration": str(args.demonstration), "imitation_updates": update}
            save_checkpoint(args.output, result)
        if stats["success"]:
            break


if __name__ == "__main__":
    main()
