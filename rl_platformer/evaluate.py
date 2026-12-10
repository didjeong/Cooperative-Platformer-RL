"""Evaluate a checkpoint from the map spawn and save the first successful rollout."""

from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
import torch

from .replay import REPLAY_VERSION
from .train import _array, _checkpoint_actor, _environment_options, _saved_actor_spec, _summary
from .training_env import TrainingEnv


@torch.inference_mode()
def evaluate(checkpoint_path: Path, episodes: int, seed: int, greedy: bool, output: Path | None) -> dict:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["args"]
    max_steps = config["max_episode_steps"]
    actor = _checkpoint_actor(checkpoint).eval()
    env_options = _environment_options(config, _saved_actor_spec(checkpoint), checkpoint=checkpoint)

    rng = torch.Generator().manual_seed(seed)
    envs = [TrainingEnv(max_steps=max_steps, **env_options) for _ in range(episodes)]
    observations = np.stack([_array(env.reset()[0]) for env in envs])
    active = list(range(episodes))
    actions = [torch.empty((max_steps, len(env.possible_agents)), dtype=torch.int64) for env in envs] if output else []
    records = []
    for tick in range(max_steps):
        logits = actor(torch.from_numpy(observations[active]))
        if greedy:
            chosen = logits.argmax(dim=-1)
        else:
            probabilities = logits.flatten(0, 1).softmax(dim=-1)
            chosen = torch.multinomial(probabilities, 1, generator=rng).reshape(logits.shape[:-1])
        remaining = []
        for row, index in zip(chosen, active, strict=True):
            if output is not None:
                actions[index][tick] = row
            after, _, _, truncated, infos = envs[index].step(dict(enumerate(row.tolist())))
            observations[index] = _array(after)
            if envs[index].agents:
                remaining.append(index)
                continue
            episode = {**infos[0], "timeout": truncated[0]}
            records.append(episode)
            if output is not None and episode["success"]:
                replay = {
                    "version": REPLAY_VERSION, "source": "checkpoint", "scenario": env_options["scenario"],
                    "reward_mode": env_options["reward_mode"], "d1_failure_penalty": env_options["d1_failure_penalty"],
                    "seed": seed, "solo_curb": env_options["solo_curb"], "d1_approach_points": env_options["d1_approach_points"],
                    "team_curb": env_options["team_curb"], "legacy_camera_layout": env_options["legacy_camera_layout"],
                    "env_steps": checkpoint["env_steps"], "max_episode_steps": max_steps,
                    "episode": episode, "actions": actions[index][:tick + 1].tolist(),
                }
                with output.open("x") as target:
                    json.dump(replay, target)
                    target.write("\n")
                output = None
                actions.clear()
        active = remaining
        if not active:
            break
    return {"env_episodes": checkpoint.get("env_episodes"), "env_steps": checkpoint["env_steps"],
            "seed": seed, "greedy": greedy, **_summary(records, team_size=len(envs[0].possible_agents))}


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--episodes", type=int, default=32)
    parser.add_argument("--seed", type=int, default=10019)
    parser.add_argument("--greedy", action="store_true")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.episodes <= 0 or args.seed < 0:
        parser.error("Expected a positive episode count and a nonnegative seed")
    if args.replay is not None and (args.replay.suffix != ".json" or args.replay.exists()):
        parser.error("The replay output must be a new JSON file")
    torch.set_num_threads(1)
    print(json.dumps(evaluate(args.checkpoint, args.episodes, args.seed, args.greedy, args.replay)))


if __name__ == "__main__":
    main()
