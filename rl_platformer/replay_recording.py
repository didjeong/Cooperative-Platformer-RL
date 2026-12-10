"""Keep the actions of selected completed training episodes across PPO rollouts."""

import json
from pathlib import Path

import torch
from torch import distributed as dist

from .replay import REPLAY_VERSION, episode_milestones


class ReplayRecorder:
    def __init__(self, output: Path, *, scenario: str, seed: int, max_steps: int, rollout_steps: int, limit: int,
                 workers: int = 1, rank: int = 0, reward_mode: str = "sparse", d1_failure_penalty: float = 0.0,
                 solo_curb: bool = False, team_curb: bool = False, legacy_camera_layout: bool = False,
                 d1_approach_points: float = 0.0):
        self.output = output
        self.scenario = scenario
        self.seed = seed
        self.reward_mode = reward_mode
        self.d1_failure_penalty = d1_failure_penalty
        self.solo_curb = solo_curb
        self.team_curb = team_curb
        self.legacy_camera_layout = legacy_camera_layout
        self.d1_approach_points = d1_approach_points
        # Keep a full episode even when its final tick is near the start of the rollout.
        self.capacity = max_steps + rollout_steps
        self.limit = limit
        self.workers = workers
        self.rank = rank
        self.ticks = 0
        self.step_offset = 0
        self.history = None
        self.saved: dict[str, int] = {}

    def record(self, actions, episodes: list[dict], locations: list[tuple[int, int]]) -> None:
        batch = torch.as_tensor(actions)
        if self.history is None:
            self.history = batch.new_empty((self.capacity, *batch.shape[1:]), dtype=torch.uint8)
        offset = self.ticks % self.capacity
        count = min(len(batch), self.capacity - offset)
        self.history[offset:offset + count].copy_(batch[:count])
        self.history[:len(batch) - count].copy_(batch[count:])

        local_envs = batch.shape[1]
        envs = local_envs * self.workers
        provisional = self.saved.copy()
        candidates = []
        for episode, (tick, index) in zip(episodes, locations, strict=True):
            targets = [name for name in episode_milestones(episode, self.scenario) if provisional.get(name, 0) < self.limit]
            if targets:
                candidates.append((tick, self.rank * local_envs + index, episode, targets))
                for target in targets:
                    provisional[target] = provisional.get(target, 0) + 1
        if self.workers > 1:
            gathered = [None] * self.workers
            dist.all_gather_object(gathered, candidates)
            candidates = sorted((candidate for group in gathered for candidate in group), key=lambda entry: entry[:2])

        for tick, environment, episode, milestones in candidates:
            targets = [name for name in milestones if self.saved.get(name, 0) < self.limit]
            if not targets:
                continue
            for target in targets:
                self.saved[target] = self.saved.get(target, 0) + 1
            rank, index = divmod(environment, local_envs)
            if rank != self.rank:
                continue
            end = self.ticks + tick + 1
            length = episode["length"]
            start = (end - length) % self.capacity
            count = min(length, self.capacity - start)
            inputs = self.history[start:start + count, index].tolist()
            if count < length:
                inputs.extend(self.history[:length - count, index].tolist())
            end_steps = self.step_offset + end * envs
            replay = {
                "version": REPLAY_VERSION, "source": "training", "scenario": self.scenario, "training_seed": self.seed,
                "reward_mode": self.reward_mode, "d1_failure_penalty": self.d1_failure_penalty,
                "solo_curb": self.solo_curb, "team_curb": self.team_curb, "legacy_camera_layout": self.legacy_camera_layout,
                "d1_approach_points": self.d1_approach_points,
                "env_steps": end_steps, "envs": envs, "environment": environment,
                "captured_milestones": targets, "episode": episode, "actions": inputs,
            }
            self.output.mkdir(parents=True, exist_ok=True)
            path = self.output / f"steps-{end_steps:012d}-env-{environment:05d}.json"
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(replay) + "\n", encoding="utf-8")
            temporary.replace(path)
        self.ticks += len(batch)
