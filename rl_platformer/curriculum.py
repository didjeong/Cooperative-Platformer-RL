"""Use verified clear replays to move the training start toward spawn."""

from dataclasses import dataclass
from hashlib import sha256
import json
from math import lcm
from pathlib import Path

import torch

from .cuda_simulator import encode_world
from .physics import Action
from .training_env import TrainingEnv


GOALS = {"success", "d2_switch", "tower", "team_tower", "team_dismounted", "lift_top"}


def goal_reached(episode: dict, goal: str) -> bool:
    if goal == "d2_switch":
        return bool(episode["d2_landed"] and episode["switch"])
    if goal in {"tower", "team_tower"}:
        return episode["max_d2_tower_layers"] == 4 and (goal == "tower" or bool(episode["team_at_d2"]))
    return bool(episode[goal])


def _replay_worlds(path: Path, *, scenario: str, reward_mode: str, d1_failure_penalty: float,
                   start_goals: dict[int, set[str]] | None = None, solo_curb: bool = False, team_curb: bool = False,
                   legacy_camera_layout: bool = False) -> torch.Tensor:
    replay = json.loads(path.read_text())
    if replay.get("scenario") != scenario or not replay.get("actions"):
        raise ValueError(f"{path} needs a clear replay of {scenario}")
    actions = replay["actions"]
    if start_goals and any(not 0 <= tick < len(actions) for tick in start_goals):
        raise ValueError(f"All starts in {path} must be before its clear")
    env = TrainingEnv(max_steps=len(actions) + 1, scenario=scenario, reward_mode=reward_mode,
                      d1_failure_penalty=d1_failure_penalty, solo_curb=solo_curb, team_curb=team_curb,
                      legacy_camera_layout=legacy_camera_layout)
    env.reset()
    rows = []
    for tick, inputs in enumerate(actions):
        if (not env.agents or len(inputs) != len(env.possible_agents)
                or any(type(action) is not int or not 0 <= action < len(Action) for action in inputs)):
            raise ValueError(f"Invalid curriculum replay action in {path} at tick {tick + 1}")
        if start_goals and tick in start_goals:
            episode = env.episode_stats()
            for goal in start_goals[tick]:
                if (goal_reached(episode, goal)
                        or goal == "d2_switch" and (episode["d2_landed"] or episode["switch"])
                        or goal == "team_tower" and (episode["team_at_d2"] or episode["max_d2_tower_layers"] == 4)):
                    raise ValueError(f"{path} tick {tick} already has progress toward {goal} meant to be learned")
        rows.append(encode_world(env, reset_clock=True))
        env.step(dict(enumerate(inputs)))
    if not env.stage.completed:
        raise ValueError(f"{path} must clear the current map")
    return torch.tensor(rows, dtype=torch.float64)


class ReplayCurriculum:
    def __init__(self, path: Path, *, scenario: str, reward_mode: str, d1_failure_penalty: float,
                 first_tick: int | None, backstep: int, solo_curb: bool = False, team_curb: bool = False,
                 legacy_camera_layout: bool = False) -> None:
        self.worlds = _replay_worlds(path, scenario=scenario, reward_mode=reward_mode,
                                     d1_failure_penalty=d1_failure_penalty, solo_curb=solo_curb, team_curb=team_curb,
                                     legacy_camera_layout=legacy_camera_layout)
        self.first_tick = max(0, len(self.worlds) - 512) if first_tick is None else first_tick
        if not 0 <= self.first_tick < len(self.worlds) or backstep <= 0:
            raise ValueError("Curriculum start must precede the clear and the backstep must be positive")
        self.backstep = backstep

    def frontier_worlds(self) -> torch.Tensor:
        return self.worlds[self.first_tick:self.first_tick + self.backstep]

    def training_worlds(self) -> torch.Tensor:
        end = self.first_tick + 2 * self.backstep
        # Sample the current stretch densely and keep practicing the later sections and spawn.
        focus = self.worlds[self.first_tick:end]
        later_stride = max(4, (len(self.worlds) - end) // len(focus))
        later = self.worlds[end::later_stride]
        spawn = self.worlds[:1].expand(max(1, (len(focus) + len(later)) // 9), -1)
        return torch.cat((focus, later, spawn))

    def advance(self) -> bool:
        if self.first_tick == 0:
            return False
        self.first_tick = max(0, self.first_tick - self.backstep)
        return True


@dataclass(frozen=True, slots=True)
class StartGroup:
    stage: int
    stage_name: str
    name: str
    goal: str
    training: torch.Tensor
    evaluation: torch.Tensor


class StagedReplayCurriculum:
    def __init__(self, path: Path, *, scenario: str, reward_mode: str, d1_failure_penalty: float,
                 solo_curb: bool = False, team_curb: bool = False, legacy_camera_layout: bool = False) -> None:
        contents = path.read_bytes()
        plan = json.loads(contents)
        paths = {name: path.parent / relative for name, relative in plan["replays"].items()}
        stages = plan["stages"]
        self.min_clear_rate = plan.get("min_clear_rate", 0.5)
        if type(self.min_clear_rate) not in (int, float) or not 0 <= self.min_clear_rate <= 1:
            raise ValueError("The minimum curriculum clear rate must be between 0 and 1")
        if not paths or not stages or any(not stage["groups"] or stage["goal"] not in GOALS for stage in stages):
            raise ValueError("The curriculum plan needs replay sources and named groups with supported goals")

        start_goals: dict[str, dict[int, set[str]]] = {name: {} for name in paths}
        training_starts, evaluation_starts = set(), set()
        for stage in stages:
            for group in stage["groups"]:
                for split, starts in (("train", training_starts), ("eval", evaluation_starts)):
                    if not group[split]:
                        raise ValueError(f"Group {group['name']} needs {split} starts")
                    for replay, tick in group[split]:
                        if replay not in paths or type(tick) is not int or tick < 0:
                            raise ValueError(f"Invalid start {replay!r} at {tick!r} in {group['name']}")
                        starts.add((replay, tick))
                        start_goals[replay].setdefault(tick, set()).add(stage["goal"])
        if training_starts & evaluation_starts:
            raise ValueError("Use distinct replay ticks for training and evaluation")

        fingerprint = sha256(contents)
        worlds = {}
        for name, replay_path in paths.items():
            fingerprint.update(sha256(replay_path.read_bytes()).digest())
            worlds[name] = _replay_worlds(replay_path, scenario=scenario, reward_mode=reward_mode,
                                           d1_failure_penalty=d1_failure_penalty, start_goals=start_goals[name],
                                           solo_curb=solo_curb, team_curb=team_curb,
                                           legacy_camera_layout=legacy_camera_layout)
        self.digest = fingerprint.hexdigest()
        self.spawn = next(iter(worlds.values()))[:1]
        self.groups = [
            StartGroup(stage_number, stage["name"], group["name"], stage["goal"],
                       torch.stack([worlds[replay][tick] for replay, tick in group["train"]]),
                       torch.stack([worlds[replay][tick] for replay, tick in group["eval"]]))
            for stage_number, stage in enumerate(stages, start=1)
            for group in stage["groups"]
        ]
        self.index = 0
        self.consecutive_passes = 0
        self.evaluations = 0

    @property
    def complete(self) -> bool:
        return self.index == len(self.groups)

    @property
    def current(self) -> StartGroup:
        return self.groups[min(self.index, len(self.groups) - 1)]

    def describe(self) -> dict:
        return {"stage": self.current.stage, "stage_name": self.current.stage_name,
                "start_group": self.current.name, "goal": self.current.goal,
                "group_index": min(self.index + 1, len(self.groups)), "group_count": len(self.groups)}

    def training_worlds(self) -> torch.Tensor:
        focus = self.current.training
        if self.index == 0:
            return torch.cat((focus.repeat(9, 1), self.spawn.repeat(len(focus), 1)))
        previous = torch.cat([group.training for group in self.groups[:self.index]])
        unit = lcm(len(focus), len(previous))
        return torch.cat((focus.repeat(7 * unit // len(focus), 1),
                          previous.repeat(2 * unit // len(previous), 1),
                          self.spawn.repeat(unit, 1)))

    def record_evaluation(self, goal_rate: float, clear_rate: float) -> bool:
        self.evaluations += 1
        passed = goal_rate >= 0.7 and clear_rate >= self.min_clear_rate
        self.consecutive_passes = self.consecutive_passes + 1 if passed else 0
        if self.consecutive_passes < 2:
            return False
        self.index += 1
        self.consecutive_passes = 0
        return True

    def state_dict(self) -> dict:
        return {"digest": self.digest, "index": self.index, "consecutive_passes": self.consecutive_passes,
                "evaluations": self.evaluations}

    def load_state_dict(self, state: dict) -> None:
        if state["digest"] != self.digest:
            raise ValueError("The checkpoint's curriculum plan or replay inputs differ from this run")
        index, passes, evaluations = (state[key] for key in ("index", "consecutive_passes", "evaluations"))
        if (any(type(value) is not int for value in (index, passes, evaluations))
                or not 0 <= index <= len(self.groups) or not 0 <= passes < 2 or evaluations < 0):
            raise ValueError("Invalid curriculum progress in the checkpoint")
        self.index, self.consecutive_passes, self.evaluations = index, passes, evaluations
