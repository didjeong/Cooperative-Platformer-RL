"""Train a shared actor and centralized team critic with PPO."""

import argparse
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from datetime import timedelta
import json
from math import ceil, isfinite, sqrt
import os
from pathlib import Path
from shutil import which
import signal
import sys
from time import monotonic

import numpy as np
import torch
from torch import distributed as dist, nn
from torch.distributions import Categorical
from torch.nn.parallel import DistributedDataParallel

from .artifact_io import save_checkpoint
from .map_stage import CAMERA_SCENARIOS, MAP_SCENARIOS, REWARD_MODES, scenario_team_size
from .physics import Action
from .training_env import TrainingEnv


def _network(inputs: int, outputs: int, width: int, output_gain: float) -> nn.Sequential:
    first = nn.Linear(inputs, width)
    second = nn.Linear(width, width)
    head = nn.Linear(width, outputs)
    for layer, gain in ((first, sqrt(2)), (second, sqrt(2)), (head, output_gain)):
        nn.init.orthogonal_(layer.weight, gain=gain)
        nn.init.zeros_(layer.bias)
    return nn.Sequential(first, nn.ReLU(), second, nn.ReLU(), head)


def _make_actor(architecture: str, observation_size: int, width: int, *, version: int,
                personal_coins: bool = False, team_size: int = 4) -> nn.Module:
    if architecture == "camera-attention":
        from .camera_actor import CameraAttentionActor, RelationalCameraActor

        if version in (2, 3):
            return RelationalCameraActor(observation_size, width, personal_coins=personal_coins,
                                         team_size=team_size, include_laser=version == 3)
        if version == 1:
            return CameraAttentionActor(observation_size, width)
    if architecture == "mlp" and version == 1:
        return _network(observation_size, len(Action), width, 0.01)
    raise ValueError(f"Unsupported actor architecture: {architecture} version {version}")


def _saved_actor_spec(checkpoint: dict) -> tuple[str, int]:
    return checkpoint.get("actor_architecture", "mlp"), checkpoint.get("actor_version", 1)


def _uses_supports(architecture: str, version: int) -> bool:
    return architecture == "camera-attention" and version in (2, 3)


def _uses_laser(architecture: str, version: int) -> bool:
    return (architecture, version) == ("camera-attention", 3)


def _environment_options(config: dict, actor_spec: tuple[str, int], *, checkpoint: dict | None = None) -> dict:
    scenario = config["scenario"]
    layout = checkpoint if checkpoint is not None else {}
    legacy_default = checkpoint is not None
    return dict(
        scenario=scenario,
        reward_mode=config.get("reward_mode", "sparse"),
        d1_failure_penalty=config.get("d1_failure_penalty", 0.0),
        d1_approach_points=config.get("d1_approach_points", 0.0),
        d2_landing_bonus=config.get("d2_landing_bonus", 0.0),
        lift_dismount_bonus=config.get("lift_dismount_bonus", 0.0),
        solo_curb=scenario == "solo-camera" and layout.get("solo_curb", legacy_default),
        team_curb=scenario == "team-camera" and layout.get("team_curb", legacy_default),
        legacy_camera_layout=scenario in CAMERA_SCENARIOS and layout.get("legacy_camera_layout", legacy_default),
        include_supports=_uses_supports(*actor_spec),
        include_laser=_uses_laser(*actor_spec),
    )


def _checkpoint_actor(checkpoint: dict) -> nn.Module:
    architecture, version = _saved_actor_spec(checkpoint)
    args = checkpoint["args"]
    actor = _make_actor(architecture, checkpoint["obs_size"], args["hidden_size"], version=version,
                        personal_coins=args.get("reward_mode") == "personal-coins",
                        team_size=scenario_team_size(args["scenario"]))
    actor.load_state_dict(checkpoint["actor"])
    return actor


def _gae(rewards, values, next_values, terminated, truncated, gamma, gae_lambda):
    if rewards.ndim == 3:
        terminated = terminated[..., None]
        truncated = truncated[..., None]
    # Time limits bootstrap from the last state, then end the advantage trace.
    residual = rewards + gamma * next_values * ~terminated - values
    continuing = ~(terminated | truncated)
    advantages = np.empty_like(rewards)
    carry = np.zeros_like(rewards[0])
    for tick in range(len(rewards) - 1, -1, -1):
        carry = residual[tick] + gamma * gae_lambda * continuing[tick] * carry
        advantages[tick] = carry
    return advantages, advantages + values


RolloutArray = np.ndarray | torch.Tensor


@dataclass(slots=True)
class Rollout:
    observations: RolloutArray
    states: RolloutArray
    next_states: RolloutArray
    actions: RolloutArray
    log_probs: RolloutArray
    values: RolloutArray
    rewards: RolloutArray
    terminated: RolloutArray
    truncated: RolloutArray


def _array(observations: dict[int, np.ndarray]) -> np.ndarray:
    return np.stack([observations[index] for index in range(len(observations))])


class ActorCritic(nn.Module):
    def __init__(self, actor: nn.Module, critic: nn.Module) -> None:
        super().__init__()
        self.actor = actor
        self.critic = critic

    def forward(self, observations: torch.Tensor, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.actor(observations), self.critic(states).squeeze(-1)


class Trainer:
    def __init__(self, args: argparse.Namespace, device: torch.device) -> None:
        self.args = args
        self.device = device
        self.restored_episodes = 0
        self.restored_curriculum = None
        self.workers = dist.get_world_size() if dist.is_initialized() else 1
        self.rank = dist.get_rank() if self.workers > 1 else 0
        requested = getattr(args, "actor_architecture", None)
        resume = getattr(args, "resume", None)
        init_actor = getattr(args, "init_actor", None)
        source = resume or init_actor
        saved = torch.load(source, map_location="cpu", weights_only=True) if source else None
        if saved is not None:
            self.actor_architecture, self.actor_version = _saved_actor_spec(saved)
            if requested is not None and requested != self.actor_architecture:
                raise ValueError("The requested actor architecture differs from the checkpoint's")
            if init_actor and args.hidden_size != saved["args"]["hidden_size"]:
                raise ValueError("--init-actor requires the checkpoint's --hidden-size")
        else:
            self.actor_architecture = requested or "mlp"
            self.actor_version = 3 if self.actor_architecture == "camera-attention" else 1
        if self.actor_architecture == "camera-attention" and args.scenario not in CAMERA_SCENARIOS:
            raise ValueError("Camera attention requires a camera scenario")
        self.env_options = _environment_options(
            vars(args), (self.actor_architecture, self.actor_version), checkpoint=saved if resume is not None else None,
        )
        self.reward_mode = self.env_options["reward_mode"]
        self.personal_coins = self.reward_mode == "personal-coins"
        self.d1_failure_penalty = self.env_options["d1_failure_penalty"]
        self.d1_approach_points = self.env_options["d1_approach_points"]
        self.d2_landing_bonus = self.env_options["d2_landing_bonus"]
        self.lift_dismount_bonus = self.env_options["lift_dismount_bonus"]
        self.solo_curb = self.env_options["solo_curb"]
        self.team_curb = self.env_options["team_curb"]
        self.legacy_camera_layout = self.env_options["legacy_camera_layout"]
        local_envs = args.envs // self.workers
        self.replay_recorder = None
        if getattr(args, "record_replays", 0):
            from .replay_recording import ReplayRecorder

            self.replay_recorder = ReplayRecorder(
                Path(args.output) / "replays", scenario=args.scenario, seed=args.seed, max_steps=args.max_episode_steps,
                rollout_steps=args.rollout_steps, limit=args.record_replays, workers=self.workers, rank=self.rank,
                reward_mode=self.reward_mode, d1_failure_penalty=self.d1_failure_penalty, solo_curb=self.solo_curb,
                team_curb=self.team_curb, legacy_camera_layout=self.legacy_camera_layout,
                d1_approach_points=self.d1_approach_points,
            )
        self.simulator = None
        if getattr(args, "simulator", "python") == "cuda":
            from .cuda_simulator import CudaSimulator

            self.simulator = CudaSimulator(
                local_envs, max_steps=getattr(args, "curriculum_episode_steps", None) or args.max_episode_steps,
                device=device, **self.env_options,
            )
            self.observations = self.simulator.observations
            self.states = self.simulator.states
        else:
            self.envs = [
                TrainingEnv(max_steps=args.max_episode_steps, **self.env_options)
                for _ in range(local_envs)
            ]
            self.observations = np.stack([_array(env.reset(seed=args.seed + i)[0]) for i, env in enumerate(self.envs)])
            self.states = np.stack([env.state() for env in self.envs])
        self.actor = _make_actor(
            self.actor_architecture, self.observations.shape[-1], args.hidden_size,
            version=self.actor_version, personal_coins=self.personal_coins, team_size=self.observations.shape[1],
        )
        if init_actor:
            try:
                self.actor.load_state_dict(saved["actor"], strict=True)
            except RuntimeError as error:
                raise ValueError("--init-actor requires weights compatible with the target observations") from error
        self.actor.to(device)
        agents = self.observations.shape[1]
        self.reward_shape = (agents,) if self.personal_coins and agents > 1 else ()
        self.critic = _network(self.states.shape[-1], agents if self.personal_coins else 1,
                               args.hidden_size, 1.0).to(device)
        self.model = ActorCritic(self.actor, self.critic)
        if self.workers > 1:
            self.model = DistributedDataParallel(self.model, device_ids=[device.index], broadcast_buffers=False,
                                                 gradient_as_bucket_view=True)
            torch.cuda.manual_seed(args.seed + self.rank)
        self.parameters = [*self.actor.parameters(), *self.critic.parameters()]
        self.optimizer = torch.optim.Adam(
            self.parameters, lr=args.learning_rate, eps=1e-5, fused=True if self.simulator is not None else None,
        )

    def collect(self, steps: int) -> tuple[Rollout, list[dict]]:
        if self.simulator is not None:
            return self._collect_cuda(steps)
        batch_shape = (steps, len(self.envs))
        value_shape = (*batch_shape, *self.reward_shape)
        rollout = Rollout(
            observations=np.empty((steps, *self.observations.shape), dtype=np.float32),
            states=np.empty((steps, *self.states.shape), dtype=np.float32),
            next_states=np.empty((steps, *self.states.shape), dtype=np.float32),
            actions=np.empty((*batch_shape, self.observations.shape[1]), dtype=np.int64),
            log_probs=np.empty((*batch_shape, self.observations.shape[1]), dtype=np.float32),
            values=np.empty(value_shape, dtype=np.float32),
            rewards=np.empty(value_shape, dtype=np.float32),
            terminated=np.empty(batch_shape, dtype=bool),
            truncated=np.empty(batch_shape, dtype=bool),
        )
        episodes = []
        locations = [] if self.replay_recorder is not None else None
        for tick in range(steps):
            rollout.observations[tick] = self.observations
            rollout.states[tick] = self.states
            with torch.inference_mode():
                logits = self.actor(torch.as_tensor(self.observations, device=self.device))
                policy = Categorical(logits=logits, validate_args=False)
                actions = policy.sample()
                log_probs = policy.log_prob(actions)
                values = self.critic(torch.as_tensor(self.states, device=self.device)).squeeze(-1)
            rollout.actions[tick] = actions.cpu().numpy()
            rollout.log_probs[tick] = log_probs.cpu().numpy()
            rollout.values[tick] = values.cpu().numpy()

            for index, env in enumerate(self.envs):
                actions_by_agent = dict(enumerate(rollout.actions[tick, index].tolist()))
                observations, rewards, terminated, truncated, infos = env.step(actions_by_agent)
                rollout.rewards[tick, index] = list(rewards.values()) if self.reward_shape else rewards[0]
                rollout.terminated[tick, index] = terminated[0]
                rollout.truncated[tick, index] = truncated[0]
                next_state = env.state()
                rollout.next_states[tick, index] = next_state
                if terminated[0] or truncated[0]:
                    episodes.append({**infos[0], "timeout": truncated[0]})
                    if locations is not None:
                        locations.append((tick, index))
                    observations, _ = env.reset()
                    next_state = env.state()
                self.observations[index] = _array(observations)
                self.states[index] = next_state
        if self.replay_recorder is not None:
            self.replay_recorder.record(rollout.actions, episodes, locations)
        return rollout, episodes

    @torch.no_grad()
    def _collect_cuda(self, steps: int) -> tuple[Rollout, list[dict]]:
        simulator = self.simulator
        results = simulator.allocate_results(steps)
        action_shape = (steps, *self.observations.shape[:2])
        rollout = Rollout(
            observations=self.observations.new_empty((steps, *self.observations.shape)),
            states=self.states.new_empty((steps, *self.states.shape)),
            next_states=results.next_states,
            actions=torch.empty(action_shape, dtype=torch.int64, device=self.device),
            log_probs=self.observations.new_empty(action_shape),
            values=torch.empty_like(results.rewards),
            rewards=results.rewards,
            terminated=results.terminated,
            truncated=results.truncated,
        )
        for tick in range(steps):
            rollout.observations[tick].copy_(self.observations)
            rollout.states[tick].copy_(self.states)
            policy = Categorical(logits=self.actor(self.observations), validate_args=False)
            actions = policy.sample()
            rollout.actions[tick].copy_(actions)
            rollout.log_probs[tick].copy_(policy.log_prob(actions))
            rollout.values[tick].copy_(self.critic(self.states).squeeze(-1))
            simulator.step(actions, results.at(tick))
        locations = [] if self.replay_recorder is not None else None
        episodes = simulator.read_episodes(results.episodes, locations=locations)
        if self.replay_recorder is not None:
            self.replay_recorder.record(rollout.actions, episodes, locations)
        return rollout, episodes

    def update(self, rollout: Rollout) -> dict:
        args, device = self.args, self.device
        with torch.no_grad():
            next_values = self.critic(torch.as_tensor(rollout.next_states, device=device)).squeeze(-1).contiguous()
            if self.simulator is None:
                advantages, returns = _gae(
                    rollout.rewards, rollout.values, next_values.cpu().numpy(), rollout.terminated, rollout.truncated,
                    args.gamma, args.gae_lambda,
                )
            else:
                advantages, returns = self.simulator.advantages(
                    rollout.rewards, rollout.values, next_values, rollout.terminated, rollout.truncated,
                    args.gamma, args.gae_lambda,
                )
        count = rollout.terminated.shape[0] * rollout.terminated.shape[1]
        agents, obs_size = self.observations.shape[1:]
        observations = torch.as_tensor(rollout.observations.reshape(count, agents, obs_size), device=device)
        states = torch.as_tensor(rollout.states.reshape(count, -1), device=device)
        actions = torch.as_tensor(rollout.actions.reshape(count, agents), device=device)
        old_log_probs = torch.as_tensor(rollout.log_probs.reshape(count, agents), device=device)
        advantages = torch.as_tensor(advantages.reshape(count, -1), device=device)
        if self.workers > 1:
            samples = advantages.double()
            moments = torch.stack((samples.sum(), samples.square().sum()))
            dist.all_reduce(moments)
            mean, second_moment = moments / (advantages.numel() * self.workers)
            deviation = (second_moment - mean.square()).clamp_min(0).sqrt()
        else:
            mean, deviation = advantages.mean(), advantages.std(unbiased=False)
        advantages = (advantages - mean) / (deviation + 1e-8)
        returns = torch.as_tensor(returns.reshape(count, *self.reward_shape), device=device)

        totals = torch.zeros(3, device=device)
        updates = 0
        minibatch_size = args.minibatch_size // self.workers
        for _ in range(args.epochs):
            for indices in torch.randperm(count, device=device).split(minibatch_size):
                logits, predicted_values = self.model(observations[indices], states[indices])
                policy = Categorical(logits=logits, validate_args=False)
                ratios = (policy.log_prob(actions[indices]) - old_log_probs[indices]).exp()
                advantage = advantages[indices]
                clipped = ratios.clamp(0.8, 1.2)
                actor_loss = -torch.minimum(ratios * advantage, clipped * advantage).mean()
                value_loss = (predicted_values - returns[indices]).square().mean()
                entropy = policy.entropy().mean()
                loss = actor_loss + 0.5 * value_loss - args.entropy_coef * entropy
                self.optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters, 0.5, error_if_nonfinite=True)
                self.optimizer.step()
                totals += torch.stack((actor_loss.detach(), value_loss.detach(), entropy.detach()))
                updates += 1

        if self.workers > 1:
            dist.all_reduce(totals)
        actor_loss, value_loss, entropy = (totals / (updates * self.workers)).tolist()
        return {"actor_loss": actor_loss, "value_loss": value_loss, "entropy": entropy}

    def evaluate(self, start_worlds: torch.Tensor | None = None, *, seed_offset: int = 0) -> list[dict]:
        if self.simulator is not None:
            return self._evaluate_cuda(start_worlds, seed_offset=seed_offset)
        actor = deepcopy(self.actor).cpu().eval()
        env = TrainingEnv(max_steps=self.args.max_episode_steps, **self.env_options)
        rng = torch.Generator().manual_seed(self.args.seed + 10_000 + seed_offset)
        episodes = []
        with torch.inference_mode():
            for _ in range(self.args.eval_episodes):
                observations, _ = env.reset()
                while env.agents:
                    probabilities = actor(torch.from_numpy(_array(observations))).softmax(dim=-1)
                    actions = torch.multinomial(probabilities, 1, generator=rng).squeeze(-1).tolist()
                    observations, _, terminated, truncated, infos = env.step(dict(enumerate(actions)))
                    if terminated[0] or truncated[0]:
                        episodes.append({**infos[0], "timeout": truncated[0]})
        return episodes

    @torch.no_grad()
    def _evaluate_cuda(self, start_worlds: torch.Tensor | None = None, *, seed_offset: int = 0) -> list[dict]:
        from .cuda_simulator import CudaSimulator

        args = self.args
        local_episodes = args.eval_episodes // self.workers
        max_steps = args.max_episode_steps
        if start_worlds is not None and args.curriculum_episode_steps is not None:
            max_steps = args.curriculum_episode_steps
        simulator = CudaSimulator(
            local_episodes, max_steps=max_steps, device=self.device, **self.env_options,
        )
        rng = torch.Generator(device=self.device).manual_seed(args.seed + 10_000 + self.rank + seed_offset)
        if start_worlds is not None:
            simulator.set_reset_worlds(start_worlds, seed=args.seed + 20_000 + self.rank + seed_offset)

        def select_actions(batch):
            probabilities = self.actor(batch.observations).reshape(-1, len(Action)).softmax(dim=-1)
            return torch.multinomial(probabilities, 1, generator=rng).reshape(batch.batch, -1)

        episodes, _ = simulator.rollout_episodes(select_actions)
        return episodes

    def checkpoint(self, path: Path, env_steps: int, *, env_episodes: int = 0,
                   curriculum_state: dict | None = None) -> None:
        checkpoint = {
            "actor": self.actor.state_dict(), "critic": self.critic.state_dict(),
            "actor_architecture": self.actor_architecture, "actor_version": self.actor_version,
            "solo_curb": self.solo_curb,
            "team_curb": self.team_curb,
            "legacy_camera_layout": self.legacy_camera_layout,
            "optimizer": self.optimizer.state_dict(), "env_steps": env_steps, "env_episodes": env_episodes,
            "args": vars(self.args), "obs_size": self.observations.shape[-1], "state_size": self.states.shape[-1],
        }
        if curriculum_state is not None:
            checkpoint["curriculum_state"] = curriculum_state
        save_checkpoint(path, checkpoint)

    def restore(self, path: Path) -> int:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True) if self.rank == 0 else None
        if self.workers > 1:
            payload = [checkpoint]
            dist.broadcast_object_list(payload, src=0, device=self.device)
            checkpoint = payload[0]
        saved_args = checkpoint["args"]
        if (saved_args["scenario"], saved_args.get("reward_mode", "sparse")) != (self.args.scenario, self.reward_mode):
            raise ValueError("Resume requires the checkpoint's scenario and reward mode")
        if (checkpoint["obs_size"], checkpoint["state_size"]) != (self.observations.shape[-1], self.states.shape[-1]):
            raise ValueError("Resume checkpoint observation sizes do not match the environment")
        if _saved_actor_spec(checkpoint) != (self.actor_architecture, self.actor_version):
            raise ValueError("Resume requires the checkpoint's actor architecture and version")
        env_steps = checkpoint["env_steps"]
        env_episodes = checkpoint.get("env_episodes", 0)
        if not isinstance(env_steps, int) or env_steps < 0:
            raise ValueError("Invalid checkpoint step count")
        if not isinstance(env_episodes, int) or not 0 <= env_episodes <= env_steps:
            raise ValueError("Invalid checkpoint episode count")
        step_target = self.args.steps
        episode_target = getattr(self.args, "episodes", None)
        if step_target is not None and env_steps >= step_target:
            raise ValueError("--steps must exceed the checkpoint's recorded step count")
        if episode_target is not None and env_episodes >= episode_target:
            raise ValueError("--episodes must exceed the checkpoint's recorded episode count")

        self.actor.load_state_dict(checkpoint["actor"])
        self.critic.load_state_dict(checkpoint["critic"])
        optimizer = checkpoint["optimizer"]
        for saved, current in zip(optimizer["param_groups"], self.optimizer.param_groups, strict=True):
            for key in ("lr", "fused", "foreach", "capturable"):
                saved[key] = current[key]
        self.optimizer.load_state_dict(optimizer)
        self.restored_episodes = env_episodes
        self.restored_curriculum = checkpoint.get("curriculum_state")
        if self.replay_recorder is not None:
            self.replay_recorder.step_offset = env_steps
        return env_steps

    @classmethod
    def from_checkpoint(cls, path: Path, checkpoint: dict, device: torch.device, **config_overrides) -> "Trainer":
        """Restore a saved trainer for imitation or evaluation using a fresh batch."""
        args = argparse.Namespace(**{
            **checkpoint["args"], "resume": str(path), "envs": 1, "steps": None,
            "episodes": None, "record_replays": 0, **config_overrides,
        })
        trainer = cls(args, device)
        trainer.restore(path)
        return trainer


def _summary(episodes: list[dict], device: torch.device | None = None, *, goal: str | None = None,
             team_size: int = 4) -> dict:
    count = len(episodes)
    clears = sum(episode["success"] for episode in episodes)
    fields = {
        "episodes": count, "clears": clears,
        "d1_approached": sum(episode.get("d1_approached", False) for episode in episodes),
        "max_d1_approach_px": max((episode.get("d1_approach_px", 0) for episode in episodes), default=0),
        "all_across_d1": sum(episode["d1_agents"] == team_size for episode in episodes),
        "max_d1_agents": max((episode["d1_agents"] for episode in episodes), default=0),
        "lift_top": sum(episode["lift_top"] for episode in episodes),
        "switches": sum(episode["switch"] for episode in episodes),
        "d1_failures": sum(episode["d1_failure"] for episode in episodes),
        "d1_failures_after_team_crossed": sum(
            episode["d1_failure"] and episode["d1_agents"] == team_size for episode in episodes
        ),
        "timeouts": sum(episode["timeout"] for episode in episodes),
        "respawns": sum(episode["respawns"] for episode in episodes),
        "coins_collected": sum(episode.get("coins_collected", 0) for episode in episodes),
        "max_camera_progress_px": max((episode.get("camera_progress_px", 0) for episode in episodes), default=0),
        "max_lift_rise_px": max((episode.get("max_lift_rise_px", 0) for episode in episodes), default=0),
        "max_d2_tower_layers": max((episode.get("max_d2_tower_layers", 0) for episode in episodes), default=0),
        "d2_landings": sum(episode.get("d2_landed", False) for episode in episodes),
        "teams_boarded": sum(episode.get("team_boarded", False) for episode in episodes),
        "teams_dismounted": sum(episode.get("team_dismounted", False) for episode in episodes),
        "teams_at_d2": sum(episode.get("team_at_d2", False) for episode in episodes),
        "towers_before_respawn": sum(episode.get("tower_before_respawn", False) for episode in episodes),
    }
    if goal is not None:
        from .curriculum import goal_reached

        fields["goal_successes"] = sum(goal_reached(episode, goal) for episode in episodes)
    if dist.is_initialized():
        counts = torch.tensor(list(fields.values()), dtype=torch.int64, device=device)
        gathered = [torch.empty_like(counts) for _ in range(dist.get_world_size())]
        dist.all_gather(gathered, counts)
        batches = [dict(zip(fields, row, strict=True)) for row in torch.stack(gathered).tolist()]
        fields = {key: sum(batch[key] for batch in batches) for key in fields}
        for key in ("max_d1_agents", "max_camera_progress_px", "max_lift_rise_px", "max_d2_tower_layers"):
            fields[key] = max(batch[key] for batch in batches)
    fields["clear_rate"] = fields["clears"] / fields["episodes"] if fields["episodes"] else None
    if goal is not None:
        fields["goal_rate"] = fields["goal_successes"] / fields["episodes"] if fields["episodes"] else None
    return fields


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume", metavar="CHECKPOINT", help="Restore the policy, critic, optimizer, and progress")
    actor = parser.add_mutually_exclusive_group()
    actor.add_argument("--init-actor", metavar="CHECKPOINT",
                       help="Start a new run with the checkpoint's actor and a fresh critic and optimizer")
    actor.add_argument("--actor-architecture", choices=("mlp", "camera-attention"),
                       help="Choose the shared actor. Defaults to MLP or inherits the resumed checkpoint.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--simulator", choices=("python", "cuda"),
                        help="Defaults to CUDA on Linux with --device cuda and nvcc, otherwise to Python")
    parser.add_argument("--scenario", choices=MAP_SCENARIOS, default="map")
    parser.add_argument("--reward-mode", choices=REWARD_MODES, default="sparse")
    parser.add_argument("--d1-failure-penalty", type=float, default=0.0, metavar="POINTS",
                        help="Team score points deducted once on D1 failure")
    parser.add_argument("--d1-approach-points", type=float, default=0.0, metavar="POINTS",
                        help="Solo score points for reaching the D1 takeoff point, earned on new progress")
    parser.add_argument("--d2-landing-bonus", type=float, default=0.0, metavar="REWARD",
                        help="Team training reward for the first landing on the far side of D2")
    parser.add_argument("--lift-dismount-bonus", type=float, default=0.0, metavar="REWARD",
                        help="Team training reward for the first dismount by the entire team")
    curriculum = parser.add_mutually_exclusive_group()
    curriculum.add_argument("--curriculum-replay", type=Path,
                            help="Use states from a successful replay as CUDA training starts")
    curriculum.add_argument("--curriculum-plan", type=Path,
                            help="Use named stages with distinct training and evaluation replay ticks")
    parser.add_argument("--curriculum-first-tick", type=int,
                        help="First replay tick eligible as a training start")
    parser.add_argument("--curriculum-backstep", type=int, default=128,
                        help="Move the curriculum frontier back this many ticks when it reaches 60%% clearance")
    parser.add_argument("--curriculum-episode-steps", type=int,
                        help="Time limit for curriculum starts. Full map evaluation uses --max-episode-steps.")
    parser.add_argument("--seed", type=int, default=0)
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--steps", type=int, help="Total team steps (default: 10000000)")
    target.add_argument("--episodes", type=int, help="Total completed training team episodes")
    parser.add_argument("--envs", type=int, default=32)
    parser.add_argument("--rollout-steps", type=int, default=256)
    parser.add_argument("--max-episode-steps", type=int, default=6000)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--gamma", type=float, default=0.999)
    parser.add_argument("--gae-lambda", type=float, default=0.99)
    parser.add_argument("--save-every", type=int, default=100_000)
    evaluation = parser.add_mutually_exclusive_group()
    evaluation.add_argument("--eval-every", type=int, help="Evaluation interval in team steps (default: 500000)")
    evaluation.add_argument("--eval-every-episodes", type=int, help="Evaluation interval in completed training episodes")
    parser.add_argument("--eval-episodes", type=int, default=8)
    parser.add_argument("--target-clear-rate", type=float, metavar="RATE",
                        help="Stop when a full-map evaluation reaches this clearance rate")
    parser.add_argument("--record-replays", type=int, default=0, metavar="N",
                        help="Save up to N training episodes per milestone as replay JSON")
    parser.add_argument("--wall-seconds", type=int)
    args = parser.parse_args()
    if args.steps is None and args.episodes is None and args.target_clear_rate is None:
        args.steps = 10_000_000
    if args.eval_every is None and args.eval_every_episodes is None:
        args.eval_every = 500_000
    if args.resume and args.init_actor:
        parser.error("Choose actor initialization or checkpoint resume")
    if args.actor_architecture == "camera-attention" and args.scenario not in CAMERA_SCENARIOS:
        parser.error("Camera attention requires --scenario team-camera or --scenario solo-camera")
    if args.simulator is None:
        cuda_simulation = args.device == "cuda" and sys.platform == "linux" and which("nvcc") is not None
        args.simulator = "cuda" if cuda_simulation else "python"
    target_count = args.episodes if args.episodes is not None else args.steps
    eval_every = args.eval_every_episodes if args.eval_every_episodes is not None else args.eval_every
    counts = (target_count, args.envs, args.rollout_steps, args.max_episode_steps, args.hidden_size,
              args.minibatch_size, args.epochs, args.save_every, eval_every, args.eval_episodes)
    if any(count is not None and count <= 0 for count in counts) or (args.wall_seconds is not None and args.wall_seconds <= 0):
        parser.error("Counts and limits must be positive")
    if args.target_clear_rate is not None and not 0 < args.target_clear_rate <= 1:
        parser.error("--target-clear-rate must be greater than 0 and at most 1")
    if args.record_replays < 0:
        parser.error("--record-replays must be nonnegative")
    if not (0 < args.gamma <= 1 and 0 <= args.gae_lambda <= 1):
        parser.error("Gamma and GAE lambda must be valid discounts")
    if args.seed < 0 or not isfinite(args.learning_rate) or args.learning_rate <= 0:
        parser.error("Expected a nonnegative seed and a positive finite learning rate")
    if not isfinite(args.entropy_coef) or args.entropy_coef < 0:
        parser.error("Expected a finite nonnegative entropy coefficient")
    if not isfinite(args.d1_failure_penalty) or args.d1_failure_penalty < 0:
        parser.error("--d1-failure-penalty must be finite and nonnegative")
    if not isfinite(args.d1_approach_points) or args.d1_approach_points < 0:
        parser.error("--d1-approach-points must be finite and nonnegative")
    if args.d1_approach_points and args.scenario != "solo-camera":
        parser.error("--d1-approach-points requires --scenario solo-camera")
    if not isfinite(args.d2_landing_bonus) or args.d2_landing_bonus < 0:
        parser.error("--d2-landing-bonus must be finite and nonnegative")
    if not isfinite(args.lift_dismount_bonus) or args.lift_dismount_bonus < 0:
        parser.error("--lift-dismount-bonus must be finite and nonnegative")
    if args.simulator == "cuda" and (args.device != "cuda" or sys.platform != "linux"):
        parser.error("--simulator cuda requires Linux and --device cuda")
    if args.curriculum_replay or args.curriculum_plan:
        if args.simulator != "cuda" or args.record_replays:
            parser.error("Replay curricula require the CUDA simulator and disable training replay recording")
        if args.curriculum_backstep <= 0 or (args.curriculum_first_tick is not None and args.curriculum_first_tick < 0):
            parser.error("Curriculum first tick must be nonnegative and backstep must be positive")
        if args.curriculum_plan and (args.curriculum_first_tick is not None or args.curriculum_backstep != 128):
            parser.error("A curriculum plan selects its own start ticks and progression")
        if args.curriculum_episode_steps is not None and not 0 < args.curriculum_episode_steps <= args.max_episode_steps:
            parser.error("Curriculum episode limit must be positive and at most --max-episode-steps")
        if args.curriculum_replay:
            args.curriculum_replay = str(args.curriculum_replay)
        else:
            args.curriculum_plan = str(args.curriculum_plan)
    elif args.curriculum_first_tick is not None or args.curriculum_episode_steps is not None:
        parser.error("Curriculum start and episode limit require a replay curriculum")
    return args


def _run(args: argparse.Namespace, device: torch.device, start: float) -> None:
    primary = not dist.is_initialized() or dist.get_rank() == 0
    deadline = start + args.wall_seconds if args.wall_seconds is not None else float("inf")
    stopping = False

    def request_stop(_signum, _frame):
        nonlocal stopping
        stopping = True

    def stop_status() -> int:
        code = 2 if stopping else int(monotonic() >= deadline)
        if dist.is_initialized():
            decision = torch.tensor(code, device=device, dtype=torch.int32)
            dist.all_reduce(decision, op=dist.ReduceOp.MAX)
            code = decision.item()
        return code

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    output = Path(args.output)
    if primary:
        output.mkdir(parents=True, exist_ok=True)
        with (output / "config.json").open("x") as config:
            json.dump(vars(args), config, indent=2)
            config.write("\n")

    trainer = Trainer(args, device)
    start_steps = trainer.restore(Path(args.resume)) if args.resume else 0
    start_episodes = trainer.restored_episodes
    curriculum = None
    staged = None
    if args.curriculum_plan:
        from .curriculum import StagedReplayCurriculum

        staged = StagedReplayCurriculum(Path(args.curriculum_plan), scenario=args.scenario,
                                        reward_mode=args.reward_mode, d1_failure_penalty=args.d1_failure_penalty,
                                        solo_curb=trainer.solo_curb, team_curb=trainer.team_curb,
                                        legacy_camera_layout=trainer.legacy_camera_layout)
        if trainer.restored_curriculum is not None:
            staged.load_state_dict(trainer.restored_curriculum)
        if not staged.complete:
            trainer.simulator.set_reset_worlds(staged.training_worlds(),
                                               seed=args.seed + 1000 * staged.index + trainer.rank)
    elif args.curriculum_replay:
        from .curriculum import ReplayCurriculum

        curriculum = ReplayCurriculum(
            Path(args.curriculum_replay), scenario=args.scenario, reward_mode=args.reward_mode,
            d1_failure_penalty=args.d1_failure_penalty, first_tick=args.curriculum_first_tick,
            backstep=args.curriculum_backstep, solo_curb=trainer.solo_curb, team_curb=trainer.team_curb,
            legacy_camera_layout=trainer.legacy_camera_layout,
        )
        trainer.simulator.set_reset_worlds(curriculum.training_worlds(), seed=args.seed + trainer.rank)
    env_steps = start_steps
    env_episodes = start_episodes
    team_size = scenario_team_size(args.scenario)
    cleared_target = False

    def target_reached() -> bool:
        if args.episodes is not None:
            return env_episodes >= args.episodes
        return args.steps is not None and env_steps >= args.steps

    def evaluation_progress() -> int:
        return env_episodes if args.eval_every_episodes is not None else env_steps

    eval_every = args.eval_every_episodes if args.eval_every_episodes is not None else args.eval_every
    next_save = (env_steps // args.save_every + 1) * args.save_every
    next_eval = (evaluation_progress() // eval_every + 1) * eval_every
    metrics_file = (output / "metrics.jsonl").open("x", buffering=1) if primary else nullcontext(None)
    with metrics_file as metrics:
        def save(name: str) -> None:
            trainer.checkpoint(output / name, env_steps, env_episodes=env_episodes,
                               curriculum_state=staged.state_dict() if staged is not None else None)

        def record(event: str, **fields) -> None:
            if metrics is None:
                return
            line = json.dumps({"event": event, "env_episodes": env_episodes, "env_steps": env_steps, **fields},
                              allow_nan=False)
            metrics.write(line + "\n")
            print(line, flush=True)

        record("start", output=str(output.resolve()),
               device=torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
               simulator=args.simulator, reward_mode=args.reward_mode, d1_failure_penalty=args.d1_failure_penalty,
               d1_approach_points=args.d1_approach_points,
               d2_landing_bonus=args.d2_landing_bonus, lift_dismount_bonus=args.lift_dismount_bonus, envs=args.envs,
               resumed_from=args.resume, actor_initialized_from=args.init_actor,
               target_episodes=args.episodes, target_steps=args.steps,
               target_clear_rate=args.target_clear_rate,
               workers=trainer.workers, envs_per_worker=args.envs // trainer.workers,
               obs_size=trainer.observations.shape[-1], state_size=trainer.states.shape[-1],
               solo_curb=trainer.solo_curb, team_curb=trainer.team_curb,
               legacy_camera_layout=trainer.legacy_camera_layout,
               actor_architecture=trainer.actor_architecture, actor_version=trainer.actor_version,
               actor_parameters=sum(parameter.numel() for parameter in trainer.actor.parameters()))
        if staged is not None:
            record("curriculum_start", **staged.describe(), plan=args.curriculum_plan,
                   consecutive_passes=staged.consecutive_passes, evaluations=staged.evaluations)
        elif curriculum is not None:
            record("curriculum_start", first_tick=curriculum.first_tick, replay_ticks=len(curriculum.worlds))
        while not target_reached() and not cleared_target and (staged is None or not staged.complete) and stop_status() == 0:
            ticks = args.rollout_steps
            if args.steps is not None:
                ticks = min(ticks, ceil((args.steps - env_steps) / args.envs))
            update_start = monotonic()
            rollout, episodes = trainer.collect(ticks)
            losses = trainer.update(rollout)
            update_steps = ticks * args.envs
            env_steps += update_steps
            finished = monotonic()
            elapsed = finished - start
            summary = _summary(episodes, device, team_size=team_size)
            env_episodes += summary["episodes"]
            record("update", **summary, **losses, elapsed_seconds=round(elapsed, 2),
                   env_episodes_per_second=round((env_episodes - start_episodes) / elapsed, 1),
                   update_steps_per_second=round(update_steps / (finished - update_start), 1),
                   env_steps_per_second=round((env_steps - start_steps) / elapsed, 1))
            if primary and (env_steps == start_steps + update_steps or env_steps >= next_save):
                save("latest.pt")
                next_save = (env_steps // args.save_every + 1) * args.save_every
            eval_progress = evaluation_progress()
            if eval_progress >= next_eval:
                if primary and staged is None:
                    save(f"steps-{env_steps:09d}.pt")
                evaluation = _summary(trainer.evaluate(), device, team_size=team_size)
                record("eval", **evaluation)
                if args.target_clear_rate is not None and evaluation["clear_rate"] is not None:
                    cleared_target = evaluation["clear_rate"] >= args.target_clear_rate
                    if cleared_target:
                        break
                if staged is not None:
                    info = staged.describe()
                    episodes = trainer.evaluate(staged.current.evaluation,
                                                seed_offset=staged.evaluations * trainer.workers)
                    frontier = _summary(episodes, device, goal=staged.current.goal)
                    advanced = staged.record_evaluation(frontier["goal_rate"], frontier["clear_rate"])
                    record("curriculum_eval", **info, **frontier, evaluations=staged.evaluations,
                           consecutive_passes=2 if advanced else staged.consecutive_passes)
                    if advanced:
                        if staged.complete:
                            record("curriculum_complete", **info)
                        else:
                            trainer.simulator.set_reset_worlds(staged.training_worlds(),
                                                               seed=args.seed + 1000 * staged.index + trainer.rank)
                            record("curriculum_advance", **staged.describe())
                elif curriculum is not None:
                    frontier = _summary(trainer.evaluate(curriculum.frontier_worlds()), device)
                    record("curriculum_eval", first_tick=curriculum.first_tick, **frontier)
                    if frontier["clear_rate"] >= 0.6 and curriculum.advance():
                        trainer.simulator.set_reset_worlds(curriculum.training_worlds(),
                                                          seed=args.seed + curriculum.first_tick + trainer.rank)
                        record("curriculum_advance", first_tick=curriculum.first_tick)
                if primary and staged is not None:
                    save(f"steps-{env_steps:09d}.pt")
                    save("latest.pt")
                    next_save = (env_steps // args.save_every + 1) * args.save_every
                next_eval = (eval_progress // eval_every + 1) * eval_every

        status = stop_status()
        if primary:
            save("latest.pt")
        if env_steps and status != 2:
            final = evaluation if cleared_target else _summary(trainer.evaluate(), device, team_size=team_size)
            record("final_eval", **final)
            if staged is not None:
                episodes = trainer.evaluate(staged.current.evaluation, seed_offset=staged.evaluations * trainer.workers)
                record("final_curriculum_eval", **staged.describe(), **_summary(episodes, device, goal=staged.current.goal))
        reason = "time"
        if target_reached():
            reason = "episodes" if args.episodes is not None else "steps"
        if staged is not None and staged.complete:
            reason = "curriculum"
        if cleared_target:
            reason = "clear_rate"
        record("finish", reason="signal" if status == 2 else reason)


def main() -> None:
    start = monotonic()
    args = _arguments()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable. Allocate a GPU or set --device cpu.")
    workers = int(os.environ.get("WORLD_SIZE", "1"))
    args.workers = workers
    device = torch.device(args.device)
    if workers > 1:
        if args.simulator != "cuda":
            raise SystemExit("Multi-GPU training requires --simulator cuda")
        if any(count % workers for count in (args.envs, args.minibatch_size, args.eval_episodes)):
            raise SystemExit("--envs, --minibatch-size and --eval-episodes must be divisible by the GPU count")
        local_rank = int(os.environ["LOCAL_RANK"])
        device = torch.device("cuda", local_rank)
        torch.cuda.set_device(device)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    if workers > 1:
        dist.init_process_group("nccl", device_id=device, timeout=timedelta(minutes=3))
    try:
        _run(args, device, start)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
