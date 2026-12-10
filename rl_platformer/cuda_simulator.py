"""CUDA batches of the platformer, backed by tensors on PyTorch's current stream."""

import ctypes as C
import fcntl
from collections.abc import Callable
from enum import IntEnum
from functools import lru_cache
from hashlib import sha256
import os
from pathlib import Path
from shutil import which
from subprocess import run
from tempfile import TemporaryDirectory
from typing import NamedTuple

import torch

from .elevator_stage import _LIFT_SPEED
from .gap_stage import FALL_Y, LASER_Y
from .map_stage import CAMERA_PROGRESS_POINTS, CAMERA_TEAM_MARGIN, CLEAR_POINTS, COIN_POINTS, scenario_team_size
from .test_room import FLOOR_Y, ROOM_HEIGHT, ROOM_WALLS, ROOM_WIDTH
from .training_env import TrainingEnv


AGENTS = 4
OBSERVATION_SIZE = 41
STATE_SIZE = 28
MAX_COINS = 3
AGENT_STATE_WIDTH = 6
CAMERA_OBSERVATION_EXTRA = 16
CAMERA_STATE_EXTRA = 3
EPISODE_FIELDS = (
    "length", "success", "d1_failure", "d1_agents", "lift_top", "switch", "exit_agents", "respawns", "timeout",
    "coins_collected", "camera_progress_px", "max_lift_rise_px", "max_d2_tower_layers", "d2_landed",
    "team_boarded", "team_dismounted", "team_at_d2", "tower_before_respawn",
    "d1_approached", "d1_approach_px",
)


class WorldField(IntEnum):
    """World fields after the per-agent state, in cuda_world.h order."""

    LOADED = 0
    LIFT_Y = 1
    BRIDGE = 2
    TICKS = 3
    BEST_D1 = 4
    LIFT_REACHED = 5
    RESPAWNS = 6
    FAILED = 7
    COMPLETED = 8
    COLLECTED_COINS = 9
    CAMERA_PROGRESS = 10
    MAX_LIFT_RISE = 11
    MAX_D2_TOWER_LAYERS = 12
    D2_LANDED = 13
    CAMERA_LEFT = 14
    TEAM_BOARDED = 15
    TEAM_DISMOUNTED = 16
    TEAM_AT_D2 = 17
    TOWER_BEFORE_RESPAWN = 18
    D1_APPROACH_PROGRESS = 19
    ERROR = 20


def encode_world(env: TrainingEnv, *, reset_clock: bool = False) -> list[float]:
    stage = env.stage
    agents = [
        value for agent in stage.world.agents for value in (
            agent.bounds.x, agent.bounds.y, agent.vx, agent.vy, agent.grounded,
            agent.support_id if agent.support_id is not None else -1,
        )
    ]
    loaded = sum(1 << index for index in stage.world._loaded_agents)
    ticks, respawns = (0, 0) if reset_clock else (env.ticks, env.respawns)
    milestones = (False,) * 4 if reset_clock else (
        env.team_boarded, env.team_dismounted, env.team_at_d2, env.tower_before_respawn,
    )
    return [*agents, loaded, stage.lift.platform.y, stage.gaps.bridge_active, ticks, env.best_d1,
            stage.lift_reached, respawns, stage.failed, stage.completed, stage.collected_coin_mask,
            stage.camera_progress, stage.max_lift_rise, stage.max_d2_tower_layers, stage.d2_landed,
            stage.camera_left, *milestones, stage.d1_approach_progress, False]


class _Box(C.Structure):
    _fields_ = [(name, C.c_double) for name in ("x", "y", "width", "height")]


class _MapConfig(C.Structure):
    _fields_ = [
        ("solids", _Box * 20),
        *((name, _Box) for name in ("d1", "d2", "bridge_switch", "exit_zone", "curb", "approach")),
        ("coins", _Box * MAX_COINS),
        *((name, C.c_double * AGENTS) for name in ("spawn_x", "spawn_y", "respawn_x")),
        *((name, C.c_double) for name in (
            "map_width", "floor_y", "room_height", "ceiling_bottom", "laser_y", "fall_y", "width", "height",
            "dt", "move_speed", "jump_speed", "gravity", "max_fall_speed", "lift_speed", "lift_start", "lift_top",
            "coin_reward", "camera_width", "camera_reward", "camera_team_margin", "camera_progress_before_lift",
            "lift_reward_per_pixel", "d1_failure_penalty", "d2_landing_bonus", "lift_dismount_bonus", "d1_approach_distance",
            "d1_approach_reward_per_pixel",
        )),
        *((name, C.c_int) for name in ("solid_count", "lift_index", "max_steps", "coin_count", "include_supports",
                                     "personal_coins", "include_laser")),
    ]


def _configuration(max_steps: int, scenario: str, reward_mode: str = "sparse",
                   d1_failure_penalty: float = 0.0, d2_landing_bonus: float = 0.0,
                   *, lift_dismount_bonus: float = 0.0, include_supports: bool = False, include_laser: bool = False,
                   solo_curb: bool = False, team_curb: bool = False, legacy_camera_layout: bool = False,
                   d1_approach_points: float = 0.0) -> _MapConfig:
    reference = TrainingEnv(max_steps=max_steps, scenario=scenario, reward_mode=reward_mode,
                            d1_failure_penalty=d1_failure_penalty, d2_landing_bonus=d2_landing_bonus,
                            lift_dismount_bonus=lift_dismount_bonus,
                            solo_curb=solo_curb, team_curb=team_curb, legacy_camera_layout=legacy_camera_layout,
                            d1_approach_points=d1_approach_points)
    reference.reset()
    stage = reference.stage
    world = stage.world
    physics = world.config

    def box(bounds) -> _Box:
        return _Box(bounds.x, bounds.y, bounds.width, bounds.height)

    result = _MapConfig()
    result.include_supports = include_supports
    result.include_laser = include_laser
    extra_solids = 3 if stage.team_camera else 1
    if len(world.solids) + extra_solids > len(result.solids):
        raise ValueError("The CUDA simulator needs terrain slots for the bridge and camera walls")
    for index, solid in enumerate(world.solids):
        result.solids[index] = box(solid)
    result.solid_count = len(world.solids)
    result.lift_index = stage.lift._platform_index
    result.d1 = box(stage.gaps.d1)
    result.d2 = box(stage.gaps.d2)
    result.bridge_switch = box(stage.gaps.switch)
    result.exit_zone = box(stage.exit_zone)
    result.approach = box(stage.approach)
    if stage.curb is not None:
        result.curb = box(stage.curb)
    if stage.team_camera:
        result.camera_width = ROOM_WIDTH
        result.camera_reward = CAMERA_PROGRESS_POINTS / CLEAR_POINTS / (stage.width - ROOM_WIDTH)
        result.camera_team_margin = CAMERA_TEAM_MARGIN
        result.camera_progress_before_lift = stage.camera_progress_before_lift
    if len(stage.coins) > len(result.coins):
        raise ValueError("The CUDA simulator has too few slots for the map's coins")
    result.coin_count = len(stage.coins)
    result.personal_coins = stage.personal_coins
    result.coin_reward = COIN_POINTS / CLEAR_POINTS
    result.d1_failure_penalty = stage.d1_failure_penalty / CLEAR_POINTS
    result.d2_landing_bonus = d2_landing_bonus
    result.lift_dismount_bonus = lift_dismount_bonus
    result.d1_approach_distance = stage.d1_approach_distance
    if stage.d1_approach_distance:
        result.d1_approach_reward_per_pixel = stage.d1_approach_points / (CLEAR_POINTS * stage.d1_approach_distance)
    if stage.lift_progress_reward:
        result.lift_reward_per_pixel = result.coin_reward / stage.lift.travel
    for index, coin in enumerate(stage.coins):
        result.coins[index] = box(coin)
    agents = len(world.agents)
    result.spawn_x[:agents] = [agent.bounds.x for agent in world.agents]
    result.spawn_y[:agents] = [agent.bounds.y for agent in world.agents]
    result.respawn_x[:agents] = stage.gaps._respawn_columns
    result.map_width = stage.width
    result.floor_y = FLOOR_Y
    result.room_height = ROOM_HEIGHT
    result.ceiling_bottom = ROOM_WALLS[0].bottom
    result.laser_y = LASER_Y
    result.fall_y = FALL_Y
    result.width = physics.agent_width
    result.height = physics.agent_height
    result.dt = physics.dt
    result.move_speed = physics.move_speed
    result.jump_speed = physics.jump_speed
    result.gravity = physics.gravity
    result.max_fall_speed = physics.max_fall_speed
    result.lift_speed = _LIFT_SPEED
    result.lift_start = stage.lift.start_y
    result.lift_top = stage.lift.top_y
    result.max_steps = max_steps
    return result


@lru_cache(maxsize=None)
def _library(capability: tuple[int, int], agents: int = AGENTS) -> C.CDLL:
    location = Path(__file__).resolve().parent
    source = location / "cuda_simulator.cu"
    header = location / "cuda_world.h"
    compiler = which("nvcc")
    if compiler is None:
        raise RuntimeError("nvcc is required to build the CUDA simulator. Use the training container.")
    arch = f"sm_{capability[0]}{capability[1]}"
    version = run([compiler, "--version"], check=True, capture_output=True).stdout
    team_define = f"-DPLATFORMER_AGENTS={agents}"
    identifier = sha256(source.read_bytes() + header.read_bytes() + arch.encode() + team_define.encode() + version
                        ).hexdigest()[:16]
    cache = Path(os.environ.get("RLPROJECT_CUDA_CACHE", str(location.parent / ".cuda-cache")))
    cache.mkdir(parents=True, exist_ok=True)
    binary = cache / f"platformer-{arch}-{identifier}.so"
    with (cache / f"{binary.stem}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not binary.is_file():
            with TemporaryDirectory(prefix="build-", dir=cache) as temporary:
                output = Path(temporary) / binary.name
                run([compiler, "-O3", "-std=c++17", "--fmad=false", "--shared", "-Xcompiler=-fPIC",
                     f"-arch={arch}", team_define, "-o", str(output), str(source)], check=True)
                output.replace(binary)

    native = C.CDLL(str(binary.resolve()))
    pointer = C.c_void_p
    native.platformer_config_size.restype = C.c_size_t
    if native.platformer_config_size() != C.sizeof(_MapConfig):
        raise RuntimeError("CUDA simulator configuration layout mismatch")
    native.platformer_reset.argtypes = [pointer] * 6 + [C.c_int, C.c_int, pointer]
    native.platformer_step.argtypes = [pointer] * 12 + [C.c_int, C.c_int, C.c_int, pointer]
    native.platformer_gae.argtypes = [pointer] * 7 + [C.c_int, C.c_int, C.c_float, C.c_float, pointer]
    return native


class StepResult(NamedTuple):
    next_states: torch.Tensor
    rewards: torch.Tensor
    terminated: torch.Tensor
    truncated: torch.Tensor
    episodes: torch.Tensor

    def at(self, tick: int) -> "StepResult":
        return StepResult(*(tensor[tick] for tensor in self))


class CudaSimulator:
    def __init__(self, batch: int, *, max_steps: int, scenario: str, device: torch.device,
                 reward_mode: str = "sparse", d1_failure_penalty: float = 0.0, d2_landing_bonus: float = 0.0,
                 lift_dismount_bonus: float = 0.0,
                 include_supports: bool = False, include_laser: bool = False, solo_curb: bool = False,
                 team_curb: bool = False, legacy_camera_layout: bool = False, d1_approach_points: float = 0.0) -> None:
        if device.type != "cuda" or batch <= 0:
            raise ValueError("The CUDA simulator requires a CUDA device and a positive batch size")
        index = torch.cuda.current_device() if device.index is None else device.index
        self.device = torch.device("cuda", index)
        self.batch = batch
        self.max_steps = max_steps
        self.agents = scenario_team_size(scenario)
        self.world_offset = AGENT_STATE_WIDTH * self.agents
        self.world_size = self.world_offset + len(WorldField)
        self.native = _library(torch.cuda.get_device_capability(self.device), self.agents)
        config = _configuration(max_steps, scenario, reward_mode, d1_failure_penalty, d2_landing_bonus,
                                lift_dismount_bonus=lift_dismount_bonus,
                                include_supports=include_supports, include_laser=include_laser, solo_curb=solo_curb,
                                team_curb=team_curb, legacy_camera_layout=legacy_camera_layout,
                                d1_approach_points=d1_approach_points)
        self.settings = torch.frombuffer(bytearray(config), dtype=torch.uint8).to(self.device)
        self.state_size = STATE_SIZE + 6 * (self.agents - AGENTS) + config.coin_count
        observation_size = OBSERVATION_SIZE + 7 * (self.agents - AGENTS) + config.coin_count
        if config.camera_width > 0:
            self.state_size += CAMERA_STATE_EXTRA + config.coin_count
            observation_size += CAMERA_OBSERVATION_EXTRA + config.coin_count
        if include_supports:
            observation_size += self.agents
        if include_laser:
            observation_size += 2
        self.reward_shape = (self.agents,) if config.personal_coins and self.agents > 1 else ()
        if config.personal_coins:
            self.state_size += self.agents * config.coin_count
            observation_size += self.agents * config.coin_count
        self.worlds = torch.empty((batch, self.world_size), dtype=torch.float64, device=self.device)
        self.observations = torch.empty((batch, self.agents, observation_size),
                                        dtype=torch.float32, device=self.device)
        self.states = torch.empty((batch, self.state_size), dtype=torch.float32, device=self.device)
        self.reset_worlds = self.worlds.new_empty((0, self.world_size))
        self.reset_random = torch.empty(0, dtype=torch.int32, device=self.device)
        self.reset()

    def _launch(self, function, *arguments) -> None:
        with torch.cuda.device(self.device):
            stream = torch.cuda.current_stream(self.device).cuda_stream
            status = function(*arguments, stream)
        if status:
            raise RuntimeError(f"CUDA simulator launch failed with error {status}")

    def reset(self) -> None:
        self._launch(self.native.platformer_reset, self.settings.data_ptr(), self.worlds.data_ptr(),
                     self.observations.data_ptr(), self.states.data_ptr(), self.reset_worlds.data_ptr(),
                     self.reset_random.data_ptr(), len(self.reset_worlds), self.batch)

    def set_reset_worlds(self, worlds: torch.Tensor, *, seed: int) -> None:
        """Sample a saved world at each reset. An empty bank restores the map spawn."""
        if worlds.ndim != 2 or worlds.shape[1] != self.world_size or worlds.dtype != torch.float64:
            raise ValueError(f"Expected float64 replay world rows of width {self.world_size}")
        self.reset_worlds = worlds.to(self.device).contiguous()
        generator = torch.Generator(device=self.device).manual_seed(seed)
        self.reset_random = torch.randint(1, 2**31, (self.batch,), dtype=torch.int32, device=self.device,
                                          generator=generator)
        self.reset()

    def allocate_results(self, *leading: int) -> StepResult:
        shape = (*leading, self.batch)
        return StepResult(
            torch.empty((*shape, self.state_size), device=self.device, dtype=torch.float32),
            torch.empty((*shape, *self.reward_shape), device=self.device, dtype=torch.float32),
            torch.empty(shape, device=self.device, dtype=torch.bool),
            torch.empty(shape, device=self.device, dtype=torch.bool),
            torch.empty((*shape, len(EPISODE_FIELDS)), device=self.device, dtype=torch.int32),
        )

    @property
    def agent_states(self) -> torch.Tensor:
        return self.worlds[:, :self.world_offset].unflatten(1, (self.agents, AGENT_STATE_WIDTH))

    def world_field(self, field: WorldField) -> torch.Tensor:
        return self.worlds[:, self.world_offset + field]

    def step(self, actions: torch.Tensor, result: StepResult, *, auto_reset: bool = True) -> None:
        expected = (
            (actions, (self.batch, self.agents), torch.int64),
            (result.next_states, (self.batch, self.state_size), torch.float32),
            (result.rewards, (self.batch, *self.reward_shape), torch.float32),
            (result.terminated, (self.batch,), torch.bool),
            (result.truncated, (self.batch,), torch.bool),
            (result.episodes, (self.batch, len(EPISODE_FIELDS)), torch.int32),
        )
        for tensor, shape, dtype in expected:
            if tensor.shape != shape or tensor.dtype != dtype or tensor.device != self.device or not tensor.is_contiguous():
                raise ValueError(f"CUDA batch buffers must be contiguous {shape} {dtype} tensors on {self.device}")
        self._launch(self.native.platformer_step, self.settings.data_ptr(), self.worlds.data_ptr(), actions.data_ptr(),
                     self.observations.data_ptr(), self.states.data_ptr(), *(tensor.data_ptr() for tensor in result),
                     self.reset_worlds.data_ptr(), self.reset_random.data_ptr(), len(self.reset_worlds),
                     self.batch, int(auto_reset))

    def rollout_episodes(
        self, select_actions: Callable[["CudaSimulator"], torch.Tensor], *, record_dtype: torch.dtype | None = None,
    ) -> tuple[list[dict], torch.Tensor | None]:
        """Run each current world to termination and optionally keep its actions."""
        result = self.allocate_results()
        episodes = torch.zeros_like(result.episodes)
        history = None
        if record_dtype is not None:
            history = self.worlds.new_empty((self.max_steps, self.batch, self.agents), dtype=record_dtype)
        for tick in range(self.max_steps):
            actions = select_actions(self)
            if history is not None:
                history[tick] = actions
            self.step(actions, result, auto_reset=False)
            # The step reports an episode only on its final tick.
            torch.where(result.episodes[:, :1] > 0, result.episodes, episodes, out=episodes)
            if (tick + 1) % 64 == 0 and (episodes[:, 0] > 0).all().item():
                break
        return self.read_episodes(episodes), history

    def first_snapshots(
        self,
        select_actions: Callable[["CudaSimulator"], torch.Tensor],
        ready: Callable[["CudaSimulator"], torch.Tensor],
        *,
        stop_on_termination: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Keep each world's first state and observation that meet the condition."""
        result = self.allocate_results()
        seen = torch.zeros(self.batch, dtype=torch.bool, device=self.device)
        worlds = torch.zeros_like(self.worlds)
        observations = torch.zeros_like(self.observations)
        for tick in range(self.max_steps):
            self.step(select_actions(self), result, auto_reset=False)
            first = ready(self) & ~seen
            worlds = torch.where(first[:, None], self.worlds, worlds)
            observations = torch.where(first[:, None, None], self.observations, observations)
            seen |= first
            if (tick + 1) % 64 == 0:
                done = seen | result.terminated if stop_on_termination else seen
                if done.all().item():
                    break
        self.check()
        return worlds[seen], observations[seen]

    def check(self) -> None:
        if self.world_field(WorldField.ERROR).any().item():
            raise RuntimeError("A CUDA simulation encountered an invalid action or could not place a respawn")

    def read_episodes(self, episodes: torch.Tensor, *, locations: list[tuple[int, int]] | None = None) -> list[dict]:
        self.check()
        rows = episodes.reshape(-1, len(EPISODE_FIELDS))
        completed = (rows[:, 0] > 0).nonzero(as_tuple=True)[0]
        if locations is not None:
            locations.extend(divmod(index, self.batch) for index in completed.tolist())
        return [dict(zip(EPISODE_FIELDS, row, strict=True)) for row in rows[completed].tolist()]

    def advantages(self, rewards, values, next_values, terminated, truncated, gamma, gae_lambda):
        if rewards.ndim != 2 + len(self.reward_shape) or not len(rewards) or rewards.shape[1:] != (self.batch, *self.reward_shape):
            raise ValueError("GAE expects a nonempty rollout with the configured reward shape")
        mask_shape = rewards.shape[:2]
        for tensor, shape, dtype in ((rewards, rewards.shape, torch.float32), (values, rewards.shape, torch.float32),
                                     (next_values, rewards.shape, torch.float32), (terminated, mask_shape, torch.bool),
                                     (truncated, mask_shape, torch.bool)):
            if tensor.shape != shape or tensor.dtype != dtype or tensor.device != self.device or not tensor.is_contiguous():
                raise ValueError("GAE needs contiguous rollout tensors of matching shapes on the simulation device")
        if self.reward_shape:
            terminated = terminated.unsqueeze(-1).expand_as(rewards).contiguous()
            truncated = truncated.unsqueeze(-1).expand_as(rewards).contiguous()
        advantages = torch.empty_like(rewards)
        returns = torch.empty_like(rewards)
        self._launch(self.native.platformer_gae,
                     *(tensor.data_ptr() for tensor in (rewards, values, next_values, terminated, truncated, advantages, returns)),
                     rewards.shape[0], rewards[0].numel(), gamma, gae_lambda)
        return advantages, returns
