"""The complete cooperative course from the project's original map sketch."""

from math import isfinite
from typing import Sequence

from .elevator_stage import LIFT_TOP_Y, Lift, make_lift_platform
from .gap_stage import BANK_DEPTH, GapMechanics
from .physics import AABB, Action, AgentState, CONTACT_EPSILON, PhysicsConfig, PhysicsWorld
from .test_room import FLOOR_Y, ROOM_HEIGHT, ROOM_WIDTH, make_room_walls


MAP_PHYSICS = PhysicsConfig(move_speed=140, gravity=900, jump_speed=295)
MAP_D1_WIDTH = 76
MAP_D2_WIDTH = 204
COIN_POINTS = 100
CLEAR_POINTS = 10_000
CAMERA_PROGRESS_POINTS = 100
CAMERA_TEAM_MARGIN = 32
CAMERA_SCENARIOS = ("team-camera", "solo-camera")
MAP_SCENARIOS = ("map", "exit", *CAMERA_SCENARIOS)
REWARD_MODES = ("sparse", "coins", "lift-progress", "personal-coins")

_LIFT_REWARD_CAMERA_OFFSET = 240
_LEGACY_CAMERA_LEADER_OFFSET = ROOM_WIDTH / 4
_LEGACY_CAMERA_START_BANK_WIDTH = 424
_SOLO_CAMERA_START_BANK_WIDTH = 536
_TEAM_CAMERA_START_BANK_WIDTH = 584
_D1_JUMP_MARGIN = 8
_TEAM_SIZE = 4


def scenario_team_size(scenario: str) -> int:
    return 1 if scenario == "solo-camera" else _TEAM_SIZE


def make_training_stage(scenario: str, reward_mode: str, *, d1_failure_penalty: float = 0.0,
                        d1_approach_points: float = 0.0,
                        legacy_team_camera: bool = False, solo_curb: bool = False, team_curb: bool = False,
                        legacy_camera_layout: bool = False,
                        config: PhysicsConfig = MAP_PHYSICS, d1_width: float = MAP_D1_WIDTH,
                        d2_width: float | None = None) -> "MapStage":
    solo = scenario == "solo-camera"
    if d2_width is None:
        d2_width = d1_width if solo else MAP_D2_WIDTH
    return MapStage(
        config=config, team_size=scenario_team_size(scenario), d1_width=d1_width, d2_width=d2_width,
        team_camera=scenario in CAMERA_SCENARIOS, coins_enabled=reward_mode != "sparse",
        lift_progress_reward=reward_mode in ("lift-progress", "personal-coins"),
        personal_coins=reward_mode == "personal-coins", d1_failure_penalty=d1_failure_penalty,
        d1_approach_points=d1_approach_points,
        legacy_team_camera=legacy_team_camera, start_curb=solo_curb if solo else team_curb,
        legacy_camera_layout=legacy_camera_layout,
    )
_START_BANK_WIDTH = 224
_LIFT_APPROACH_WIDTH = 180
_LANDING_WIDTH = 112
_STEP_WIDTH = 72
_STEP_HEIGHT = 36
_TOWER_APPROACH_WIDTH = 320
_FAR_BANK_WIDTH = 352
_EXIT_WIDTH = 144
_EXIT_HEIGHT = 60


class MapStage:
    def __init__(
        self,
        *,
        config: PhysicsConfig = MAP_PHYSICS,
        d1_width: float = MAP_D1_WIDTH,
        d2_width: float = MAP_D2_WIDTH,
        team_size: int = _TEAM_SIZE,
        coins_enabled: bool = False,
        team_camera: bool = False,
        lift_progress_reward: bool = False,
        personal_coins: bool = False,
        legacy_team_camera: bool = False,
        start_curb: bool = False,
        legacy_camera_layout: bool = False,
        d1_failure_penalty: float = 0.0,
        d1_approach_points: float = 0.0,
    ) -> None:
        if any(not isfinite(width) or width <= 0 for width in (d1_width, d2_width)):
            raise ValueError("Gap widths must be finite and positive")
        if not isfinite(d1_failure_penalty) or d1_failure_penalty < 0:
            raise ValueError("D1 failure penalty must be finite and nonnegative")
        if not isfinite(d1_approach_points) or d1_approach_points < 0:
            raise ValueError("D1 approach points must be finite and nonnegative")
        if d1_approach_points and not (team_camera and team_size == 1):
            raise ValueError("D1 approach points require the solo-camera scenario")
        width, height = config.agent_width, config.agent_height
        self.team_camera = team_camera
        self._legacy_team_camera = legacy_team_camera
        self.lift_progress_reward = lift_progress_reward
        self.personal_coins = personal_coins
        self.d1_failure_penalty = d1_failure_penalty
        start_bank_width = _START_BANK_WIDTH
        if team_camera:
            if legacy_camera_layout:
                start_bank_width = _LEGACY_CAMERA_START_BANK_WIDTH
            else:
                start_bank_width = _SOLO_CAMERA_START_BANK_WIDTH if team_size == 1 else _TEAM_CAMERA_START_BANK_WIDTH
        start_columns = [24 + index * (width + 8) for index in range(team_size)]
        if not start_columns or start_columns[-1] + width > start_bank_width or team_size * width > _EXIT_WIDTH:
            raise ValueError("The agents must fit on the starting bank and in the exit")

        d1 = AABB(start_bank_width, FLOOR_Y, d1_width, BANK_DEPTH)
        self._d1_approach_start = start_columns[0]
        self.d1_approach_distance = (
            d1.x - _D1_JUMP_MARGIN - self._d1_approach_start - width if team_camera and team_size == 1 else 0.0
        )
        self.d1_approach_points = d1_approach_points
        platform = make_lift_platform(d1.right + _LIFT_APPROACH_WIDTH)
        self.camera_progress_before_lift = platform.x - _LIFT_REWARD_CAMERA_OFFSET
        x = platform.right
        stairs = []
        for y in range(LIFT_TOP_Y, FLOOR_Y, _STEP_HEIGHT):
            run = _LANDING_WIDTH if y == LIFT_TOP_Y else _STEP_WIDTH
            stairs.append(AABB(x, y, run, FLOOR_Y + BANK_DEPTH - y))
            x += run

        self.curb = AABB(260, FLOOR_Y - 18, 32, 18) if team_camera and start_curb else None
        approach_solids = (self.curb,) if self.curb is not None else ()
        if team_camera and legacy_camera_layout:
            landing = stairs[0]
            pocket_depth = 88
            opening_y = FLOOR_Y - 128
            stairs[0] = AABB(landing.x, landing.y, landing.width, opening_y - landing.y)
            approach_solids += (
                AABB(landing.x + pocket_depth, opening_y, landing.width - pocket_depth, landing.bottom - opening_y),
                AABB(landing.x, FLOOR_Y, pocket_depth, BANK_DEPTH),
            )
        self.stairs = tuple(stairs)
        self.approach = AABB(x, FLOOR_Y, _TOWER_APPROACH_WIDTH, BANK_DEPTH)
        d2 = AABB(self.approach.right, FLOOR_Y, d2_width, BANK_DEPTH)
        self.width = d2.right + _FAR_BANK_WIDTH
        walls = make_room_walls(self.width)
        exit_right = walls[-1].x
        self.exit_zone = AABB(exit_right - _EXIT_WIDTH, FLOOR_Y - _EXIT_HEIGHT, _EXIT_WIDTH, _EXIT_HEIGHT)

        terrain = (
            *walls,
            AABB(0, FLOOR_Y, d1.x, BANK_DEPTH),
            AABB(d1.right, FLOOR_Y, platform.right - d1.right, BANK_DEPTH),
            *self.stairs,
            self.approach,
            AABB(d2.right, FLOOR_Y, _FAR_BANK_WIDTH, BANK_DEPTH),
            *approach_solids,
        )
        spawns = [(x, FLOOR_Y - height) for x in start_columns]
        self.world = PhysicsWorld((*terrain, platform), spawns, config)
        self.gaps = GapMechanics(self.world, d1, d2, self.approach.x)
        self.lift = Lift(self.world, len(terrain), LIFT_TOP_Y)
        coin_positions = [(d1.right + _LIFT_APPROACH_WIDTH / 3, FLOOR_Y)]
        if not lift_progress_reward:
            landing = self.stairs[0]
            coin_positions.append((landing.x + landing.width / 2, landing.y))
        switch = self.gaps.switch
        coin_positions.append((switch.x + switch.width / 2, switch.y))
        self.coins = tuple(AABB(x - 10, y - height / 2 - 10, 20, 20) for x, y in coin_positions) if coins_enabled else ()
        self._reset_progress()

    @property
    def camera_view(self) -> AABB | None:
        if not self.team_camera:
            return None
        left = self.camera_left
        if self._legacy_team_camera:
            rear, front = self._team_horizontal_bounds()
            target = front - self.world.config.agent_width / 2 - _LEGACY_CAMERA_LEADER_OFFSET
            left = max(0.0, front - ROOM_WIDTH, min(target, rear, self.width - ROOM_WIDTH))
        top = max(0.0, max(agent.bounds.bottom for agent in self.world.agents) - ROOM_HEIGHT)
        return AABB(left, top, ROOM_WIDTH, ROOM_HEIGHT)

    def _team_horizontal_bounds(self) -> tuple[float, float]:
        agents = self.world.agents
        return min(agent.bounds.x for agent in agents), max(agent.bounds.right for agent in agents)

    def _camera_walls(self, view: AABB) -> tuple[AABB, AABB]:
        left, right = view.x, view.right
        if not self._legacy_team_camera:
            rear, front = self._team_horizontal_bounds()
            # The distance limit is between player centers. The walls enclose their full hitboxes.
            playable_width = min(view.width, view.width - CAMERA_TEAM_MARGIN + self.world.config.agent_width)
            centered_left = (rear + front - playable_width) / 2
            playable_left = max(left, min(centered_left, right - playable_width))
            left = min(playable_left, rear)
            right = max(playable_left + playable_width, front)
        return AABB(left - 1, 0, 1, FLOOR_Y + BANK_DEPTH), AABB(right, 0, 1, FLOOR_Y + BANK_DEPTH)

    def _advance_camera(self) -> None:
        if self._legacy_team_camera:
            left = self.camera_view.x
        else:
            rear, front = self._team_horizontal_bounds()
            target = (rear + front - ROOM_WIDTH) / 2
            self.camera_left = max(self.camera_left, min(target, self.width - ROOM_WIDTH))
            left = self.camera_left
        if not self.lift_reached:
            left = min(left, self.camera_progress_before_lift)
        self.camera_progress = max(self.camera_progress, left)

    @property
    def failed(self) -> bool:
        return self.gaps.failed

    @property
    def coins_collected(self) -> int:
        return self.collected_coin_mask.bit_count()

    @property
    def camera_points(self) -> float:
        return CAMERA_PROGRESS_POINTS * self.camera_progress / (self.width - ROOM_WIDTH) if self.team_camera else 0

    @property
    def d1_approach_score(self) -> float:
        if not self.d1_approach_distance:
            return 0.0
        return self.d1_approach_points * self.d1_approach_progress / self.d1_approach_distance

    @property
    def score(self) -> float:
        lift_points = COIN_POINTS * self.max_lift_rise / self.lift.travel if self.lift_progress_reward else 0
        failure_penalty = self.d1_failure_penalty if self.failed else 0
        coin_points = 0 if self.personal_coins else self.coins_collected * COIN_POINTS
        milestone_points = coin_points + int(self.completed) * CLEAR_POINTS
        return milestone_points + self.camera_points + lift_points + self.d1_approach_score - failure_penalty

    @property
    def coin_availability(self) -> tuple[bool, ...]:
        if self.personal_coins:
            return tuple(
                any(not (self.agent_coin_mask(i) & (1 << coin)) for i in range(len(self.world.agents)))
                for coin in range(len(self.coins))
            )
        return tuple(not (self.collected_coin_mask & (1 << index)) for index in range(len(self.coins)))

    def agent_coin_mask(self, index: int) -> int:
        # Pack the per-agent masks into the existing coin field of a world snapshot.
        count = len(self.coins)
        return (self.collected_coin_mask >> (index * count)) & ((1 << count) - 1)

    @property
    def exit_count(self) -> int:
        return sum(
            agent.grounded
            and abs(agent.bounds.bottom - self.exit_zone.bottom) <= CONTACT_EPSILON
            and agent.bounds.x >= self.exit_zone.x - CONTACT_EPSILON
            and agent.bounds.right <= self.exit_zone.right + CONTACT_EPSILON
            for agent in self.world.agents
        )

    def _reset_progress(self) -> None:
        self.completed = False
        self.collected_coin_mask = 0
        self.lift_reached = False
        self.max_lift_rise = 0.0
        self.camera_left = 0.0
        self.camera_progress = 0.0
        self.d1_approach_progress = 0.0
        self.max_d2_tower_layers = 0
        self.d2_landed = False

    def reset(self) -> tuple[AgentState, ...]:
        self._reset_progress()
        self.lift.reset_motion()
        return self.gaps.reset()

    def reset_at_exit(self) -> tuple[AgentState, ...]:
        self.reset()
        edge = self.exit_zone.x
        ground = FLOOR_Y - self.world.config.agent_height
        return self.world.update_scene({
            index: (edge + offset, ground) for index, offset in enumerate((-7, 32, 66, 100))
        })

    def _record_d2_progress(self) -> None:
        agents = self.world.agents
        if not self.d2_landed:
            self.d2_landed = any(
                agent.grounded
                and abs(agent.bounds.bottom - FLOOR_Y) <= CONTACT_EPSILON
                and agent.bounds.right > self.gaps.d2.right + CONTACT_EPSILON
                for agent in agents
            )
        if self.gaps.bridge_active or self.max_d2_tower_layers == len(self.world.agents):
            return
        for agent in agents:
            if not agent.grounded:
                continue
            base = agent
            layers = 1
            while base.support_id is not None:
                base = agents[base.support_id]
                layers += 1
            if (abs(base.bounds.bottom - FLOOR_Y) <= CONTACT_EPSILON
                    and base.bounds.overlap_x(self.approach) > CONTACT_EPSILON):
                self.max_d2_tower_layers = max(self.max_d2_tower_layers, layers)

    def step(self, actions: Sequence[Action | int]) -> tuple[AgentState, ...]:
        if not self.completed:
            view = self.camera_view
            walls = () if view is None else self._camera_walls(view)
            self.gaps.step(actions, horizontal_walls=walls)
            if self.d1_approach_distance:
                progress = self.world.agents[0].bounds.x - self._d1_approach_start
                self.d1_approach_progress = max(self.d1_approach_progress, min(self.d1_approach_distance, progress))
            if not self.failed:
                self.lift.update()
                self.lift_reached |= self.lift.at_top
                if self.lift_reached:
                    self.max_lift_rise = self.lift.travel
                    self._record_d2_progress()
                else:
                    self.max_lift_rise = max(self.max_lift_rise, self.lift.start_y - self.lift.platform.y)
                if view is not None:
                    self._advance_camera()
                for index, coin in enumerate(self.coins):
                    for player, agent in enumerate(self.world.agents):
                        slot = index + player * len(self.coins) if self.personal_coins else index
                        bit = 1 << slot
                        if not self.collected_coin_mask & bit and agent.bounds.overlaps(coin):
                            self.collected_coin_mask |= bit
                            if not self.personal_coins:
                                break
                self.completed = self.exit_count == len(self.world.agents)
        return self.world.agents
