"""Headless PettingZoo interface for the cooperative platformer."""

import numpy as np
from gymnasium.spaces import Box, Discrete
from pettingzoo import ParallelEnv

from .gap_stage import LASER_Y
from .map_stage import CLEAR_POINTS, COIN_POINTS, MAP_SCENARIOS, REWARD_MODES, MapStage, make_training_stage
from .physics import AABB, Action, CONTACT_EPSILON
from .test_room import FLOOR_Y, ROOM_HEIGHT


def _visible(view: AABB | None, x: float, y: float) -> bool:
    return view is None or (view.x <= x < view.right and view.y <= y < view.bottom)


def _visible_gimmicks(stage: MapStage, view: AABB | None) -> tuple[bool, bool, tuple[bool, ...], tuple[bool, ...]]:
    lift = view is None or stage.lift.platform.overlaps(view)
    bridge = view is None or stage.gaps.d2.overlaps(view) or stage.gaps.switch.overlaps(view)
    coin_visible = tuple(view is None or coin.overlaps(view) for coin in stage.coins)
    coins = tuple(visible and available for visible, available in zip(coin_visible, stage.coin_availability, strict=True))
    return lift, bridge, coins, coin_visible


class TrainingEnv(ParallelEnv):
    metadata = {"name": "cooperative_platformer_v0", "render_modes": [], "is_parallelizable": True}

    def __init__(self, *, max_steps: int = 6000, scenario: str = "map", reward_mode: str = "sparse",
                 d1_failure_penalty: float = 0.0, d2_landing_bonus: float = 0.0,
                 lift_dismount_bonus: float = 0.0,
                 include_supports: bool = False, include_laser: bool = False, solo_curb: bool = False,
                 team_curb: bool = False, legacy_camera_layout: bool = False, d1_approach_points: float = 0.0) -> None:
        if max_steps <= 0 or scenario not in MAP_SCENARIOS:
            raise ValueError("Expected a positive time limit and a supported scenario")
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"Expected one of the reward modes {REWARD_MODES}")
        if not np.isfinite(d2_landing_bonus) or d2_landing_bonus < 0:
            raise ValueError("D2 landing bonus must be finite and nonnegative")
        if not np.isfinite(lift_dismount_bonus) or lift_dismount_bonus < 0:
            raise ValueError("Lift dismount bonus must be finite and nonnegative")
        self.stage = make_training_stage(scenario, reward_mode, d1_failure_penalty=d1_failure_penalty,
                                         solo_curb=solo_curb, team_curb=team_curb, legacy_camera_layout=legacy_camera_layout,
                                         d1_approach_points=d1_approach_points)
        self.max_steps = max_steps
        self.d2_landing_bonus = d2_landing_bonus
        self.lift_dismount_bonus = lift_dismount_bonus
        self.scenario = scenario
        self.include_supports = include_supports
        self.include_laser = include_laser
        self.possible_agents = list(range(len(self.stage.world.agents)))
        self.agents: list[int] = []
        self.render_mode = None
        example = self._observations()[0]
        self.action_spaces = {i: Discrete(len(Action)) for i in self.possible_agents}
        self.observation_spaces = {i: Box(-np.inf, np.inf, example.shape, np.float32) for i in self.possible_agents}
        self.state_space = Box(-np.inf, np.inf, self.state().shape, np.float32)

    def action_space(self, agent: int) -> Discrete:
        return self.action_spaces[agent]

    def observation_space(self, agent: int) -> Box:
        return self.observation_spaces[agent]

    def reset(self, seed: int | None = None, options: dict | None = None):
        if self.scenario == "exit":
            self.stage.reset_at_exit()
        else:
            self.stage.reset()
        self.agents = self.possible_agents.copy()
        if seed is not None:
            for index, space in self.action_spaces.items():
                space.seed(seed + index)
        self.ticks = 0
        self.best_d1 = 0
        self.respawns = 0
        self.team_boarded = False
        self.team_dismounted = False
        self.team_at_d2 = False
        self.tower_before_respawn = False
        return self._observations(), {i: {} for i in self.agents}

    def step(self, actions: dict[int, int]):
        if not self.agents:
            return {}, {}, {}, {}, {}
        if actions.keys() != self.action_spaces.keys():
            raise ValueError("Supply one action for each agent")

        previous_score = self.stage.score
        previous_coins = self.stage.collected_coin_mask
        previously_landed = self.stage.d2_landed
        previously_dismounted = self.team_dismounted
        previous_tower = self.stage.max_d2_tower_layers
        agents = self.stage.step([actions[i] for i in self.agents])
        self.ticks += 1
        self.best_d1 = max(self.best_d1, sum(agent.bounds.x >= self.stage.gaps.d1.right for agent in agents))
        self.respawns += len(self.stage.gaps.respawned)
        self._record_team_progress(previous_tower)
        terminated = self.stage.completed or self.stage.failed
        truncated = self.ticks >= self.max_steps and not terminated
        reward = (self.stage.score - previous_score) / CLEAR_POINTS
        if self.stage.d2_landed and not previously_landed:
            reward += self.d2_landing_bonus
        if self.team_dismounted and not previously_dismounted:
            reward += self.lift_dismount_bonus

        observations = self._observations()
        rewards = dict.fromkeys(self.agents, reward)
        if self.stage.personal_coins:
            count = len(self.stage.coins)
            new_coins = self.stage.collected_coin_mask & ~previous_coins
            for i in self.agents:
                touches = (new_coins >> (i * count)) & ((1 << count) - 1)
                rewards[i] += touches.bit_count() * COIN_POINTS / CLEAR_POINTS
        terminations = dict.fromkeys(self.agents, terminated)
        truncations = dict.fromkeys(self.agents, truncated)
        episode = self.episode_stats() if terminated or truncated else {}
        infos = {i: episode.copy() for i in self.agents}
        if terminated or truncated:
            self.agents = []
        return observations, rewards, terminations, truncations, infos

    def _record_team_progress(self, previous_tower: int) -> None:
        stage = self.stage
        team_size = len(self.possible_agents)
        self.team_boarded |= len(stage.lift.riders) == team_size
        if stage.lift_reached and not self.team_dismounted:
            landing_x = stage.stairs[0].x
            self.team_dismounted = all(
                agent.grounded and agent.bounds.x >= landing_x - CONTACT_EPSILON
                and (agent.bounds.bottom < FLOOR_Y - CONTACT_EPSILON or agent.bounds.x >= stage.approach.x)
                for agent in stage.world.agents
            )
        if stage.lift_reached and not stage.d2_landed and not self.team_at_d2:
            self.team_at_d2 = all(
                agent.grounded and stage.approach.x <= agent.bounds.x < stage.gaps.d2.right
                for agent in stage.world.agents
            )
        self.tower_before_respawn |= (
            1 < team_size == stage.max_d2_tower_layers and previous_tower < team_size and self.respawns == 0
        )

    def episode_stats(self) -> dict:
        return {
            "length": self.ticks,
            "success": self.stage.completed,
            "d1_failure": self.stage.failed,
            "d1_agents": self.best_d1,
            "d1_approached": (self.stage.d1_approach_distance > 0
                              and self.stage.d1_approach_progress >= self.stage.d1_approach_distance - CONTACT_EPSILON),
            "d1_approach_px": int(self.stage.d1_approach_progress),
            "lift_top": self.stage.lift_reached,
            "switch": self.stage.gaps.bridge_active,
            "exit_agents": self.stage.exit_count,
            "respawns": self.respawns,
            "coins_collected": self.stage.coins_collected,
            "camera_progress_px": int(self.stage.camera_progress),
            "max_lift_rise_px": int(self.stage.max_lift_rise),
            "max_d2_tower_layers": self.stage.max_d2_tower_layers,
            "d2_landed": self.stage.d2_landed,
            "team_boarded": self.team_boarded,
            "team_dismounted": self.team_dismounted,
            "team_at_d2": self.team_at_d2,
            "tower_before_respawn": self.tower_before_respawn,
        }

    def _coin_contacts(self, players, visible):
        return [
            seen and bool(self.stage.agent_coin_mask(player) & (1 << coin))
            for player in players for coin, seen in enumerate(visible)
        ]

    def state(self) -> np.ndarray:
        stage = self.stage
        config = stage.world.config
        team_size = len(self.possible_agents)
        view = stage.camera_view
        x_origin, x_scale = (view.x, view.width) if view is not None else (0, stage.width)
        y_origin, y_scale = (view.y, view.height) if view is not None else (0, FLOOR_Y)
        lift_visible, bridge_visible, coins, coin_visible = _visible_gimmicks(stage, view)
        exit_visible = view is None or stage.exit_zone.overlaps(view)
        global_agents = [
            value
            for agent in stage.world.agents
            for value in (
                (agent.bounds.x - x_origin) / x_scale, (agent.bounds.bottom - y_origin) / y_scale,
                agent.vx / config.move_speed, agent.vy / config.max_fall_speed,
                float(agent.grounded), (agent.support_id + 1) / team_size if agent.support_id is not None else 0,
            )
        ]
        state = [
            *global_agents, (stage.lift.platform.y - y_origin) / y_scale if lift_visible else 0,
            len(stage.lift.riders) / team_size if lift_visible else 0,
            float(bridge_visible and stage.gaps.bridge_active), stage.exit_count / team_size if exit_visible else 0, *coins,
        ]
        if view is not None:
            state.extend((lift_visible, bridge_visible, exit_visible, *coin_visible))
        if stage.personal_coins:
            state.extend(self._coin_contacts(self.possible_agents, coin_visible))
        return np.asarray(state, dtype=np.float32)

    def _observations(self) -> dict[int, np.ndarray]:
        stage = self.stage
        agents = stage.world.agents
        config = stage.world.config
        platform = stage.lift.platform
        riders = stage.lift.riders
        view = stage.camera_view
        lift_visible, bridge_visible, coins, coin_visible = _visible_gimmicks(stage, view)
        y_origin, y_scale = (view.y, view.height) if view is not None else (0, FLOOR_Y)
        ground_bottom = view.bottom if view is not None else ROOM_HEIGHT
        grounds = [solid for solid in stage.world.solids if solid is not platform and solid.y >= stage.lift.top_y]
        landmarks = (
            (stage.gaps.d1.x, FLOOR_Y), (stage.gaps.d1.right, FLOOR_Y),
            (stage.gaps.d2.x, FLOOR_Y), (stage.gaps.d2.right, FLOOR_Y),
            (platform.x, platform.y), (platform.right, platform.y),
            (stage.gaps.switch.x, stage.gaps.switch.y), (stage.exit_zone.x, stage.exit_zone.y),
        )
        if stage.curb is not None:
            landmarks += ((stage.curb.x, stage.curb.y), (stage.curb.right, stage.curb.y))
        elif view is not None:
            landmarks += ((0, -1), (0, -1))  # Keep the camera observation layout stable.
        landmark_visible = tuple(_visible(view, x, y) for x, y in landmarks)
        laser_visible = view is None or (
            view.y <= LASER_Y < view.bottom and stage.gaps.d1.overlap_x(view) > 0
        )
        order = sorted(self.possible_agents, key=lambda i: (agents[i].bounds.x, agents[i].bounds.y))
        observations = {}
        for index, agent in enumerate(agents):
            x = agent.bounds.x + agent.bounds.width / 2
            foot = agent.bounds.bottom
            teammate_order = [j for j in order if j != index]
            teammates = [
                value
                for j in teammate_order
                for other in (agents[j],)
                for value in (
                    (other.bounds.x - agent.bounds.x) / 256, (other.bounds.y - agent.bounds.y) / 128,
                    other.vx / config.move_speed, other.vy / config.max_fall_speed,
                    float(other.grounded), float(agent.support_id == j), float(other.support_id == index),
                )
            ]
            ground_deltas = []
            for probe in (x - config.agent_width, x, x + config.agent_width):
                ground = foot
                if view is None or view.x <= probe < view.right:
                    ground = min((solid.y for solid in grounds if solid.x <= probe < solid.right
                                  and _visible(view, probe, solid.y)), default=ground_bottom)
                ground_deltas.append((ground - foot) / 128)
            features = [
                (foot - y_origin) / y_scale, agent.vx / config.move_speed, agent.vy / config.max_fall_speed,
                float(agent.grounded), float(index in riders), *teammates, *ground_deltas,
                *((edge - x) / 256 if visible else 0
                  for (edge, _), visible in zip(landmarks, landmark_visible, strict=True)),
                (platform.y - foot) / 128 if lift_visible else 0,
                (stage.lift.top_y - foot) / 128 if lift_visible and _visible(view, platform.x + platform.width / 2,
                                                                           stage.lift.top_y) else 0,
                len(riders) / len(agents) if lift_visible else 0, float(bridge_visible and stage.gaps.bridge_active), *coins,
            ]
            if view is not None:
                features.extend(((x - view.x) / view.width, (view.right - x) / view.width,
                                 *landmark_visible, lift_visible, bridge_visible, *coin_visible))
            token_order = (index, *teammate_order)
            if stage.personal_coins:
                features.extend(self._coin_contacts(token_order, coin_visible))
            if self.include_supports:
                # Each entry is the supporting character's slot in this actor's token order.
                slot_by_agent = {player: slot for slot, player in enumerate(token_order)}
                features.extend(slot_by_agent.get(agents[player].support_id, -1) for player in token_order)
            if self.include_laser:
                features.extend((laser_visible, (LASER_Y - foot) / 128 if laser_visible else 0))
            observations[index] = np.asarray(features, dtype=np.float32)
        return observations
