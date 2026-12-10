"""The two gap mechanics, bridge switch, and standalone gap test room."""

from math import isfinite
from typing import Sequence

from .physics import AABB, Action, AgentState, CONTACT_EPSILON, PhysicsConfig, PhysicsWorld
from .test_room import FLOOR_Y, ROOM_WALLS, ROOM_WIDTH


DEFAULT_D1_WIDTH = 84
DEFAULT_D2_WIDTH = 220
LASER_Y = FLOOR_Y + 12
FALL_Y = FLOOR_Y + 52
BANK_DEPTH = 180

_D1_START = 192
_D2_START = 528
_SIDE_MARGIN = 12
_TEAM_SIZE = 4


class GapMechanics:
    """D1 ends the round on contact. D2 respawns falling agents until the switch fills it."""

    def __init__(
        self,
        world: PhysicsWorld,
        d1: AABB,
        d2: AABB,
        respawn_bank_x: float,
    ) -> None:
        self.world = world
        self.d1 = d1
        self.d2 = d2
        width = world.config.agent_width
        self._respawn_columns = [
            respawn_bank_x + _SIDE_MARGIN + index * (width + 4) for index in range(len(world.agents))
        ]
        if self._respawn_columns[-1] + width + _SIDE_MARGIN > self.d2.x:
            raise ValueError("The middle bank needs room for all four respawns")

        self.switch = AABB(self.d2.right + width, FLOOR_Y - 7, width, 7)
        self._reset_gimmicks()

    @property
    def across_count(self) -> int:
        return sum(
            agent.grounded and agent.bounds.x >= self.d2.right - CONTACT_EPSILON
            for agent in self.world.agents
        )

    def reset(self) -> tuple[AgentState, ...]:
        agents = self.world.reset()
        self._reset_gimmicks()
        return agents

    def _reset_gimmicks(self) -> None:
        self.failed = False
        self.bridge_active = False
        self.respawned: tuple[int, ...] = ()

    def step(self, actions: Sequence[Action | int], *, horizontal_walls: Sequence[AABB] = ()) -> tuple[AgentState, ...]:
        if self.failed:
            return self.world.agents

        agents = self.world.step(actions, horizontal_walls=horizontal_walls)
        self.respawned = ()
        if any(
            agent.bounds.bottom >= LASER_Y - CONTACT_EPSILON
            and agent.bounds.overlap_x(self.d1) > CONTACT_EPSILON
            for agent in agents
        ):
            self.failed = True
            return agents

        filling = not self.bridge_active and any(
            agent.grounded
            and abs(agent.bounds.bottom - FLOOR_Y) <= CONTACT_EPSILON
            and agent.bounds.overlap_x(self.switch) > CONTACT_EPSILON
            for agent in agents
        )
        respawn_ids = {
            index for index, agent in enumerate(agents)
            if (agent.bounds.y >= FALL_Y and agent.bounds.overlap_x(self.d2) > CONTACT_EPSILON)
            or (filling and agent.bounds.overlaps(self.d2))
        }
        if respawn_ids or filling:
            respawns = self._choose_respawns(agents, respawn_ids)
            agents = self.world.update_scene(respawns, add_solid=self.d2 if filling else None)
            self.respawned = tuple(respawns)
            self.bridge_active = self.bridge_active or filling
        return agents

    def _choose_respawns(
        self, agents: tuple[AgentState, ...], indices: set[int],
    ) -> dict[int, tuple[float, float]]:
        width = self.world.config.agent_width
        height = self.world.config.agent_height
        min_y = ROOM_WALLS[0].bottom
        max_y = FLOOR_Y - height
        start_y = max(min_y, FLOOR_Y - len(agents) * height - 16)
        # Prefer the air above the normal spawn, then try lower positions if needed.
        rows = range(1, 2 * len(agents) - 1)
        offsets = (0, *(-row for row in rows), *rows)
        occupants = list(self.world.solids)
        occupants.extend(agent.bounds for index, agent in enumerate(agents) if index not in indices)
        order = sorted(indices, key=lambda index: (agents[index].bounds.x, agents[index].bounds.y))
        respawns = {}
        for index, x in zip(order, self._respawn_columns):
            # Distinct columns keep simultaneous respawns from starting on each other's heads.
            for row in offsets:
                y = start_y + row * (height + 4)
                if not min_y <= y <= max_y:
                    continue
                candidate = AABB(x, y, width, height)
                if all(not candidate.overlaps(box) for box in occupants):
                    respawns[index] = (x, y)
                    break
            else:
                raise RuntimeError("No free respawn on the middle bank")
        return respawns


class GapStage(GapMechanics):
    def __init__(
        self,
        *,
        d1_width: float = DEFAULT_D1_WIDTH,
        d2_width: float = DEFAULT_D2_WIDTH,
        config: PhysicsConfig = PhysicsConfig(),
    ) -> None:
        if any(not isfinite(width) or width <= 0 for width in (d1_width, d2_width)):
            raise ValueError("Gap widths must be finite and positive")

        width = config.agent_width
        d1 = AABB(_D1_START, FLOOR_Y, d1_width, BANK_DEPTH)
        d2 = AABB(_D2_START, FLOOR_Y, d2_width, BANK_DEPTH)
        start_columns = [24 + index * (width + 8) for index in range(_TEAM_SIZE)]
        if start_columns[-1] + width > d1.x:
            raise ValueError("The four agents do not fit on the starting bank")
        if d2.right + _TEAM_SIZE * width + _SIDE_MARGIN > ROOM_WIDTH - _SIDE_MARGIN:
            raise ValueError("D2 is too wide to leave room for the team on the far bank")

        terrain = (
            *ROOM_WALLS,
            AABB(0, FLOOR_Y, d1.x, BANK_DEPTH),
            AABB(d1.right, FLOOR_Y, d2.x - d1.right, BANK_DEPTH),
            AABB(d2.right, FLOOR_Y, ROOM_WIDTH - d2.right, BANK_DEPTH),
        )
        spawns = [(x, FLOOR_Y - config.agent_height) for x in start_columns]
        super().__init__(PhysicsWorld(terrain, spawns, config), d1, d2, d1.right)
