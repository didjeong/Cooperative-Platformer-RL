"""The four-agent elevator and its standalone test room."""

from typing import Sequence

from .physics import AABB, Action, AgentState, CONTACT_EPSILON, PhysicsConfig, PhysicsWorld
from .test_room import FLOOR_Y, ROOM_HEIGHT, ROOM_WALLS, ROOM_WIDTH


_DECK_HEIGHT = 18
LIFT_START_Y = FLOOR_Y - _DECK_HEIGHT
LIFT_TOP_Y = FLOOR_Y - 216
_LIFT_SPEED = 72


def make_lift_platform(x: float) -> AABB:
    return AABB(x, LIFT_START_Y, 208, _DECK_HEIGHT)


class Lift:
    """The lift rises with four riders and lowers whenever someone is missing."""

    def __init__(self, world: PhysicsWorld, platform_index: int, top_y: float) -> None:
        self.world = world
        self._platform_index = platform_index
        self.start_y = self.platform.y
        self.top_y = top_y
        self.returning = False

    @property
    def platform(self) -> AABB:
        return self.world.solids[self._platform_index]

    @property
    def travel(self) -> float:
        return self.start_y - self.top_y

    @property
    def riders(self) -> tuple[int, ...]:
        return self.world.riders_on(self._platform_index)

    @property
    def activated(self) -> bool:
        return self.platform.y < self.start_y - CONTACT_EPSILON

    @property
    def at_top(self) -> bool:
        return self.platform.y <= self.top_y + CONTACT_EPSILON

    def reset_motion(self) -> None:
        self.returning = False

    def update(self) -> tuple[AgentState, ...]:
        full = len(self.riders) == len(self.world.agents)
        target_y = self.top_y if full else self.start_y
        remaining = target_y - self.platform.y
        if abs(remaining) > CONTACT_EPSILON:
            distance = _LIFT_SPEED * self.world.config.dt
            offset = max(-distance, min(distance, remaining))
            self.world.move_platform(self._platform_index, offset)
        self.returning = not full and self.activated
        return self.world.agents


class ElevatorStage(Lift):
    def __init__(self, config: PhysicsConfig = PhysicsConfig()) -> None:
        platform = make_lift_platform(330)
        self.upper_floor = AABB(platform.right, LIFT_TOP_Y, ROOM_WIDTH - platform.right, ROOM_HEIGHT - LIFT_TOP_Y)
        terrain = (
            *ROOM_WALLS,
            AABB(0, FLOOR_Y, platform.right, ROOM_HEIGHT - FLOOR_Y),
            self.upper_floor,
        )
        spawns = [(x, FLOOR_Y - config.agent_height) for x in (75, 134, 193, 252)]
        world = PhysicsWorld((*terrain, platform), spawns, config)
        super().__init__(world, len(terrain), LIFT_TOP_Y)

    def reset(self) -> tuple[AgentState, ...]:
        self.reset_motion()
        return self.world.reset()

    def step(self, actions: Sequence[Action | int]) -> tuple[AgentState, ...]:
        self.world.step(actions)
        return self.update()
