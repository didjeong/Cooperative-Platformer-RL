"""Static geometry for the four-agent physics test room."""

from .physics import AABB, PhysicsConfig, PhysicsWorld


ROOM_WIDTH = 960
ROOM_HEIGHT = 540
CEILING_Y = 56
FLOOR_Y = 480

def make_room_walls(width: float) -> tuple[AABB, ...]:
    wall = 12
    wall_height = FLOOR_Y - CEILING_Y - wall
    return (
        AABB(0, CEILING_Y, width, wall),
        AABB(0, CEILING_Y + wall, wall, wall_height),
        AABB(width - wall, CEILING_Y + wall, wall, wall_height),
    )


ROOM_WALLS = make_room_walls(ROOM_WIDTH)

TERRAIN = (
    *ROOM_WALLS,
    AABB(0, FLOOR_Y, ROOM_WIDTH, 18),
    AABB(612, 376, 188, 16),
    AABB(846, 424, 102, 56),
)


def make_test_room(config: PhysicsConfig = PhysicsConfig()) -> PhysicsWorld:
    spawns = [(x, FLOOR_Y - config.agent_height) for x in (112, 240, 368, 496)]
    return PhysicsWorld(TERRAIN, spawns, config)
