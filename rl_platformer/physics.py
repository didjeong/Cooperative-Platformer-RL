"""Fixed-step physics for rectangular agents and solid axis-aligned terrain."""

from dataclasses import dataclass, replace
from enum import IntEnum
from itertools import combinations
from math import isfinite
from typing import Iterable, Mapping, Sequence


CONTACT_EPSILON = 1e-8


class Action(IntEnum):
    IDLE = 0
    LEFT = 1
    RIGHT = 2
    JUMP = 3
    LEFT_JUMP = 4
    RIGHT_JUMP = 5

    @property
    def direction(self) -> int:
        if self in (Action.LEFT, Action.LEFT_JUMP):
            return -1
        if self in (Action.RIGHT, Action.RIGHT_JUMP):
            return 1
        return 0

    @property
    def jumps(self) -> bool:
        return self in (Action.JUMP, Action.LEFT_JUMP, Action.RIGHT_JUMP)


@dataclass(frozen=True, slots=True)
class PhysicsConfig:
    dt: float = 1 / 60
    agent_width: float = 28
    agent_height: float = 36
    move_speed: float = 210
    jump_speed: float = 440
    gravity: float = 1800
    max_fall_speed: float = 900

    def __post_init__(self) -> None:
        values = (
            self.dt, self.agent_width, self.agent_height, self.move_speed,
            self.jump_speed, self.gravity, self.max_fall_speed,
        )
        if any(not isfinite(value) or value <= 0 for value in values):
            raise ValueError("Physics settings must be finite and positive")


@dataclass(frozen=True, slots=True)
class AABB:
    x: float
    y: float
    width: float
    height: float

    @property
    def right(self) -> float:
        return self.x + self.width

    @property
    def bottom(self) -> float:
        return self.y + self.height

    def overlap_x(self, other: "AABB") -> float:
        return min(self.right, other.right) - max(self.x, other.x)

    def overlap_y(self, other: "AABB") -> float:
        return min(self.bottom, other.bottom) - max(self.y, other.y)

    def overlaps(self, other: "AABB") -> bool:
        return (
            self.overlap_x(other) > CONTACT_EPSILON
            and self.overlap_y(other) > CONTACT_EPSILON
        )


@dataclass(frozen=True, slots=True)
class AgentState:
    bounds: AABB
    vx: float
    vy: float
    grounded: bool
    support_id: int | None


class PhysicsWorld:
    """A deterministic world. Coordinates increase rightward and downward."""

    def __init__(
        self,
        solids: Iterable[AABB],
        spawns: Iterable[tuple[float, float]],
        config: PhysicsConfig = PhysicsConfig(),
    ) -> None:
        self.config = config
        self._initial_solids = tuple(solids)
        for solid in self._initial_solids:
            _validate_solid(solid)

        self._spawn_boxes = tuple(AABB(x, y, config.agent_width, config.agent_height) for x, y in spawns)
        if not self._spawn_boxes:
            raise ValueError("The world needs at least one agent")
        _validate_agent_positions(self._spawn_boxes, self._initial_solids)

        self.reset()

    @property
    def agents(self) -> tuple[AgentState, ...]:
        return self._agents

    def reset(self) -> tuple[AgentState, ...]:
        self.solids = self._initial_solids
        zeros = [0.0] * len(self._spawn_boxes)
        return self._update_states(self._spawn_boxes, zeros, zeros)

    def update_scene(
        self, respawns: Mapping[int, tuple[float, float]], *, add_solid: AABB | None = None,
    ) -> tuple[AgentState, ...]:
        """Validate and apply relocations and a solid together between physics steps."""
        solids = self.solids
        if add_solid is not None:
            _validate_solid(add_solid)
            solids = (*solids, add_solid)

        boxes = [agent.bounds for agent in self._agents]
        vx = [agent.vx for agent in self._agents]
        vy = [agent.vy for agent in self._agents]
        for index, (x, y) in respawns.items():
            if not 0 <= index < len(boxes):
                raise ValueError(f"Unknown agent {index}")
            boxes[index] = AABB(x, y, self.config.agent_width, self.config.agent_height)
            vx[index] = vy[index] = 0.0

        _validate_agent_positions(boxes, solids)
        self.solids = solids
        return self._update_states(boxes, vx, vy)

    def riders_on(self, solid_index: int) -> tuple[int, ...]:
        """Return the agents supported by this solid, directly or by a stack."""
        if not 0 <= solid_index < len(self.solids):
            raise ValueError(f"Unknown solid {solid_index}")
        solid = self.solids[solid_index]
        riders: set[int] = set()
        order = sorted(range(len(self._agents)), key=lambda index: self._agents[index].bounds.y, reverse=True)
        for index in order:
            agent = self._agents[index]
            box = agent.bounds
            on_solid = (
                agent.grounded
                and abs(box.bottom - solid.y) <= CONTACT_EPSILON
                and box.overlap_x(solid) > CONTACT_EPSILON
            )
            if on_solid or agent.support_id in riders:
                riders.add(index)
        return tuple(sorted(riders))

    def raise_platform(self, solid_index: int, distance: float) -> float:
        """Raise a platform and return how far it moved upward."""
        if not isfinite(distance) or distance < 0:
            raise ValueError("Platform rise must be finite and nonnegative")
        return -self.move_platform(solid_index, -distance)

    def move_platform(self, solid_index: int, offset_y: float) -> float:
        """Move a platform vertically and return its signed displacement."""
        if not isfinite(offset_y):
            raise ValueError("Platform movement must be finite")
        riders = self.riders_on(solid_index)
        platform = self.solids[solid_index]
        boxes = [agent.bounds for agent in self._agents]
        upward = offset_y < 0
        moving = [platform]
        if upward:
            moving.extend(boxes[index] for index in riders)
        obstacles = (
            *self.solids[:solid_index], *self.solids[solid_index + 1:],
            *(box for index, box in enumerate(boxes) if index not in riders),
        )
        distance = abs(offset_y)
        for box in moving:
            for obstacle in obstacles:
                gap = box.y - obstacle.bottom if upward else obstacle.y - box.bottom
                if gap >= -CONTACT_EPSILON and box.overlap_x(obstacle) > CONTACT_EPSILON:
                    distance = min(distance, max(0.0, gap))
        if distance == 0:
            return 0.0

        moved_y = -distance if upward else distance
        moved_platform = replace(platform, y=platform.y + moved_y)
        self.solids = (*self.solids[:solid_index], moved_platform, *self.solids[solid_index + 1:])
        if upward:
            for index in riders:
                boxes[index] = replace(boxes[index], y=boxes[index].y + moved_y)
        else:
            # A rider supported by a ledge can stay there while the lift lowers.
            moves = [moved_y if index in riders else 0.0 for index in range(len(boxes))]
            _sweep_axis(boxes, self.solids, moves)
        self._update_states(boxes, [agent.vx for agent in self._agents], [agent.vy for agent in self._agents])
        return moved_y

    def step(self, actions: Sequence[Action | int], *, horizontal_walls: Sequence[AABB] = ()) -> tuple[AgentState, ...]:
        """Apply one action per agent and return the new immutable snapshot."""
        if len(actions) != len(self._agents):
            raise ValueError(f"Expected {len(self._agents)} actions, got {len(actions)}")
        commands = tuple(Action(action) for action in actions)

        config = self.config
        before = self._agents
        boxes = [agent.bounds for agent in before]
        jumping = [
            action.jumps and self._can_jump(agent_id) for agent_id, action in enumerate(commands)
        ]
        parents = [
            None if jumps else agent.support_id
            for agent, jumps in zip(before, jumping, strict=True)
        ]
        horizontal_moves = [action.direction * config.move_speed * config.dt for action in commands]
        horizontal_solids = (*self.solids, *horizontal_walls) if horizontal_walls else self.solids
        _move_stacks(boxes, horizontal_solids, parents, horizontal_moves)

        vertical_moves = [
            min(
                config.max_fall_speed,
                (-config.jump_speed if jumps else agent.vy) + config.gravity * config.dt,
            ) * config.dt
            for agent, jumps in zip(before, jumping, strict=True)
        ]
        vertical_rates = _sweep_axis(boxes, self.solids, vertical_moves)
        horizontal_velocities = [
            (box.x - old.bounds.x) / config.dt for box, old in zip(boxes, before, strict=True)
        ]
        vertical_velocities = [rate / config.dt for rate in vertical_rates]
        return self._update_states(boxes, horizontal_velocities, vertical_velocities)

    def _can_jump(self, agent_id: int) -> bool:
        agent = self._agents[agent_id]
        box = agent.bounds
        return (
            agent.grounded
            and agent_id not in self._loaded_agents
            and not any(
                abs(box.y - solid.bottom) <= CONTACT_EPSILON
                and box.overlap_x(solid) > CONTACT_EPSILON
                for solid in self.solids
            )
        )

    def _update_states(
        self, boxes: Sequence[AABB], vx: list[float], vy: list[float],
    ) -> tuple[AgentState, ...]:
        grounded = [False] * len(boxes)
        supports: list[int | None] = [None] * len(boxes)
        loaded: set[int] = set()

        # A support is always lower than its rider. Process ground connections first.
        for index in sorted(range(len(boxes)), key=lambda index: boxes[index].y, reverse=True):
            box = boxes[index]
            on_terrain = abs(vy[index]) <= CONTACT_EPSILON and any(
                abs(box.bottom - solid.y) <= CONTACT_EPSILON
                and box.overlap_x(solid) > CONTACT_EPSILON
                for solid in self.solids
            )
            below = [
                other_id for other_id, other in enumerate(boxes)
                if other_id != index
                and abs(box.bottom - other.y) <= CONTACT_EPSILON
                and box.overlap_x(other) > CONTACT_EPSILON
                and abs(vy[index] - vy[other_id]) <= CONTACT_EPSILON
            ]
            loaded.update(below)
            grounded[index] = on_terrain or any(grounded[other_id] for other_id in below)
            if below and not on_terrain:
                # Overlap chooses the carrier. A spatial tie is independent of agent IDs.
                supports[index] = max(
                    below, key=lambda other_id: (box.overlap_x(boxes[other_id]), -boxes[other_id].x),
                )

        self._loaded_agents = loaded
        self._agents = tuple(
            AgentState(box, vx[index], vy[index], grounded[index], supports[index])
            for index, box in enumerate(boxes)
        )
        return self._agents


def _validate_solid(solid: AABB) -> None:
    if (
        not all(isfinite(value) for value in (solid.x, solid.y, solid.right, solid.bottom))
        or solid.width <= 0
        or solid.height <= 0
    ):
        raise ValueError("Terrain must have finite coordinates and positive dimensions")


def _validate_agent_positions(boxes: Sequence[AABB], solids: Sequence[AABB]) -> None:
    for index, box in enumerate(boxes):
        if not isfinite(box.right) or not isfinite(box.bottom):
            raise ValueError(f"Spawn {index} must have finite coordinates")
        if any(box.overlaps(solid) for solid in solids):
            raise ValueError(f"Spawn {index} overlaps terrain")
        if any(box.overlaps(other) for other in boxes[:index]):
            raise ValueError(f"Spawn {index} overlaps another agent")


def _move_stacks(
    boxes: list[AABB],
    solids: tuple[AABB, ...],
    parents: list[int | None],
    moves: list[float],
) -> None:
    if not any(moves):
        return

    # Keep actions in their original support order for this step.
    order = sorted(range(len(boxes)), key=lambda index: boxes[index].y)
    levels = [0] * len(boxes)
    for index in reversed(order):
        parent = parents[index]
        if parent is not None:
            levels[index] = levels[parent] + 1

    for level in range(max(levels) + 1):
        movers = [
            index for index, depth in enumerate(levels) if depth == level and moves[index]
        ]
        if not movers:
            continue

        # A lower layer can already have slid out from under its rider in this step.
        stacks = [[index] for index in range(len(boxes))]
        for index in order:
            parent = parents[index]
            if parent is None:
                continue
            if boxes[index].overlap_x(boxes[parent]) > CONTACT_EPSILON:
                stacks[parent].extend(stacks[index])
            else:
                parents[index] = None

        carriers = list(range(len(boxes)))
        carried_moves = [0.0] * len(boxes)
        for mover in movers:
            for member in stacks[mover]:
                carriers[member] = mover
                carried_moves[member] = moves[mover]
        _sweep_axis(boxes, solids, carried_moves, stack_motion=_StackMotion(carriers, stacks))


@dataclass(frozen=True, slots=True)
class _StackMotion:
    carriers: list[int]
    stacks: list[list[int]]

    def stops_at_contact(self, mover: int, obstacle: int) -> list[int]:
        carrier = self.carriers[mover]
        if obstacle >= len(self.carriers) or self.carriers[obstacle] == carrier:
            # A wall, or a rider already caught in the same stack, stops this branch.
            return self.stacks[mover]
        return self.stacks[carrier]


@dataclass(frozen=True, slots=True)
class _Contact:
    first: int
    second: int
    gap: float


def _sweep_axis(
    boxes: list[AABB],
    solids: tuple[AABB, ...],
    moves: list[float],
    *,
    stack_motion: _StackMotion | None = None,
) -> list[float]:
    """Move bodies to their first contacts and resolve simultaneous constraints.

    Each rate is the distance a body would cover over the entire pass on this axis.
    Riders start with the carrier's horizontal rate and can stop independently.
    """
    vertical = stack_motion is None
    bodies = [*boxes, *solids]
    if vertical:
        starts = [body.y for body in bodies]
        ends = [body.bottom for body in bodies]
        overlap = AABB.overlap_x
    else:
        starts = [body.x for body in bodies]
        ends = [body.right for body in bodies]
        overlap = AABB.overlap_y

    # Perpendicular coordinates stay constant, so potential contacts cannot change order.
    order = sorted(range(len(bodies)), key=starts.__getitem__)
    rates = moves + [0.0] * len(solids)
    contacts = [
        _Contact(first, second, starts[second] - ends[first])
        for first, second in combinations(order, 2)
        if (rates[first] or rates[second])
        and overlap(bodies[first], bodies[second]) > CONTACT_EPSILON
    ]
    traveled = [0.0] * len(rates)
    remaining = 1.0

    while True:
        advance = remaining
        hits: list[_Contact] = []
        for contact in contacts:
            closing = rates[contact.first] - rates[contact.second]
            if closing <= 0:
                continue
            gap = contact.gap + traveled[contact.second] - traveled[contact.first]
            if gap > closing * advance + CONTACT_EPSILON:
                continue
            when = 0.0 if gap <= CONTACT_EPSILON else min(remaining, gap / closing)
            if when < advance:
                advance = when
                hits.clear()
            if when == advance:
                hits.append(contact)

        for index, rate in enumerate(rates):
            traveled[index] += rate * advance
        if not hits:
            break
        remaining -= advance

        # A rate can only slow down. Recheck contacts because a new stop can block its neighbor.
        constrained = rates.copy()
        for contact in hits:
            first, second = contact.first, contact.second
            for mover, obstacle, direction in ((first, second, 1), (second, first, -1)):
                if rates[mover] * direction <= 0:
                    continue
                if stack_motion is None:
                    # Falling onto a moving support can match its rate without pushing it.
                    limit = max(0.0, rates[obstacle] * direction)
                    constrained[mover] = direction * min(constrained[mover] * direction, limit)
                else:
                    for member in stack_motion.stops_at_contact(mover, obstacle):
                        constrained[member] = 0.0
        rates = constrained

    for index, box in enumerate(boxes):
        distance = traveled[index]
        if distance:
            if vertical:
                boxes[index] = AABB(box.x, box.y + distance, box.width, box.height)
            else:
                boxes[index] = AABB(box.x + distance, box.y, box.width, box.height)
    return rates[:len(boxes)]
