"""Run the cooperative map and interactive test rooms with Pygame."""

from argparse import ArgumentParser
from dataclasses import replace

import pygame

from .elevator_stage import ElevatorStage, Lift
from .gap_stage import DEFAULT_D1_WIDTH, DEFAULT_D2_WIDTH, LASER_Y, GapMechanics, GapStage
from .map_stage import COIN_POINTS, MAP_D1_WIDTH, MAP_D2_WIDTH, MAP_PHYSICS, MapStage, make_training_stage
from .physics import AABB, Action, PhysicsConfig, PhysicsWorld
from .test_room import CEILING_Y, FLOOR_Y, ROOM_HEIGHT, ROOM_WIDTH, make_test_room


AGENT_COLORS = ((255, 133, 126), (116, 194, 255), (162, 226, 137), (220, 164, 251))
SELECT_KEYS = (pygame.K_1, pygame.K_2, pygame.K_3, pygame.K_4)
MOVE_ACTIONS = (Action.LEFT, Action.IDLE, Action.RIGHT)
JUMP_ACTIONS = (Action.LEFT_JUMP, Action.JUMP, Action.RIGHT_JUMP)
ROOM_TITLES = {
    "physics": "Physics Test Room",
    "gaps": "Gap Test Room",
    "elevator": "Elevator Test Room",
    "map": "Cooperative Map",
    "solo-camera": "Solo Map",
}


def _manual_actions(count: int, selected: int, direction: int, jumps: set[int]) -> list[Action]:
    actions = [Action.JUMP if index in jumps else Action.IDLE for index in range(count)]
    choices = JUMP_ACTIONS if selected in jumps else MOVE_ACTIONS
    actions[selected] = choices[direction + 1]
    return actions


def _view_rect(box: AABB, camera_x: int, camera_y: int = 0) -> pygame.Rect:
    return pygame.Rect(round(box.x) - camera_x, round(box.y) - camera_y, round(box.width), round(box.height))


def _draw_gap_markers(
    screen: pygame.Surface, stage: GapMechanics, font: pygame.font.Font, camera_x: int, camera_y: int,
) -> None:
    danger = (250, 112, 116)
    bridge = (132, 223, 174) if stage.bridge_active else (135, 183, 241)
    for gap, name, color in ((stage.d1, "D1", danger), (stage.d2, "D2", bridge)):
        start, end = round(gap.x) - camera_x, round(gap.right) - camera_x
        pygame.draw.line(screen, color, (start, 132 - camera_y), (end, 132 - camera_y))
        for edge in (start, end):
            pygame.draw.line(screen, color, (edge, 128 - camera_y), (edge, 136 - camera_y))
        label = font.render(f"{name}   {gap.width:g} px", True, color)
        screen.blit(label, label.get_rect(midbottom=((start + end) // 2, 124 - camera_y)))

    start, end = round(stage.d1.x) - camera_x, round(stage.d1.right) - camera_x
    laser_y = LASER_Y - camera_y
    pygame.draw.line(screen, (112, 48, 56), (start, laser_y), (end - 1, laser_y), width=7)
    pygame.draw.line(screen, danger, (start, laser_y), (end - 1, laser_y), width=2)

    plate = _view_rect(stage.switch, camera_x, camera_y)
    pygame.draw.rect(screen, (132, 223, 174) if stage.bridge_active else (255, 210, 110), plate)
    switch_label = font.render("Switch", True, (219, 230, 244))
    label_y = plate.top - round(stage.world.config.agent_height) - 4
    screen.blit(switch_label, switch_label.get_rect(midbottom=(plate.centerx, label_y)))


def _draw_lift_sign(
    screen: pygame.Surface, lift: Lift, needed: int, font: pygame.font.Font, camera_x: int, camera_y: int,
) -> None:
    deck = lift.platform
    deck_y = round(deck.y) - camera_y
    center_x = round(deck.x + deck.width / 2) - camera_x
    board = pygame.Rect(0, 0, 72, 42)
    board.midbottom = (center_x, deck_y - 40)
    post = pygame.Rect(center_x - 5, board.bottom - 2, 10, deck_y - board.bottom + 2)
    face = board.inflate(-8, -8)

    pygame.draw.rect(screen, (190, 143, 65), post)
    pygame.draw.rect(screen, (255, 210, 110), board, border_radius=3)
    pygame.draw.rect(screen, (235, 239, 242), face, border_radius=1)

    color = (29, 102, 63) if needed == 0 else (35, 49, 68)
    number = font.render(str(needed), True, color)
    screen.blit(number, number.get_rect(center=face.center))


def _draw_exit(screen: pygame.Surface, zone: AABB, font: pygame.font.Font, camera_x: int, camera_y: int) -> None:
    door = _view_rect(zone, camera_x, camera_y)
    pygame.draw.rect(screen, (74, 140, 123), door, border_top_left_radius=10, border_top_right_radius=10)
    opening = door.inflate(-8, -4).move(0, 2)
    pygame.draw.rect(screen, (29, 58, 55), opening, border_top_left_radius=7, border_top_right_radius=7)
    label = font.render("Exit", True, (132, 223, 174))
    screen.blit(label, label.get_rect(midbottom=(door.centerx, door.top - 7)))


def _draw_coins(screen: pygame.Surface, stage: MapStage, camera_x: int, camera_y: int) -> None:
    for bounds, available in zip(stage.coins, stage.coin_availability, strict=True):
        if not available:
            continue
        coin = _view_rect(bounds, camera_x, camera_y)
        pygame.draw.ellipse(screen, (140, 93, 35), coin)
        pygame.draw.ellipse(screen, (254, 200, 76), coin.inflate(-3, -3))
        pygame.draw.ellipse(screen, (255, 233, 146), coin.inflate(-7, -7), width=2)
        pygame.draw.line(screen, (178, 122, 43), (coin.centerx, coin.top + 6), (coin.centerx, coin.bottom - 7), width=2)


def _draw_outcome(screen: pygame.Surface, font: pygame.font.Font, cleared: bool, reset_hint: bool) -> None:
    if cleared:
        message = "Stage clear."
        text, fill, outline = (156, 238, 186), (25, 51, 47), (74, 140, 123)
    else:
        message = "D1 laser hit."
        text, fill, outline = (255, 165, 165), (39, 28, 38), (143, 65, 73)
    if reset_hint:
        message += " Press R to reset."
    title = font.render(message, True, text)
    label = title.get_rect(center=(ROOM_WIDTH // 2, ROOM_HEIGHT // 2))
    panel = label.inflate(44, 28)
    pygame.draw.rect(screen, fill, panel, border_radius=8)
    pygame.draw.rect(screen, outline, panel, width=1, border_radius=8)
    screen.blit(title, label)


def _draw_room(
    screen: pygame.Surface,
    world: PhysicsWorld,
    selected: int,
    title_font: pygame.font.Font,
    font: pygame.font.Font,
    room_name: str,
    stage: GapStage | ElevatorStage | MapStage | None,
    *,
    replay_caption: str | None = None,
    camera_left: int | None = None,
    show_controls: bool = True,
) -> None:
    map_stage = stage if isinstance(stage, MapStage) else None
    team_view = map_stage.camera_view if map_stage is not None else None
    camera_y = 0
    if map_stage is None:
        gaps = stage if isinstance(stage, GapStage) else None
        lift = stage if isinstance(stage, ElevatorStage) else None
        camera_x = 0
    else:
        gaps, lift = map_stage.gaps, map_stage.lift
        if team_view is not None:
            camera_x, camera_y = round(team_view.x), round(team_view.y)
        else:
            player = world.agents[selected].bounds
            follow_x = player.x + player.width / 2 - ROOM_WIDTH / 3 if camera_left is None else camera_left
            camera_x = round(max(0, min(follow_x, map_stage.width - ROOM_WIDTH)))
    platform = lift.platform if lift is not None else None
    riders = lift.riders if lift is not None else ()

    screen.fill((16, 22, 32))
    old_clip = screen.get_clip()
    screen.set_clip(None if team_view is not None else (0, CEILING_Y, ROOM_WIDTH, ROOM_HEIGHT - 40 - CEILING_Y))
    ceiling, floor = CEILING_Y - camera_y, FLOOR_Y - camera_y
    pygame.draw.rect(screen, (22, 30, 43), (0, ceiling, ROOM_WIDTH, FLOOR_Y - CEILING_Y))
    for x in range(32 - camera_x % 32, ROOM_WIDTH, 32):
        pygame.draw.line(screen, (29, 39, 54), (x, ceiling), (x, floor))
    for y in range(floor - 32, ceiling, -32):
        pygame.draw.line(screen, (29, 39, 54), (0, y), (ROOM_WIDTH, y))

    if lift is not None:
        track_x = round(lift.platform.x + lift.platform.width / 2) - camera_x
        pygame.draw.line(screen, (99, 86, 66), (track_x, round(lift.top_y) - camera_y),
                         (track_x, round(lift.start_y) - camera_y), width=2)

    for solid in world.solids:
        rect = _view_rect(solid, camera_x, camera_y)
        if solid is platform:
            fill, trim = (127, 94, 44), (255, 210, 110)
        elif gaps is not None and gaps.bridge_active and solid == gaps.d2:
            fill, trim = (48, 98, 85), (132, 223, 174)
        else:
            fill, trim = (57, 74, 97), (100, 122, 147)
        pygame.draw.rect(screen, fill, rect)
        pygame.draw.line(screen, trim, rect.topleft, (rect.right - 1, rect.top), width=2)

    if gaps is not None:
        _draw_gap_markers(screen, gaps, font, camera_x, camera_y)
    if lift is not None:
        _draw_lift_sign(screen, lift, len(world.agents) - len(riders), title_font, camera_x, camera_y)
    if map_stage is not None:
        _draw_exit(screen, map_stage.exit_zone, font, camera_x, camera_y)
        _draw_coins(screen, map_stage, camera_x, camera_y)

    for index, agent in enumerate(world.agents):
        rect = _view_rect(agent.bounds, camera_x, camera_y)
        pygame.draw.rect(screen, AGENT_COLORS[index], rect)
        if index == selected:
            pygame.draw.rect(screen, (245, 248, 255), rect, width=2)
        number = font.render(str(index + 1), True, (16, 22, 32))
        screen.blit(number, number.get_rect(center=rect.center))

    screen.set_clip(old_clip)
    title = title_font.render(room_name, True, (239, 244, 252))
    screen.blit(title, title.get_rect(midleft=(22, CEILING_Y // 2)))
    if map_stage is not None:
        color = (132, 223, 174) if map_stage.completed else (171, 188, 209)
        team_size = len(world.agents)
        label = f"Exit   {map_stage.exit_count}/{team_size}"
        if replay_caption is not None:
            d1_count = sum(agent.bounds.x >= map_stage.gaps.d1.right for agent in world.agents)
            label = f"D1 {d1_count}/{team_size}    Lift {len(riders)}/{team_size}    Exit {map_stage.exit_count}/{team_size}"
        progress = font.render(label, True, color)
        screen.blit(progress, progress.get_rect(center=(ROOM_WIDTH // 2, CEILING_Y // 2)))
    elif gaps is not None:
        color = (132, 223, 174) if gaps.across_count == len(world.agents) else (171, 188, 209)
        progress = font.render(f"Across D2   {gaps.across_count}/{len(world.agents)}", True, color)
        screen.blit(progress, progress.get_rect(center=(ROOM_WIDTH // 2, CEILING_Y // 2)))
    elif lift is not None:
        lift_status = "Waiting"
        if lift.at_top:
            lift_status = "At top"
        elif lift.returning:
            lift_status = "Returning"
        elif lift.activated:
            lift_status = "Rising"
        progress = font.render(lift_status, True, (255, 210, 110))
        screen.blit(progress, progress.get_rect(center=(ROOM_WIDTH // 2, CEILING_Y // 2)))

    agent = world.agents[selected]
    if agent.support_id is not None:
        support = f"On agent {agent.support_id + 1}"
    elif selected in riders:
        support = "On lift"
    elif agent.grounded:
        support = "On terrain"
    else:
        support = "Airborne"
    status = font.render(f"Agent {selected + 1}   /   {support}", True, AGENT_COLORS[selected])
    screen.blit(status, status.get_rect(midright=(ROOM_WIDTH - 22, CEILING_Y // 2)))

    if show_controls:
        selection_hint = "1-4 Select      " if len(world.agents) > 1 else ""
        controls_text = replay_caption if replay_caption is not None else (
            selection_hint + "A/D or arrows Move      Space Jump      R Reset      Esc Quit"
        )
        controls = font.render(controls_text, True, (171, 188, 209))
        screen.blit(controls, controls.get_rect(midleft=(22, ROOM_HEIGHT - 20)))
    if map_stage is not None and (map_stage.coins or team_view is not None):
        points = map_stage.score
        if map_stage.personal_coins:
            points += COIN_POINTS * map_stage.coins_collected
        decimals = 1 if team_view is not None and len(world.agents) == 1 else 0
        score_text = f"Score {points:,.{decimals}f}"
        score = font.render(score_text, True, (255, 210, 110))
        screen.blit(score, score.get_rect(midright=(ROOM_WIDTH - 22, ROOM_HEIGHT - 20)))
    if gaps is not None and gaps.failed:
        _draw_outcome(screen, title_font, cleared=False, reset_hint=replay_caption is None)
    elif map_stage is not None and map_stage.completed:
        _draw_outcome(screen, title_font, cleared=True, reset_hint=replay_caption is None)


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--room", choices=tuple(ROOM_TITLES), default="physics")
    parser.add_argument(
        "--d1-width", type=float, help=f"D1 width in pixels (gaps {DEFAULT_D1_WIDTH}, map {MAP_D1_WIDTH})",
    )
    parser.add_argument(
        "--d2-width", type=float, help=f"D2 width in pixels (gaps {DEFAULT_D2_WIDTH}, map {MAP_D2_WIDTH})",
    )
    parser.add_argument("--move-speed", type=float, help="Horizontal speed in pixels per second")
    parser.add_argument("--gravity", type=float, help="Gravity in pixels per second squared")
    parser.add_argument("--jump-speed", type=float, help="Initial jump speed in pixels per second")
    args = parser.parse_args()
    options = {
        key: value for key, value in (("d1_width", args.d1_width), ("d2_width", args.d2_width))
        if value is not None
    }
    if options and args.room not in ("gaps", "map", "solo-camera"):
        parser.error("Gap widths require --room gaps, --room map or --room solo-camera")
    try:
        defaults = MAP_PHYSICS if args.room in ("map", "solo-camera") else PhysicsConfig()
        overrides = {
            key: getattr(args, key) for key in ("move_speed", "gravity", "jump_speed") if getattr(args, key) is not None
        }
        config = replace(defaults, **overrides)
        stage: GapStage | ElevatorStage | MapStage | None = None
        if args.room == "gaps":
            stage = GapStage(config=config, **options)
        elif args.room == "elevator":
            stage = ElevatorStage(config)
        elif args.room == "map":
            stage = make_training_stage("team-camera", "lift-progress", config=config, **options)
        elif args.room == "solo-camera":
            stage = make_training_stage("solo-camera", "personal-coins", config=config, **options)
    except ValueError as error:
        parser.error(str(error))

    try:
        pygame.display.init()
        if pygame.display.get_driver() in ("dummy", "offscreen"):
            raise SystemExit(
                "No graphical display is available. Run from a desktop terminal "
                "or reconnect with SSH X11 forwarding (ssh -X)."
            )
        pygame.font.init()
        world = stage.world if stage is not None else make_test_room(config)
        step = stage.step if stage is not None else world.step
        reset = stage.reset if stage is not None else world.reset
        screen = pygame.display.set_mode((ROOM_WIDTH, ROOM_HEIGHT))
        room_name = ROOM_TITLES[args.room]
        pygame.display.set_caption(f"Cooperative Platformer | {room_name}")
        title_font = pygame.font.Font(None, 34)
        font = pygame.font.Font(None, 24)
        clock = pygame.time.Clock()
        dt = world.config.dt
        accumulated = 0.0
        select_keys = SELECT_KEYS[:len(world.agents)]
        selected = 0
        pending_jumps: set[int] = set()

        while True:
            accumulated += min(clock.tick(120) / 1000, 0.25)
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return
                if event.type != pygame.KEYDOWN:
                    continue
                if event.key == pygame.K_ESCAPE:
                    return
                if event.key in select_keys:
                    selected = select_keys.index(event.key)
                elif event.key == pygame.K_SPACE:
                    pending_jumps.add(selected)
                elif event.key == pygame.K_r:
                    reset()
                    pending_jumps.clear()
                    selected = 0
                    accumulated = 0.0

            keys = pygame.key.get_pressed()
            left = keys[pygame.K_a] or keys[pygame.K_LEFT]
            right = keys[pygame.K_d] or keys[pygame.K_RIGHT]
            direction = int(right) - int(left)
            while accumulated >= dt:
                step(_manual_actions(len(world.agents), selected, direction, pending_jumps))
                pending_jumps.clear()
                accumulated -= dt

            _draw_room(screen, world, selected, title_font, font, room_name, stage)
            pygame.display.flip()
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
