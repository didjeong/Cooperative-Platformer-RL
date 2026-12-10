"""Render a saved four-agent episode to MP4 without a graphical display."""

from argparse import ArgumentParser
import json
from pathlib import Path
from shutil import which
from subprocess import PIPE, Popen
from tempfile import TemporaryDirectory

from .map_stage import MAP_SCENARIOS, REWARD_MODES, MapStage, make_training_stage, scenario_team_size
from .physics import Action
from .test_room import ROOM_HEIGHT, ROOM_WIDTH


REPLAY_VERSION = 2
SOURCE_LABELS = {"training": "Training replay", "checkpoint": "Checkpoint playback", "scripted": "Scripted playthrough"}
MILESTONE_LABELS = {
    "camera": "Camera advances",
    "d1": "D1 crossing",
    "coin": "First coin collected",
    "d1-team": "Team crossed D1",
    "lift-rise": "Lift starts rising",
    "lift-top": "Lift reached the top",
    "d2-tower": "Four-agent D2 tower before any respawn",
    "d2-landing": "First landing across D2",
    "switch": "D2 switch pressed",
    "clear": "Stage cleared",
}


def episode_milestones(episode: dict, scenario: str) -> tuple[str, ...]:
    if scenario == "exit":
        return ("clear",) if episode["success"] else ()
    return tuple(name for name, reached in (
        ("camera", episode.get("camera_progress_px", 0) > 0),
        ("d1", episode["d1_agents"] >= 1),
        ("coin", episode.get("coins_collected", 0) > 0),
        ("d1-team", episode["d1_agents"] == scenario_team_size(scenario)),
        ("lift-rise", episode.get("max_lift_rise_px", 0) > 0),
        ("lift-top", episode["lift_top"]),
        ("d2-tower", episode.get("tower_before_respawn", False)),
        ("d2-landing", episode.get("d2_landed", False)),
        ("switch", episode["switch"]),
        ("clear", episode["success"]),
    ) if reached)


def _stage_for(replay: dict) -> MapStage:
    scenario = replay["scenario"]
    reward_mode = replay.get("reward_mode", "sparse")
    if reward_mode not in REWARD_MODES:
        raise ValueError("Unsupported replay reward mode")
    stage = make_training_stage(
        scenario, reward_mode,
        legacy_team_camera=replay["version"] == 1,
        d1_failure_penalty=replay.get("d1_failure_penalty", 0.0),
        d1_approach_points=replay.get("d1_approach_points", 0.0),
        solo_curb=replay.get("solo_curb", True),
        team_curb=replay.get("team_curb", True),
        legacy_camera_layout=replay.get("legacy_camera_layout", True),
    )
    if scenario == "exit":
        stage.reset_at_exit()
    return stage


def _load_replay(path: Path) -> dict:
    replay = json.loads(path.read_text(encoding="utf-8"))
    if (replay.get("scenario") == "solo-camera" and replay.get("source") == "training"
            and "d1_approach_points" not in replay and path.parent.name == "replays"):
        config_path = path.parent.parent / "config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text(encoding="utf-8"))
            if config.get("scenario") == replay["scenario"] and config.get("seed") == replay.get("training_seed"):
                replay["d1_approach_points"] = config.get("d1_approach_points", 0.0)
    return replay


def _inspect(replay: dict) -> dict[str, int]:
    if replay.get("version") not in (1, REPLAY_VERSION) or replay.get("scenario") not in MAP_SCENARIOS:
        raise ValueError("Unsupported replay format or map scenario")
    if replay.get("source") not in SOURCE_LABELS:
        raise ValueError("Unsupported replay source")
    stage = _stage_for(replay)
    actions = replay["actions"]
    if not actions or len(actions) != replay["episode"]["length"]:
        raise ValueError("Replay action count does not match the recorded episode length")
    events = {}
    best_d1 = respawns = 0
    lift_top = False
    for tick, inputs in enumerate(actions, start=1):
        if len(inputs) != len(stage.world.agents) or any(
            type(action) is not int or not 0 <= action < len(Action) for action in inputs
        ):
            raise ValueError(f"Invalid action at replay tick {tick}")
        if stage.failed or stage.completed:
            raise ValueError(f"Replay continued past the end at tick {tick}")
        stage.step(inputs)
        d1_agents = sum(agent.bounds.x >= stage.gaps.d1.right for agent in stage.world.agents)
        best_d1 = max(best_d1, d1_agents)
        lift_top |= stage.lift.at_top
        respawns += len(stage.gaps.respawned)
        progress = {"d1_agents": d1_agents, "lift_top": stage.lift.at_top,
                    "switch": stage.gaps.bridge_active, "success": stage.completed,
                    "coins_collected": stage.coins_collected, "camera_progress_px": int(stage.camera_progress),
                    "max_lift_rise_px": int(stage.max_lift_rise), "d2_landed": stage.d2_landed,
                    "tower_before_respawn": respawns == 0 and 1 < stage.max_d2_tower_layers == len(stage.world.agents)}
        for milestone in episode_milestones(progress, replay["scenario"]):
            events.setdefault(milestone, tick)

    actual = {"success": stage.completed, "d1_failure": stage.failed, "d1_agents": best_d1,
              "lift_top": lift_top, "switch": stage.gaps.bridge_active, "exit_agents": stage.exit_count,
              "respawns": respawns, "timeout": not (stage.completed or stage.failed)}
    if stage.coins or "coins_collected" in replay["episode"]:
        actual["coins_collected"] = stage.coins_collected
    if stage.team_camera or "camera_progress_px" in replay["episode"]:
        actual["camera_progress_px"] = int(stage.camera_progress)
    progress = {
        "max_lift_rise_px": int(stage.max_lift_rise),
        "max_d2_tower_layers": stage.max_d2_tower_layers,
        "d2_landed": stage.d2_landed,
    }
    actual.update({key: value for key, value in progress.items() if key in replay["episode"]})
    if any(replay["episode"][key] != value for key, value in actual.items()):
        raise ValueError("The replay results differ from the recorded episode. Check the map and physics version.")
    return events


def render(replay_path: Path, output: Path, focus: str | None = None) -> None:
    import pygame

    from .__main__ import _draw_room

    ffmpeg = which("ffmpeg")
    if not ffmpeg:
        raise ValueError("ffmpeg is required for MP4 export")
    replay = _load_replay(replay_path)
    events = _inspect(replay)
    stage = _stage_for(replay)
    actions = replay["actions"]
    dt = stage.world.config.dt
    fps = round(1 / (2 * dt))
    start, end = 0, len(actions)
    camera_left = None
    if focus:
        if focus not in events:
            raise ValueError(f"No {MILESTONE_LABELS[focus]} milestone in this episode")
        start = max(0, events[focus] - round(6 / dt))
        end = min(end, events[focus] + round(5 / dt))
        landmarks = {"d1": stage.gaps.d1.x, "d1-team": stage.gaps.d1.x,
                     "lift-rise": stage.lift.platform.x, "lift-top": stage.lift.platform.x,
                     "d2-tower": stage.gaps.d2.x, "d2-landing": stage.gaps.d2.right,
                     "switch": stage.gaps.d2.x, "clear": stage.exit_zone.x}
        if focus in landmarks:
            camera_left = round(landmarks[focus] - ROOM_WIDTH / 3)

    output.parent.mkdir(parents=True, exist_ok=True)
    pygame.font.init()
    try:
        screen = pygame.Surface((ROOM_WIDTH, ROOM_HEIGHT))
        title_font = pygame.font.Font(None, 34)
        font = pygame.font.Font(None, 24)
        source = SOURCE_LABELS[replay["source"]]
        end_steps = replay.get("env_steps", 0)
        envs = replay["envs"] if replay["source"] == "training" else 0
        solo = replay["scenario"] == "solo-camera"
        title = MILESTONE_LABELS[focus] if focus else ("Solo Map" if solo else "Cooperative Map")
        with TemporaryDirectory(prefix="render-", dir=output.parent) as temporary:
            video = Path(temporary) / "replay.mp4"
            with Popen([
                ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
                "-video_size", f"{ROOM_WIDTH}x{ROOM_HEIGHT}", "-framerate", str(fps), "-i", "pipe:0",
                "-threads", "2", "-c:v", "libx264", "-preset", "fast", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(video),
            ], stdin=PIPE) as encoder:
                for tick in range(end + 1):
                    if tick:
                        stage.step(actions[tick - 1])
                    if tick < start or ((tick - start) % 2 and tick != end):
                        continue
                    selected = max(range(len(stage.world.agents)), key=lambda index: stage.world.agents[index].bounds.x)
                    steps = end_steps - (len(actions) - tick) * envs
                    step_unit = "steps" if solo else "team steps"
                    steps_label = "" if replay["source"] == "scripted" else f"   |   {steps:,} {step_unit}"
                    caption = f"{source}{steps_label}   |   {tick * dt:.1f}s"
                    _draw_room(screen, stage.world, selected, title_font, font, title, stage,
                               replay_caption=caption, camera_left=camera_left)
                    frame = pygame.image.tobytes(screen, "RGB")
                    encoder.stdin.write(frame)
                for _ in range(fps):
                    encoder.stdin.write(frame)
                encoder.stdin.close()
                if encoder.wait():
                    raise ValueError("ffmpeg failed to encode the replay")
            video.replace(output)
    finally:
        pygame.font.quit()


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("replay", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--focus", choices=tuple(MILESTONE_LABELS))
    args = parser.parse_args()
    output = args.output if args.output is not None else args.replay.with_suffix(".mp4")
    if output.suffix.lower() != ".mp4" or output.resolve() == args.replay.resolve():
        parser.error("Choose an .mp4 output path separate from the replay JSON")
    try:
        render(args.replay, output, args.focus)
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    print(output)


if __name__ == "__main__":
    main()
