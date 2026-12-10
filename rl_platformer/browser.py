"""Play the full cooperative map in a local browser."""

from argparse import ArgumentParser
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from secrets import token_urlsafe
from threading import Lock, Thread
from time import monotonic, sleep
import webbrowser

import pygame

from .__main__ import ROOM_TITLES, _draw_room, _manual_actions
from .map_stage import make_training_stage
from .test_room import ROOM_HEIGHT, ROOM_WIDTH


SELECT_KEYS = ("Digit1", "Digit2", "Digit3", "Digit4")
MOVE_LEFT = {"KeyA", "ArrowLeft"}
MOVE_RIGHT = {"KeyD", "ArrowRight"}
MOVE_KEYS = MOVE_LEFT | MOVE_RIGHT
KEYS = set(SELECT_KEYS) | MOVE_KEYS | {"Space", "KeyR", "ReleaseAll", "Heartbeat"}


class _GameServer(ThreadingHTTPServer):
    def __init__(self, port: int) -> None:
        self.prefix = f"/{token_urlsafe(18)}/"
        self.page = Path(__file__).with_suffix(".html").read_bytes()
        self.lock = Lock()
        self.events = deque(maxlen=128)
        self.frame = b""
        self.viewer_time = 0.0
        self.input_time = 0.0
        super().__init__(("127.0.0.1", port), _GameHandler)

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}{self.prefix}"


class _GameHandler(BaseHTTPRequestHandler):
    server: _GameServer
    protocol_version = "HTTP/1.1"
    timeout = 5

    def log_message(self, *_):
        pass

    def _send(self, status: int, body: bytes = b"", content_type: str = "text/plain") -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        if status != 204:
            self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def do_GET(self) -> None:
        path = self.path.partition("?")[0]
        if path == self.server.prefix:
            self._send(200, self.server.page, "text/html; charset=utf-8")
        elif path == self.server.prefix + "frame":
            with self.server.lock:
                self.server.viewer_time = monotonic()
                frame = self.server.frame
            self._send(200 if frame else 503, frame, "image/png")
        else:
            self._send(404)

    def do_POST(self) -> None:
        if self.path != self.server.prefix + "input":
            self.close_connection = True
            self._send(404)
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if not 0 < size <= 256:
                raise ValueError
            message = json.loads(self.rfile.read(size))
            key, down = message["key"], message["down"]
            if key not in KEYS or not isinstance(down, bool):
                raise ValueError
        except (ValueError, KeyError, TypeError):
            self.close_connection = True
            self._send(400)
            return
        with self.server.lock:
            self.server.input_time = monotonic()
            if key != "Heartbeat":
                self.server.events.append((key, down))
        self._send(204)


def _play(server: _GameServer) -> None:
    stage = make_training_stage("team-camera", "lift-progress")
    screen = pygame.Surface((ROOM_WIDTH, ROOM_HEIGHT))
    title_font, font = pygame.font.Font(None, 34), pygame.font.Font(None, 24)
    clock = pygame.time.Clock()
    dt = stage.world.config.dt
    selected = 0
    pressed, jumps = set(), set()
    accumulated, next_frame = 0.0, 0.0
    while True:
        elapsed = min(clock.tick(120) / 1000, 0.25)
        now = monotonic()
        with server.lock:
            viewing = now - server.viewer_time < 2
            stale_input = now - server.input_time > 2
            events = list(server.events)
            server.events.clear()
        if not viewing:
            pressed.clear()
            jumps.clear()
            accumulated = 0.0
            sleep(0.08)
            continue

        if stale_input:
            pressed.clear()
        accumulated += elapsed
        for key, down in events:
            if key == "ReleaseAll":
                pressed.clear()
            elif key in SELECT_KEYS and down:
                selected = SELECT_KEYS.index(key)
            elif key == "Space" and down:
                jumps.add(selected)
            elif key == "KeyR" and down:
                stage.reset()
                jumps.clear()
                selected = 0
                accumulated = 0.0
            elif key in MOVE_KEYS:
                if down:
                    pressed.add(key)
                else:
                    pressed.discard(key)

        direction = int(bool(pressed & MOVE_RIGHT)) - int(bool(pressed & MOVE_LEFT))
        while accumulated >= dt:
            stage.step(_manual_actions(len(stage.world.agents), selected, direction, jumps))
            jumps.clear()
            accumulated -= dt

        if now >= next_frame:
            _draw_room(screen, stage.world, selected, title_font, font, ROOM_TITLES["map"], stage,
                       show_controls=False)
            frame = BytesIO()
            pygame.image.save(screen, frame, "frame.png")
            with server.lock:
                server.frame = frame.getvalue()
            next_frame = now + 0.05


def main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=0, help="Local port. An available port is picked by default.")
    parser.add_argument("--no-open", action="store_true", help="Print the URL without opening the browser.")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port must be between 0 and 65535")

    with _GameServer(args.port) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        print(f"Open {server.url}", flush=True)
        if not args.no_open:
            Thread(target=webbrowser.open, args=(server.url,), daemon=True).start()
        try:
            pygame.font.init()
            _play(server)
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            pygame.quit()


if __name__ == "__main__":
    main()
