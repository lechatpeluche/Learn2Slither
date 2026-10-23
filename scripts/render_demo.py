"""Rebuild the README comparison from complete, frozen-policy game traces.

Run from the repository root: python scripts/render_demo.py
Requires the project's Pygame dependency and FFmpeg on PATH.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame  # noqa: E402 -- hide the support banner before importing.

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from learn2slither.agent import load_checkpoint  # noqa: E402
from learn2slither.main import run_episode  # noqa: E402
from learn2slither.types import BoardSnapshot  # noqa: E402

OUTPUT = ROOT / "docs/assets"
CLI_SEED = 4
BOARD_SIZE = 10
WEAK_SESSIONS = 20
FPS = 20
STRONG_MOVES_PER_SECOND = 12
RESTART_FRAMES = 12  # 0.6 seconds to read each death before the next game.
INTRO_FRAMES = FPS
OUTRO_FRAMES = 3 * FPS
WIDTH, HEIGHT = 1000, 800
CELL = 40

BG = (10, 17, 24)
CARD = (17, 28, 37)
BOARD = (12, 22, 29)
GRID = (24, 39, 48)
TEXT = (234, 244, 247)
MUTED = (141, 164, 178)
TEAL = (92, 226, 193)
AMBER = (244, 190, 99)
BODY = (41, 164, 144)
HEAD = (190, 255, 229)
GREEN = (187, 237, 99)
RED = (249, 112, 128)


class Recorder:
    """Observe the existing game loop without duplicating policy or rules."""

    def begin(self, snapshot, **kwargs):
        self.snapshots = [snapshot]

    def decision(self, snapshot, state, action):
        pass

    def transition(self, result):
        self.snapshots.append(result.after)

    def end(self, snapshot, **kwargs):
        assert snapshot == self.snapshots[-1]


def record(model, sessions):
    path = ROOT / "models" / model
    agent = load_checkpoint(path, seed=CLI_SEED)
    before = agent.state_dict()
    seeds = random.Random(CLI_SEED)
    episodes = []
    for index in range(sessions):
        recorder = Recorder()
        result = run_episode(
            agent, seed=seeds.getrandbits(63), board_size=BOARD_SIZE,
            training=False, display=recorder, session_index=index + 1,
            total_sessions=sessions,
        )
        assert len(recorder.snapshots) == result["duration"] + 1
        episodes.append((recorder.snapshots, result))
    assert agent.state_dict() == before, "Frozen playback changed the model"
    return episodes, hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class Event:
    frame: int
    snapshot: BoardSnapshot
    game: int
    ended: bool
    reason: str | None


def timeline(episodes, total_frames, pause_frames):
    """Keep every move; distribute move time evenly and insert death holds."""
    total_moves = sum(result["duration"] for _, result in episodes)
    active_frames = total_frames - pause_frames * (len(episodes) - 1)
    assert active_frames >= total_moves, "Frame rate would skip moves"
    events = []
    completed_moves = 0
    for game, (snapshots, result) in enumerate(episodes, start=1):
        for step, snapshot in enumerate(snapshots):
            frame = round((completed_moves + step) * active_frames / total_moves)
            frame += (game - 1) * pause_frames
            events.append(Event(frame, snapshot, game, step == result["duration"],
                                result["termination_reason"]))
        completed_moves += result["duration"]
    assert events[-1].frame == total_frames
    assert all(a.frame < b.frame for a, b in zip(events, events[1:]))
    return events, total_moves * FPS / active_frames


class Renderer:
    def __init__(self, weak_rate):
        pygame.font.init()
        self.surface = pygame.Surface((WIDTH, HEIGHT))
        self.fonts = {size: pygame.font.Font(None, size)
                      for size in (20, 22, 24, 30, 34, 50)}
        self.weak_rate = weak_rate

    def text(self, value, x, y, size=22, color=TEXT, right=False):
        label = self.fonts[size].render(value, True, color)
        left = x - label.get_width() if right else x
        assert 0 <= left and left + label.get_width() <= WIDTH
        self.surface.blit(label, (left, y))

    def board(self, snapshot, x, y):
        pygame.draw.rect(self.surface, BOARD, (x, y, 400, 400))
        for index in range(11):
            offset = index * CELL
            pygame.draw.line(self.surface, GRID, (x + offset, y),
                             (x + offset, y + 400))
            pygame.draw.line(self.surface, GRID, (x, y + offset),
                             (x + 400, y + offset))
        for apples, color in ((snapshot.green_apples, GREEN),
                              (snapshot.red_apples, RED)):
            for apple in apples:
                cx = x + apple.column * CELL + CELL // 2
                cy = y + apple.row * CELL + CELL // 2
                pygame.draw.circle(self.surface, color, (cx, cy + 1), 10)
                pygame.draw.line(self.surface, color, (cx, cy - 9),
                                 (cx + 4, cy - 13), 3)
                pygame.draw.circle(self.surface, TEXT, (cx - 3, cy - 2), 2)
        centers = [(x + p.column * CELL + CELL // 2,
                    y + p.row * CELL + CELL // 2) for p in snapshot.snake]
        for first, second in zip(centers, centers[1:]):
            pygame.draw.line(self.surface, BODY, first, second, 25)
        for cx, cy in reversed(centers):
            pygame.draw.rect(self.surface, BODY, (cx - 16, cy - 16, 32, 32),
                             border_radius=7)
        if centers:
            cx, cy = centers[0]
            pygame.draw.rect(self.surface, HEAD, (cx - 17, cy - 17, 34, 34),
                             border_radius=8)
            if len(centers) > 1:
                dx = (cx - centers[1][0]) // CELL
                dy = (cy - centers[1][1]) // CELL
            else:
                dx, dy = 0, -1
            for side in (-1, 1):
                eye = (cx + dx * 8 - dy * 7 * side,
                       cy + dy * 8 + dx * 7 * side)
                pygame.draw.circle(self.surface, BOARD, eye, 3)

    def panel(self, event, *, strong):
        x = 516 if strong else 32
        accent = TEAL if strong else AMBER
        total = 1 if strong else WEAK_SESSIONS
        rate = STRONG_MOVES_PER_SECOND if strong else self.weak_rate
        pygame.draw.rect(self.surface, CARD, (x, 150, 452, 570),
                         border_radius=18)
        pygame.draw.rect(self.surface, GRID, (x, 150, 452, 570), 1,
                         border_radius=18)
        self.text("TRAINED POLICY" if strong else "EARLY CHECKPOINT",
                  x + 24, 171, 20, accent)
        self.text("1mil.json" if strong else "100sess.json", x + 428, 171,
                  20, MUTED, right=True)
        self.text("1,000,000 training games" if strong else "100 training games",
                  x + 24, 199, 34)
        self.text(f"GAME {event.game:02d} / {total:02d}", x + 26, 243, 22, MUTED)
        self.text(f"LENGTH {event.snapshot.length:02d}", x + 426, 240,
                  30, accent, right=True)
        self.board(event.snapshot, x + 26, 270)
        if event.ended:
            reason = {"wall": "Wall collision", "self_collision": "Self collision",
                      "cycle": "Cycle detected"}.get(event.reason, event.reason)
            status = f"{reason} / " + ("finished" if event.game == total else "restart")
            color = RED
        else:
            status = f"Playing / move {event.snapshot.steps:03d}"
            color = MUTED
        self.text(status, x + 26, 688, 20, color)
        self.text(f"{rate:.2f} moves/s", x + 426, 688, 20, MUTED, right=True)

    def draw(self, weak, strong, progress):
        self.surface.fill(BG)
        self.text("LEARN2SLITHER / TABULAR Q-LEARNING", 32, 25, 20, TEAL)
        self.text("Four rays. One million lessons.", 32, 57, 50)
        self.text("20 short games on the left. One long run on the right.",
                  34, 108, 24, MUTED)
        self.panel(weak, strong=False)
        self.panel(strong, strong=True)
        pygame.draw.circle(self.surface, GREEN, (40, 750), 6)
        self.text("Green apple +1", 54, 742, 20, MUTED)
        pygame.draw.circle(self.surface, RED, (219, 750), 6)
        self.text("Red apple -1", 233, 742, 20, MUTED)
        self.text("10 x 10 / seed 4 / frozen policies", 968, 742,
                  20, MUTED, right=True)
        pygame.draw.rect(self.surface, GRID, (32, 778, 936, 3))
        if progress:
            pygame.draw.rect(self.surface, TEAL, (32, 778, round(936 * progress), 3))
        return pygame.image.tobytes(self.surface, "RGB")


def encode(weak_events, strong_events, total_frames, weak_rate):
    renderer = Renderer(weak_rate)
    weak_times = [event.frame for event in weak_events]
    strong_times = [event.frame for event in strong_events]
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="learn2slither-demo-") as temp:
        lossless = Path(temp) / "comparison.mkv"
        command = [
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
            "-f", "rawvideo", "-pixel_format", "rgb24",
            "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS),
            "-i", "pipe:0", "-an", "-c:v", "ffv1", str(lossless),
        ]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                for frame in range(-INTRO_FRAMES, total_frames + OUTRO_FRAMES + 1):
                    tick = min(max(frame, 0), total_frames)
                    weak = weak_events[bisect_right(weak_times, tick) - 1]
                    strong = strong_events[bisect_right(strong_times, tick) - 1]
                    pixels = renderer.draw(weak, strong, tick / total_frames)
                    encoder.stdin.write(pixels)
                    if frame in (0, total_frames // 2, total_frames):
                        still = Path(temp) / f"{frame}.png"
                        pygame.image.save(renderer.surface, str(still))
                encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError("FFmpeg could not encode the game frames")
            except BaseException:
                encoder.kill()
                raise
        # A global palette and fixed dithering keep text and boards stable.
        filters = ("split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];"
                   "[b][p]paletteuse=dither=bayer:bayer_scale=3:diff_mode=rectangle")
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(lossless),
            "-filter_complex", filters, "-loop", "0", str(OUTPUT / "comparison.gif"),
        ], check=True)
        subprocess.run([
            "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(lossless),
            "-c:v", "libx264", "-crf", "18", "-preset", "slow",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            str(OUTPUT / "comparison.mp4"),
        ], check=True)
        # One still lets README visitors inspect the final board without motion.
        shutil.copyfile(Path(temp) / f"{total_frames}.png",
                        OUTPUT / "comparison-final.png")
    pygame.quit()


def main():
    if shutil.which("ffmpeg") is None:
        raise SystemExit("Install FFmpeg to rebuild the README animation.")
    weak, weak_hash = record("100sess.json", WEAK_SESSIONS)
    strong, strong_hash = record("1mil.json", 1)
    assert weak[0][0][0] == strong[0][0][0], "Opening boards must match"
    assert strong[0][1]["final_length"] >= 40
    assert all(not result["truncated"] for _, result in weak + strong)
    total_frames = round(strong[0][1]["duration"] * FPS / STRONG_MOVES_PER_SECOND)
    weak_events, weak_rate = timeline(weak, total_frames, RESTART_FRAMES)
    strong_events, _ = timeline(strong, total_frames, 0)
    encode(weak_events, strong_events, total_frames, weak_rate)
    metadata = {
        "cli_seed": CLI_SEED, "board_size": BOARD_SIZE, "frozen": True,
        "fps": FPS, "width": WIDTH, "height": HEIGHT,
        "gameplay_seconds": total_frames / FPS,
        "intro_seconds": INTRO_FRAMES / FPS, "outro_seconds": OUTRO_FRAMES / FPS,
        "restart_hold_seconds": RESTART_FRAMES / FPS,
        "frame_count": INTRO_FRAMES + total_frames + OUTRO_FRAMES + 1,
        "weak": {"model": "models/100sess.json", "sha256": weak_hash,
                 "moves_per_second": weak_rate, "episodes": [r for _, r in weak]},
        "strong": {"model": "models/1mil.json", "sha256": strong_hash,
                   "moves_per_second": STRONG_MOVES_PER_SECOND,
                   "episodes": [r for _, r in strong]},
    }
    (OUTPUT / "comparison.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Rendered {WEAK_SESSIONS} weak games / 1 strong game; "
          f"final strong length {strong[0][1]['final_length']}.")
    for path in sorted(OUTPUT.glob("comparison*")):
        print(f"{path.relative_to(ROOT)}: {path.stat().st_size / 1024:.0f} KiB")


if __name__ == "__main__":
    main()
