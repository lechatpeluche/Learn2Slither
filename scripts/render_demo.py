"""Record the project's actual Pygame windows and place them side by side.

Run from a graphical desktop: python scripts/render_demo.py
Requires the project's Pygame dependency and FFmpeg on PATH.
"""

from __future__ import annotations

from bisect import bisect_right
import hashlib
import json
import math
import os
from pathlib import Path
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "docs/assets"
FPS = 20
WIDTH, HEIGHT = 920, 608
WINDOW_SIZE = (420, 412)
POSITIONS = ((28, 148), (472, 148))
RUNS = (
    {"name": "weak", "model": "100sess.json", "sessions": 28, "trained": "100"},
    {"name": "strong", "model": "1mil.json", "sessions": 1, "trained": "1,000,000"},
)


def arguments(run):
    return ["-load", f"models/{run['model']}", "-dontlearn",
            "-sessions", str(run["sessions"]), "-seed", "4", "-board-size", "10",
            "-visual", "on", "-speed", "normal"]


def capture(name, directory):
    """Observe display flips while the unmodified CLI runs with -visual on."""
    import pygame

    run = next(item for item in RUNS if item["name"] == name)
    directory.mkdir(parents=True, exist_ok=True)
    original_flip = pygame.display.flip
    frames = []
    drivers = set()

    def record_flip():
        original_flip()
        timestamp = time.monotonic()
        surface = pygame.display.get_surface()
        assert surface.get_size() == WINDOW_SIZE
        driver = pygame.display.get_driver()
        assert driver != "dummy", "Recording requires a real graphical display"
        drivers.add(driver)
        caller = sys._getframe(1)
        assert Path(caller.f_code.co_filename).resolve() == (
            ROOT / "learn2slither/display.py"
        ), "Only the project's Display may draw game frames"
        snapshot = caller.f_locals["snapshot"]
        filename = f"{len(frames):04d}.png"
        pygame.image.save(surface, str(directory / filename))
        frames.append({
            "file": filename, "time": timestamp,
            "draw_method": caller.f_code.co_name,
            "step": snapshot.steps, "length": snapshot.length,
        })

    pygame.display.flip = record_flip
    sys.path.insert(0, str(ROOT))
    sys.argv = ["learn2slither.main", *arguments(run)]
    try:
        runpy.run_module("learn2slither.main", run_name="__main__")
    finally:
        pygame.display.flip = original_flip
        if frames:
            end = time.monotonic() - frames[0]["time"]
            start = frames[0]["time"]
            for frame in frames:
                frame["time"] -= start
            (directory / "capture.json").write_text(json.dumps({
                "arguments": arguments(run), "drivers": sorted(drivers),
                "duration_seconds": end, "frames": frames,
            }, indent=2) + "\n")


def record_windows(directory):
    """Run both real windows concurrently, at the same native normal speed."""
    processes = []
    try:
        for index, run in enumerate(RUNS):
            folder = directory / run["name"]
            folder.mkdir()
            log = (folder / "stdout.log").open("w")
            env = dict(os.environ, PYGAME_HIDE_SUPPORT_PROMPT="1",
                       SDL_VIDEO_WINDOW_POS=f"{80 + index * 440},180")
            process = subprocess.Popen(
                [sys.executable, str(Path(__file__).resolve()),
                 "--capture", run["name"], str(folder)],
                cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
            )
            processes.append((process, log, folder))
        recordings = []
        for process, log, folder in processes:
            status = process.wait()
            log.close()
            if status:
                raise RuntimeError((folder / "stdout.log").read_text())
            recording = json.loads((folder / "capture.json").read_text())
            recording["directory"] = folder
            recording["results"] = [
                {"final_length": int(final), "max_length": int(peak),
                 "moves": int(moves), "ending": ending}
                for final, peak, moves, ending in re.findall(
                    r"Game over: final_length=(\d+), max_length=(\d+), "
                    r"duration=(\d+), reason=(\w+)",
                    (folder / "stdout.log").read_text(),
                )
            ]
            recordings.append(recording)
        return recordings
    finally:
        for process, log, _ in processes:
            if process.poll() is None:
                process.terminate()
                process.wait()
            log.close()


def compose(recordings, directory):
    """Copy window pixels 1:1; add labels only outside the captured windows."""
    import pygame

    pygame.font.init()
    background = pygame.Surface((WIDTH, HEIGHT))
    background.fill((15, 17, 21))
    text_color = (235, 239, 247)
    muted = (155, 171, 185)

    def label(text, xy, size, color=text_color):
        image = pygame.font.Font(None, size).render(text, True, color)
        background.blit(image, xy)

    label("Learn2Slither", (28, 20), 42, (92, 220, 124))
    label("Both: normal speed / 8 moves per second", (472, 32), 23)
    for run, (x, _) in zip(RUNS, POSITIONS):
        label(run["model"], (x, 79), 32)
        session_word = "session" if run["sessions"] == 1 else "sessions"
        label(f"{run['trained']} training games / {run['sessions']} {session_word}",
              (x, 116), 22, muted)
    label("Original Pygame windows / -visual on / seed 4 / frozen evaluation",
          (28, 581), 22, muted)
    frame = background.copy()
    for recording in recordings:
        recording["times"] = [f["time"] for f in recording["frames"]]
        recording["pixels"] = [
            pygame.image.load(str(recording["directory"] / f["file"]))
            for f in recording["frames"]
        ]

    def blit_frame(indices):
        for recording, position, index in zip(recordings, POSITIONS, indices):
            source = recording["pixels"][index]
            frame.blit(source, position)
            copied = frame.subsurface((*position, *WINDOW_SIZE))
            assert pygame.image.tobytes(copied, "RGB") == pygame.image.tobytes(
                source, "RGB"
            ), "The compositor must preserve every captured window pixel"
        return pygame.image.tobytes(frame, "RGB")

    # Capture the final native game boards before their native results screens.
    final_boards = [max(i for i, f in enumerate(r["frames"])
                        if f["draw_method"] == "_draw") for r in recordings]
    blit_frame(final_boards)
    pygame.image.save(frame, str(OUTPUT / "comparison-final.png"))
    duration = max(r["duration_seconds"] for r in recordings)
    frame_count = math.ceil((duration + 3) * FPS)
    lossless = directory / "comparison.mkv"
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24",
        "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS),
        "-i", "pipe:0", "-an", "-c:v", "ffv1", str(lossless),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        try:
            for number in range(frame_count):
                seconds = number / FPS
                indices = [bisect_right(r["times"], seconds) - 1 for r in recordings]
                encoder.stdin.write(blit_frame(indices))
            encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError("FFmpeg could not encode the captured frames")
        except BaseException:
            encoder.kill()
            raise
    filters = ("split[a][b];[a]palettegen=max_colors=256[p];"
               "[b][p]paletteuse=dither=none:diff_mode=rectangle")
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(lossless),
        "-filter_complex", filters, "-loop", "0", str(OUTPUT / "comparison.gif"),
    ], check=True)
    subprocess.run([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(lossless),
        "-c:v", "libx264", "-crf", "18", "-preset", "slow", "-pix_fmt", "yuv420p",
        "-movflags", "+faststart", str(OUTPUT / "comparison.mp4"),
    ], check=True)
    pygame.quit()
    return frame_count


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if shutil.which("ffmpeg") is None:
        raise SystemExit("Install FFmpeg to record the README animation.")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    paths = [ROOT / "models" / r["model"] for r in RUNS]
    hashes = [file_hash(path) for path in paths]
    with tempfile.TemporaryDirectory(prefix="learn2slither-capture-") as temp:
        directory = Path(temp)
        recordings = record_windows(directory)
        for run, recording in zip(RUNS, recordings):
            assert len(recording["results"]) == run["sessions"]
        assert recordings[1]["results"][0]["final_length"] == 50
        frame_count = compose(recordings, directory)
        metadata = {
            "capture": "Native Pygame display.flip during the unmodified project CLI",
            "display_source_sha256": file_hash(ROOT / "learn2slither/display.py"),
            "visual": "on", "speed": "normal", "moves_per_second": 8,
            "cli_seed": 4, "board_size": 10, "fps": FPS,
            "width": WIDTH, "height": HEIGHT, "frame_count": frame_count,
            "retimed": False, "extra_final_hold_seconds": 3, "runs": [],
        }
        for run, recording, model_hash in zip(RUNS, recordings, hashes):
            metadata["runs"].append({
                "model": f"models/{run['model']}", "sha256": model_hash,
                "command": ["python", "-m", "learn2slither.main",
                            *recording["arguments"]],
                "display_drivers": recording["drivers"],
                "captured_frames": len(recording["frames"]),
                "recorded_seconds": recording["duration_seconds"],
                "episodes": recording["results"],
            })
        (OUTPUT / "comparison.json").write_text(json.dumps(metadata, indent=2) + "\n")
    assert hashes == [file_hash(path) for path in paths], "A model file changed"
    print(f"Recorded native windows at normal speed; {frame_count / FPS:.2f}s.")
    for path in sorted(OUTPUT.glob("comparison*")):
        print(f"{path.relative_to(ROOT)}: {path.stat().st_size / 1024:.0f} KiB")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--capture":
        capture(sys.argv[2], Path(sys.argv[3]))
    else:
        main()
