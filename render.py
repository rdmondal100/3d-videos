"""Render a story in parallel on a machine without a GPU, then add one sound mix.

xvfb-run -a python render.py stories/buried-tomatoes --engine ../nocodehack/animation-engine
"""

import argparse
import hashlib
import json
import os
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

SIZES = {"draft": 540, "preview": 1080, "final": 2160}


def load(folder):
    words = json.loads((folder / "words.json").read_text(encoding="utf-8"))
    story = runpy.run_path(str(folder / "scene.py"))
    scene = story["scene"]
    scene.overlay = story.get("overlay")  # optional overlay(frame, seconds) for big words on screen
    return scene, words


def story_key(folder):
    inputs = [folder / "scene.py", folder / "words.json", *sorted(folder.glob("*.glsl"))]
    return hashlib.sha256(b"".join(x.read_bytes() for x in inputs)).hexdigest()[:12]


def encode(size, dest):
    w, h = size, size * 16 // 9
    return ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "bgr24", "-s", f"{w}x{h}", "-r", "30", "-i", "-",
            "-c:v", "libx264", "-preset", "fast", "-threads", "1", "-crf", "17" if size == 540 else "14",
            "-vf", "scale=out_color_matrix=bt709,format=yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(dest)]


def work(folder, size, first, last, dest):
    from engine.renderer import Renderer

    scene, words = load(folder)
    r = Renderer(scene, size, words)
    with subprocess.Popen(encode(size, dest), stdin=subprocess.PIPE) as pipe:
        for f in range(first, last):
            frame = r.draw(f)
            if scene.overlay:
                scene.overlay(frame, f / scene.fps)
            pipe.stdin.write(frame.tobytes())
        pipe.stdin.close()
        if pipe.wait():
            raise RuntimeError("encode failed")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--engine", type=Path, required=True)
    p.add_argument("--quality", choices=SIZES, default="draft")
    p.add_argument("--jobs", type=int, default=4)
    p.add_argument("--chunk", type=int, default=30, help="frames per piece")
    p.add_argument("--range", type=int, nargs=2)
    p.add_argument("--piece", type=Path)
    a = p.parse_args()
    sys.path.insert(0, str(a.engine.resolve()))
    size = SIZES[a.quality]
    if a.piece:
        part = a.piece.with_name(f"part-{os.getpid()}-{a.piece.name}")
        work(a.folder, size, *a.range, part)
        part.replace(a.piece)
        return

    from engine.audio import mix

    scene, _ = load(a.folder)
    frames = scene.frames()
    out = a.folder / "out"
    out.mkdir(exist_ok=True)
    # Finished pieces are kept, so a stopped render carries on. Editing the story starts afresh.
    key = story_key(a.folder)
    keep = (out / f"pieces-{a.quality}-{a.chunk}-{key}").resolve()
    keep.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        todo = [(i, min(i + a.chunk, len(frames))) for i in range(0, len(frames), a.chunk)]
        pieces = [keep / f"{first:05}.mp4" for first, _ in todo]
        waiting, live = [x for x in zip(todo, pieces) if not x[1].exists()], []
        print(f"{len(pieces) - len(waiting)}/{len(pieces)} pieces already done", flush=True)
        while waiting or live:
            while waiting and len(live) < a.jobs:
                (first, last), dest = waiting.pop(0)
                cmd = [sys.executable, __file__, str(a.folder), "--engine", str(a.engine), "--quality", a.quality, "--range", str(first), str(last), "--piece", str(dest)]
                live.append((subprocess.Popen(cmd, stdout=subprocess.DEVNULL), first))
            job, first = live.pop(0)
            if job.wait():
                for other, _ in live:
                    other.kill()
                raise SystemExit(f"Frames from {first} failed")
            print(f"{first + a.chunk}/{len(frames)} frames", flush=True)
        mix(scene, a.folder / "voice.mp3", frames, tmp / "mix.wav")
        (tmp / "list.txt").write_text("".join(f"file '{x}'\n" for x in pieces))
        dest = out / f"{a.quality}.mp4"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "concat", "-safe", "0", "-i", str(tmp / "list.txt"), "-i", str(tmp / "mix.wav"),
                        "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-movflags", "+faststart", str(dest)], check=True)
        dest.with_suffix(".key").write_text(key)  # which story version this video shows
        print(dest)


if __name__ == "__main__":
    main()
