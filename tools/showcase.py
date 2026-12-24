"""Produce the 7 s and 9 s particle / mouse-drag demos from one exported bundle."""

import argparse
import base64
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FPS = 60
INTRO = 120
FRAMES = 420
SIZE = (1440, 1800)
VARIANTS = {"turntable.mp4": 300, "turntable-9s.mp4": 420}


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_bundle(bundle, view):
    data = (bundle / "viewer.html").read_bytes()
    start = data.index(b">", data.index(b'<script id="model"')) + 1
    end = data.index(b"</script>", start)
    digest = sha256(bundle / "model.ply")
    if (
        hashlib.sha256(base64.b64decode(data[start:end], validate=True)).hexdigest()
        != digest
    ):
        raise ValueError("The HTML must embed the exact PLY used for the particles")
    start = data.index(b">", data.index(b'<script id="pose"')) + 1
    pose = json.loads(data[start : data.index(b"</script>", start)])
    jobs = json.loads(view.read_text())
    first = jobs["views"][0]
    if (
        pose["count"] != jobs["gaussians"]
        or pose["camera"] != [row[3] for row in first["c2w"][:3]]
        or pose["center"] != jobs["center"]
        or pose["up"] != jobs["up"]
        or pose["halfHeight"] != first["size"][1] / (2 * first["K"][1][1])
        or not pose["captureOrbit"]
    ):
        raise ValueError("The HTML and PLY need matching capture cameras")
    return dict(
        model_sha256=digest,
        viewer_sha256=sha256(bundle / "viewer.html"),
        points=pose["count"],
    )


def verify_movie(movie, frames):
    command = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=width,height,avg_frame_rate,nb_frames,codec_name,pix_fmt,duration",
        "-of",
        "json",
        movie,
    ]
    info = json.loads(subprocess.check_output(command))["streams"][0]
    if (
        (info["width"], info["height"]) != SIZE
        or int(info["nb_frames"]) != frames
        or info["avg_frame_rate"] != "60/1"
        or float(info["duration"]) != frames / FPS
        or info["codec_name"] != "h264"
        or info["pix_fmt"] != "yuv420p"
    ):
        raise ValueError(info)
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-loglevel",
            "error",
            "-xerror",
            "-i",
            movie,
            "-f",
            "null",
            "-",
        ],
        check=True,
    )
    return dict(frames=frames, duration=frames / FPS, sha256=sha256(movie))


def encode_sequence(paths, movie):
    # Number hard links so both lengths use the exact same intro and drag frames.
    with tempfile.TemporaryDirectory(dir=movie.parent) as folder:
        for index, source in enumerate(paths):
            target = Path(folder) / f"{index:04}.png"
            try:
                target.hardlink_to(source)
            except OSError:
                shutil.copyfile(source, target)
        render = Path(folder) / movie.name
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-framerate",
                str(FPS),
                "-i",
                Path(folder) / "%04d.png",
                "-an",
                "-vf",
                "scale=out_color_matrix=bt709:flags=lanczos+accurate_rnd,format=yuv420p",
                "-c:v",
                "libx264",
                "-threads",
                "10",
                "-preset",
                "medium",
                "-crf",
                "13",
                "-colorspace",
                "bt709",
                "-color_trc",
                "bt709",
                "-color_primaries",
                "bt709",
                "-movflags",
                "+faststart",
                render,
            ],
            check=True,
        )
        stats = verify_movie(render, len(paths))
        render.replace(movie)
    return stats


def finish(out, stats):
    intro = [out / "intro" / f"{i:04}.png" for i in range(INTRO)]
    frames = [out / "frames" / f"{i:04}.png" for i in range(FRAMES)]
    with Image.open(intro[-1]) as left, Image.open(frames[0]) as right:
        if (
            left.size != SIZE
            or left.convert("RGB").tobytes() != right.convert("RGB").tobytes()
        ):
            raise ValueError("Particle handoff does not match the page")
    if intro[0].read_bytes() == intro[-1].read_bytes():
        raise ValueError("Static intro")
    data = json.loads((out / "angles.json").read_text())
    if [row[0] for row in data] != list(range(FRAMES)):
        raise ValueError("Missing browser frames")
    angles = [int(row[-1][:-1]) for row in data]
    stats.update(
        width=SIZE[0],
        height=SIZE[1],
        fps=FPS,
        seed=9281,
        intro_frames=INTRO,
        matched_handoff=True,
        mouse_down=[24, 219],
        mouse_up=[185, 389],
        source_frames=FRAMES,
        files={},
    )
    for name, count in VARIANTS.items():
        # Keep both endpoints. Dropping the last 120 frames would cut off the second drag.
        ids = [round(i * (FRAMES - 1) / (count - 1)) for i in range(count)]
        yaw = [angles[i] for i in ids]
        steps = [(right - left) % 360 for left, right in zip(yaw, yaw[1:])]
        if (
            yaw[0] != 0
            or yaw[-1] != 0
            or 180 not in yaw
            or sum(steps) != 360
            or max(steps) > 3
        ):
            raise ValueError(f"Incomplete or reversed orbit for {name}")
        print("Encoding", name, flush=True)
        result = encode_sequence(intro + [frames[i] for i in ids], out / name)
        result.update(
            browser_frames=count, sweep_degrees=sum(steps), max_step_degrees=max(steps)
        )
        stats["files"][name] = result
    (out / "showcase.json").write_text(json.dumps(stats, indent=2) + "\n")
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-i",
            out / "turntable.mp4",
            "-vf",
            "fps=16,scale=352:440:flags=lanczos",
            "-an",
            "-c:v",
            "libwebp_anim",
            "-loop",
            "0",
            "-quality",
            "82",
            out / "turntable.webp",
        ],
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle",
        type=Path,
        default=ROOT / "release",
        help="Directory with viewer.html and model.ply",
    )
    parser.add_argument("--out", type=Path, default=ROOT / "work/showcase")
    args = parser.parse_args()
    bundle = args.bundle.resolve()
    out = args.out.resolve()
    view = (
        ROOT / "records/view.json"
        if bundle == ROOT / "release"
        else bundle / "jobs.json"
    )
    report = check_bundle(bundle, view)
    out.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            os.getenv("BROWSER_PYTHON") or sys.executable,
            ROOT / "tools/capture.py",
            bundle / "viewer.html",
            out,
        ],
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            ROOT / "pipeline/refine/particles.py",
            bundle / "model.ply",
            view,
            out,
        ],
        check=True,
    )
    finish(out, report)


if __name__ == "__main__":
    main()
