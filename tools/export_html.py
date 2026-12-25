"""Build a standalone Spark viewer from an exported binary 3DGS PLY."""

import argparse
import base64
import json
import math
import subprocess
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]


def count_vertices(path):
    with path.open("rb") as f:
        if (
            f.readline() != b"ply\n"
            or f.readline() != b"format binary_little_endian 1.0\n"
        ):
            raise ValueError("Expected a binary little-endian 3DGS PLY")
        fields = []
        count = 0
        for line in f:
            if line == b"end_header\n":
                break
            if line.startswith(b"element vertex "):
                count = int(line.split()[-1])
            if line.startswith(b"property float "):
                fields.append(line.split()[-1].decode())
        else:
            raise ValueError("Missing PLY end_header")
        if (
            not {"x", "y", "z", "f_dc_0", "opacity", "scale_0", "rot_0"}.issubset(
                fields
            )
            or not count
        ):
            raise ValueError("Missing 3DGS properties")
        if f.tell() + 4 * len(fields) * count != path.stat().st_size:
            raise ValueError("Unexpected PLY payload size")
        return count


def vector(value, length):
    if (
        not isinstance(value, list)
        or len(value) != length
        or any(type(x) not in (int, float) or not math.isfinite(x) for x in value)
    ):
        raise ValueError(f"Expected {length} finite camera values")
    return value


def camera_pose(model, config):
    jobs = json.loads(config.read_text())
    first = jobs["views"][0]
    w, h = vector(first["size"], 2)
    if len(first["K"]) != 3 or len(first["c2w"]) != 4:
        raise ValueError("Expected a 3x3 intrinsic matrix and a 4x4 camera pose")
    k = [vector(row, 3) for row in first["K"]]
    transform = [vector(row, 4) for row in first["c2w"]]
    if min(w, h, k[0][0], k[1][1]) <= 0 or type(jobs["capture_orbit"]) is not bool:
        raise ValueError("Invalid camera dimensions, focal length or orbit flag")
    count = count_vertices(model)
    if count != jobs["gaussians"]:
        raise ValueError("Point count does not match camera record")
    return dict(
        studio=True,
        captureOrbit=jobs["capture_orbit"],
        halfWidth=w / (2 * k[0][0]),
        halfHeight=h / (2 * k[1][1]),
        center=vector(jobs["center"], 3),
        up=vector(jobs["up"], 3),
        count=count,
        camera=[r[3] for r in transform[:3]],
    )


def bundle(entry="viewer/viewer.js", hosted=False):
    return subprocess.check_output(
        [
            ROOT / "node_modules/.bin/esbuild",
            entry,
            f"--define:__HOSTED__={'true' if hosted else 'false'}",
            "--bundle",
            "--minify",
            "--format=esm",
            "--legal-comments=inline",
        ],
        cwd=ROOT,
        text=True,
    )


def html_start(title, pose):
    page = (ROOT / "viewer/index.html").read_text().replace("__TITLE__", escape(title))
    for name in ("LICENSE.spark", "LICENSE.three", "LICENSE.fflate"):
        page += "\n<!--\n" + (ROOT / "viewer" / name).read_text() + "\n-->\n"
    data = json.dumps(pose, allow_nan=False).replace("<", r"\u003c")
    return page + f'<script id="pose" type="application/json">{data}</script>'


def build(model, config, filename, title):
    for source in (model, config):
        if filename.resolve() == source.resolve() or (
            filename.exists() and filename.samefile(source)
        ):
            raise ValueError("The output cannot overwrite the model or camera record")
    pose = camera_pose(model, config)
    page = html_start(title, pose)
    js = bundle()
    filename.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=filename.parent) as folder:
        pending = Path(folder) / "viewer.html"
        with pending.open("wb") as f:
            f.write(page.encode())
            f.write(b'<script id="model" type="application/octet-stream">')
            with model.open("rb") as source:
                for block in iter(lambda: source.read(3 * 1024**2), b""):
                    f.write(base64.b64encode(block))
            f.write(b'</script><script type="module">')
            f.write(js.replace("</script", r"<\/script").encode())
            f.write(b"</script></html>")
        pending.replace(filename)
    print(f"{filename} ({pose['count']:,} splats)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "release/model.ply")
    parser.add_argument("--view", type=Path, default=ROOT / "records/view.json")
    parser.add_argument("--output", type=Path, default=ROOT / "release/viewer.html")
    parser.add_argument("--title", default="圣诞肖像")
    args = parser.parse_args()
    build(args.model, args.view, args.output, args.title)
