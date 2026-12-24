"""Build a standalone Spark viewer from an exported binary 3DGS PLY."""

import argparse
import base64
import json
import subprocess
from html import escape
from pathlib import Path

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


def build(model, config, filename, title):
    jobs = json.loads(config.read_text())
    first = jobs["views"][0]
    w, h = first["size"]
    count = count_vertices(model)
    if count != jobs["gaussians"]:
        raise ValueError("Point count does not match camera record")
    pose = dict(
        studio=True,
        captureOrbit=jobs["capture_orbit"],
        halfWidth=w / (2 * first["K"][0][0]),
        halfHeight=h / (2 * first["K"][1][1]),
        center=jobs["center"],
        up=jobs["up"],
        count=count,
        camera=[r[3] for r in first["c2w"][:3]],
    )
    js = subprocess.check_output(
        [
            ROOT / "node_modules/.bin/esbuild",
            "viewer/viewer.js",
            "--bundle",
            "--minify",
            "--format=esm",
            "--legal-comments=inline",
        ],
        cwd=ROOT,
        text=True,
    )
    page = (ROOT / "viewer/index.html").read_text().replace("__TITLE__", escape(title))
    filename.parent.mkdir(parents=True, exist_ok=True)
    with filename.open("wb") as f:
        f.write(page.encode())
        for name in [
            "viewer/LICENSE.spark",
            "viewer/LICENSE.three",
            "viewer/LICENSE.fflate",
        ]:
            f.write(("\n<!--\n" + (ROOT / name).read_text() + "\n-->\n").encode())
        f.write(
            f'<script id="pose" type="application/json">{json.dumps(pose)}</script>'.encode()
        )
        f.write(b'<script id="model" type="application/octet-stream">')
        with model.open("rb") as source:
            for block in iter(lambda: source.read(3 * 1024**2), b""):
                f.write(base64.b64encode(block))
        f.write(b'</script><script type="module">')
        f.write(js.replace("</script", r"<\/script").encode())
        f.write(b"</script></html>")
    print(f"{filename} ({count:,} splats)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "release/model.ply")
    parser.add_argument("--view", type=Path, default=ROOT / "records/view.json")
    parser.add_argument("--output", type=Path, default=ROOT / "release/viewer.html")
    parser.add_argument("--title", default="圣诞肖像")
    args = parser.parse_args()
    build(args.model, args.view, args.output, args.title)
