"""Verify the repository, optional release downloads and local model files."""

import argparse
import base64
import hashlib
import json
import struct
from pathlib import Path
from zipfile import ZipFile

from export_html import count_vertices

ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "release"
RECORDS = ROOT / "records"


def read(name):
    return json.loads((RECORDS / name).read_text())


def require(ok, message):
    if not ok:
        raise ValueError(message)


def verify(path, digest, size=None):
    if size is not None:
        require(path.stat().st_size == size, f"Unexpected size: {path.name}")
    with path.open("rb") as f:
        require(
            hashlib.file_digest(f, "sha256").hexdigest() == digest,
            f"Wrong SHA-256: {path.name}",
        )
    print("OK", path.name)


def inspect_zip(path, color_type):
    with ZipFile(path) as z:
        require(
            sorted(z.namelist()) == [f"{n:06d}.png" for n in range(124)],
            "Unexpected archive contents",
        )
        for name in z.namelist():
            data = z.read(name)
            require(
                data[:8] == b"\x89PNG\r\n\x1a\n"
                and struct.unpack(">IIBB", data[16:26]) == (896, 1792, 8, color_type),
                f"Unexpected PNG {name}",
            )


def check_views():
    validation = read("validation.json")
    views = read("views.json")
    groups = [
        [v["frame"] for v in views[k]] for k in ("training", "extra", "validation")
    ]
    require(list(map(len, groups)) == [48, 50, 8], "Incorrect view counts")
    require(
        len(set(sum(groups, []))) == 106
        and all(0 <= n < 124 for group in groups for n in group),
        "Duplicate or invalid frame",
    )
    require(
        sorted(groups[0] + groups[1]) == validation["train_frames"]
        and sorted(groups[2]) == validation["held_out"],
        "View split mismatch",
    )
    require(
        sorted(map(int, validation["frames"])) == validation["held_out"],
        "Missing validation record",
    )
    angles = [
        v["yaw"]
        for v in sorted(views["training"] + views["extra"], key=lambda v: v["frame"])
    ] + [360]
    gaps = [b - a for a, b in zip(angles, angles[1:])]
    require(
        angles[0] == 0 and min(gaps) > 0 and max(gaps) < 6, "Inconsistent camera path"
    )
    require(
        validation["points"]
        == read("view.json")["gaussians"]
        == read("browser.json")["pose"]["count"],
        "Model counts disagree",
    )
    print(f"OK 98 training views, 8 held out, max gap {max(gaps):.3f}°")


def check_graphs():
    for name in ["portrait", "orbit"]:
        graph = json.loads((ROOT / f"workflows/{name}.api.json").read_text())
        for node in graph.values():
            inputs = node["inputs"]
            for value in inputs.values():
                if isinstance(value, list):
                    require(
                        len(value) == 2 and value[0] in graph,
                        "Dangling node connection",
                    )
            if node["class_type"] == "LoadImage":
                require(
                    (ROOT / "assets" / Path(inputs["image"]).name).is_file(),
                    "Missing reference",
                )
            for key in ("unet_name", "clip_name", "vae_name", "lora_name"):
                if key in inputs:
                    require(
                        inputs[key] in [Path(k).name for k in read("models.json")],
                        "Unlisted model file",
                    )
        if name == "orbit":
            h3 = graph["10"]["inputs"]
            require(
                h3["first_frame"] == h3["last_frame"] == ["31", 0]
                and h3["length"] == 124
                and graph["19"]["inputs"]["images"] == ["16", 0],
                "Bad orbit inputs or output",
            )
        print("OK", name, "workflow")


def check_showcase(hashes, full):
    report = read("showcase.json")
    require(
        report["model_sha256"] == hashes["model.ply"]
        and report["viewer_sha256"] == hashes["viewer.html"],
        "Showcase input mismatch",
    )
    require(
        report["points"] == read("view.json")["gaussians"]
        and report["matched_handoff"],
        "Missing particle transition",
    )
    require(
        (report["width"], report["height"], report["fps"], report["intro_frames"])
        == (1440, 1800, 60, 120),
        "Unexpected showcase format",
    )
    for name, frames in [("turntable.mp4", 420), ("turntable-9s.mp4", 540)]:
        video = report["files"][name]
        require(
            video["sha256"] == hashes[name]
            and video["frames"] == frames
            and video["browser_frames"] + report["intro_frames"] == frames
            and video["sweep_degrees"] == 360
            and video["max_step_degrees"] <= 3,
            f"Unexpected edit for {name}",
        )
        if full or name == "turntable.mp4":
            verify(RELEASE / name, hashes[name])
    verify(RELEASE / "model-orbit.mp4", hashes["model-orbit.mp4"])


def check_release(hashes):
    for name in ("viewer.html", "model.ply"):
        verify(RELEASE / name, hashes[name])
    inspect_zip(RELEASE / "orbit-124.zip", 2)
    require(
        count_vertices(RELEASE / "model.ply") == read("validation.json")["points"],
        "PLY count mismatch",
    )
    data = (RELEASE / "viewer.html").read_bytes()
    start = data.index(b">", data.index(b'<script id="model"')) + 1
    end = data.index(b"</script>", start)
    payload = base64.b64decode(data[start:end], validate=True)
    require(
        hashlib.sha256(payload).hexdigest() == hashes["model.ply"],
        "Wrong embedded model",
    )
    print("OK HTML embeds the released PLY")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--release", action="store_true", help="Include all release downloads"
    )
    cli.add_argument("--models", type=Path, help="ComfyUI models folder")
    cli.add_argument("--u2net", type=Path, help="Path to u2net.onnx")
    args = cli.parse_args()
    check_views()
    check_graphs()
    hashes = {
        name: digest
        for digest, name in (
            line.split() for line in (RELEASE / "SHA256SUMS").read_text().splitlines()
        )
    }
    require(
        hashes["model.ply"] == read("validation.json")["sha256"],
        "Model record mismatch",
    )
    require(
        hashes["orbit-124.zip"]
        == read("inputs.json")["release/orbit-124.zip"]["sha256"],
        "Orbit record mismatch",
    )
    check_showcase(hashes, args.release)
    for name, meta in read("inputs.json").items():
        if args.release or name.startswith("assets/"):
            verify(ROOT / name, meta["sha256"], meta["bytes"])
    inspect_zip(ROOT / "assets/masks.zip", 0)
    if args.release:
        check_release(hashes)
    for name, meta in read("models.json").items():
        path = (
            args.u2net
            if name == "u2net.onnx"
            else args.models / name
            if args.models
            else None
        )
        if path:
            verify(path, meta["sha256"], meta["bytes"])


if __name__ == "__main__":
    main()
