"""Reconstruct the Christmas portrait using a single full-body orbit."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

PROJECT = Path(__file__).resolve().parents[1]
PIPELINE = PROJECT / "pipeline"
RECORDS = PROJECT / "records"
DEFAULT_ORBIT = PROJECT / "release/orbit-124.zip"
NAMES = [f"{i:06d}.png" for i in range(124)]
STAGES = ("prepare", "calibrate", "train", "refine", "export", "video")


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def unpack(archive, folder, mode):
    from PIL import Image

    folder.mkdir(exist_ok=True)
    with ZipFile(archive) as z:
        if sorted(z.namelist()) != NAMES:
            raise ValueError(
                "Expected frames 000000.png through 000123.png at ZIP root"
            )
        for name in NAMES:
            if z.getinfo(name).file_size > 10_000_000:
                raise ValueError(name)
            path = folder / name
            path.write_bytes(z.read(name))
            with Image.open(path) as im:
                if (im.format, im.size, im.mode) != ("PNG", (896, 1792), mode):
                    raise ValueError(f"Wrong format, size or channels in {name}")
                im.verify()


def run(work, script, *args):
    env = dict(os.environ, GAUSSIAN_WORK=str(work))
    env.setdefault("OMP_NUM_THREADS", "6")
    env.setdefault("OPENBLAS_NUM_THREADS", "2")
    print(f"\n→ {script}", flush=True)
    subprocess.run(
        [sys.executable, "-u", PIPELINE / script, *map(str, args)],
        cwd=PROJECT,
        env=env,
        check=True,
    )


def prepare(work, args):
    if (work / "turntable").exists() or (work / "input.json").exists():
        raise FileExistsError(
            "Select a fresh --work directory or resume at a later stage"
        )
    work.mkdir(parents=True, exist_ok=True)
    inputs = read(RECORDS / "inputs.json")
    digest = sha(args.orbit)
    reference = digest == inputs["release/orbit-124.zip"]["sha256"]
    if not reference and not (args.recompute and args.marks):
        raise ValueError(
            "Different orbit SHA-256. A new sequence needs --recompute and five --marks."
        )
    if args.marks and not args.recompute:
        raise ValueError("--marks requires --recompute")
    marks = args.marks or read(RECORDS / "views.json")["marks"]
    if marks != sorted(set(marks)) or marks[0] < 0 or marks[-1] >= len(NAMES):
        raise ValueError("Marks must be strictly increasing zero-based frame numbers")
    unpack(args.orbit, work / "frames", "RGB")
    if args.recompute:
        from PIL import Image
        from rembg import new_session, remove

        session = new_session("u2net", providers=["CPUExecutionProvider"])
        raw = work / "masks-u2net"
        raw.mkdir(exist_ok=True)
        (work / "masks").mkdir(exist_ok=True)
        for i, name in enumerate(NAMES):
            with Image.open(work / "frames" / name) as image:
                mask = remove(image, session=session, only_mask=True).convert("L")
                mask.save(raw / name)
            if i % 10 == 0:
                print("U²-Net", i, flush=True)
        run(work, "segment.py")
    else:
        masks = PROJECT / "assets/masks.zip"
        if sha(masks) != inputs["assets/masks.zip"]["sha256"]:
            raise ValueError("Damaged mask archive")
        unpack(masks, work / "masks", "L")
    (work / "input.json").write_text(
        json.dumps(
            dict(
                sha256=digest,
                reference=reference,
                recompute=args.recompute,
                marks=marks,
            ),
            indent=2,
        )
    )


def calibrate(work):
    meta = read(work / "input.json")
    t = work / "turntable"
    if (t / "base").exists():
        raise FileExistsError("Calibration is locked for this training directory")
    t.mkdir(exist_ok=True)
    if meta["recompute"]:
        run(
            work,
            "angles.py",
            work,
            "--marks",
            *meta["marks"],
            "--direction",
            1,
            "--count",
            48,
            "--save",
        )
        run(work, "hull.py", "search")
        run(work, "calibrate.py")
    elif meta["reference"]:
        shutil.copyfile(RECORDS / "views.json", work / "refined.json")
        shutil.copyfile(RECORDS / "intrinsics.json", t / "choice.json")
    else:
        raise ValueError("Camera data does not belong to these frames")
    views = read(work / "refined.json")
    groups = [views[k] for k in ("training", "extra", "validation")]
    ids = [v["frame"] for g in groups for v in g]
    if list(map(len, groups)) != [48, 50, 8] or len(set(ids)) != 106:
        raise ValueError(
            "This recipe expects 48 base, 50 extra and 8 disjoint validation views. Review the turn and adapt selection before continuing."
        )
    run(work, "hull.py", "build")


def registration_complete(folder, steps, source_steps):
    path = folder / "settings.json"
    if not path.is_file():
        return False
    info = read(path)
    if info["source_steps"] != source_steps:
        raise ValueError(
            f"Unexpected input checkpoint for {folder}. Use a fresh --work."
        )
    if info["steps"] == steps // 2:
        return False  # Older runs wrote settings.json at the halfway checkpoint.
    if info["steps"] != steps:
        raise ValueError(f"Unexpected training length in {path}")
    for name in ("dataset.json", "samples.json", f"params_{steps - 1}.pt"):
        item = folder / name
        if not item.is_file() or not item.stat().st_size:
            raise ValueError(f"Incomplete registration output: {item}")
    return True


def train(work):
    t = work / "turntable"
    base, aligned, dense = (t / k for k in ("base", "aligned", "dense"))
    if not (base / "person.ply").is_file():
        resume = ["--resume"] if (base / "latest.pt").is_file() else []
        run(
            work,
            "train.py",
            "--scene",
            t / "scene",
            "--out",
            base,
            "--size",
            1792,
            "--cap",
            340000,
            "--pose-opt",
            "--steps",
            6000,
            *resume,
        )
    if not registration_complete(aligned, 2400, 6000):
        run(work, "polish.py", base, aligned, "--steps", 2400)
    if not registration_complete(dense, 3332, 2400):
        run(
            work,
            "polish.py",
            aligned,
            dense,
            "--steps",
            3332,
            "--extra",
            t / "extra.json",
        )


def refine(work):
    folder = work / "refine"
    if not (folder / "dense.ply").is_file():
        run(work, "refine/seed.py")
    if not (folder / "tracks.npz").is_file():
        run(work, "refine/trajectories.py")
    if not (folder / "alignment.json").is_file():
        run(work, "refine/align.py")
    if not (folder / "balanced/epoch36.json").is_file():
        run(work, "refine/balanced.py", "--split", 125000, "--epochs", 36)
    if not (folder / "balanced/texture16.json").is_file():
        run(work, "refine/texture_pass.py")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("all", *STAGES))
    parser.add_argument("--work", type=Path, default=PROJECT / "work/reconstruction")
    parser.add_argument("--orbit", type=Path, default=DEFAULT_ORBIT)
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Estimate masks and cameras from the images",
    )
    parser.add_argument(
        "--marks", type=int, nargs=5, help="Frame indices at 0/90/180/270/360 degrees"
    )
    args = parser.parse_args()
    if args.stage not in ("all", "prepare") and (
        args.recompute or args.marks or args.orbit != DEFAULT_ORBIT
    ):
        parser.error("Specify the input and calibration options during prepare or all")
    work = args.work.resolve()
    for stage in STAGES if args.stage == "all" else [args.stage]:
        print(f"[{stage}] {work}", flush=True)
        if stage == "prepare":
            prepare(work, args)
        elif stage == "calibrate":
            calibrate(work)
        elif stage == "train":
            train(work)
        elif stage == "refine":
            refine(work)
        else:
            run(work, "refine/export.py", stage)


if __name__ == "__main__":
    main()
