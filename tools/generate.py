"""Run a ComfyUI API workflow or collect a completed job on the same server."""

import argparse
import hashlib
import json
import time
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile, ZipInfo

import requests
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def upload(url, path):
    with path.open("rb") as stream:
        result = requests.post(
            url + "/upload/image",
            files={"image": (path.name, stream, "image/png")},
            data={"subfolder": "gaussian-turntable"},
            timeout=90,
        )
    result.raise_for_status()
    item = result.json()
    return "/".join(filter(None, [item.get("subfolder"), item["name"]]))


def fetch(url, item):
    query = {k: item[k] for k in ("filename", "subfolder", "type") if k in item}
    result = requests.get(url + "/view", params=query, timeout=120)
    result.raise_for_status()
    return result.content


def rgb_png(data, size):
    with Image.open(BytesIO(data)) as src:
        if src.format != "PNG" or src.size != size:
            raise ValueError(f"Expected a {size} PNG, got {src.format} {src.size}")
        image = src.convert("RGB")
        image.info.clear()
        stream = BytesIO()
        image.save(stream, format="PNG")
        return stream.getvalue()


def collect(stage, url, outputs, folder):
    if stage == "portrait":
        data = fetch(url, outputs["8"]["images"][0])
        (folder / "portrait.png").write_bytes(rgb_png(data, (2048, 4096)))
        return
    frames = outputs["19"]["images"]
    if len(frames) != 124:
        raise ValueError(f"Expected 124 source frames, got {len(frames)}")
    path = folder / "orbit-124.zip"
    temp = path.with_suffix(".partial")
    with ZipFile(temp, "w") as archive:
        for i, item in enumerate(frames):
            frame = rgb_png(fetch(url, item), (896, 1792))
            archive.writestr(
                ZipInfo(f"{i:06d}.png", date_time=(2026, 12, 24, 0, 0, 0)), frame
            )
            if i % 20 == 0:
                print(f"{i + 1}/124", flush=True)
    temp.replace(path)
    with path.open("rb") as stream:
        print("SHA-256", hashlib.file_digest(stream, "sha256").hexdigest())
    for group in outputs.get("18", {}).values():
        if not isinstance(group, list):
            continue
        for item in group:
            if isinstance(item, dict) and item.get("filename", "").endswith(".mp4"):
                (folder / "orbit.mp4").write_bytes(fetch(url, item))
                return


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("portrait", "orbit"))
    cli.add_argument("--server", default="http://127.0.0.1:8188")
    cli.add_argument("--portrait", type=Path, default=ROOT / "assets/portrait.png")
    cli.add_argument("--pose", type=Path, default=ROOT / "assets/pose.png")
    cli.add_argument("--identity", type=Path, default=ROOT / "assets/identity.png")
    cli.add_argument("--out", type=Path, default=ROOT / "work/generated")
    cli.add_argument(
        "--wait", type=int, default=7200, help="Seconds to wait for ComfyUI"
    )
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--resume", action="store_true")
    group.add_argument("--collect", metavar="PROMPT_ID")
    group.add_argument(
        "--check",
        action="store_true",
        help="Check required node types without queuing a job",
    )
    args = cli.parse_args()
    stage = args.stage
    url = args.server.rstrip("/")
    graph = json.loads((ROOT / "workflows" / f"{stage}.api.json").read_text())
    if args.check:
        response = requests.get(url + "/object_info", timeout=90)
        response.raise_for_status()
        nodes = response.json()
        required = {v["class_type"] for v in graph.values()}
        missing = required - set(nodes)
        if missing:
            cli.error(f"Missing node types: {sorted(missing)}")
        print(f"{len(required)} node types available. Check weights separately.")
        return
    folder = args.out
    folder.mkdir(exist_ok=True, parents=True)
    receipt = folder / f"{stage}-job.json"
    if args.collect:
        job_id = args.collect
    elif args.resume:
        job_id = json.loads(receipt.read_text())["prompt_id"]
    else:
        if receipt.exists():
            cli.error("Use --resume or select another --out folder")
        inputs = (
            {"4": args.portrait}
            if stage == "orbit"
            else {"4": args.pose, "9": args.identity}
        )
        for key, path in inputs.items():
            graph[key]["inputs"]["image"] = upload(url, path)
        result = requests.post(url + "/prompt", json={"prompt": graph}, timeout=90)
        if not result.ok:
            raise RuntimeError(result.text[:1600])
        job_id = result.json()["prompt_id"]
        receipt.write_text(
            json.dumps(
                dict(prompt_id=job_id, graph=graph), indent=2, ensure_ascii=False
            )
        )
    end = time.monotonic() + args.wait
    while time.monotonic() < end:
        result = requests.get(f"{url}/history/{job_id}", timeout=60)
        result.raise_for_status()
        entry = result.json().get(job_id)
        if entry:
            if entry["status"]["status_str"] != "success":
                raise RuntimeError(str(entry["status"])[-1600:])
            collect(stage, url, entry["outputs"], folder)
            print(f"{stage} saved in {folder}")
            return
        time.sleep(4)
    raise TimeoutError(
        "ComfyUI is still running. Collect the job later with --resume or --collect."
    )


if __name__ == "__main__":
    main()
