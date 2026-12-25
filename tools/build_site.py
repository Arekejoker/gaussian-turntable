"""Build the static GitHub Pages viewer from the verified release PLY."""

import argparse
import base64
import gzip
import hashlib
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

from export_html import ROOT, bundle, camera_pose, html_start


def asset(site, name, data, suffix):
    digest = hashlib.sha256(data).hexdigest()[:16]
    filename = f"{name}-{digest}.{suffix}"
    (site / filename).write_bytes(data)
    return filename


def pack(site, model, count):
    resources = []
    with sync_playwright() as p:
        browser = p.chromium.launch(executable_path=os.getenv("CHROMIUM"))
        page = browser.new_page(offline=True)
        page.set_content('<input type="file">')
        page.set_input_files("input", model)
        page.add_script_tag(content=bundle("viewer/pack.js"))
        if page.evaluate("packModel()") != count:
            raise ValueError("Spark and PLY point counts differ")
        for index, name in enumerate(("points", "color", "sh1", "sh2", "sh3a", "sh3b")):
            raw = base64.b64decode(
                page.evaluate("i => readBuffer(i)", index), validate=True
            )
            data = gzip.compress(raw, compresslevel=6, mtime=0)
            file = asset(site, name, data, "bin")
            resources.append(dict(file=file, size=len(data), raw=len(raw)))
            print(file, len(raw), "->", len(data), flush=True)
        browser.close()
    return resources


def build(site):
    model = ROOT / "release/model.ply"
    hashes = {
        name: digest
        for digest, name in (
            line.split()
            for line in (ROOT / "release/SHA256SUMS").read_text().splitlines()
        )
    }
    with model.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != hashes[model.name]:
            raise ValueError("Expected the published model.ply")
    pose = camera_pose(model, ROOT / "records/view.json")
    pose["resources"] = pack(site, model, pose["count"])
    js = asset(site, "viewer", bundle(hosted=True).encode(), "js")
    page = html_start("圣诞肖像", pose)
    page = page.replace("<html ", '<html class="loading" ', 1)
    meta = (ROOT / "viewer/site-head.html").read_text()
    page = page.replace("</title>", "</title>\n" + meta)
    page += (ROOT / "viewer/loading.html").read_text()
    page += f'<script type="module" src="./{js}"></script></html>\n'
    (site / "index.html").write_text(page)
    (site / ".nojekyll").touch()
    for name in ["github-social-preview.png", "turntable.webp"]:
        shutil.copyfile(ROOT / "docs" / name, site / name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "work/site")
    out = cli.parse_args().out.resolve()
    if out.exists():
        cli.error("Use a new output directory for a clean deployment")
    out.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=out.parent) as folder:
        staging = Path(folder) / "site"
        staging.mkdir()
        build(staging)
        staging.rename(out)
    print(out)
