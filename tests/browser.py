"""Check the offline release in a fresh Chromium profile. No HTTP server required."""

import base64
import hashlib
import json
import os
import re
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright

project = Path(__file__).resolve().parents[1]
dest = project / "work/browser"
dest.mkdir(parents=True, exist_ok=True)


def verify(root):
    data = (root / "viewer.html").read_bytes()
    pose = json.loads(re.search(b'<script id="pose" [^>]*>([^<]+)</script>', data)[1])
    k = data.index(b'<script id="model"')
    start = data.index(b">", k) + 1
    end = data.index(b"</script>", start)
    assert base64.b64decode(data[start:end]) == (root / "model.ply").read_bytes()
    return pose, hashlib.sha256(data[data.index(b"</script>", end) + 9 :]).hexdigest()


def test(browser, label, root, *, open_site=None):
    pose, code = verify(root)
    page = browser.new_page(viewport={"width": 920, "height": 960})
    page.set_default_timeout(90000)
    errors = []
    page.on("pageerror", lambda e: errors.append(str(e)[:200]))
    page.on(
        "console",
        lambda msg: errors.append(msg.text[:170]) if msg.type == "error" else None,
    )
    if open_site is None:
        page.context.set_offline(True)
        page.goto((root / "viewer.html").as_uri())
    else:
        open_site(page)
        page.wait_for_selector("#splash", state="hidden", timeout=30000)
        page.add_style_tag(content="#project {display:none}")
    page.wait_for_function(
        "document.querySelector('output').textContent.includes('个高斯点')"
    )
    sizes = []

    def ck(deg=None):
        page.wait_for_selector('canvas[aria-busy="false"]')
        if deg is not None:
            page.wait_for_function(
                "document.querySelector('#angle').textContent==='%03d°'" % (deg % 360)
            )

    def capture(name, deg=None):
        ck(deg)
        page.wait_for_timeout(160)
        page.screenshot(path=str(dest / f"{label}-{name}.png"))

    def click(t):
        page.get_by_role("button", name=t, exact=True).click()

    ck(0)
    click("面部")
    capture("front", 0)
    for _ in range(4):
        page.keyboard.press("Shift+ArrowRight")
    for _ in range(5):
        page.keyboard.press("ArrowLeft")
    capture("55a", 55)
    for _ in range(10):
        page.keyboard.press("ArrowLeft")
    ck(45)
    for _ in range(10):
        page.keyboard.press("ArrowRight")
    capture("55b", 55)
    # Sample drawing buffer size throughout an actual mouse drag and while idle.
    page.evaluate("""() => {const cv=document.querySelector('canvas'); window.qaSamples=[];window.keepSampling=true;
 const go=()=>{window.qaSamples.push([cv.width,cv.height,document.querySelector('#angle').textContent,cv.getAttribute('aria-busy')]);if(window.keepSampling)requestAnimationFrame(go)};go()}""")
    page.mouse.move(418, 470)
    page.mouse.down()
    page.mouse.move(254, 470, steps=22)
    page.mouse.up()
    ck()
    sizes = page.evaluate("()=>{window.keepSampling=false;return window.qaSamples}")
    assert len(set(r[2] for r in sizes)) > 3
    assert len(set((r[0], r[1]) for r in sizes)) == 1
    click("复位")
    ck(0)
    click("面部")
    ck(0)
    for _ in range(4):
        page.keyboard.press("Shift+ArrowLeft")
    for _ in range(5):
        page.keyboard.press("ArrowRight")
    capture("305", 305)
    click("复位")
    ck(0)
    click("背面")
    ck(180)
    click("复位")
    ck(0)
    capture("body", 0)
    click("自由视角")
    ck(0)
    click("水平环绕")
    ck(0)
    before = page.locator("#floor").evaluate("el => el.style.width")
    page.mouse.move(460, 490)
    page.mouse.wheel(0, -120)
    page.wait_for_function(
        "width => document.querySelector('#floor').style.width !== width", arg=before
    )
    ck(0)
    click("自动旋转")
    page.wait_for_function("document.querySelector('#angle').textContent !== '000°'")
    click("暂停旋转")
    click("复位")
    ck(0)
    assert not errors, errors
    page.close()
    out = dict(
        pose=pose,
        renderer_hash=code,
        drag_observations=len(sizes),
        angles=len(set(s[2] for s in sizes)),
        moving_busy=sum(s[3] == "true" for s in sizes),
        buffer=sizes[0][:2],
        errors=errors,
        controls=[
            "drag",
            "wheel",
            "portrait",
            "arrows",
            "shift+arrows",
            "back",
            "reset",
            "free",
            "auto",
        ],
    )
    print(label, out, flush=True)
    return out


if __name__ == "__main__":
    target = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else project / "release"
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=os.getenv("CHROMIUM"),
            args=os.getenv("BROWSER_ARGS", "").split(),
        )
        result = test(browser, "portrait", target)
        result["chromium"] = browser.version
        browser.close()
    result["same_view_pixels"] = (dest / "portrait-55a.png").read_bytes() == (
        dest / "portrait-55b.png"
    ).read_bytes()
    (dest / "browser.json").write_text(json.dumps(result, indent=2) + "\n")
