"""Record one 360° orbit in the standalone HTML with two real mouse drags."""

import argparse
import json
import math
import os
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

script = """
() => {
 const m = document.createElement('div')
 m.style.cssText = 'pointer-events:none;position:fixed;inset:0 auto auto 0;width:0;height:0;z-index:9999'
 m.innerHTML = `<span style="display:block;position:absolute;top:-13px;left:-13px;border-radius:50%;width:26px;height:26px;border:1.5px solid #ae213c;background:#a5143021;box-shadow:0 0 0 1px #ffffffcf;opacity:0"></span><i style="position:absolute;top:-14px;left:-14px;width:28px;height:28px;border-radius:50%;border:1.5px solid #ae213c;opacity:0"></i><svg width="24" height="30" viewBox="0 0 24 30" style="position:absolute;top:-2px;left:-2px;filter:drop-shadow(0 1px 1.5px #0006);transform-origin:2px 2px"><path d="M2 2 L2 23 L7.8 17.8 L12 27.2 L16.7 25.1 L12.4 16 L20.5 16 Z" fill="#161619" stroke="#fff" stroke-width="1.65" stroke-linejoin="round"/></svg>`
 document.body.appendChild(m)
 const [ring,pulse,arrow]=m.children
 window.addEventListener('pointermove',e=>{m.style.transform='translate3d('+e.clientX+'px,'+e.clientY+'px,0)';window.mx=e.clientX})
 window.addEventListener('pointerdown',()=>{ring.style.opacity=1; arrow.style.transform='scale(.91)'})
 window.addEventListener('pointerup',()=>{ring.style.opacity=0; arrow.style.transform='scale(1)'})
 window.statusFrame=(age)=>{
   const norm=age/19
   pulse.style.opacity=norm>=0&&norm<1 ? (1-norm)**2*.95 : 0
   pulse.style.transform='scale('+(1+1.2*Math.min(1,Math.max(0,norm)))+')'
   return [document.getElementById('angle').textContent,window.mx]
 }
}
"""


def tween(t):
    t = max(0, min(1, t))
    return t * t * (3 - 2 * t)


def glide(t):
    t = max(0, min(1, t))
    d = 0.134
    if t < d:
        return 0.5 * t * t / d / (1 - d)
    if t > 1 - d:
        return 1 - 0.5 * (1 - t) ** 2 / d / (1 - d)
    return (t - 0.5 * d) / (1 - d)


def pose(i):
    if i < 25:
        u = tween(i / 24)
        return 492 + 28 * u, 503 - 87 * u - 9 * math.sin(math.pi * u)
    if i <= 185:
        u = glide((i - 28) / 154)
        return 520 - 400 * u, 416 + 10 * math.sin(math.pi * u) - 10 * u
    if i < 220:
        u = tween((i - 185) / 34)
        return 120 + 400 * u, 406 - 46 * math.sin(math.pi * u) + 31 * u
    if i <= 389:
        u = glide((i - 223) / 163)
        return 520 - 400 * u, 437 + 15 * math.sin(math.pi * u) + 9 * u
    u = tween((i - 389) / 30)
    return 120 + 372 * u, 446 + 57 * u + 34 * math.sin(math.pi * u)


def capture(viewer, folder):
    out = folder / "frames"
    out.mkdir(exist_ok=True, parents=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=os.getenv("CHROMIUM") or None,
            args=os.getenv("BROWSER_ARGS", "").split(),
        )
        page = browser.new_page(
            viewport={"width": 640, "height": 800}, device_scale_factor=2.25
        )
        page.context.set_offline(True)
        page.set_default_timeout(120000)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)[:250]))
        page.on(
            "console",
            lambda e: errors.append(e.text[:180]) if e.type == "error" else None,
        )
        page.goto(viewer.resolve().as_uri())
        page.wait_for_selector('canvas[aria-busy="false"]')
        page.wait_for_timeout(600)
        page.evaluate(script)
        print(page.locator("output").text_content(), flush=True)
        data = []
        start = time.monotonic()
        for i in range(420):
            x, y = pose(i)
            page.mouse.move(x, y)
            if i in [24, 219]:
                page.mouse.down()
            elif i in [185, 389]:
                page.mouse.up()
            age = i - (219 if i >= 219 else 24)
            page.wait_for_function(
                'document.querySelector("canvas").getAttribute("aria-busy")==="false"'
            )
            angle, mx = page.evaluate("age=>window.statusFrame(age)", age)
            page.screenshot(path=str(out / f"{i:04}.png"))
            if errors:
                raise RuntimeError(errors)
            if abs(mx - x) > 0.001:
                raise ValueError("Pointer did not reach its target")
            data.append([i, x, y, mx, angle])
            if i % 30 == 0 or i in [182, 385, 419]:
                print(i, angle, round(time.monotonic() - start, 2), flush=True)
        browser.close()
    angles = [int(row[-1][:-1]) for row in data]
    delta = [(y - x) % 360 for x, y in zip(angles, angles[1:])]
    if (
        angles[0] != 0
        or angles[182] != 180
        or angles[-1] != 0
        or max(delta) > 2
        or sum(delta) != 360
    ):
        raise ValueError("The two mouse drags must cover one forward 360 degree orbit")
    (folder / "angles.json").write_text(json.dumps(data, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("viewer", type=Path)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    capture(args.viewer, args.folder)
