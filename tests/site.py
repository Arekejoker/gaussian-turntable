"""Compare the hosted assets with the offline release without a web server."""

import os
import sys
from pathlib import Path
from urllib.parse import urlparse

import browser as checks
from playwright.sync_api import sync_playwright

URL = "https://site.invalid/gaussian-turntable/"


def serve(page, site, fail=False):
    def respond(route):
        url = urlparse(route.request.url)
        name = url.path.removeprefix("/gaussian-turntable/") or "index.html"
        if url.hostname != "site.invalid" or Path(name).name != name:
            return route.abort()
        if fail and name.startswith("points-"):
            return route.fulfill(status=503)
        route.fulfill(path=site / name)

    page.route("**/*", respond)
    page.goto(URL)


def main(site):
    checks.dest = checks.project / "work/site-test"
    checks.dest.mkdir(exist_ok=True)
    release = checks.project / "release"
    with sync_playwright() as p:
        browser = p.chromium.launch(
            executable_path=os.getenv("CHROMIUM"),
            args=os.getenv("BROWSER_ARGS", "").split(),
        )
        checks.test(browser, "offline", release)
        checks.test(
            browser, "online", release, open_site=lambda page: serve(page, site)
        )
        for angle in ("body", "front", "55a", "55b", "305"):
            original = (checks.dest / f"offline-{angle}.png").read_bytes()
            assert original == (checks.dest / f"online-{angle}.png").read_bytes(), angle
            print(f"Identical pixels: {angle}")
        page = browser.new_page(viewport={"width": 390, "height": 844}, has_touch=True)
        serve(page, site, fail=True)
        page.wait_for_selector("#retry", timeout=15000)
        assert page.locator("#splash img").evaluate("img => img.naturalWidth > 0")
        page.unroute("**/*")
        serve(page, site)
        page.wait_for_selector('canvas[aria-busy="false"]')
        page.locator("#portrait").tap()
        assert page.locator("#portrait").inner_text() == "全身"
        page.locator("#back").tap()
        assert page.locator("#angle").inner_text() == "180°"
        page.locator("#reset").tap()
        assert page.locator("#angle").inner_text() == "000°"
        page.wait_for_selector('canvas[aria-busy="false"]')
        page.screenshot(path=str(checks.dest / "phone.png"))
        print("OK: mobile controls and preview fallback")
        browser.close()


if __name__ == "__main__":
    main(
        Path(sys.argv[1]).resolve()
        if len(sys.argv) > 1
        else checks.project / "work/site"
    )
