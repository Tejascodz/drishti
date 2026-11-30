"""Save one image per photo block of a review page (scripts/review_reads.py) for the README.

    python scripts/review_reads.py samples --labels samples/labels.csv --out review
    python scripts/screenshot_review.py review --pick in_hr_traffic.jpg=review_page_two_plates.jpg \
        --pick in_dl_dashcam.png=review_page.jpg --out docs/images

Needs Playwright with Chromium (`pip install playwright && playwright install chromium`).
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("review_dir", help="folder written by scripts/review_reads.py")
    ap.add_argument("--pick", action="append", required=True, metavar="PHOTO=OUT.jpg",
                    help="photo file name on the page and the image to write; repeatable")
    ap.add_argument("--out", default="docs/images")
    ap.add_argument("--width", type=int, default=1400)
    a = ap.parse_args()

    from PIL import Image
    from playwright.sync_api import sync_playwright

    picks = dict(p.split("=", 1) for p in a.pick)
    page_file = (Path(a.review_dir) / "index.html").resolve()
    out = Path(a.out)
    with sync_playwright() as pw:
        browser = pw.chromium.launch()
        page = browser.new_page(viewport={"width": a.width, "height": 900})
        page.goto(page_file.as_uri())
        page.wait_for_load_state("networkidle")
        found = set()
        for block in page.locator(".photo").all():
            name = block.inner_text().split("\n", 1)[0].strip()
            if name in picks:
                img = Image.open(io.BytesIO(block.screenshot())).convert("RGB")
                img.save(out / picks[name], quality=85)
                found.add(name)
                print(f"{name} -> {out / picks[name]}")
        browser.close()
    missing = set(picks) - found
    if missing:
        print(f"not on the page: {', '.join(sorted(missing))}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
