"""Draw the README results chart from the committed result files.

    python scripts/make_figures.py            # writes docs/images/results.svg
    python scripts/make_figures.py --check    # exit 1 if the committed chart is out of date

Inputs: docs/results/detector.json and docs/results/grammar.json. The chart is plain SVG
written by hand (no plotting library), so the output is identical on every machine.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "docs" / "results"
OUT = ROOT / "docs" / "images" / "results.svg"

W, H = 960, 404
LABEL_X, PLOT_X0, PLOT_X1 = 24, 360, 912
AX_MIN, AX_MAX = 40.0, 100.0
ROW0, ROW_H = 112, 62
INK, INK_2, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BASE, OURS = "#8f8f8f", "#257de0"
FONT = "Inter, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"


def wilson(rate: float, n: int, z: float = 1.959964) -> tuple[float, float]:
    k = round(rate * n)
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def rows() -> list[dict]:
    det = json.loads((RESULTS / "detector.json").read_text())["sets"]["validation"]
    gram = json.loads((RESULTS / "grammar.json").read_text())["results"][0]
    base, ours = det["models"]["yolo-v9-s-608-license-plate-end2end"], det["models"]["drishti-yolo26s-in-960"]
    n_img, n_small = det["images"], det["small_plates"]
    return [
        {"label": "Plate detection recall", "sub": f"{n_img:,} validation photos, vs public yolo-v9-s-608",
         "base": base["recall"], "ours": ours["recall"]},
        {"label": "Plate detection precision", "sub": "same photos and baseline",
         "base": base["precision"], "ours": ours["precision"]},
        {"label": "Recall, plates under 24 px tall", "sub": f"{n_small} small plates in the same photos",
         "base": base["small_plate_recall"], "ours": ours["small_plate_recall"],
         "base_ci": wilson(base["small_plate_recall"], n_small), "ours_ci": wilson(ours["small_plate_recall"], n_small)},
        {"label": "Exact reads, synthetic plates", "sub": f"{gram['plates']:,} plates, vs decoding without the grammar",
         "base": gram["free"]["rate"], "ours": gram["grammar"]["rate"],
         "base_ci": tuple(gram["free"]["ci95"]), "ours_ci": tuple(gram["grammar"]["ci95"])},
    ]


def x(v: float) -> float:
    return PLOT_X0 + (100 * v - AX_MIN) / (AX_MAX - AX_MIN) * (PLOT_X1 - PLOT_X0)


def text(x_: float, y: float, s: str, size: int = 12, fill: str = INK, weight: int = 400, anchor: str = "start") -> str:
    return (f'<text x="{x_:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{weight}" fill="{fill}" '
            f'text-anchor="{anchor}">{escape(s)}</text>')


def whisker(lo: float, hi: float, y: float, colour: str) -> str:
    a, b = x(lo), x(hi)
    return (f'<path d="M{a:.1f} {y:.1f}H{b:.1f}M{a:.1f} {y - 5:.1f}v10M{b:.1f} {y - 5:.1f}v10" '
            f'stroke="{colour}" stroke-width="1.5" fill="none"/>')


def dot(v: float, y: float, colour: str) -> str:
    return f'<circle cx="{x(v):.1f}" cy="{y:.1f}" r="6" fill="{colour}" stroke="{SURFACE}" stroke-width="2"/>'


def render() -> str:
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
           f'font-family="{FONT}" role="img" aria-labelledby="t d">',
           '<title id="t">Drishti compared with its baselines</title>',
           '<desc id="d">Dot plot of four measured rates, each with the baseline and Drishti. Values are in '
           'docs/results/detector.json and docs/results/grammar.json.</desc>',
           f'<rect width="{W}" height="{H}" fill="{SURFACE}"/>',
           text(LABEL_X, 36, "Drishti compared with its baselines", 17, INK, 600),
           text(LABEL_X, 58, "Dots are measured rates. Whiskers are 95% Wilson intervals, drawn where per-plate "
                "counts were recorded.", 12, INK_2)]
    # legend, top right
    lx = PLOT_X1 - 190
    out += [f'<circle cx="{lx}" cy="{32}" r="6" fill="{BASE}"/>', text(lx + 12, 36, "baseline named in each row", 12, INK_2),
            f'<circle cx="{lx}" cy="{54}" r="6" fill="{OURS}"/>', text(lx + 12, 58, "Drishti default", 12, INK_2)]
    data = rows()
    top, bottom = ROW0 - 24, ROW0 + ROW_H * (len(data) - 1) + 24
    for t in range(int(AX_MIN), int(AX_MAX) + 1, 10):
        xx = x(t / 100)
        out.append(f'<line x1="{xx:.1f}" y1="{top}" x2="{xx:.1f}" y2="{bottom}" stroke="{GRID}" stroke-width="1"/>')
        out.append(text(xx, bottom + 18, f"{t}%", 12, INK_2, anchor="middle"))
    for i, r in enumerate(data):
        y = ROW0 + i * ROW_H
        out.append(text(LABEL_X, y - 2, r["label"], 13, INK, 600))
        out.append(text(LABEL_X, y + 15, r["sub"], 12, INK_2))
        out.append(f'<line x1="{x(r["base"]):.1f}" y1="{y:.1f}" x2="{x(r["ours"]):.1f}" y2="{y:.1f}" '
                   f'stroke="{GRID}" stroke-width="2"/>')
        for key, colour in (("base_ci", BASE), ("ours_ci", OURS)):
            if key in r:
                out.append(whisker(*r[key], y, colour))
        out += [dot(r["base"], y, BASE), dot(r["ours"], y, OURS)]
        lo_edge = min(r["base"], r.get("base_ci", (r["base"],))[0])
        hi_edge = max(r["ours"], r.get("ours_ci", (0, r["ours"]))[1])
        out.append(text(x(lo_edge) - 12, y + 4, f"{100 * r['base']:.1f}%", 12, INK_2, anchor="end"))
        out.append(text(x(hi_edge) + 12, y + 4, f"{100 * r['ours']:.1f}%", 12, INK, 600))
    out.append(text(LABEL_X, H - 14, "Data: docs/results/detector.json, docs/results/grammar.json. "
                    "Drawn by scripts/make_figures.py.", 11, INK_2))
    out.append("</svg>")
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="fail if the committed chart differs from the data")
    a = ap.parse_args()
    svg = render()
    if a.check:
        same = OUT.exists() and OUT.read_text() == svg
        print("results.svg is up to date" if same else "results.svg is out of date: run scripts/make_figures.py")
        return 0 if same else 1
    OUT.write_text(svg)
    print(f"wrote {OUT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
