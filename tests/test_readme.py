"""The README stays truthful: local links and anchors resolve, the results chart matches
its data, and the headline numbers are the ones in docs/results/."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
RESULTS = ROOT / "docs" / "results"


def _slug(heading: str) -> str:
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


def _targets() -> list[str]:
    md = re.findall(r"\]\(([^)\s]+)\)", README)
    html = re.findall(r'(?:src|href)="([^"]+)"', README)
    return md + html


def test_local_links_and_images_exist():
    missing = []
    for t in _targets():
        if t.startswith(("http://", "https://", "#", "mailto:")):
            continue
        if not (ROOT / t.split("#")[0]).exists():
            missing.append(t)
    assert not missing, missing


def test_anchors_exist():
    anchors = {_slug(h) for h in re.findall(r"^#{1,6} (.+)$", README, flags=re.M)}
    broken = [t for t in _targets() if t.startswith("#") and t[1:] not in anchors]
    assert not broken, broken


def test_results_chart_matches_its_data():
    spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts" / "make_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert (ROOT / "docs" / "images" / "results.svg").read_text() == mod.render(), "run scripts/make_figures.py"


def test_headline_numbers_come_from_the_result_files():
    det = json.loads((RESULTS / "detector.json").read_text())["sets"]["validation"]
    ours, base = det["models"]["drishti-yolo26s-in-960"], det["models"]["yolo-v9-s-608-license-plate-end2end"]
    gram = json.loads((RESULTS / "grammar.json").read_text())["results"][0]
    pct = lambda v: f"{100 * v:.1f}%"  # noqa: E731
    expected = [
        pct(ours["recall"]), pct(base["recall"]), pct(ours["precision"]), pct(base["precision"]),
        pct(ours["small_plate_recall"]), pct(base["small_plate_recall"]), f"{det['images']:,}", str(det["small_plates"]),
        pct(gram["free"]["rate"]), pct(gram["grammar"]["rate"]), f"{gram['plates']:,} synthetic",
        f"+{100 * (gram['grammar']['rate'] - gram['free']['rate']):.1f} points",
        f"{gram['only_grammar_right']} reads fixed", f"{gram['only_free_right']} broken",
    ]
    missing = [e for e in expected if e not in README]
    assert not missing, missing


def test_video_and_degraded_tables_match_their_files():
    video = json.loads((RESULTS / "video.json").read_text())["clips"]
    for c in video:
        row = next(line for line in README.splitlines() if line.startswith(f"| {c['plate']} |"))
        assert f"{c['frames_read_correctly']} of {c['frames_with_a_read']}" in row.replace(" frames with a read", "")
        assert ("correct" if c["track_correct"] else "wrong") in row and f"{c['track_confidence']:.2f}" in row
    for w in json.loads((RESULTS / "degraded.json").read_text())["by_width"]:
        row = next(line for line in README.splitlines() if line.startswith(f"| {w['plate_width_px']} px |"))
        assert f"{w['read']} of {w['cases']}" in row
