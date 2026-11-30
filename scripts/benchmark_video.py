"""Single frames vs tracked, fused reads on synthetic 'approaching vehicle' clips.

Each labelled photo becomes a clip (scripts/make_demo_video.py) that starts wide, with the
plate tiny, and closes in on the labelled plate under blur, noise and JPEG artefacts. Every
frame is read on its own (`recognize`), then the clip is run through the video pipeline
(tracking, frame selection, multi-frame fusion and restoration) and the main track's event
is compared with the label.

    python scripts/benchmark_video.py samples/labels.csv --json docs/results/video.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from make_demo_video import make_clip  # noqa: E402

from drishti.config import load_config  # noqa: E402
from drishti.pipeline import Drishti  # noqa: E402
from drishti.watchlist import normalize_plate  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("labels")
    ap.add_argument("--config", action="append", default=None)
    ap.add_argument("--frames", type=int, default=60)
    ap.add_argument("--fps", type=float, default=15.0)
    ap.add_argument("--level", type=float, default=0.8, help="degradation 0..1")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", help="also write the results to this JSON file")
    a = ap.parse_args()

    eng = Drishti(load_config(a.config, {"runtime": {"providers": "cpu"}, "models": {"vehicle_detector": None}}))
    labels = Path(a.labels)
    rows = []
    for row in csv.DictReader(open(labels, newline="", encoding="utf-8")):
        img = cv2.imread(str(labels.parent / row["image_path"]))
        truth = normalize_plate(row["plate_text"].split("|")[0])
        ref = [r for r in eng.recognize(img) if r.read.text == truth]
        if not ref:
            print(f"skip {row['image_path']}: the original photo is not read correctly")
            continue
        b = ref[0].bbox
        frames = make_clip(img, (b.cx, b.cy), a.frames, (1280, 720), a.level, 900.0, a.seed)
        reads = correct = 0
        for f in frames:
            texts = [r.read.text for r in eng.recognize(f) if r.read.text]
            reads += bool(texts)
            correct += truth in texts
        sess = eng.session(camera="bench", fps=a.fps)
        events = []
        for i, f in enumerate(frames):
            events += [e for e in sess.step(f, i) if not e.provisional]
        events += sess.finish()
        main_ev = max(events, key=lambda e: e.n_reads, default=None)
        rows.append({
            "plate": truth, "frames": len(frames), "frames_with_a_read": reads, "frames_read_correctly": correct,
            "track_read": main_ev.text if main_ev else None,
            "track_confidence": round(main_ev.confidence, 3) if main_ev else None,
            "track_level": main_ev.level if main_ev else None,
            "track_correct": bool(main_ev and main_ev.text == truth),
        })
        r = rows[-1]
        print(f"{truth:<12} single frames {correct}/{reads} correct | track: {r['track_read']} "
              f"{r['track_confidence']} ({'ok' if r['track_correct'] else 'wrong'})", flush=True)
    if a.json:
        out = {"what": __doc__.splitlines()[0], "command": "python scripts/benchmark_video.py " + " ".join(sys.argv[1:]),
               "fps": a.fps, "degradation": a.level, "seed": a.seed, "clips": rows}
        Path(a.json).write_text(json.dumps(out, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
