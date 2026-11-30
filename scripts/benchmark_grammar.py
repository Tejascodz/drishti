"""How much the Indian format grammar adds to the OCR, on synthetic plates with known text.

Renders single-line Indian plates with a fixed seed (blur, noise, JPEG, perspective,
overhead and infrared variants from training/synth), reads each crop once with the OCR, and decodes the same probabilities
twice: free (arg-max per slot) and with the Indian grammar (Drishti's default decoding).
Reports exact-match rates with Wilson 95% intervals and an exact McNemar test on the
paired results.

    python scripts/benchmark_grammar.py --out docs/results/grammar.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training" / "synth"))

from degrade import degrade_plate  # noqa: E402
from render_plates import TextSampler, _fonts, render  # noqa: E402

from drishti import Drishti, load_config  # noqa: E402
from drishti.formats.grammar import FormatGrammar  # noqa: E402


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = k / n
    d = 1 + z * z / n
    c = p + z * z / (2 * n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact p-value for b vs c discordant pairs."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=1800, help="plates per degradation level")
    ap.add_argument("--levels", default="0.6", help="geometric distortion strengths (training/synth --hard)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="docs/results/grammar.json")
    a = ap.parse_args()

    eng = Drishti(load_config(overrides={"models": {"vehicle_detector": None, "sr_model": None}}))
    free = FormatGrammar.from_pack(None, eng.ocr.alphabet, eng.ocr.pad_char)
    rc = eng.cfg.recognition
    fonts = _fonts()
    rows = []
    for level in [float(x) for x in a.levels.split(",")]:
        rng = np.random.default_rng(a.seed)
        sampler = TextSampler(rng)
        labels, crops = [], []
        for _ in range(a.n):
            label, groups, layout = sampler.sample()
            plate = render(groups, layout, rng, fonts, False, [])
            crops.append(degrade_plate(plate, rng, level, overhead=rng.random() < 0.5, ir=rng.random() < 0.15))
            labels.append(label)
        probs = np.concatenate([eng.ocr(crops[i:i + 64])[0] for i in range(0, len(crops), 64)])
        logps = np.log(probs + 1e-9)
        ok_free = [free.decode(lp, mode="free").text == t for lp, t in zip(logps, labels)]
        ok_gram = [eng.grammar.decode(lp, mode=eng.mode, fallback_nats=rc.auto_fallback_nats).text == t
                   for lp, t in zip(logps, labels)]
        kf, kg = sum(ok_free), sum(ok_gram)
        b = sum(g and not f for f, g in zip(ok_free, ok_gram))  # grammar right, free wrong
        c = sum(f and not g for f, g in zip(ok_free, ok_gram))  # free right, grammar wrong
        rows.append({
            "degradation": level, "plates": a.n,
            "free": {"correct": kf, "rate": round(kf / a.n, 4), "ci95": [round(x, 4) for x in wilson(kf, a.n)]},
            "grammar": {"correct": kg, "rate": round(kg / a.n, 4), "ci95": [round(x, 4) for x in wilson(kg, a.n)]},
            "only_grammar_right": b, "only_free_right": c, "mcnemar_p": float(f"{mcnemar_exact(b, c):.3g}"),
        })
        print(f"degradation {level}: free {kf}/{a.n}  grammar {kg}/{a.n}  (grammar-only {b}, free-only {c})", flush=True)

    out = {
        "what": "exact-match rate of one OCR read per synthetic single-line Indian plate, free vs grammar decoding",
        "command": "python scripts/benchmark_grammar.py " + " ".join(sys.argv[1:]),
        "ocr": str(eng.cfg.models.ocr),
        "seed": a.seed,
        "python": platform.python_version(),
        "results": rows,
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
    print(f"-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
