# Changelog

All notable changes to this project. Versions follow [Semantic Versioning](https://semver.org).

## [Unreleased]

### Security
- API key checked before the request body is read, on every path except `/healthz` (also
  behind a `--root-path` prefix); constant-time comparison; 20 wrong keys per client per
  minute then `429`. `/metrics` and the new `/v1/status` need the key; `/healthz` only says
  `ok`; `/docs` and `/openapi.json` are off unless `server.docs`.
- `drishti serve` refuses a non-loopback host without `DRISHTI_API_KEY` (`--insecure-no-auth`).
- Request bodies capped while streaming; image type allow-list with header size check
  (a 1 MB PNG declaring 20000x20000 pixels no longer reaches the decoder); video container
  sniffed from its first bytes, playlists refused, FFmpeg limited to the uploaded file.
- Inference runs off the event loop, so a long upload no longer stalls other requests.
- Generic error messages; validated query and watchlist fields; negative `limit` refused
  (SQLite reads it as no limit).
- Hashed-plate mode no longer stores plate text in the event payload, and exact lookups
  of hashed plates work (they never matched before).
- `privacy.retention_days` is enforced, crops included, and only inside `storage.crops_dir`.
- Webhooks and VLM: http(s) only, no redirects, capped responses, no API key over plain
  HTTP to another host; optional HMAC signature on webhook bodies.
- API uploads cannot change a camera's learned bad pixel map; event IDs no longer repeat
  across sessions (a repeat silently replaced an earlier stored event).
- Higher dependency floors (FastAPI, Starlette, python-multipart, OpenCV, Pillow, onnx);
  CI actions pinned to commit SHAs; model downloads HTTPS only.

### Documentation
- README rewritten as the single document: measured results with intervals, a hand-drawn
  architecture diagram, usage, related work and limitations. `docs/RESULTS.md`,
  `docs/TRAINING.md` and `docs/RESEARCH.md` are folded into it.
- Result files in `docs/results/`, each naming the command that produced it; new
  `scripts/benchmark_grammar.py`, `scripts/benchmark_video.py`, `scripts/make_figures.py`
  and `scripts/screenshot_review.py`; `scripts/benchmark_degraded.py --json`.
- `tests/test_readme.py`: README links, images and anchors resolve, the chart matches its
  data, and the headline numbers match the result files.
- Four README images of unknown licence removed; the sample-photo images regenerated with
  the current pipeline.

### Changed
- `drishti eval` reports give image paths relative to the labels file, not absolute paths.
- `scripts/kaggle_train_ocr.sh` leaves the labelling journal (absolute local paths) out of
  the Kaggle upload, and has no default Kaggle user name.

### Added
- `scripts/check_models.py`: validates a detector + OCR pair (loads, shapes, OCR vs its
  plate config, comparison with the public OCR) and runs them together.
- `scripts/review_reads.py`: HTML page to check reads by eye (annotated photo, enlarged
  crop, text, confidence, alternatives).
- `scripts/compare_setups.py`: every public/own detector and OCR combination, plus the
  local VLM, on one labelled set.
- `scripts/make_readme_images.py`: README results image from real photos.
- Optional REST API key (`DRISHTI_API_KEY`), pinned SHA-256 for hub downloads,
  non-root Docker image, GitHub Actions CI, security policy.

### Added (recognition)
- Plates under 90 px wide are read from tight crops only (`ocr.small_plate_px`, `ocr.small_views`).
- Deblocking retry for unreadable plates: 3x upscale + non-local-means denoising.
- The local VLM reads plates the OCR cannot read at all (`vlm.read_unreadable`); answers must be
  valid plates and are capped at Poor confidence for manual review.
- Super-resolution on by default (`realesr-general-x4v3`, release v0.1.0, BSD-3-Clause): restored
  crops are an extra opinion on small or unsure plates, never a replacement. 48 shrunk/compressed
  sample cases: 4 -> 5 read; clean photos unchanged.
- OCR training notebook v3: pre-flight checks (GPU, internet, project version, fonts), unusable labels
  skipped, a green EV validation set, colour/polarity augmentation, a time guard under Kaggle's 12 h
  limit, one retry on a failed run, and the model zipped even if export fails.
- `render_plates.py --schemes`: render only chosen colour schemes (e.g. `ev_private,ev_commercial`).
- `drishti image --debug DIR` and best guesses for unreadable plates.
- The VLM is shown only the characters' band (densest vertical edges), as dark characters on a light
  plate: green EV, black rental and army plates become greyscale negatives.
- Synthetic plates for OCR training add green EV share, separator dots (`KA·53HS·3074`), aftermarket
  emblems and long thin strips; labels stay plain characters.
- `scripts/benchmark_degraded.py`: accuracy on shrunk, JPEG-compressed, blurred copies of labelled
  photos.

### Changed
- The default plate detector is Drishti's YOLO26-s model trained for Indian roads
  (`drishti-yolo26s-in-960`, release v0.1.0, AGPL-3.0); the OCR stays the public CCT-S v2.
  Default crop views add the tight first view this detector needs.
- The OCR never runs on CoreML (it could stall for minutes on Apple silicon).
- `models/drishti.yaml` is a template for your own model files.
- Overlay labels stay inside the frame.
- Model downloads show progress; an interrupted download leaves no partial file.

### Removed
- Plate datasets, third-party sample photos and camera frames from the repository.

## [0.1.0] - 2026-10-24

First release: detection, multi-view slot OCR with Indian format grammar, tracking and
multi-frame fusion, CLI, REST API, event store, watchlist, tolling rules, camera health,
labelling workflow and Kaggle training notebooks.
