<div align="center">

# Drishti

**Number plate recognition for Indian roads, for photos, video files and live camera streams on an ordinary CPU.**

Drishti reads each vehicle's plate once, with a confidence you can act on. Plates it cannot support are reported as unreadable instead of guessed, so a toll lane or a gate can act automatically when Drishti is sure and send the rest to a person.

[![CI](https://github.com/Tejascodz/drishti/actions/workflows/ci.yml/badge.svg)](https://github.com/Tejascodz/drishti/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.12-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Detector model: AGPL-3.0](https://img.shields.io/badge/default%20detector-AGPL--3.0-lightgrey.svg)](#license)

[Overview](#overview) · [Quickstart](#quickstart) · [How it works](#how-it-works) · [Results](#results) · [Usage](#usage) · [Related work](#related-work) · [Limitations](#limitations) · [Reproducing](#reproducing-the-results) · [Security](#security) · [License](#license)

</div>

![Four Indian road photos read by Drishti. Each is annotated with its plate boxes, and under each photo the enlarged plate crop is shown with the text read and its confidence level: TN22DA5047 at 0.98 Good, HR85A0398 at 0.96 Good, GJ02CG3862 at 0.96 Good and DL1CR9541 at 0.95 Average. Small background plates are marked with a question mark because they are too small to read.](docs/images/results.jpg)

<sub>The four sample photos (`scripts/fetch_samples.sh`) read with the default models; drawn by `scripts/make_readme_images.py`. Distant plates marked `?` are reported as unreadable. DL1CR9541 is read at 0.947, shown rounded, which is just below Good (0.95).</sub>

<table>
<tr>
<td align="center" width="33%"><h3>96.1%</h3>plate detection recall<br><sub>public yolo-v9-s-608: 93.6%<br>precision 97.5% vs 96.4%</sub></td>
<td align="center" width="33%"><h3>86.0%</h3>recall on plates under 24 px tall<br><sub>public detector: 79.3%<br>487 plates, 95% CI 82.7–88.8%</sub></td>
<td align="center" width="33%"><h3>+10.9 points</h3>exact reads from the Indian format grammar<br><sub>44.1% → 55.0% on 1,800 synthetic plates<br>198 reads fixed, 1 broken</sub></td>
</tr>
</table>

<sub>Detection: 2,082 validation photos, of which only 37 are Indian (the rest are Roboflow License Plate Recognition v13, mostly Vietnamese), measured on a Kaggle T4 with the trained PyTorch weights; overall recall and precision have no interval because per-plate counts were not kept. On 500 further held-out photos the trained detector is level with the public one (F1 0.980 vs 0.978) and its precision is lower (98.0% vs 98.2%). Reading: synthetic plates, one OCR read each, same OCR both ways. Reading real photos is measured on 4 labelled photos only. Sources: [`docs/results/`](docs/results/).</sub>

## Overview

Global plate readers struggle on Indian roads: state-specific formats, high-security plate fonts, two-line plates on two-wheelers, white, yellow, green and black colour schemes, and cameras that are far away, mounted high or working at night. Drishti pairs a plate detector trained for Indian roads with a public OCR model and keeps the OCR's full probability for every character in every position. With those probabilities it can search for the most probable plate that is actually valid in India, combine several crops of the same plate and several video frames, and report how much the evidence agrees.

- **Format-aware decoding.** An exact search for the most probable valid Indian registration mark: real state codes (including TS→TG, OR→OD, UA→UK), series letters without I or O, Delhi's short RTO codes, Bharat, vintage, temporary, armed-forces and diplomatic layouts.
- **Several opinions, fused only when they agree.** Crop views, super-resolved copies, enhanced rescue copies and video frames are averaged at the probability level only if they agree on the plate's layout, so one bad view cannot outvote the rest.
- **Confidence you can act on.** Every read has a confidence and a level (Good, Average, Poor). Tolling is automatic only above 0.95; rescued and model-checked reads are capped below that. A logistic calibration can be fitted on your own labelled frames.
- **Video and camera operations.** Tracking, one event per vehicle, lane zones and trigger lines, de-duplication across overlapping cameras, bad pixel correction and camera health alerts.
- **Local by default.** ONNX Runtime on CPU, with presets for NVIDIA (TensorRT), Apple silicon and small edge boxes. Nothing leaves the machine unless you configure a webhook or a remote model endpoint.

Ships as a command line tool (`drishti`), a Python library, a REST API server with a Docker image, and Kaggle notebooks to train the detector and the OCR.

## Quickstart

Python 3.10 or newer.

```bash
git clone https://github.com/Tejascodz/drishti.git && cd drishti && pip install -e ".[server,track]"
```

Use a virtual environment (`python -m venv .venv && source .venv/bin/activate`) if your system Python refuses packages.

Download the default models (161 MB, each checked against a pinned SHA-256) and four labelled sample photos, then read them:

```bash
drishti models pull
bash scripts/fetch_samples.sh samples
drishti image samples --save-vis out
```

Expected output (timings depend on the machine; annotated copies go to `out/`):

```console
in_dl_dashcam.png: 1 plate found  [1104 ms]
  1. DL1CR9541    confidence 0.95 (Average)
in_gj_street.jpg: 2 plates found  [1960 ms]
  1. unreadable   (too small to read, 37 px wide)  best guess: OJ1IIDIJI1 (very unsure, check by eye)
  2. GJ02CG3862   confidence 0.96 (Good)
in_hr_traffic.jpg: 2 plates found  [1678 ms]
  1. HP839617     confidence 0.81 (Average)  (read after zoom / contrast / brightness retry)
  2. HR85A0398    confidence 0.96 (Good)
in_tn_highway.jpg: 2 plates found  [1509 ms]
  1. unreadable   (too small to read, 64 px wide)  best guess: IN124B, TN124682, TN124692 (very unsure, check by eye)
  2. TN22DA5047   confidence 0.98 (Good)
```

Best guesses for unreadable plates are printed for a person to check; they are never reported as readings. To score the reads against the labels:

```console
$ drishti eval samples/labels.csv
{
  "images": 4,
  "gt_plates": 5,
  "recognition_rate": 1.0,
  "precision": 1.0,
  "char_accuracy": 1.0,
  "abstained": 2,
  "mean_conf_correct": 0.9311,
  ...
}
```

## How it works

![Flow of one plate through Drishti. Row one: input, bad pixel correction, plate detector, then for video a lane zone and tracker, then crop views. Row two, right to left: slot OCR, format grammar, view fusion, confidence and rescue. Row three: multi-frame fusion for video, an optional local vision-language model check, the result with its confidence level, the toll decision and the outputs.](docs/images/architecture.svg)

**Bad pixel correction** (`drishti/imaging.py`). A pixel brighter or darker than every neighbour by more than 40 grey levels, in a 3×3 or 5×5 ring, is replaced by the median of its neighbourhood. Character strokes are never isolated, so they survive. In video, pixels that are flagged in most frames, or that never change while their neighbourhood does, form a per-camera map that is saved and reused. On a 30 px tall plate a single hot pixel can turn a 0 into an 8.

**Plate detector** (`drishti/detect/plate.py`). YOLO26-s at 960 px input, trained on Indian and Roboflow photos (`training/kaggle/`). YOLOv9 end-to-end and raw Ultralytics heads are also supported and recognised from the ONNX output shape. Frames 3,360 px or wider are also read in overlapping tiles so distant plates keep their pixels.

**Crop views** (`drishti/geometry.py`). Each plate is cut at four paddings, or three tight ones when it is under 90 px wide (wide paddings shrink small characters further), deskewed when the detector gives no corners, and stitched into one line when it may be a two-line plate. Plates under 24 px tall also get 4× super-resolved copies (Real-ESRGAN). Super-resolution can invent strokes, so its copies are extra opinions, never replacements.

**Slot OCR and format grammar** (`drishti/ocr/slot_ocr.py`, `drishti/formats/`). The OCR (fast-plate-ocr CCT-S v2) returns a probability for every character in each of its 10 slots. The grammar then searches for the most probable sequence that is a valid plate under the active region pack, so `GJO2CG3862` becomes `GJ02CG3862`. In `auto` mode a plate that fits no Indian layout falls back to free decoding instead of being forced into one. Region packs are YAML files; a Brazil pack ships as an example.

**Fusion and confidence** (`drishti/fusion.py`). Views whose decoded strings have the same length and are within a small edit distance of the weighted vote are averaged in log-probability space and decoded once more. Confidence is the fused string probability × (0.5 + 0.5 × agreement), or a logistic model fitted with `drishti calibrate`. Below 0.10 the text is withheld and the plate is reported as unreadable.

**Rescue** (`drishti/imaging.py`). Plates below 0.80, or unreadable, get a second look through deblocked, zoomed, contrast-enhanced, gamma-corrected, best-channel grey and super-resolved copies, fused with the original views by the same rule. A rescued read is capped at 0.94, below the automatic-tolling threshold.

**Video** (`drishti/track.py`, `drishti/pipeline.py`). ByteTrack-style tracking with buffered IoU keeps small, fast plates on one track. Each track keeps the reads of its 8 best frames by image quality (size, sharpness, contrast, exposure) and its 8 best crops, which are aligned with ECC and averaged into restored images that are read as well. A vehicle produces one stored event when it crosses the trigger line or when its track ends; a provisional event can be emitted earlier once a track is above 0.92, and a later change of read is published as a correction.

**Local model check** (`drishti/ocr/vlm.py`, optional, off by default). A local vision-language model in Ollama re-reads plates below 0.60. Its answer counts only if it is a valid plate and one of the OCR's candidates or one edit from the top read. Plates the OCR cannot read at all may be read by the model alone, but only as a valid plate and at Poor confidence.

**Toll decision** (`drishti/tolling.py`). Automatic only above 0.95; everything else goes to manual review with a reason. Plates narrower than the 100 px guideline and repeats from overlapping cameras are flagged.

## Results

![Dot plot comparing Drishti with its baselines. Plate detection recall: public detector 93.6%, Drishti 96.1%. Precision: 96.4% and 97.5%. Recall on plates under 24 px tall: 79.3% and 86.0%, with non-overlapping 95% intervals. Exact reads of synthetic plates: 44.1% without the grammar and 55.0% with it, also with non-overlapping 95% intervals.](docs/images/results.svg)

**Setup.** Detection was measured once, at the end of the training run that produced release v0.1.0 (Kaggle T4, IoU ≥ 0.5, score ≥ 0.30). Everything else was measured on a 2-core Intel Xeon at 2.30 GHz with 7 GB of RAM, CPU only, one run each, with the default configuration. Intervals are 95% Wilson intervals, given wherever per-item counts were recorded.

| Measurement | Data | Baseline | Drishti |
|---|---|---|---|
| Plate detection recall | 2,082 validation photos | 93.6% (public yolo-v9-s-608) | **96.1%** |
| Plate detection precision | same | 96.4% | **97.5%** |
| Recall, plates under 24 px tall | 487 plates in those photos | 79.3% (75.4–82.6) | **86.0% (82.7–88.8)** |
| Plate detection F1 | 500 further held-out photos | 0.978 | 0.980 |
| Recall, plates under 24 px tall | 84 plates in those photos | 91.7% (83.8–95.9) | 92.9% (85.3–96.7) |
| Exact reads, one OCR read per plate | 1,800 synthetic single-line plates | 44.1% (41.8–46.4), no grammar | **55.0% (52.7–57.3)** |
| Labelled plates read | 4 sample photos, 5 plates | | 5 of 5 (56.6–100), precision 100% |

The grammar fixed 198 synthetic reads and broke 1 (exact McNemar test p < 10⁻⁵⁰). On the 500 extra photos the two detectors differ by one small plate, which is not a meaningful difference.

**Small, compressed plates.** The sample photos shrunk until the plate is 70, 55 or 45 px wide, saved as JPEG at quality 60 and 30, with and without blur (16 cases per width). The detector finds the plate every time; reading is what fails.

| Plate width | Read exactly | Mean confidence when right |
|---|---|---|
| 70 px | 5 of 16 (31%, 14–56) | 0.72 |
| 55 px | 0 of 16 | |
| 45 px | 0 of 16 | |

**Video.** Each sample photo turned into a 60-frame clip that starts wide, with the plate tiny, and closes in under blur, noise and JPEG artefacts (`scripts/benchmark_video.py`). Four clips are a smoke test, not a benchmark.

| Plate | Single frames read correctly | Track-level read |
|---|---|---|
| GJ02CG3862 | 7 of 36 frames with a read | correct, 0.54 (Poor: manual review) |
| TN22DA5047 | 12 of 20 | correct, 0.92 (Average) |
| DL1CR9541 | 26 of 29 | correct, 0.99 (Good) |
| HR85A0398 | 4 of 30 | correct, 0.55 (Poor: manual review) |

**Speed** (same 2-core CPU). Plate detector 441 ms on a 1080p frame, OCR 21 ms per crop view, 551 ms for a whole synthetic 1080p frame with one plate (`drishti bench`). The sample photos take 1.5 s each at the median, because each has several plates and some go through the rescue views and super-resolution.

**What did not work, and is not used.**

- An extra edge-enhanced OCR view gave no gain and made one wrong clip read more confident; it is off (`imaging.edge_enhance`). Bad pixel correction is on: on 6 photos with about 2% of plate pixels made defective it raised correct reads from 2 to 4, with clean photos unchanged.
- Crop views tuned on synthetic clips misread a real night-infrared plate (5 of 6 real photos instead of 6 of 6); the default uses tight and wide views together.
- Replacing crops with super-resolved ones made a 54 px plate worse; as an extra opinion, super-resolution raised the 48 degraded cases from 4 to 5 read.
- Test-time augmentation (9 to 75 shifted and scaled copies of one photo) gave no gain, nor did Lanczos upscaling with sharpening, contrast enhancement alone or denoising before upscaling.
- The first fine-tuned OCR read the same 4 of 4 sample plates at a mean confidence of 0.65 instead of 0.95, which would send every plate to manual review. A fine-tune on synthetic green EV plates raised synthetic green accuracy from 27% to 65% but read real photos worse. Neither is used; the public OCR is the default.

Raw numbers and their commands: [`docs/results/`](docs/results/).

## Usage

### Command line

| Command | Purpose |
|---|---|
| `drishti image PATH... [--save-vis DIR] [--json] [--debug DIR]` | Read plates in photos or folders; `--debug` saves every crop the OCR reads |
| `drishti video SOURCE [--save-vis out.mp4] [--out events.jsonl] [--store]` | A file, RTSP or HTTP stream, or webcam index; one event per vehicle |
| `drishti toll PHOTO` | Automatic or manual-review decision for the main plate |
| `drishti zones SOURCE --out zones.jpg` | A frame with a 0–1 grid, for drawing a lane polygon and trigger line |
| `drishti eval labels.csv [--report eval.json]` | Recognition rate, precision, character accuracy, confidence gap, latency |
| `drishti calibrate eval.json` | Fit the confidence model on an evaluation report |
| `drishti label PATH... --out DIR` | Label plates with the OCR and a local model; disagreements go to an offline review page |
| `drishti watch add\|remove\|list PLATE` | Watchlist with confusion-aware matching (`O`≈`0`, `1`≈`I`) |
| `drishti events [--plate 'KA05*']` | Query stored events |
| `drishti serve [--host --port]` | REST API |
| `drishti bench` | Detector, OCR and full-image latency on this machine |
| `drishti vlm-check` | Whether the local vision-language model is reachable and installed |
| `drishti models pull\|list` | Download or list models |

Common options: `--config FILE` (repeatable; later files win), `--region india|brazil|generic|pack.yaml`, `--providers auto|cpu|cuda|tensorrt|coreml|openvino`, `--no-vehicles`, `--vlm`.

Labelled CSVs have the columns `image_path,plate_text`, with paths relative to the CSV and several plates in one photo separated by `|`. To check reads by eye, `scripts/review_reads.py` builds a page with each photo, its annotated copy and every plate enlarged:

![Review page for one photo: the original next to Drishti's output, and two plate crops. HP839617, 75 px wide, read at 0.81 Average after the rescue views, and HR85A0398, 108 px wide, read at 0.96 Good, each listed with other guesses and marked as matching its label.](docs/images/review_page_two_plates.jpg)

<details>
<summary>Another review example</summary>

![Review page for a dashcam photo: the original next to Drishti's output and the plate crop, read as DL1CR9541 at 0.95 Average, 118 px wide, matching its label.](docs/images/review_page.jpg)

</details>

### Python

```python
from drishti import Drishti, load_config

eng = Drishti(load_config())
for plate in eng.recognize("samples/in_hr_traffic.jpg"):
    r = plate.read
    print(r.text, round(r.confidence, 2), r.level, [t for t, _ in r.alternatives[:3]])
# HP839617 0.81 Average ['HP839617', 'HP839612', 'HP839517']
# HR85A0398 0.96 Good ['HR85A0398', 'HR95A0398', 'HR85A0399']

print(eng.toll("samples/in_hr_traffic.jpg"))
# {'action': 'auto', 'vrn': 'HR85A0398', 'plate': 'HR85A0398', 'confidence': 0.9589, 'level': 'Good', 'reasons': []}

events = eng.process_video("clip.mp4", on_event=lambda e: print(e.text, e.confidence, e.level))
```

### REST API

```bash
export DRISHTI_API_KEY=$(python -c 'import secrets; print(secrets.token_urlsafe(32))')
drishti serve --host 0.0.0.0 --port 8000
curl -H "X-API-Key: $DRISHTI_API_KEY" -F file=@samples/in_hr_traffic.jpg http://localhost:8000/v1/recognize
```

Each plate in the response looks like this (shortened):

```json
{"bbox": [547, 736, 655, 772], "plate": {"text": "HR85A0398", "confidence": 0.9589, "confidence_level": "Good",
 "alternatives": [{"text": "HR85A0398", "confidence": 0.9589}, {"text": "HR95A0398", "confidence": 0.0058}], "rescued": false}}
```

| Method | Path | Description |
|---|---|---|
| POST | `/v1/recognize` | Photo → plates (`?annotate=true` adds an annotated JPEG) |
| POST | `/v1/toll` | Photo → automatic or manual-review decision |
| POST | `/v1/recognize/video` | Video → one event per vehicle (`?persist=true` stores them) |
| GET | `/v1/events` | Stored events: `?plate=KA05*&camera=&since=&limit=` |
| GET, POST, DELETE | `/v1/watchlist` | Manage the watchlist |
| GET | `/v1/status` | Models and execution providers |
| GET | `/metrics` | Prometheus metrics |
| GET | `/healthz` | Liveness only, no key needed |

Every route except `/healthz` needs `X-API-Key: <key>` or `Authorization: Bearer <key>` when `DRISHTI_API_KEY` is set, and `drishti serve` refuses to listen beyond localhost without it. Images must be JPEG, PNG, WebP or BMP up to 25 MB and 50 megapixels; videos MP4, MOV, AVI, MKV/WebM or MPEG-TS up to 512 MB.

Docker (CPU, non-root, models included, data in a volume):

```bash
docker build -t drishti .
docker run -p 8000:8000 -e DRISHTI_API_KEY -v drishti-data:/data drishti
```

### Configuration

Defaults live in [`drishti/default.yaml`](drishti/default.yaml), with every key documented. Override them with `--config FILE` (repeatable, later files win) or environment variables such as `DRISHTI__VIDEO__MAX_AGE=45`.

| Preset | For |
|---|---|
| `configs/toll-booth.yaml` | One lane, overhead camera, lane polygon and trigger line |
| `configs/highway-mlff.yaml` | Barrier-free gantries: fast vehicles, few frames per plate |
| `configs/edge-cpu.yaml` | Raspberry Pi 5, NUC, older laptops: smaller models, fewer views |
| `configs/gpu-server.yaml` | NVIDIA with TensorRT FP16 (`pip install -e ".[gpu]"`) |
| `configs/apple-silicon.yaml` | Detector on CoreML; the OCR stays on CPU |
| `models/drishti.yaml` | Template for your own detector and OCR files |

<details>
<summary>Main configuration keys</summary>

| Key | Default | Meaning |
|---|---|---|
| `models.plate_detector` | `drishti-yolo26s-in-960` | Hub name or ONNX path; `yolo-v9-s-608-license-plate-end2end` is the MIT alternative |
| `models.ocr` | `cct-s-v2-global-model` | Slot OCR (fast-plate-ocr compatible) |
| `models.sr_model` | `realesr-general-x4v3` | Super-resolution for small plates; `null` turns it off |
| `models.vehicle_detector` | `rf-detr-nano-384-coco` | Vehicle type and colour; `null` turns it off |
| `detection.plate_conf` | 0.30 | Minimum detector score |
| `ocr.small_plate_px` | 90 | Below this width only tight crop views are read |
| `ocr.rescue_below` / `ocr.rescue_max_confidence` | 0.80 / 0.94 | When rescue views run, and the cap on what they return |
| `recognition.region` | `india` | Format pack: `india`, `brazil`, `generic` or a YAML path |
| `recognition.calibration` | `null` | JSON from `drishti calibrate` |
| `recognition.abstain_below` | 0.10 | Withhold the text below this confidence |
| `tolling.levels` | Good 0.95, Average 0.80 | Confidence bands |
| `tolling.auto_min` | 0.95 | Automatic transactions only above this |
| `imaging.bad_pixel` | on | Bad pixel correction |
| `video.top_k_frames` | 8 | Frames and crops kept per track for fusion |
| `zones.roi`, `zones.trigger_line` | `null` | Lane polygon and trigger line |
| `vlm.enabled` | false | Local model check (Ollama, `qwen3-vl:2b`) |
| `privacy.hash_plates` | false | Store HMAC-SHA256 hashes instead of plate text |
| `privacy.retention_days` | 30 | Delete stored events and crops older than this |
| `server.max_image_mb` / `server.max_video_mb` | 25 / 512 | Upload limits |

</details>

<details>
<summary>Toll plazas and barrier-free gantries</summary>

A camera above a lane, looking down at the front plates of approaching vehicles:

```bash
drishti zones rtsp://cam/lane3 --out zones.jpg       # pick the lane polygon and trigger line off the grid
drishti --config configs/toll-booth.yaml video rtsp://cam/lane3 --camera lane-3 --store
```

Plates outside the lane polygon are ignored. When a plate crosses the trigger line in the configured direction, the event is emitted at once from every frame seen so far; if later frames change the read, a correction event (`corrects: <event_id>`) follows. `configs/highway-mlff.yaml` is tuned for barrier-free gantries.

How Drishti maps to the Indian MLFF ANPR camera specification (IHMCL):

| Requirement | Drishti |
|---|---|
| Confidence level on every read | Good / Average / Poor on every read and event |
| Camera-only transaction above 95% confidence | `drishti toll`, `engine.toll()`: automatic only above `tolling.auto_min` (0.95) |
| Bad pixel correction | Per-frame outlier correction and a learned per-camera map (`imaging.bad_pixel`) |
| Edge enhancement | Optional extra OCR view (`imaging.edge_enhance`), off by default |
| Plate pixel density (100–150 px wide) | `plate_width_px` on every event; narrower plates are flagged |
| Lane reconfiguration in software | `zones`: polygon, trigger line, direction |
| Overlapping cameras, no duplicates | `dedupe`: the same plate from another camera within a window is marked `duplicate_of` |
| Maintenance | Camera health alerts: dark, overexposed, soft, blocked, frozen, moved, sensor defects |

Thresholds mean something only after calibration on labelled frames from the lane camera: `drishti eval labels.csv --report eval.json`, then `drishti calibrate eval.json`.

</details>

<details>
<summary>Training your own detector and OCR</summary>

Labelling runs on your machine with a local vision model in Ollama; training runs on Kaggle's free T4 GPUs.

1. **Label real plates.** `ollama pull qwen3-vl:2b`, then `drishti label photos/ --out data/ocr_real`. The OCR and the vision model read every plate independently; agreements are accepted, disagreements go to `data/ocr_real/review.html`, where Enter accepts, typing corrects and Esc marks a plate unreadable. Folders of ready-cut plates use `--crops`.
2. **Train.** Upload the project and the labelled folder as private Kaggle datasets, or run `bash scripts/kaggle_train_ocr.sh <kaggle-username> data/ocr_real`, which uploads both and starts the OCR notebook. Run `training/kaggle/drishti_detector_kaggle.ipynb` and `training/kaggle/drishti_ocr_kaggle.ipynb` with GPU T4 and internet on, using *Save & Run All (Commit)*. Both notebooks score the current and the new model on the same validation set. The OCR notebook renders synthetic Indian plates (`training/synth/render_plates.py`: HSRP layouts, colour schemes, two-line plates, overhead geometry, infrared), splits real crops by plate number, and validates on real, hard synthetic and green EV plates.
3. **Compare before switching.** `python scripts/check_models.py --detector models/my_detector.onnx --ocr models/my_ocr.onnx --ocr-config models/my_ocr_plate_config.yaml` checks shapes and configs and runs both together; `python scripts/compare_setups.py samples/labels.csv --ocr ...` scores every detector and OCR combination on one labelled set. Point a copy of `models/drishti.yaml` at whichever wins.

Rules that matter more than the model: split by plate, not by image, so frames of one car never sit on both sides; validate on real plates; crop training plates the way inference crops them. Keep a labelled set from your own camera that is never trained on, and calibrate on it.

</details>

## Related work

| Project | What it is | How Drishti differs |
|---|---|---|
| [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) and [fast-alpr](https://github.com/ankandrew/fast-alpr) | Slot-based plate OCR models for many countries, and a detector-plus-OCR pipeline (MIT) | Drishti uses fast-plate-ocr's CCT-S v2 model and keeps its per-slot probabilities, which the Indian grammar, multi-view fusion and video fusion need |
| [open-image-models](https://github.com/ankandrew/open-image-models) | YOLOv9 plate detectors (MIT) | The MIT-licensed alternative detector in Drishti; the default is a YOLO26-s trained on Indian roads |
| [Indian Licence Plate Dataset in the wild](https://arxiv.org/abs/2111.06054) | An Indian plate dataset paper with a segmentation detector and an LPRNet OCR; the data is not public | Drishti ships trained models and a full pipeline; its sample photos come from that project's demo folder |
| [Open-LPR](https://github.com/faisalthaheem/open-lpr) | A plate reader built on the Qwen3-VL vision-language model | Drishti uses a vision-language model only as an optional check, limited to valid plates and capped confidences |
| [PaddleOCR](https://pypi.org/project/paddleocr/) | General-purpose text detection and recognition | General text, no plate formats; Drishti's decoding works on per-slot probabilities |
| [MF-LPR²](https://arxiv.org/abs/2508.14797v1) and the [ICPR 2026 low-resolution plate competition](https://arxiv.org/pdf/2604.22506) | Research on reading low-resolution plates from several frames | Drishti applies the shared ideas, multi-frame fusion and layout constraints, in a CPU pipeline. It has not been evaluated on that competition's data |

## Limitations

- **Small evidence for reading real photos.** Detection is validated on 2,082 photos, but only 37 are Indian. Reading is checked on 4 labelled sample photos, 48 degraded copies of them, 4 synthetic clips and 1,800 synthetic plates. Run `drishti eval` on labelled frames from your own camera before relying on the numbers above.
- **Green EV plates** with dotted separators or emblems (for example KA·53HS·3074) are not read by the public OCR. A synthetic-only fine-tune did not help on real photos; real labelled green plates are needed.
- **Plates under about 60 px wide** are at the information limit. At 55 px and below, none of the degraded sample plates were read.
- **Small two-line plates** (two-wheelers at a distance) are the weakest case.
- **No corner (keypoint) detector** ships, so perspective is corrected by deskewing. `training/detector/` can train a YOLO26-pose corner model given 4-corner labels.
- **Confidence is not calibrated** for your camera until `drishti calibrate` has been run on your labelled data.
- **CPU speed.** About 0.5 to 1.5 s per photo on 2 CPU cores. No GPU, TensorRT or CoreML timings are published here.
- **The API speaks plain HTTP** and does not time out half-open connections; put it behind a TLS reverse proxy outside a trusted network.

## Reproducing the results

Every number above is in [`docs/results/`](docs/results/), and each file names the command that produced it.

```bash
bash scripts/fetch_samples.sh samples
drishti eval samples/labels.csv --report eval.json                         # docs/results/samples_eval.json
python scripts/benchmark_grammar.py --out docs/results/grammar.json         # 1,800 synthetic plates
python scripts/benchmark_degraded.py samples/labels.csv --json docs/results/degraded.json
python scripts/benchmark_video.py samples/labels.csv --json docs/results/video.json
drishti bench --runs 30                                                     # docs/results/latency.json
```

Detection results (`docs/results/detector.json`) come from `training/kaggle/drishti_detector_kaggle.ipynb`, which needs the Kaggle datasets it names. The design checks in `docs/results/ablations.json` were run before the result files existed and record where their numbers were first written down.

Figures:

```bash
python scripts/make_figures.py                                              # docs/images/results.svg
python scripts/make_readme_images.py samples --count 4 --out docs/images    # docs/images/results.jpg
python scripts/review_reads.py samples --labels samples/labels.csv --out review
python scripts/screenshot_review.py review --pick in_hr_traffic.jpg=review_page_two_plates.jpg \
    --pick in_dl_dashcam.png=review_page.jpg --out docs/images             # needs Playwright
```

`docs/images/architecture.svg` is drawn by hand from the code; the component descriptions in [How it works](#how-it-works) name the file behind each box.

## Development

```bash
pip install -e ".[server,track,dev]"
ruff check drishti scripts tests training
pytest
```

CI runs lint and the tests on Python 3.10 and 3.12 for every push and pull request. `tests/test_readme.py` checks that every link, image and anchor in this README resolves and that the results chart matches its data. See [`CONTRIBUTING.md`](CONTRIBUTING.md) and [`CHANGELOG.md`](CHANGELOG.md).

```
drishti/            library: pipeline.py, fusion.py, track.py, imaging.py, geometry.py, tolling.py, health.py
  detect/           plate and vehicle detectors (ONNX)
  ocr/              slot OCR, local vision-language model client
  formats/          format grammar and region packs (india, brazil)
  server/           REST API
configs/            deployment presets
models/             template config for your own models (weights are not committed)
scripts/            benchmarks, figures, review pages, model checks, sample download
training/           synthetic plates, detector and OCR recipes, Kaggle notebooks
docs/               README images and result files
tests/              pytest suite
```

## Security

The API refuses to listen beyond localhost without `DRISHTI_API_KEY`. The key is checked before a request body is read, and clients that send wrong keys repeatedly are blocked for a minute. Uploads are limited by size, format and decoded pixel count, and errors return no internal details. Model downloads are HTTPS only and checked against pinned SHA-256 digests. Plates can be stored as keyed hashes, old events and crops are deleted after `privacy.retention_days`, webhooks can be signed, and outbound requests never follow redirects. `tests/test_security.py` exercises these defences.

Deployment guidance and how to report a vulnerability privately: [`SECURITY.md`](SECURITY.md). Plate numbers are personal data in many jurisdictions; use ANPR only where you are permitted to.

## License

Drishti's code is released under the [MIT License](LICENSE).

Models downloaded at run time keep their own licences. The default plate detector (`drishti-yolo26s-in-960`, from this repository's [releases](https://github.com/Tejascodz/drishti/releases)) was trained with Ultralytics YOLO26 and is **AGPL-3.0**. A closed product needs an Ultralytics enterprise licence or the MIT-licensed `yolo-v9-s-608-license-plate-end2end` (`models.plate_detector`). fast-plate-ocr and open-image-models models are MIT, RF-DETR is Apache-2.0, and the super-resolution model (Real-ESRGAN realesr-general-x4v3, converted by `training/sr/export_realesrgan.py`) is BSD-3-Clause, © Xintao Wang.

Training data: Indian licence plates (Kaggle, CC0) and Roboflow License Plate Recognition v13 (CC BY 4.0). The sample photos are the demo images of [Indian_LPR](https://github.com/sanchit2843/Indian_LPR), downloaded by `scripts/fetch_samples.sh`.
