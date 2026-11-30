"""Privacy helpers: keyed hashing of plate text and redaction of plates in media."""

from __future__ import annotations

import hashlib
import hmac
import os

import cv2
import numpy as np

from .config import expand_path
from .types import BBox


def plate_digest(text: str, key_env: str = "DRISHTI_HMAC_KEY") -> str:
    """HMAC-SHA256 of the normalised plate. Equal plates hash equal, so lookups and
    watchlists still work, but the stored value cannot be reversed without the key."""
    key = os.environ.get(key_env)
    if not key:
        raise RuntimeError(f"privacy.hash_plates is on but {key_env} is not set")
    norm = "".join(ch for ch in text.upper() if ch.isalnum())
    return hmac.new(key.encode(), norm.encode(), hashlib.sha256).hexdigest()


def plate_filter(plate: str | None, privacy_cfg) -> str | None:
    """The value to look a plate up by in the event store: the plate itself, or its keyed
    hash when plates are stored hashed (then wildcards cannot work and are refused)."""
    if not plate or not (privacy_cfg or {}).get("hash_plates"):
        return plate
    if "*" in plate or "%" in plate:
        raise ValueError("wildcard plate searches are not possible when privacy.hash_plates is on")
    return plate_digest(plate, privacy_cfg.get("hmac_key_env", "DRISHTI_HMAC_KEY"))


def apply_retention(store, cfg) -> int:
    """Delete stored events (and their crops) older than privacy.retention_days.
    0 or null keeps everything. Returns the number of events deleted."""
    days = (cfg.get("privacy") or {}).get("retention_days")
    if not days or float(days) <= 0:
        return 0
    crops = (cfg.get("storage") or {}).get("crops_dir")
    return store.purge_older_than(float(days), crops_dir=expand_path(crops) if crops else None)


def blur_region(img: np.ndarray, bbox: BBox, pad: float = 0.15) -> None:
    H, W = img.shape[:2]
    b = bbox.expand(pad, pad).clip(W, H)
    x1, y1, x2, y2 = int(b.x1), int(b.y1), int(b.x2), int(b.y2)
    if x2 - x1 < 2 or y2 - y1 < 2:
        return
    roi = img[y1:y2, x1:x2]
    k = max(3, (min(roi.shape[:2]) // 3) | 1)
    small = cv2.resize(roi, (max(1, roi.shape[1] // 8), max(1, roi.shape[0] // 8)), interpolation=cv2.INTER_LINEAR)
    img[y1:y2, x1:x2] = cv2.GaussianBlur(cv2.resize(small, (roi.shape[1], roi.shape[0]), interpolation=cv2.INTER_NEAREST), (k, k), 0)
