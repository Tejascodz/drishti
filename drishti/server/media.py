"""Upload checks done on the raw bytes, before any decoder sees them.

Images: only JPEG, PNG, WebP and BMP are accepted, and their width and height are read
from the file header so that a small file declaring a huge image (a decompression bomb)
is refused before OpenCV allocates memory for it. Other formats OpenCV can open (TIFF,
OpenEXR, JPEG 2000, PFM, ...) are refused: fewer decoders, less attack surface.

Videos: the container is recognised from its first bytes (MP4/MOV, AVI, Matroska/WebM,
MPEG-TS) and the temporary file gets that extension, whatever the client called it.
Playlists and other text files that FFmpeg would follow to other files or URLs are refused.
"""

from __future__ import annotations

import struct

_JPEG_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def _jpeg_size(d: bytes) -> tuple[int, int] | None:
    i, n = 2, len(d)
    while i + 9 < n:
        if d[i] != 0xFF:
            return None
        marker = d[i + 1]
        if marker == 0xFF:  # fill byte
            i += 1
            continue
        if marker in (0xD8, 0x01) or 0xD0 <= marker <= 0xD7:  # no length field
            i += 2
            continue
        seg = struct.unpack(">H", d[i + 2:i + 4])[0]
        if seg < 2:
            return None
        if marker in _JPEG_SOF:
            h, w = struct.unpack(">HH", d[i + 5:i + 9])
            return w, h
        if marker == 0xD9:
            return None
        i += 2 + seg
    return None


def image_info(data: bytes) -> tuple[str, int, int] | None:
    """(format, width, height) from the header of an accepted image type, else None."""
    if len(data) < 32:
        return None
    if data[:3] == b"\xff\xd8\xff":
        wh = _jpeg_size(data)
        return ("jpeg", *wh) if wh else None
    if data[:8] == b"\x89PNG\r\n\x1a\n" and data[12:16] == b"IHDR":
        w, h = struct.unpack(">II", data[16:24])
        return "png", w, h
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        kind = data[12:16]
        if kind == b"VP8 " and data[23:26] == b"\x9d\x01\x2a":
            w, h = struct.unpack("<HH", data[26:30])
            return "webp", w & 0x3FFF, h & 0x3FFF
        if kind == b"VP8L" and data[20] == 0x2F:
            bits = struct.unpack("<I", data[21:25])[0]
            return "webp", (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
        if kind == b"VP8X":
            w = int.from_bytes(data[24:27], "little") + 1
            h = int.from_bytes(data[27:30], "little") + 1
            return "webp", w, h
        return None
    if data[:2] == b"BM":
        dib = struct.unpack("<I", data[14:18])[0]
        if dib == 12:
            w, h = struct.unpack("<HH", data[18:22])
            return "bmp", w, h
        if dib >= 40:
            w, h = struct.unpack("<ii", data[18:26])
            return "bmp", abs(w), abs(h)
    return None


def video_suffix(head: bytes) -> str | None:
    """File extension for a recognised video container, from the first bytes of the file."""
    if len(head) < 12:
        return None
    if head[4:8] == b"ftyp":
        return ".mp4"
    if head[4:8] in (b"moov", b"mdat", b"wide", b"free", b"skip"):
        return ".mov"
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return ".avi"
    if head[:4] == b"\x1a\x45\xdf\xa3":
        return ".mkv"
    if len(head) > 376 and head[0] == 0x47 and head[188] == 0x47 and head[376] == 0x47:
        return ".ts"
    return None
