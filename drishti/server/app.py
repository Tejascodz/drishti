"""REST API (FastAPI).

    POST   /v1/recognize          multipart image -> plates (optionally annotated JPEG, base64)
    POST   /v1/toll               multipart image -> transaction decision
    POST   /v1/recognize/video    multipart video -> fused plate events
    GET    /v1/events             stored events (?plate=KA05*&camera=&since=&limit=)
    GET    /v1/watchlist          list
    POST   /v1/watchlist          {"plate": "...", "reason": "...", "level": "alert"}
    DELETE /v1/watchlist/{plate}
    GET    /v1/status             models and execution providers
    GET    /metrics               Prometheus text format
    GET    /healthz               liveness only: {"status": "ok"}

Set DRISHTI_API_KEY to require `X-API-Key: <key>` (or `Authorization: Bearer <key>`) on
every path except /healthz. The key is checked before the request body is read, request bodies
are capped while they arrive, and clients that send wrong keys repeatedly get 429.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import logging
import os
import tempfile
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Literal

import cv2
import numpy as np

try:
    from fastapi import Depends, FastAPI, File, Header, HTTPException, Path, Query, UploadFile
    from fastapi.responses import PlainTextResponse
    from pydantic import BaseModel, Field
    from starlette.concurrency import run_in_threadpool
except ImportError as exc:  # pragma: no cover
    raise ImportError("pip install 'drishti-anpr[server]'") from exc

from ..config import load_config
from ..netsafe import check_url
from ..pipeline import Drishti
from ..privacy import apply_retention, plate_filter
from ..store import EventStore
from ..watchlist import WatchEntry, Watchlist
from .media import image_info, video_suffix

log = logging.getLogger("drishti.server")

API_KEY_ENV = "DRISHTI_API_KEY"
_MB = 1024 * 1024
_FORM_OVERHEAD = 64 * 1024  # multipart boundaries and headers on top of the file itself
_SMALL_BODY = 64 * 1024  # JSON bodies (watchlist)
_CAMERA_RE = r"^[A-Za-z0-9._-]{1,64}$"
_PLATE_RE = r"^[A-Za-z0-9 -]{1,20}$"
_SECURITY_HEADERS = [
    (b"x-content-type-options", b"nosniff"),
    (b"cache-control", b"no-store"),
    (b"referrer-policy", b"no-referrer"),
    (b"x-frame-options", b"DENY"),
]


class WatchIn(BaseModel):
    plate: str = Field(pattern=_PLATE_RE)
    reason: str = Field("", max_length=200)
    level: Literal["alert", "info", "allow"] = "alert"


class _Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.requests = 0
        self.plates = 0
        self.errors = 0
        self.latency_sum = 0.0
        self.buckets = {0.05: 0, 0.1: 0, 0.25: 0, 0.5: 0, 1.0: 0, 2.5: 0, float("inf"): 0}

    def observe(self, seconds: float, plates: int) -> None:
        with self.lock:
            self.requests += 1
            self.plates += plates
            self.latency_sum += seconds
            for b in self.buckets:
                if seconds <= b:
                    self.buckets[b] += 1

    def error(self) -> None:
        with self.lock:
            self.errors += 1

    def render(self) -> str:
        with self.lock:
            lines = [
                "# TYPE drishti_requests_total counter", f"drishti_requests_total {self.requests}",
                "# TYPE drishti_plates_total counter", f"drishti_plates_total {self.plates}",
                "# TYPE drishti_errors_total counter", f"drishti_errors_total {self.errors}",
                "# TYPE drishti_recognize_seconds histogram",
            ]
            for b, c in self.buckets.items():
                le = "+Inf" if b == float("inf") else str(b)
                lines.append(f'drishti_recognize_seconds_bucket{{le="{le}"}} {c}')
            lines += [f"drishti_recognize_seconds_sum {self.latency_sum:.6f}", f"drishti_recognize_seconds_count {self.requests}"]
        return "\n".join(lines) + "\n"


def _digest(value: bytes) -> bytes:
    return hashlib.sha256(value).digest()


def key_matches(given: str | bytes | None, api_key: str) -> bool:
    """Constant-time comparison that also hides the key's length."""
    if isinstance(given, str):
        given = given.encode("utf-8", "surrogateescape")
    return hmac.compare_digest(_digest(given or b""), _digest(api_key.encode()))


def _key_from_headers(headers: list[tuple[bytes, bytes]]) -> bytes:
    """First X-API-Key, else a Bearer token, as FastAPI's Header() would read them."""
    x_key, auth = None, None
    for k, v in headers:
        k = k.lower()
        if k == b"x-api-key" and x_key is None:
            x_key = v
        elif k == b"authorization" and auth is None:
            auth = v
    x_key, auth = x_key or b"", auth or b""
    if x_key:
        return x_key
    if auth[:7].lower() == b"bearer ":
        return auth[7:].strip()
    return b""


def _app_path(scope) -> str:
    """Request path without the deployment prefix (uvicorn --root-path), as routing sees it."""
    path, root = scope.get("path", ""), scope.get("root_path", "")
    if root and path.startswith(root):
        path = path[len(root):] or "/"
    return path


class _Guard:
    """ASGI middleware in front of FastAPI. Runs before any request body is parsed:
    API key check on every path except an explicit public list, with a failed-attempt
    limit per client address; body size cap (by Content-Length and while streaming);
    hardening headers on every response."""

    def __init__(self, app, api_key: str | None, limits: dict[str, int], max_failures: int, window_s: float = 60.0,
                 public: frozenset = frozenset({"/healthz"})):
        self.app = app
        self.api_key = api_key or None
        self.limits = limits
        self.public = public  # every other path needs the key, including ones that do not exist
        self.max_failures = max(1, int(max_failures))
        self.window_s = window_s
        self._fails: dict[str, deque] = {}
        self._lock = threading.Lock()

    def _limit_for(self, path: str) -> int:
        return self.limits.get(path, _SMALL_BODY)

    def _blocked(self, client: str, now: float) -> bool:
        with self._lock:
            q = self._fails.get(client)
            if not q:
                return False
            while q and now - q[0] > self.window_s:
                q.popleft()
            if not q:
                del self._fails[client]
                return False
            return len(q) >= self.max_failures

    def _failed(self, client: str, now: float) -> None:
        with self._lock:
            if len(self._fails) > 10000:  # many addresses: drop the ones with only old failures
                for c in [c for c, q in self._fails.items() if not q or now - q[-1] > self.window_s]:
                    del self._fails[c]
            self._fails.setdefault(client, deque(maxlen=self.max_failures * 2)).append(now)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def send_hardened(msg):
            if msg["type"] == "http.response.start":
                msg = dict(msg)
                msg["headers"] = list(msg.get("headers", [])) + _SECURITY_HEADERS
            await send(msg)

        path = _app_path(scope)
        if self.api_key and path not in self.public:
            client = (scope.get("client") or ("unknown", 0))[0]
            now = time.monotonic()
            if self._blocked(client, now):
                return await _reply(send_hardened, 429, "too many wrong API keys; try again in a minute")
            if not key_matches(_key_from_headers(scope.get("headers", [])), self.api_key):
                self._failed(client, now)
                return await _reply(send_hardened, 401, "missing or wrong API key", [(b"www-authenticate", b"Bearer")])

        limit = self._limit_for(path)
        for k, v in scope.get("headers", []):
            if k.lower() == b"content-length":
                try:
                    declared = int(v)
                except ValueError:
                    return await _reply(send_hardened, 400, "bad Content-Length")
                if declared > limit:
                    return await _reply(send_hardened, 413, "request body too large")

        state = {"received": 0, "exceeded": False, "started": False}

        async def capped_receive():
            msg = await receive()
            if msg["type"] == "http.request":
                state["received"] += len(msg.get("body", b""))
                if state["received"] > limit:
                    state["exceeded"] = True
                    return {"type": "http.disconnect"}
            return msg

        async def capped_send(msg):
            if state["exceeded"]:
                if not state["started"]:
                    state["started"] = True
                    await _reply(send_hardened, 413, "request body too large")
                return
            if msg["type"] == "http.response.start":
                state["started"] = True
            await send_hardened(msg)

        try:
            await self.app(scope, capped_receive, capped_send)
        except Exception:
            if not state["exceeded"]:
                raise
            if not state["started"]:
                await _reply(send_hardened, 413, "request body too large")


async def _reply(send, status: int, detail: str, extra: list | None = None) -> None:
    """Answer without reading the request body, and close the connection so the client
    cannot keep streaming the rest of it."""
    body = ('{"detail":"' + detail + '"}').encode()
    headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
               (b"connection", b"close")] + (extra or [])
    await send({"type": "http.response.start", "status": status, "headers": headers})
    await send({"type": "http.response.body", "body": body})


def _require_key(api_key: str | None):
    """Second line of defence (the middleware already checked): also guards these routes
    if the app is mounted without the middleware."""

    def check(x_api_key: str | None = Header(None), authorization: str | None = Header(None)) -> None:
        if not api_key:
            return
        given = x_api_key or (authorization[7:].strip() if authorization and authorization.lower().startswith("bearer ") else "")
        if not key_matches(given, api_key):
            raise HTTPException(status_code=401, detail="missing or wrong API key")

    return check


async def _read_upload(file: UploadFile, limit: int) -> bytes:
    data = await file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status_code=413, detail="file too large")
    return data


def _decode_image(data: bytes, max_pixels: int) -> np.ndarray:
    info = image_info(data)
    if info is None:
        raise HTTPException(status_code=415, detail="send a JPEG, PNG, WebP or BMP image")
    _, w, h = info
    if w <= 0 or h <= 0:
        raise HTTPException(status_code=400, detail="not a decodable image")
    if w * h > max_pixels:
        raise HTTPException(status_code=413, detail=f"image is {w}x{h} pixels, above the server limit")
    try:
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        img = None
    if img is None or img.shape[0] * img.shape[1] > max_pixels:
        raise HTTPException(status_code=400, detail="not a decodable image")
    return img


def create_app(config_path: str | list | None = None, engine: Drishti | None = None, api_key: str | None = None) -> FastAPI:
    cfg = engine.cfg if engine is not None else load_config(config_path)
    key = api_key if api_key is not None else os.environ.get(API_KEY_ENV)
    sc = cfg.get("server") or {}
    max_image = int(float(sc.get("max_image_mb", 25)) * _MB)
    max_video = int(float(sc.get("max_video_mb", 512)) * _MB)
    max_pixels = int(sc.get("max_image_pixels", 50_000_000))
    max_frames = int(sc.get("max_video_frames", 18000)) or None
    hook = (cfg.get("alerts") or {}).get("webhook_url")
    if hook:
        check_url(hook, "alerts.webhook_url")  # a bad setting stops start-up, not every upload
    auth = [Depends(_require_key(key))]
    state: dict = {"engine": engine}
    metrics = _Metrics()
    store = EventStore(cfg.storage.db_path)
    lock = threading.Lock()
    infer = threading.Lock()  # one inference at a time; the event loop stays free meanwhile

    def get_engine() -> Drishti:
        with lock:
            if state["engine"] is None:
                state["engine"] = Drishti(cfg)
        return state["engine"]

    def locked(fn, *a, **kw):
        with infer:
            return fn(*a, **kw)

    async def retention_loop():
        while True:
            try:
                n = await run_in_threadpool(apply_retention, store, cfg)
                if n:
                    log.info("retention: deleted %d stored events", n)
            except Exception:
                log.exception("retention clean-up failed")
            await asyncio.sleep(3600)

    @asynccontextmanager
    async def lifespan(_app):
        get_engine()  # load models before the first request
        task = asyncio.create_task(retention_loop())
        try:
            yield
        finally:
            task.cancel()
            store.close()

    docs = bool(sc.get("docs", False))
    app = FastAPI(title="Drishti ANPR", version="0.1.0", lifespan=lifespan,
                  docs_url="/docs" if docs else None, redoc_url=None, openapi_url="/openapi.json" if docs else None)

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    @app.get("/v1/status", dependencies=auth)
    def status():
        e = get_engine()
        return {
            "status": "ok",
            "plate_detector": str(cfg.models.plate_detector),
            "vehicle_detector": cfg.models.vehicle_detector,
            "ocr": str(cfg.models.ocr),
            "region": str(cfg.recognition.region),
            "providers": e.plate_det.session.get_providers(),
        }

    @app.get("/metrics", response_class=PlainTextResponse, dependencies=auth)
    def prom():
        return metrics.render()

    @app.post("/v1/recognize", dependencies=auth)
    async def recognize(file: UploadFile = File(...), annotate: bool = Query(False)):
        img = _decode_image(await _read_upload(file, max_image), max_pixels)
        eng = get_engine()
        t = time.perf_counter()
        try:
            res = await run_in_threadpool(locked, eng.recognize, img)
        except Exception as exc:
            metrics.error()
            log.exception("recognition failed")
            raise HTTPException(status_code=500, detail="recognition failed") from exc
        dt = time.perf_counter() - t
        metrics.observe(dt, len(res))
        wl = Watchlist(store.watch_list(), cfg.alerts.watchlist_max_distance)
        plates = []
        for r in res:
            d = r.to_dict()
            hit = wl.match(r.read.text, r.read.alternatives)
            d["watchlist_hit"] = hit.to_dict() if hit else None
            plates.append(d)
        out = {"plates": plates, "latency_ms": round(dt * 1000, 1), "image_size": list(img.shape[:2])}
        if annotate:
            ok, buf = cv2.imencode(".jpg", eng.annotate(img, res), [cv2.IMWRITE_JPEG_QUALITY, 85])
            out["annotated_jpeg_base64"] = base64.b64encode(buf.tobytes()).decode() if ok else None
        return out

    @app.post("/v1/toll", dependencies=auth)
    async def toll(file: UploadFile = File(...)):
        """Transaction decision (auto above the confidence threshold, else manual_review) for an image."""
        img = _decode_image(await _read_upload(file, max_image), max_pixels)
        try:
            return await run_in_threadpool(locked, get_engine().toll, img)
        except Exception as exc:
            metrics.error()
            log.exception("toll decision failed")
            raise HTTPException(status_code=500, detail="toll decision failed") from exc

    @app.post("/v1/recognize/video", dependencies=auth)
    async def recognize_video(file: UploadFile = File(...), camera: str = Query("upload", pattern=_CAMERA_RE),
                              persist: bool = Query(False)):
        head = await file.read(1 * _MB)
        suffix = video_suffix(head)
        if suffix is None:
            raise HTTPException(status_code=415, detail="send an MP4, MOV, AVI, MKV/WebM or MPEG-TS video")
        fd, path = tempfile.mkstemp(suffix=suffix, prefix="drishti-upload-")
        size = len(head)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(head)
                while chunk := await file.read(1 * _MB):
                    size += len(chunk)
                    if size > max_video:
                        raise HTTPException(status_code=413, detail="video too large")
                    fh.write(chunk)
            wl = Watchlist(store.watch_list(), cfg.alerts.watchlist_max_distance)
            t = time.perf_counter()
            try:
                events = await run_in_threadpool(
                    locked, get_engine().process_video, path, camera=camera, store=store if persist else None,
                    watchlist=wl, max_frames=max_frames, learn_camera=False)
            except (IOError, ValueError) as exc:
                raise HTTPException(status_code=400, detail="not a readable video, or frames above the size limit") from exc
            except Exception as exc:
                metrics.error()
                log.exception("video processing failed")
                raise HTTPException(status_code=500, detail="video processing failed") from exc
            dt = time.perf_counter() - t
            metrics.observe(dt, len(events))
            return {"events": [e.to_dict() for e in events], "seconds": round(dt, 2)}
        finally:
            if os.path.exists(path):
                os.remove(path)

    @app.get("/v1/events", dependencies=auth)
    def events(plate: str | None = Query(None, max_length=32), camera: str | None = Query(None, pattern=_CAMERA_RE),
               since: float | None = None, limit: int = Query(100, ge=1, le=1000)):
        try:
            value = plate_filter(plate, cfg.get("privacy"))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"events": store.query(plate=value, camera=camera, since=since, limit=limit)}

    @app.get("/v1/watchlist", dependencies=auth)
    def watch_list():
        return {"entries": [{"plate": e.plate, "reason": e.reason, "level": e.level} for e in store.watch_list()]}

    @app.post("/v1/watchlist", dependencies=auth)
    def watch_add(item: WatchIn):
        store.watch_add(WatchEntry(item.plate, item.reason, item.level))
        return {"ok": True}

    @app.delete("/v1/watchlist/{plate}", dependencies=auth)
    def watch_remove(plate: str = Path(..., pattern=_PLATE_RE)):
        if not store.watch_remove(plate):
            raise HTTPException(status_code=404, detail="not on watchlist")
        return {"ok": True}

    limits = {
        "/v1/recognize": max_image + _FORM_OVERHEAD,
        "/v1/toll": max_image + _FORM_OVERHEAD,
        "/v1/recognize/video": max_video + _FORM_OVERHEAD,
    }
    public = frozenset({"/healthz"} | ({"/docs", "/docs/oauth2-redirect", "/openapi.json"} if docs else set()))
    app.add_middleware(_Guard, api_key=key, limits=limits, max_failures=int(sc.get("max_failed_auth", 20)),
                       public=public)
    return app
