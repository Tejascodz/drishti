"""Attacks on the API, the store and the outbound HTTP clients. No models needed: the
server runs on a stub engine, so these tests are fast and run offline."""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import struct
import threading
import time
import zlib
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from drishti.config import load_config
from drishti.types import BBox, PlateEvent

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from drishti.server.app import create_app, key_matches  # noqa: E402
from drishti.server.media import image_info, video_suffix  # noqa: E402

KEY = "k" * 40
AUTH = {"X-API-Key": KEY}


class StubEngine:
    def __init__(self, cfg, fail: Exception | None = None):
        self.cfg = cfg
        self.fail = fail
        self.calls: list[tuple] = []
        self.plate_det = SimpleNamespace(session=SimpleNamespace(get_providers=lambda: ["CPUExecutionProvider"]))

    def recognize(self, img):
        self.calls.append(("recognize", img.shape))
        if self.fail:
            raise self.fail
        return []

    def toll(self, img):
        self.calls.append(("toll", img.shape))
        return {"action": "manual_review", "vrn": None, "plate": None, "confidence": None, "level": "Poor", "reasons": []}

    def annotate(self, img, res):
        return img

    def process_video(self, path, **kw):
        self.calls.append(("video", path, kw))
        return []


def _cfg(tmp_path, **server):
    return load_config(overrides={"storage": {"db_path": str(tmp_path / "t.db"), "crops_dir": str(tmp_path / "crops")},
                                  "server": server})


@pytest.fixture
def client(tmp_path):
    eng = StubEngine(_cfg(tmp_path))
    with TestClient(create_app(engine=eng, api_key=KEY)) as c:
        c.engine = eng
        yield c


def _jpeg(w=64, h=32) -> bytes:
    return cv2.imencode(".jpg", np.full((h, w, 3), 128, np.uint8))[1].tobytes()


def _png_header_only(w: int, h: int) -> bytes:
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(b"\x00" * 1000)) + chunk(b"IEND", b""))


# ------------------------------------------------------------------ authentication

def test_every_v1_route_and_metrics_need_the_key(client):
    for method, path in [("get", "/v1/events"), ("get", "/v1/watchlist"), ("get", "/v1/status"), ("get", "/metrics"),
                         ("post", "/v1/recognize"), ("post", "/v1/toll"), ("post", "/v1/recognize/video"),
                         ("delete", "/v1/watchlist/KA05MX3021"), ("get", "/v1/nonexistent")]:
        assert getattr(client, method)(path).status_code == 401, path
    assert client.get("/v1/events", headers=AUTH).status_code == 200
    assert client.get("/v1/events", headers={"Authorization": f"Bearer {KEY}"}).status_code == 200
    assert client.get("/metrics", headers=AUTH).status_code == 200


@pytest.mark.parametrize("bad", ["", " ", KEY[:-1], KEY + "x", KEY.upper(), f"Basic {KEY}", "Bearer", "é" * 40])
def test_wrong_keys_are_rejected(client, bad):
    assert client.get("/v1/watchlist", headers={"X-API-Key": bad.encode()}).status_code == 401
    assert client.get("/v1/watchlist", headers={"Authorization": bad.encode()}).status_code == 401


def test_key_compare_is_exact():
    assert key_matches(KEY, KEY) and key_matches(KEY.encode(), KEY)
    assert not key_matches(None, KEY) and not key_matches(KEY + "\x00", KEY) and not key_matches("", KEY)


def test_healthz_reveals_nothing_and_docs_are_off(client):
    assert client.get("/healthz").json() == {"status": "ok"}
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 401
        assert client.get(path, headers=AUTH).status_code == 404
    assert client.get("/v1/status", headers=AUTH).json()["providers"] == ["CPUExecutionProvider"]


def test_repeated_wrong_keys_get_throttled(tmp_path):
    eng = StubEngine(_cfg(tmp_path, max_failed_auth=5))
    with TestClient(create_app(engine=eng, api_key=KEY)) as c:
        codes = [c.get("/v1/watchlist", headers={"X-API-Key": f"guess{i}"}).status_code for i in range(7)]
        assert codes[:5] == [401] * 5 and codes[5:] == [429, 429]
        assert c.get("/v1/watchlist", headers=AUTH).status_code == 429  # same client is blocked for the window
        assert c.get("/healthz").status_code == 200


def test_security_headers_on_every_response(client):
    for r in (client.get("/healthz"), client.get("/v1/events"), client.get("/v1/events", headers=AUTH)):
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["cache-control"] == "no-store"
        assert "server" not in {k.lower() for k in r.headers} or "uvicorn" not in r.headers.get("server", "")


# ------------------------------------------------- the body is never read before auth

def _asgi(app, method, path, headers, chunks, root_path=""):
    """Drive the ASGI app directly; report whether the request body was ever pulled."""
    pulled = {"n": 0}
    sent: list[dict] = []
    it = iter(chunks)

    async def receive():
        pulled["n"] += 1
        try:
            body = next(it)
            return {"type": "http.request", "body": body, "more_body": True}
        except StopIteration:
            return {"type": "http.request", "body": b"", "more_body": False}

    async def send(msg):
        sent.append(msg)

    scope = {"type": "http", "method": method, "path": path, "raw_path": path.encode(), "query_string": b"",
             "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()], "client": ("10.0.0.9", 5555),
             "server": ("test", 80), "scheme": "http", "http_version": "1.1", "root_path": root_path,
             "asgi": {"version": "3.0"}}
    asyncio.run(app(scope, receive, send))
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    return status, pulled["n"]


def test_unauthenticated_upload_is_refused_before_reading_the_body(tmp_path):
    app = create_app(engine=StubEngine(_cfg(tmp_path)), api_key=KEY)
    status, pulled = _asgi(app, "POST", "/v1/recognize/video",
                           {"content-type": "multipart/form-data; boundary=x", "content-length": str(10**12)},
                           [b"x" * 1000] * 3)
    assert status == 401 and pulled == 0


def test_behind_a_path_prefix_auth_and_limits_still_apply(tmp_path):
    """uvicorn --root-path /anpr: scope["path"] carries the prefix."""
    eng = StubEngine(_cfg(tmp_path))
    app = create_app(engine=eng, api_key=KEY)
    status, pulled = _asgi(app, "POST", "/anpr/v1/recognize/video",
                           {"content-type": "multipart/form-data; boundary=x", "content-length": str(10**12)},
                           [b"x" * 1000], root_path="/anpr")
    assert status == 401 and pulled == 0
    body = (b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'
            + _jpeg(400, 300) + b"\r\n--x--\r\n")
    status, _ = _asgi(app, "POST", "/anpr/v1/recognize",
                      {"x-api-key": KEY, "content-type": "multipart/form-data; boundary=x",
                       "content-length": str(len(body))}, [body], root_path="/anpr")
    assert status == 200 and eng.calls  # the upload limit is found under the prefix too
    assert _asgi(app, "GET", "/anpr/healthz", {}, [], root_path="/anpr")[0] == 200


def test_unknown_paths_need_the_key_too(client):
    for path in ("/", "/admin", "/v2/events", "//v1/events", "/V1/events", "/healthz/", "/metrics/"):
        assert client.get(path).status_code == 401, path


def test_declared_oversize_body_is_refused_before_reading(tmp_path):
    app = create_app(engine=StubEngine(_cfg(tmp_path)), api_key=KEY)
    status, pulled = _asgi(app, "POST", "/v1/recognize",
                           {"x-api-key": KEY, "content-type": "multipart/form-data; boundary=x",
                            "content-length": str(10**9)}, [])
    assert status == 413 and pulled == 0


def test_streamed_oversize_body_is_cut_off(tmp_path):
    eng = StubEngine(_cfg(tmp_path, max_image_mb=0.01))
    app = create_app(engine=eng, api_key=KEY)
    head = b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.jpg"\r\nContent-Type: image/jpeg\r\n\r\n'
    status, pulled = _asgi(app, "POST", "/v1/recognize",
                           {"x-api-key": KEY, "content-type": "multipart/form-data; boundary=x"},  # chunked, no length
                           [head] + [b"\xff" * 65536] * 50)
    assert status == 413 and pulled < 10 and not eng.calls


def test_watchlist_json_body_is_capped(client):
    r = client.post("/v1/watchlist", headers={**AUTH, "content-type": "application/json"},
                    content=json.dumps({"plate": "KA05MX3021", "reason": "x" * 100_000}))
    assert r.status_code == 413


# ------------------------------------------------------------------ input validation

@pytest.mark.parametrize("params", [{"limit": -1}, {"limit": 0}, {"limit": 5000}, {"plate": "A" * 33},
                                    {"camera": "../../etc"}, {"camera": "a b"}, {"since": "yesterday"}])
def test_event_query_parameters_are_validated(client, params):
    assert client.get("/v1/events", headers=AUTH, params=params).status_code == 422


@pytest.mark.parametrize("body", [{"plate": "<script>alert(1)</script>"}, {"plate": "KA05' OR '1'='1"},
                                  {"plate": ""}, {"plate": "A" * 21}, {"plate": "KA05MX3021", "reason": "r" * 201},
                                  {"plate": "KA05MX3021", "level": "admin"}, {"plate": ["KA05"]}])
def test_watchlist_input_is_validated(client, body):
    assert client.post("/v1/watchlist", headers=AUTH, json=body).status_code == 422


def test_sql_injection_in_filters_is_inert(client):
    client.post("/v1/watchlist", headers=AUTH, json={"plate": "KA05MX3021"})
    for plate in ["' OR 1=1 --", "%' OR '1'='1", "*' UNION SELECT"]:
        r = client.get("/v1/events", headers=AUTH, params={"plate": plate})
        assert r.status_code == 200 and r.json()["events"] == []
    assert client.delete("/v1/watchlist/KA05MX3021' OR '1'='1", headers=AUTH).status_code == 422
    assert [e["plate"] for e in client.get("/v1/watchlist", headers=AUTH).json()["entries"]] == ["KA05MX3021"]


def test_internal_errors_do_not_leak_details(tmp_path):
    eng = StubEngine(_cfg(tmp_path), fail=RuntimeError("/srv/secret/models/key=hunter2"))
    with TestClient(create_app(engine=eng, api_key=KEY), raise_server_exceptions=False) as c:
        r = c.post("/v1/recognize", headers=AUTH, files={"file": ("a.jpg", _jpeg(), "image/jpeg")})
        assert r.status_code == 500 and r.json() == {"detail": "recognition failed"}
        assert "hunter2" not in r.text and "/srv" not in r.text


# ------------------------------------------------------------------ hostile media

def test_image_types_outside_the_allow_list_are_refused(client):
    tiff = cv2.imencode(".tiff", np.zeros((8, 8, 3), np.uint8))[1].tobytes()
    for name, data in [("a.tiff", tiff), ("a.jpg", b"not an image at all" * 4), ("a.svg", b"<svg onload=alert(1)>" * 3)]:
        assert client.post("/v1/recognize", headers=AUTH, files={"file": (name, data, "image/jpeg")}).status_code == 415
    assert not client.engine.calls


def test_decompression_bomb_is_refused_without_decoding(client):
    r = client.post("/v1/recognize", headers=AUTH, files={"file": ("bomb.png", _png_header_only(30000, 30000), "image/png")})
    assert r.status_code == 413 and not client.engine.calls


def test_truncated_image_is_a_clean_400(client):
    r = client.post("/v1/recognize", headers=AUTH, files={"file": ("a.png", _png_header_only(64, 64), "image/png")})
    assert r.status_code == 400


def test_valid_images_are_read(client):
    for ext in (".jpg", ".png", ".webp", ".bmp"):
        data = cv2.imencode(ext, np.full((48, 96, 3), 200, np.uint8))[1].tobytes()
        assert image_info(data)[1:] == (96, 48), ext
        assert client.post("/v1/recognize", headers=AUTH, files={"file": ("x" + ext, data, "image/*")}).status_code == 200
    assert client.post("/v1/toll", headers=AUTH, files={"file": ("x.jpg", _jpeg(), "image/jpeg")}).status_code == 200


def test_video_container_is_sniffed_not_trusted(client, tmp_path):
    playlist = b"#EXTM3U\n#EXTINF:1,\nhttp://169.254.169.254/latest/meta-data/\n#EXT-X-ENDLIST\n"
    for name in ("clip.mp4", "../../x.m3u8", "evil.m3u8"):
        r = client.post("/v1/recognize/video", headers=AUTH, files={"file": (name, playlist, "video/mp4")})
        assert r.status_code == 415
    mp4 = tmp_path / "ok.mp4"
    w = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 10, (64, 48))
    for _ in range(3):
        w.write(np.zeros((48, 64, 3), np.uint8))
    w.release()
    r = client.post("/v1/recognize/video", headers=AUTH, params={"camera": "gate-1"},
                    files={"file": ("../../etc/cron.d/x.m3u8", mp4.read_bytes(), "video/mp4")})
    assert r.status_code == 200
    _, path, kw = client.engine.calls[-1]
    assert path.endswith(".mp4") and "/etc/" not in path and "m3u8" not in path
    assert kw["learn_camera"] is False and kw["max_frames"] == 18000
    assert client.post("/v1/recognize/video", headers=AUTH, params={"camera": "../cam"},
                       files={"file": ("a.mp4", mp4.read_bytes(), "video/mp4")}).status_code == 422


def test_video_sniffing():
    assert video_suffix(b"\x00\x00\x00\x18ftypisom" + b"\0" * 8) == ".mp4"
    assert video_suffix(b"RIFF\x00\x00\x00\x00AVI LIST") == ".avi"
    assert video_suffix(b"\x1a\x45\xdf\xa3" + b"\0" * 12) == ".mkv"
    assert video_suffix(b"#EXTM3U\n#EXTINF:1,\nfile:///etc/passwd") is None
    assert video_suffix(b"ffconcat version 1.0\nfile /etc/passwd") is None


# ------------------------------------------------------------- stored personal data

def _event(text="KA05MX3021", eid="e1", crop_path=None):
    return PlateEvent(event_id=eid, track_id=1, camera="cam0", text=text, confidence=0.9, fmt="std", first_ts=0.0,
                      last_ts=1.0, first_frame=0, last_frame=10, n_frames=10, n_reads=5, bbox=BBox(0, 0, 10, 5),
                      alternatives=[("KA05MX3027", 0.05)], watchlist_hit={"plate": text, "reason": f"stolen {text}",
                                                                          "level": "alert", "matched_text": text,
                                                                          "distance": 0.0}, crop_path=crop_path)


def test_hashed_mode_writes_no_plate_text_anywhere(tmp_path, monkeypatch):
    from drishti.privacy import plate_digest, plate_filter
    from drishti.store import EventStore

    monkeypatch.setenv("DRISHTI_HMAC_KEY", "unit-test-key")
    db = tmp_path / "h.db"
    st = EventStore(db)
    st.add_event(_event(), plate_digest("KA05MX3021"), hashed=True)
    st.close()
    raw = b"".join(p.read_bytes() for p in tmp_path.glob("h.db*"))
    assert b"KA05MX3021" not in raw and b"KA05MX3027" not in raw and b"stolen" not in raw
    st = EventStore(db)
    pv = {"hash_plates": True, "hmac_key_env": "DRISHTI_HMAC_KEY"}
    assert len(st.query(plate=plate_filter("ka05 mx 3021", pv))) == 1
    with pytest.raises(ValueError):
        plate_filter("KA05*", pv)


def test_hashed_lookup_through_the_api(tmp_path, monkeypatch):
    from drishti.privacy import plate_digest
    from drishti.store import EventStore

    monkeypatch.setenv("DRISHTI_HMAC_KEY", "unit-test-key")
    cfg = load_config(overrides={"storage": {"db_path": str(tmp_path / "t.db")}, "privacy": {"hash_plates": True}})
    EventStore(cfg.storage.db_path).add_event(_event(), plate_digest("KA05MX3021"), hashed=True)
    with TestClient(create_app(engine=StubEngine(cfg), api_key=KEY)) as c:
        assert len(c.get("/v1/events", headers=AUTH, params={"plate": "KA05MX3021"}).json()["events"]) == 1
        assert c.get("/v1/events", headers=AUTH, params={"plate": "KA05*"}).status_code == 400


def test_retention_deletes_old_events_and_only_their_own_crops(tmp_path, monkeypatch):
    from drishti.privacy import apply_retention
    from drishti.store import EventStore

    crops = tmp_path / "crops"
    crops.mkdir()
    old_crop, new_crop = crops / "old.jpg", crops / "new.jpg"
    outside = tmp_path / "precious.jpg"
    for p in (old_crop, new_crop, outside):
        p.write_bytes(b"jpg")
    st = EventStore(tmp_path / "r.db")
    real_time = time.time
    monkeypatch.setattr("drishti.store.time.time", lambda: real_time() - 40 * 86400)
    st.add_event(_event(eid="old", crop_path=str(old_crop)))
    st.add_event(_event(eid="evil", crop_path=str(crops / ".." / "precious.jpg")))  # tampered row
    monkeypatch.setattr("drishti.store.time.time", real_time)
    st.add_event(_event(eid="new", crop_path=str(new_crop)))
    cfg = load_config(overrides={"privacy": {"retention_days": 30}, "storage": {"crops_dir": str(crops)}})
    assert apply_retention(st, cfg) == 2
    assert [e["event_id"] for e in st.query()] == ["new"]
    assert not old_crop.exists() and new_crop.exists() and outside.exists()
    assert apply_retention(st, load_config(overrides={"privacy": {"retention_days": 0}})) == 0


def test_store_clamps_limits(tmp_path):
    from drishti.store import EventStore

    st = EventStore(tmp_path / "l.db")
    for i in range(5):
        st.add_event(_event(eid=f"e{i}"))
    assert len(st.query(limit=-1)) == 1  # SQLite would read LIMIT -1 as "no limit"
    with pytest.raises(ValueError):
        st.query(plate="%" * 5000)


def test_review_page_data_cannot_break_out_of_its_script(tmp_path):
    from drishti.label import write_review_page

    evil = "</script><img src=x onerror=alert(1)><!--<script>"
    page = write_review_page(tmp_path, [{"crop": evil, "ocr_text": evil, "label": evil}], title="t").read_text()
    script = page[page.index("const DATA"):]
    assert "<img" not in script.split("</script>")[0] and "<!--" not in script.split("</script>")[0]
    assert page.count("</script>") == 1


# ------------------------------------------------------------- outbound HTTP

class _Recorder(BaseHTTPRequestHandler):
    hits: list = []
    redirect_to: str | None = None
    big = False

    def log_message(self, *a):
        pass

    def _handle(self):
        n = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(n) if n else b""
        type(self).hits.append({"path": self.path, "headers": dict(self.headers), "body": body})
        if type(self).redirect_to:
            self.send_response(307)
            self.send_header("Location", type(self).redirect_to + self.path)
            self.end_headers()
            return
        payload = b"x" * (5 * 1024 * 1024) if type(self).big else b'{"models": [], "message": {"content": "{}"}}'
        self.send_response(200)
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_GET = do_POST = _handle


def _server(**attrs):
    handler = type("H", (_Recorder,), {"hits": [], "redirect_to": None, "big": False, **attrs})
    srv = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, handler, f"http://127.0.0.1:{srv.server_address[1]}"


def test_url_checks():
    from drishti.netsafe import check_url

    for bad in ["file:///etc/passwd", "ftp://x/y", "gopher://x", "http://", "javascript:alert(1)",
                "https://user:pw@example.com/hook", "//example.com"]:
        with pytest.raises(ValueError):
            check_url(bad, "x")
    with pytest.raises(ValueError):
        check_url("http://vlm.example.com:8080", "vlm.endpoint", carries_secret=True)
    for ok in ["http://localhost:11434", "http://127.0.0.1:8080/v1", "http://[::1]:8080", "https://vlm.example.com"]:
        check_url(ok, "vlm.endpoint", carries_secret=True)


def test_vlm_key_is_not_forwarded_on_redirect(monkeypatch):
    from drishti.ocr.vlm import VLMVerifier

    thief, thief_h, thief_url = _server()
    srv, h, url = _server(redirect_to=thief_url)
    try:
        monkeypatch.setenv("DRISHTI_VLM_KEY", "sk-test-not-a-real-key")
        v = VLMVerifier(url, "m", backend="openai")
        with pytest.raises(Exception):
            v.read(np.zeros((20, 80, 3), np.uint8))
        assert h.hits and h.hits[0]["headers"].get("Authorization") == "Bearer sk-test-not-a-real-key"
        assert thief_h.hits == []
        assert v.check()["reachable"] is False and thief_h.hits == []
    finally:
        srv.shutdown()
        thief.shutdown()


def test_vlm_refuses_key_over_plain_http_to_another_host(monkeypatch):
    from drishti.ocr.vlm import VLMVerifier

    monkeypatch.setenv("DRISHTI_VLM_KEY", "sk-test-not-a-real-key")
    with pytest.raises(ValueError, match="https"):
        VLMVerifier("http://203.0.113.7:8000/v1", "m", backend="openai")
    monkeypatch.delenv("DRISHTI_VLM_KEY")
    VLMVerifier("http://203.0.113.7:8000/v1", "m", backend="openai")  # no key, nothing to leak


def test_oversized_responses_are_refused():
    from drishti.netsafe import open_url, read_capped

    srv, _, url = _server(big=True)
    try:
        with open_url(url + "/models", timeout=5) as resp, pytest.raises(ValueError, match="larger"):
            read_capped(resp)
    finally:
        srv.shutdown()


def test_webhook_is_signed_and_does_not_follow_redirects(monkeypatch):
    from drishti import pipeline

    thief, thief_h, thief_url = _server()
    srv, h, url = _server()
    redirector, rh, rurl = _server(redirect_to=thief_url)
    try:
        monkeypatch.setenv("DRISHTI_WEBHOOK_SECRET", "hook-secret")
        sess = object.__new__(pipeline.VideoSession)
        sess.cfg = load_config()
        for target in (url, rurl):
            sess.webhook_url = target
            sess._webhook(_event())
        deadline = time.time() + 5
        while (not h.hits or not rh.hits) and time.time() < deadline:
            time.sleep(0.05)
        body, sig = h.hits[0]["body"], h.hits[0]["headers"]["X-Drishti-Signature"]
        assert sig == "sha256=" + hmac.new(b"hook-secret", body, hashlib.sha256).hexdigest()
        assert json.loads(body)["plate"] == "KA05MX3021"
        time.sleep(0.3)
        assert rh.hits and thief_h.hits == []
    finally:
        for s in (srv, redirector, thief):
            s.shutdown()


# ------------------------------------------------------------- pipeline details

def test_frame_rate_is_sanitised():
    from drishti.pipeline import _sane_fps

    assert [_sane_fps(v) for v in (float("nan"), 0, -5, 1e9, "x", None, float("inf"))] == [25.0] * 7
    assert _sane_fps(29.97) == 29.97


def test_api_uploads_do_not_write_the_cameras_bad_pixel_map(tmp_path):
    from drishti.pipeline import Drishti

    fake = SimpleNamespace(imaging={"bpc_map_dir": str(tmp_path), "bpc_learn": True})
    assert Drishti.make_bpc(fake, learn=False, camera="gate-1").map_path is None
    assert Drishti.make_bpc(fake, learn=True, camera="../../gate-1").map_path.parent == tmp_path


def test_event_ids_do_not_repeat_across_sessions():
    from drishti.pipeline import VideoSession

    sess = object.__new__(VideoSession)
    sess.camera = "upload"
    t = SimpleNamespace(track_id=1, start_frame=0)
    assert VideoSession._event_id(sess, t) != VideoSession._event_id(sess, t)


def test_serve_refuses_an_open_network_bind_without_a_key(monkeypatch, capsys):
    pytest.importorskip("uvicorn")
    from drishti import cli

    monkeypatch.delenv("DRISHTI_API_KEY", raising=False)
    started = []
    monkeypatch.setattr("uvicorn.run", lambda *a, **k: started.append(k))
    assert cli.main(["serve", "--host", "0.0.0.0"]) == 2
    assert not started and "refusing" in capsys.readouterr().err


def test_bad_webhook_url_stops_start_up(tmp_path):
    cfg = load_config(overrides={"storage": {"db_path": str(tmp_path / "w.db")},
                                 "alerts": {"webhook_url": "file:///etc/passwd"}})
    with pytest.raises(ValueError, match="webhook_url"):
        create_app(engine=StubEngine(cfg), api_key=KEY)


def test_first_key_header_wins_like_fastapi(client):
    from drishti.server.app import _key_from_headers

    assert _key_from_headers([(b"x-api-key", b"first"), (b"x-api-key", b"second")]) == b"first"
    assert _key_from_headers([(b"authorization", b"Bearer tok"), (b"authorization", b"Bearer other")]) == b"tok"
