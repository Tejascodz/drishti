"""Outbound HTTP for webhooks and the VLM client.

* only http:// and https:// URLs, without user:password@ in them;
* a secret (API key) is never sent over plain http to another machine;
* redirects are not followed: urllib would forward the Authorization header to
  whatever host a redirect names, and a POST has no business being redirected;
* responses are read up to a size cap.
"""

from __future__ import annotations

import ipaddress
import urllib.parse
import urllib.request

MAX_RESPONSE_BYTES = 4 * 1024 * 1024


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        return None  # urllib then raises HTTPError with the 3xx status


_OPENER = urllib.request.build_opener(_NoRedirect)


def is_loopback(host: str | None) -> bool:
    if not host:
        return False
    if host.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False


def check_url(url: str, what: str, carries_secret: bool = False) -> str:
    """Validate a configured URL; raise ValueError with a message naming the setting."""
    p = urllib.parse.urlsplit(str(url))
    if p.scheme not in ("http", "https") or not p.hostname:
        raise ValueError(f"{what} must be an http:// or https:// URL")
    if p.username or p.password:
        raise ValueError(f"{what} must not contain a user name or password; use an API key from the environment")
    if carries_secret and p.scheme == "http" and not is_loopback(p.hostname):
        raise ValueError(f"{what} uses plain http to another machine; use https so the API key is not sent in clear text")
    return str(url)


def is_plain_remote(url: str) -> bool:
    p = urllib.parse.urlsplit(str(url))
    return p.scheme == "http" and not is_loopback(p.hostname)


def open_url(req: urllib.request.Request | str, timeout: float):
    return _OPENER.open(req, timeout=timeout)


def read_capped(resp, limit: int = MAX_RESPONSE_BYTES) -> bytes:
    data = resp.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"response larger than {limit // (1024 * 1024)} MB")
    return data
