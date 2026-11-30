# Security policy

## Reporting a vulnerability

Report vulnerabilities privately through GitHub: **Security → Report a vulnerability**
on this repository. Do not open a public issue. Include the affected version or commit,
steps to reproduce and the impact you expect. You should get a first reply within a week.

## Supported versions

Only the latest commit on `main` receives fixes.

## Deployment guidance

* **REST API.** `drishti serve` refuses to listen on anything but loopback unless
  `DRISHTI_API_KEY` is set (`--insecure-no-auth` overrides this on a network you fully
  trust). Generate the key with
  `python -c 'import secrets; print(secrets.token_urlsafe(32))'`. The key is needed on
  every path except `/healthz` (also behind a `--root-path` prefix) and is checked
  before a request body is read, in constant time; a client address that sends 20 wrong
  keys in a minute gets `429` for the rest of that minute. The API speaks plain HTTP:
  outside a trusted network put it behind a TLS reverse proxy, which should also set
  header and idle timeouts (the server itself does not time out half-open connections)
  and pass the client address in `X-Forwarded-For` (set `FORWARDED_ALLOW_IPS` if the
  proxy is not on the same host, otherwise every client shares the proxy's failed-key
  limit).
* **Uploads.** Images must be JPEG, PNG, WebP or BMP; their size is read from the
  header and anything above `server.max_image_pixels` is refused before decoding.
  Videos are recognised by their first bytes (MP4/MOV, AVI, Matroska/WebM, MPEG-TS);
  playlists are refused and FFmpeg may only read the uploaded file. Bodies over
  `server.max_image_mb` / `server.max_video_mb` are cut off while they arrive. Uploaded
  clips never update a camera's learned bad pixel map. Recognition runs one request at a
  time, so a long video holds up other requests until it finishes; `server.max_video_frames`
  bounds how long that can be.
* **Errors.** Clients get a short generic message; details go to the server log only.
* **Model downloads.** Hub models are fetched over HTTPS only and verified against
  pinned SHA-256 digests in `drishti/hub.py`; a mismatching file is discarded. Your own
  ONNX files are loaded as given, so keep them in a location only you can write to.
* **Plate data.** Plate numbers, crops and event databases are personal data in many
  jurisdictions. With `privacy.hash_plates` (HMAC-SHA256, key from `DRISHTI_HMAC_KEY`)
  no plate text is written to the database at all, alternatives and watchlist matches
  included; exact lookups still work, wildcard lookups do not. Crops are images of the
  plate, so turn off `storage.save_crops` or use `privacy.blur_non_matches` if they must
  not be kept. `privacy.retention_days` deletes old events and their crops (checked at
  start-up and hourly). Webhook alerts carry the plate text even with hashing on, since
  the receiver needs it; send them over HTTPS.
* **Outbound requests.** Webhook and VLM URLs must be `http(s)://`; redirects are not
  followed (so an API key is never forwarded to another host), responses are capped at
  4 MB, and a VLM API key is never sent over plain HTTP to another machine. Set
  `DRISHTI_WEBHOOK_SECRET` to sign webhook bodies: the receiver checks
  `X-Drishti-Signature: sha256=<HMAC-SHA256 of the raw body>`.
* **Checks.** `pytest tests/test_security.py` exercises the points above.
  `pip-audit` and `bandit -r drishti` run clean on the current dependency floors.
