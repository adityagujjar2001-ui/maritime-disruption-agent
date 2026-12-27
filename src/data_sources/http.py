"""One HTTP path for every connector: timeout, bounded retry, rate limit, disk cache, explicit status.

A failed call returns the last good response marked `stale`, or raises SourceUnavailable when there is none or
it is too old. It never returns an empty result in place of an error.
"""
from __future__ import annotations

import hashlib
import json
import random
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

from config.settings import DATA_CACHE

USER_AGENT = "maritime-disruption-agent/1.0 (research prototype)"
RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504}


class SourceUnavailable(RuntimeError):
    pass


@dataclass
class Fetched:
    body: Any
    status: str               # ok | stale
    fetched_at: str
    from_cache: bool
    detail: str = ""


_last_call: dict[str, float] = {}
_lock = threading.Lock()


def _throttle(host: str, min_interval: float) -> None:
    if not min_interval:
        return
    with _lock:                                   # reserve the slot, then sleep without blocking other hosts
        slot = max(time.monotonic(), _last_call.get(host, -1e9) + min_interval)
        _last_call[host] = slot
    time.sleep(max(0.0, slot - time.monotonic()))


def _cache_path(key: str, cache_dir: Path) -> Path:
    return cache_dir / f"{hashlib.sha256(key.encode()).hexdigest()[:24]}.json"


def fetch(url: str, params: dict | None = None, *, kind: str = "json", ttl_s: int = 3600, max_stale_s: int = 86400,
          timeout: float = 25, retries: int = 2, min_interval: float = 0, headers: dict | None = None,
          check=None, cache_dir: Path | None = None, force: bool = False) -> Fetched:
    """`check(body)` may raise ValueError to reject a 200 response that carries an error."""
    cache_dir = cache_dir or DATA_CACHE
    key = url + "?" + json.dumps(params or {}, sort_keys=True)        # headers are left out: they can hold tokens
    path = _cache_path(key, cache_dir)
    cached = json.loads(path.read_text(encoding="utf-8")) if path.exists() else None
    if cached and not force and time.time() - cached["t"] < ttl_s:
        return Fetched(cached["body"], "ok", cached["fetched_at"], True)
    host, error = url.split("/")[2], ""
    for attempt in range(retries + 1):
        _throttle(host, min_interval)
        try:
            r = requests.get(url, params=params, timeout=timeout, headers={"User-Agent": USER_AGENT} | (headers or {}))
            if r.status_code in RETRY_STATUS:
                raise requests.HTTPError(f"HTTP {r.status_code}")
            if r.status_code >= 400:
                error = f"HTTP {r.status_code}"
                break                                                 # a client error will not fix itself
            body = r.json() if kind == "json" else r.text
            if check:
                check(body)
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            cache_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"t": time.time(), "fetched_at": now, "body": body}), encoding="utf-8")
            return Fetched(body, "ok", now, False)
        except requests.ConnectionError as exc:
            # Refused, blocked or offline: one quick second try, not the full back-off.
            blocked = isinstance(exc, requests.exceptions.ProxyError)
            error = "blocked by the network proxy" if blocked else "could not connect"
            if blocked or attempt >= 1:
                break
            time.sleep(0.5)
        except (requests.RequestException, ValueError) as exc:        # ValueError covers bad JSON and check()
            error = f"{type(exc).__name__}: {str(exc)[:160]}"
            if attempt < retries:
                time.sleep(min(8, 1.5 * 2 ** attempt) + random.random() / 2)
    if cached and time.time() - cached["t"] < max_stale_s:
        return Fetched(cached["body"], "stale", cached["fetched_at"], True, error)
    raise SourceUnavailable(error or "no response")
