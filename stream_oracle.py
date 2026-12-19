"""Host-Verified External Future-Stream & Unseen-Corpus MDL Compression Oracles (`stream_oracle.py`).

Provides domain-general, un-hackable physical/informational reality oracles beyond financial markets:
  1. Live Probabilistic Future-Stream Forecasting (`weather`, `crypto_vol`, `seismic`, `wiki_pulse`):
     - Fetches real live observations on the host over IPv4-first HTTP.
     - Scores calibrated `(mu, sigma)` forecasts at future horizons (10..360 min) using the strictly
       proper Gaussian NLL scoring rule against an objective persistence/random-walk baseline.
     - Compression gain `delta_nll = baseline_nll - model_nll` (nats) cannot be gamed by prose or
       lying about uncertainty.
  2. Live Unseen-Corpus MDL Compression Oracle (`arxiv`, `wiki`):
     - Host fetches fresh live unseen bytes (newest arXiv abstracts or Wikipedia recent changes).
     - Runs submitted `compress(data: bytes) -> bytes` + `decompress(blob: bytes) -> bytes` inside
       a network-isolated (`--unshare-net`) `bwrap` sandbox with strict timeout.
     - Verifies bit-exact lossless roundtrip and scores true MDL (`len(compressed) + 0.25 * len(code)`)
       against `zlib-9` AND the previous record ratio (true Schmidhuber compression progress).
"""
from __future__ import annotations

import http.client
import json
import math
import os
import re
import socket
import ssl
import subprocess
import tempfile
import time
import urllib.parse
import urllib.request
import zlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from sandbox import bwrap_available

_UA = "ICHOR-StreamOracle/1.0 (+local-research)"

WEATHER_CITIES: dict[str, tuple[float, float]] = {
    "zurich": (47.3769, 8.5417),
    "london": (51.5074, -0.1278),
    "tokyo": (35.6762, 139.6503),
    "nyc": (40.7128, -74.0060),
    "sydney": (-33.8688, 151.2093),
    "saopaulo": (-23.5505, -46.6333),
    "reykjavik": (64.1466, -21.9426),
    "singapore": (1.3521, 103.8198),
}

WEATHER_METRICS: dict[str, tuple[str, float]] = {
    # metric_name: (open_meteo_field, empirically calibrated 1-hour persistence std prior)
    "temp_c": ("temperature_2m", 0.45),
    "pressure_hpa": ("surface_pressure", 0.65),
    "wind_kmh": ("wind_speed_10m", 3.00),
    "humidity_pct": ("relative_humidity_2m", 4.50),
}

CRYPTO_SYMBOLS: tuple[str, ...] = ("btc", "eth", "sol", "doge")

STREAM_CATALOG: dict[str, dict[str, Any]] = {
    "weather": {
        "description": "Live Open-Meteo surface meteorology (8 global cities x temp_c/pressure_hpa/wind_kmh/humidity_pct).",
        "targets_example": ["zurich:temp_c", "tokyo:pressure_hpa", "reykjavik:wind_kmh", "london:humidity_pct"],
        "horizon_min_range": [15, 360],
        "unit": "physical value at t+horizon",
    },
    "crypto_vol": {
        "description": "Live Coinbase spot log-return in basis points: 10000 * ln(P_{t+h} / P_t) for btc/eth/sol/doge.",
        "targets_example": ["btc:ret_bps", "eth:ret_bps", "sol:ret_bps", "doge:ret_bps"],
        "horizon_min_range": [3, 240],
        "unit": "basis points log-return over horizon",
    },
    "poly_move": {
        "description": "Live Polymarket YES mid-price change in basis points: 10000 * (P_{t+h} - P_t) for any active market slug.",
        "targets_example": ["<polymarket-slug>:mid_bps"],
        "horizon_min_range": [3, 120],
        "unit": "basis points YES mid-price change over horizon",
    },
    "seismic": {
        "description": "Live USGS global rolling 1-hour earthquake telemetry.",
        "targets_example": ["global:count_1h", "global:max_mag_1h"],
        "horizon_min_range": [5, 180],
        "unit": "count or max magnitude in rolling 1h feed at t+horizon",
    },
    "wiki_pulse": {
        "description": "Live English Wikipedia recent-changes activity stream (50-edit window).",
        "targets_example": ["enwiki:edits_per_min", "enwiki:mean_abs_delta_bytes"],
        "horizon_min_range": [5, 180],
        "unit": "edits/min or mean |delta bytes| at t+horizon",
    },
    "custom": {
        "description": "User-registered live external HTTPS numeric feeds (`ichor stream register-niche`).",
        "targets_example": ["<registered_niche_name>"],
        "horizon_min_range": [5, 360],
        "unit": "extracted numeric value at t+horizon",
    },
}

_FORBIDDEN_CLOCK_PATH_RE = re.compile(
    r"\b(?:unixtime|timestamp|epoch|datetime|utc_offset|uptime|block_?number|block_?height|current_?time|server_?time|worldtimeapi|timeapi)\b",
    re.IGNORECASE,
)


def _extract_json_path(obj: Any, path: str) -> Any:
    cur = obj
    for part in [p for p in (path or "").strip().split(".") if p != ""]:
        if isinstance(cur, list):
            idx = int(part)
            cur = cur[idx]
        elif isinstance(cur, dict):
            if part not in cur:
                raise KeyError(f"Missing JSON key {part!r}")
            cur = cur[part]
        else:
            raise TypeError(f"Cannot traverse {part!r} on {type(cur).__name__}")
    return cur


def validate_and_fetch_custom_niche(
    url: str,
    json_path: str,
    *,
    timeout: float = 10.0,
) -> dict[str, Any]:
    """Host-verified SSRF-safe fetch & declarative numeric extraction for a Blue-Ocean external feed."""
    import ipaddress

    raw_url = (url or "").strip()
    expr = (json_path or "").strip()
    if not raw_url or not expr:
        return {"ok": False, "error": "Both --url (https://...) and --path (JSON dot-path or regex:<pat>) are required."}
    parsed = urllib.parse.urlparse(raw_url)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        return {"ok": False, "error": "Custom niche URL must use https:// with a valid public hostname."}
    host = parsed.hostname.strip().lower()
    if _FORBIDDEN_CLOCK_PATH_RE.search(raw_url) or _FORBIDDEN_CLOCK_PATH_RE.search(expr):
        return {"ok": False, "error": "Deterministic clock/timestamp/block-height endpoints cannot be registered as prediction niches."}

    # Strict SSRF guard: resolve host via IPv4 and require every resolved IP to be globally routable
    try:
        infos = socket.getaddrinfo(host, parsed.port or 443, socket.AF_INET, socket.SOCK_STREAM)
        ips = sorted({str(info[4][0]) for info in infos})
    except Exception as e:
        return {"ok": False, "error": f"DNS resolution failed for {host}: {e}"}
    if not ips:
        return {"ok": False, "error": f"No IPv4 address resolved for {host}"}
    for ip_s in ips:
        ip_obj = ipaddress.ip_address(ip_s)
        if not ip_obj.is_global:
            return {"ok": False, "error": f"Blocked non-public IP {ip_s} for host {host}."}

    # Fetch via curl -4 with --max-redirs 0 (prevents open-redirect SSRF to private IPs)
    try:
        proc = subprocess.run(
            [
                "curl", "-4", "-fsS",
                "--max-redirs", "0",
                "--max-time", str(max(3, int(timeout))),
                "-H", f"User-Agent: {_UA}",
                "-H", "Accept: application/json, text/plain, */*",
                raw_url,
            ],
            capture_output=True,
            text=True,
            timeout=timeout + 3.0,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"ok": False, "error": f"Fetch failed (rc={proc.returncode}): {(proc.stderr or '').strip()[:180]}"}
        body = proc.stdout
    except Exception as e:
        return {"ok": False, "error": f"Fetch error for {host}: {e}"}

    if len(body) > 2_000_000:
        body = body[:2_000_000]

    try:
        if expr.startswith("regex:"):
            pat = expr[len("regex:"):]
            m = re.search(pat, body)
            if not m:
                return {"ok": False, "error": f"Regex did not match response from {host}"}
            raw_val = m.group(1) if m.groups() else m.group(0)
        else:
            data = json.loads(body)
            raw_val = _extract_json_path(data, expr)
        val = float(raw_val)
        if not math.isfinite(val):
            return {"ok": False, "error": f"Extracted value is not finite: {raw_val!r}"}
    except Exception as e:
        return {"ok": False, "error": f"Extraction failed for path {expr!r}: {e}"}

    return {
        "ok": True,
        "host": host,
        "url": raw_url,
        "json_path": expr,
        "value": val,
        "ts": time.time(),
    }


class _IPv4HTTPConnection(http.client.HTTPConnection):
    def connect(self) -> None:
        err: Exception | None = None
        for fam in (socket.AF_INET, socket.AF_UNSPEC):
            try:
                for res in socket.getaddrinfo(self.host, self.port, fam, socket.SOCK_STREAM):
                    af, socktype, proto, _canon, sa = res
                    s = socket.socket(af, socktype, proto)
                    try:
                        s.settimeout(self.timeout)
                        s.connect(sa)
                        self.sock = s
                        return
                    except OSError as e:
                        err = e
                        s.close()
            except OSError as e:
                err = e
        raise err or OSError(f"Could not connect to {self.host}:{self.port}")


class _IPv4HTTPSConnection(http.client.HTTPSConnection):
    def connect(self) -> None:
        err: Exception | None = None
        for fam in (socket.AF_INET, socket.AF_UNSPEC):
            try:
                for res in socket.getaddrinfo(self.host, self.port, fam, socket.SOCK_STREAM):
                    af, socktype, proto, _canon, sa = res
                    s = socket.socket(af, socktype, proto)
                    try:
                        s.settimeout(self.timeout)
                        s.connect(sa)
                        self.sock = self._context.wrap_socket(s, server_hostname=self.host)
                        return
                    except OSError as e:
                        err = e
                        s.close()
            except OSError as e:
                err = e
        raise err or OSError(f"Could not connect to {self.host}:{self.port}")


class _IPv4HTTPHandler(urllib.request.HTTPHandler):
    def http_open(self, req: urllib.request.Request) -> Any:
        return self.do_open(_IPv4HTTPConnection, req)


class _IPv4HTTPSHandler(urllib.request.HTTPSHandler):
    def https_open(self, req: urllib.request.Request) -> Any:
        return self.do_open(_IPv4HTTPSConnection, req, context=ssl.create_default_context())


_IPV4_OPENER = urllib.request.build_opener(_IPv4HTTPHandler(), _IPv4HTTPSHandler())


def http_get_ipv4(url: str, *, timeout: float = 8.0, max_bytes: int = 512_000) -> bytes:
    """Thread-safe IPv4-first HTTP GET (avoids 4-8s dead-IPv6 fallback stalls on this host)."""
    req = urllib.request.Request(url, headers={"User-Agent": _UA, "Accept": "*/*"})
    with _IPV4_OPENER.open(req, timeout=timeout) as resp:
        return resp.read(max_bytes)


def http_json_ipv4(url: str, *, timeout: float = 8.0) -> Any:
    raw = http_get_ipv4(url, timeout=timeout)
    return json.loads(raw.decode("utf-8", errors="replace"))


def gaussian_nll(y: float, mu: float, sigma: float) -> float:
    """Strictly proper Gaussian negative log-likelihood in nats."""
    s = max(1e-4, float(sigma))
    z = (float(y) - float(mu)) / s
    return 0.5 * math.log(2.0 * math.pi * s * s) + 0.5 * z * z


def fetch_stream_observation(stream: str, target: str) -> dict[str, Any]:
    """Fetch a live external observation for `(stream, target)` on the host.

    Returns dict with keys: `ok`, `stream`, `target`, `value`, `raw_ts`, `meta` (or `ok=False, error=...`).
    """
    st = (stream or "").strip().lower()
    tg = (target or "").strip().lower()
    now = time.time()

    try:
        if st == "weather":
            if ":" not in tg:
                return {"ok": False, "error": f"weather target must be '<city>:<metric>', e.g. zurich:temp_c (got {tg!r})"}
            city, metric = tg.split(":", 1)
            if city not in WEATHER_CITIES:
                return {"ok": False, "error": f"Unknown city {city!r}; choose from {sorted(WEATHER_CITIES)}"}
            if metric not in WEATHER_METRICS:
                return {"ok": False, "error": f"Unknown metric {metric!r}; choose from {sorted(WEATHER_METRICS)}"}
            lat, lon = WEATHER_CITIES[city]
            om_field, _ = WEATHER_METRICS[metric]
            url = (
                f"https://api.open-meteo.com/v1/forecast?latitude={lat}&longitude={lon}"
                f"&current=temperature_2m,surface_pressure,wind_speed_10m,relative_humidity_2m"
            )
            data = http_json_ipv4(url, timeout=8.0)
            cur = data.get("current") or {}
            if om_field not in cur:
                return {"ok": False, "error": f"Missing {om_field} in Open-Meteo response"}
            val = float(cur[om_field])
            return {
                "ok": True,
                "stream": st,
                "target": tg,
                "value": val,
                "raw_ts": now,
                "meta": {"city": city, "metric": metric, "current": cur, "source": "open-meteo"},
            }

        if st == "crypto_vol":
            sym = tg.split(":", 1)[0]
            if sym not in CRYPTO_SYMBOLS:
                return {"ok": False, "error": f"Unknown crypto symbol {sym!r}; choose from {list(CRYPTO_SYMBOLS)}"}
            pair = f"{sym.upper()}-USD"
            url = f"https://api.coinbase.com/v2/prices/{pair}/spot"
            data = http_json_ipv4(url, timeout=8.0)
            px = float(data["data"]["amount"])
            return {
                "ok": True,
                "stream": st,
                "target": f"{sym}:ret_bps",
                "value": px,
                "raw_ts": now,
                "meta": {"pair": pair, "spot_usd": px, "source": "coinbase"},
            }

        if st == "poly_move":
            slug = tg[:-len(":mid_bps")] if tg.endswith(":mid_bps") else tg
            slug = slug.strip()
            if not slug or ":" in slug:
                return {"ok": False, "error": "poly_move target must be '<polymarket-slug>:mid_bps' (or '<polymarket-slug>')"}
            from reality_oracle import fetch_polymarket_market

            mkt = fetch_polymarket_market(slug)
            if not mkt:
                return {"ok": False, "error": f"Polymarket market {slug!r} not found"}
            if mkt.get("closed"):
                return {"ok": False, "error": f"Polymarket market {slug!r} is already closed/resolved"}
            yes_p = float(mkt["yes_price"])
            norm_slug = str(mkt.get("slug") or slug).strip().lower()
            return {
                "ok": True,
                "stream": st,
                "target": f"{norm_slug}:mid_bps",
                "value": round(yes_p, 6),
                "raw_ts": now,
                "meta": {
                    "slug": norm_slug,
                    "yes_price": yes_p,
                    "volume": float(mkt.get("volume") or 0.0),
                    "question": str(mkt.get("question") or "")[:140],
                    "source": "polymarket_gamma",
                },
            }

        if st == "seismic":
            if tg not in ("global:count_1h", "global:max_mag_1h"):
                return {"ok": False, "error": "seismic target must be 'global:count_1h' or 'global:max_mag_1h'"}
            url = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_hour.geojson"
            data = http_json_ipv4(url, timeout=8.0)
            feats = data.get("features") or []
            mags = [float(f["properties"]["mag"]) for f in feats if (f.get("properties") or {}).get("mag") is not None]
            if tg == "global:count_1h":
                val = float(len(feats))
            else:
                val = float(max(mags)) if mags else 0.0
            return {
                "ok": True,
                "stream": st,
                "target": tg,
                "value": val,
                "raw_ts": now,
                "meta": {"count": len(feats), "max_mag": max(mags) if mags else 0.0, "source": "usgs"},
            }

        if st == "wiki_pulse":
            if tg not in ("enwiki:edits_per_min", "enwiki:mean_abs_delta_bytes"):
                return {"ok": False, "error": "wiki_pulse target must be 'enwiki:edits_per_min' or 'enwiki:mean_abs_delta_bytes'"}
            url = (
                "https://en.wikipedia.org/w/api.php?action=query&list=recentchanges"
                "&rcprop=title|timestamp|sizes&rclimit=50&format=json"
            )
            data = http_json_ipv4(url, timeout=8.0)
            rc = (data.get("query") or {}).get("recentchanges") or []
            if len(rc) < 5:
                return {"ok": False, "error": "Insufficient Wikipedia recentchanges rows"}
            ts_list = []
            deltas = []
            for r in rc:
                tstr = str(r.get("timestamp") or "")
                if tstr:
                    dt = datetime.fromisoformat(tstr.replace("Z", "+00:00"))
                    ts_list.append(dt.timestamp())
                old_l = int(r.get("oldlen") or 0)
                new_l = int(r.get("newlen") or 0)
                deltas.append(abs(new_l - old_l))
            span_min = max(0.05, (max(ts_list) - min(ts_list)) / 60.0) if len(ts_list) >= 2 else 1.0
            epm = float(len(rc)) / span_min
            mad = float(sum(deltas)) / max(1, len(deltas))
            val = epm if tg == "enwiki:edits_per_min" else mad
            return {
                "ok": True,
                "stream": st,
                "target": tg,
                "value": round(val, 4),
                "raw_ts": now,
                "meta": {"edits_per_min": round(epm, 2), "mean_abs_delta": round(mad, 1), "span_min": round(span_min, 2), "source": "enwiki"},
            }

        return {"ok": False, "error": f"Unknown stream {st!r}; choose from {sorted(STREAM_CATALOG)}"}
    except Exception as e:
        return {"ok": False, "error": f"Live fetch failed for {st}/{tg}: {type(e).__name__}: {e}"}


def compute_stream_baseline(stream: str, target: str, obs_t0: float, horizon_min: float) -> tuple[float, float]:
    """Return objective `(base_mu, base_sigma)` for persistence/random-walk baseline."""
    st = (stream or "").strip().lower()
    tg = (target or "").strip().lower()
    h_hr = max(0.05, float(horizon_min) / 60.0)
    scale_t = math.sqrt(h_hr)

    if st == "weather":
        metric = tg.split(":", 1)[1] if ":" in tg else "temp_c"
        _, std_1h = WEATHER_METRICS.get(metric, ("temperature_2m", 1.0))
        return float(obs_t0), max(0.15, std_1h * scale_t)

    if st == "crypto_vol":
        # Zero-mean random walk baseline (~38 bps / sqrt(hour) empirically calibrated)
        return 0.0, max(4.0, 38.0 * scale_t)

    if st == "poly_move":
        # Zero-mean mid-price random walk (~95 bps / sqrt(hour); ~27 bps at 5m, ~21 bps at 3m)
        return 0.0, max(12.0, 95.0 * scale_t)

    if st == "seismic":
        if tg == "global:count_1h":
            return float(obs_t0), max(1.5, 0.35 * max(3.0, abs(obs_t0)) * scale_t)
        return float(obs_t0), max(0.35, 0.65 * scale_t)

    if st == "wiki_pulse":
        if tg == "enwiki:edits_per_min":
            return float(obs_t0), max(8.0, 0.55 * max(10.0, abs(obs_t0)) * scale_t)
        return float(obs_t0), max(50.0, 0.50 * max(100.0, abs(obs_t0)) * scale_t)

    return float(obs_t0), max(1.0, scale_t)


def compute_realized_target(stream: str, obs_t0: float, obs_t1: float) -> float:
    """Convert `(obs_t0, obs_t1)` into the realized forecast target `y`."""
    st = (stream or "").strip().lower()
    if st == "crypto_vol":
        if obs_t0 <= 0.0 or obs_t1 <= 0.0:
            return 0.0
        return 10_000.0 * math.log(obs_t1 / obs_t0)
    if st == "poly_move":
        return 10_000.0 * (float(obs_t1) - float(obs_t0))
    return float(obs_t1)


# ----------------------------------------------------------------------
# Live Unseen-Corpus Algorithmic MDL Compression Oracle
# ----------------------------------------------------------------------

def fetch_unseen_corpus(corpus: str) -> tuple[bytes, str]:
    """Fetch fresh unseen live bytes from `arxiv` or `wiki` for zero-leakage compression scoring."""
    c = (corpus or "arxiv").strip().lower()
    if c == "arxiv":
        # Vary category slightly by current minute bucket or fetch newest submissions across CS/Math/Physics
        cats = ("cat:cs.AI", "cat:cs.LG", "cat:math.CO", "cat:quant-ph", "cat:cond-mat")
        cat = cats[int(time.time() // 300) % len(cats)]
        url = (
            f"https://export.arxiv.org/api/query?search_query={urllib.parse.quote(cat)}"
            "&sortBy=submittedDate&sortOrder=descending&max_results=30"
        )
        raw = http_get_ipv4(url, timeout=12.0, max_bytes=256_000)
        # Extract clean title+summary blocks so compressor works on real scientific prose + LaTeX
        text = raw.decode("utf-8", errors="replace")
        entries = re.findall(r"<entry>(.*?)</entry>", text, flags=re.S)
        chunks = []
        for ent in entries:
            tm = re.search(r"<title>(.*?)</title>", ent, flags=re.S)
            sm = re.search(r"<summary>(.*?)</summary>", ent, flags=re.S)
            t = re.sub(r"\s+", " ", (tm.group(1) if tm else "")).strip()
            s = re.sub(r"\s+", " ", (sm.group(1) if sm else "")).strip()
            if t or s:
                chunks.append(f"TITLE: {t}\nABSTRACT: {s}\n")
        payload = ("\n".join(chunks)).encode("utf-8")
        if len(payload) < 2048:
            payload = raw
        return payload, f"arxiv:{cat}:{len(entries)}entries"

    if c == "wiki":
        url = (
            "https://en.wikipedia.org/w/api.php?action=query&list=recentchanges"
            "&rcprop=title|user|comment|timestamp|sizes|ids&rclimit=100&format=json"
        )
        raw = http_get_ipv4(url, timeout=12.0, max_bytes=256_000)
        return raw, f"enwiki:recentchanges:{int(time.time())}"

    raise ValueError(f"Unknown corpus {c!r}; choose 'arxiv' or 'wiki'")


_COMPRESS_HARNESS = r'''
import importlib.util, json, sys, time
from pathlib import Path

mod_path = Path(sys.argv[1])
data_path = Path(sys.argv[2])
raw = data_path.read_bytes()

spec = importlib.util.spec_from_file_location("submitted_compressor", str(mod_path))
mod = importlib.util.module_from_spec(spec)
assert spec is not None and spec.loader is not None
spec.loader.exec_module(mod)

if not callable(getattr(mod, "compress", None)) or not callable(getattr(mod, "decompress", None)):
    print(json.dumps({"ok": False, "error": "Module must define compress(data: bytes) -> bytes and decompress(blob: bytes) -> bytes"}))
    raise SystemExit(0)

t0 = time.perf_counter()
blob = mod.compress(raw)
t_comp = time.perf_counter() - t0
if not isinstance(blob, (bytes, bytearray)):
    print(json.dumps({"ok": False, "error": f"compress() must return bytes, got {type(blob).__name__}"}))
    raise SystemExit(0)
blob_b = bytes(blob)

t1 = time.perf_counter()
restored = mod.decompress(blob_b)
t_dec = time.perf_counter() - t1
if not isinstance(restored, (bytes, bytearray)) or bytes(restored) != raw:
    print(json.dumps({"ok": False, "error": "Lossless verification FAILED: decompress(compress(data)) != data"}))
    raise SystemExit(0)

print(json.dumps({
    "ok": True,
    "raw_bytes": len(raw),
    "compressed_bytes": len(blob_b),
    "compress_s": round(t_comp, 4),
    "decompress_s": round(t_dec, 4),
}))
'''


def evaluate_compressor_isolated(
    code: str,
    corpus_bytes: bytes,
    *,
    timeout_sec: int = 12,
    code_mdl_weight: float = 0.25,
) -> dict[str, Any]:
    """Run submitted compressor/decompressor in a network-less bwrap sandbox and score true MDL vs zlib-9."""
    code_bytes = code.encode("utf-8")
    if len(code_bytes) > 65_536:
        return {"ok": False, "error": f"Compressor code too large ({len(code_bytes)}B > 64KB cap)"}
    try:
        compile(code, "submitted_compressor.py", "exec")
    except SyntaxError as e:
        return {"ok": False, "error": f"SyntaxError: {e}"}

    if len(corpus_bytes) < 512:
        return {"ok": False, "error": "Corpus too small (<512B)"}

    zlib_bytes = len(zlib.compress(corpus_bytes, level=9))

    with tempfile.TemporaryDirectory(prefix="ichor_cmp_") as td:
        tdp = Path(td)
        mod_f = tdp / "compressor.py"
        data_f = tdp / "corpus.bin"
        harness_f = tdp / "harness.py"
        mod_f.write_bytes(code_bytes)
        data_f.write_bytes(corpus_bytes)
        harness_f.write_text(_COMPRESS_HARNESS, encoding="utf-8")

        py_exe = "/opt/llms/qwen4-venv/bin/python"
        if not Path(py_exe).exists():
            py_exe = "python3"

        if bwrap_available():
            argv = [
                "bwrap",
                "--ro-bind", "/", "/",
                "--proc", "/proc",
                "--dev", "/dev",
                "--unshare-pid",
                "--unshare-net",
                "--die-with-parent",
                "--tmpfs", "/tmp",
                "--ro-bind", str(tdp), "/tmp/work",
                "--chdir", "/tmp/work",
                "--",
                py_exe, "/tmp/work/harness.py", "/tmp/work/compressor.py", "/tmp/work/corpus.bin",
            ]
        else:
            argv = [py_exe, str(harness_f), str(mod_f), str(data_f)]

        try:
            proc = subprocess.run(
                argv,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": f"Compressor timed out after {timeout_sec}s"}

        if proc.returncode != 0:
            return {"ok": False, "error": f"Compressor crashed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()[:300]}"}

        lines = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
        if not lines:
            return {"ok": False, "error": "Compressor produced no harness output"}
        try:
            res = json.loads(lines[-1])
        except json.JSONDecodeError as e:
            return {"ok": False, "error": f"Invalid harness JSON: {e}"}

        if not res.get("ok"):
            return res

        raw_n = int(res["raw_bytes"])
        comp_n = int(res["compressed_bytes"])
        mdl_n = float(comp_n) + code_mdl_weight * float(len(code_bytes))
        zlib_ratio = zlib_bytes / max(1, raw_n)
        mdl_ratio = mdl_n / max(1, raw_n)
        gain_vs_zlib = zlib_ratio - mdl_ratio  # >0 means strictly beat zlib-9 including code-length MDL!
        return {
            "ok": True,
            "raw_bytes": raw_n,
            "code_bytes": len(code_bytes),
            "compressed_bytes": comp_n,
            "mdl_bytes": round(mdl_n, 1),
            "zlib9_bytes": zlib_bytes,
            "mdl_ratio": round(mdl_ratio, 5),
            "zlib9_ratio": round(zlib_ratio, 5),
            "gain_vs_zlib": round(gain_vs_zlib, 5),
            "compress_s": res["compress_s"],
            "decompress_s": res["decompress_s"],
        }
