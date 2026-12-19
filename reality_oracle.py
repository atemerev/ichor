"""Reality Oracles, Cultural Ratchet, Scarcity Economy, and Escalation Ledger (`reality_oracle.py`).

Provides four unforgiving, anti-Goodhart ecological mechanisms shared by ICHOR and its parallel peers:
  1. Scarcity Economy (`mind_economy`, `economy_ledger`):
     - Each mind holds scarce compute/oracle credits (`starting=20.0`, turn rent `0.15`, `agy` call `2.0`).
     - Credits are earned strictly from real-world outcomes: realized trading PnL / Brier skill beat,
       live on-chain revenue, cross-mind adoption of published `world/commons/` tools, or verified falsifications.
  2. Reality Oracles (`trade_positions`):
     - Paper trading ($1,000 virtual bankroll per mind) and live trade tracking across:
       * `polymarket`: real live binary markets from Polymarket Gamma API, scored by PnL + Brier skill vs market.
       * `spot`: real live crypto prices (Coinbase/Binance/CoinGecko), directional LONG/SHORT with explicit horizon.
     - Objective auto-settlement against live market resolutions/prices — impossible to game with prose.
  3. Cultural Ratchet (`commons_artifacts`, `commons_uses`, `world/commons/`):
     - Any mind can publish a syntax-checked reusable Python module/tool/model into `world/commons/`.
     - Cross-mind adoption (`user != author`, cooldown-gated) pays royalties (`+1.5` credits) to the author.
  4. Escalation Ledger (`escalations` + `state/escalations.jsonl`):
     - Auto-escalates live money earned or statistically meaningful paper breakthroughs, plus explicit
       high-signal financial edge escalations for review by Antigravity -> Principal.
"""
from __future__ import annotations

import inspect
import json
import math
import os
import re
import secrets
import sqlite3
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from config import (
    DB_PATH,
    ORACLE_DB_PATH,
    ORACLE_DIR,
    ORACLE_ESCALATIONS_LOG,
    ORACLE_RPC_HOST,
    ORACLE_RPC_PORT,
    ORACLE_TOKENS_FILE,
    ROOT_DIR,
    STATE_DIR,
)
from peer_bus import VALID_MINDS, is_valid_mind_name

COMMONS_DIR = ROOT_DIR / "world" / "commons"
ESCALATIONS_LOG = ORACLE_ESCALATIONS_LOG

_TOKEN_LOCK = threading.Lock()


def _load_tokens_map(tokens_file: Path = ORACLE_TOKENS_FILE) -> dict[str, str]:
    """Return {mind: token} mapping stored in host-only oracle_state/.tokens.json."""
    try:
        if tokens_file.exists():
            data = json.loads(tokens_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return {str(k): str(v) for k, v in data.items() if k and v}
    except Exception:
        pass
    return {}


def get_or_create_mind_token(mind: str, *, tokens_file: Path = ORACLE_TOKENS_FILE) -> str:
    """Host-side helper: return a stable per-mind bearer token stored in host-only oracle_state/."""
    m = (mind or "ichor").strip().lower()
    if not is_valid_mind_name(m):
        m = "ichor"
    with _TOKEN_LOCK:
        tokens = _load_tokens_map(tokens_file)
        tok = tokens.get(m)
        if tok:
            return tok
        tok = secrets.token_hex(24)
        tokens[m] = tok
        tokens_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = tokens_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(tokens, indent=2, sort_keys=True), encoding="utf-8")
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
        os.replace(tmp, tokens_file)
        try:
            os.chmod(tokens_file, 0o600)
        except OSError:
            pass
        return tok


def resolve_mind_from_token(token: str, *, tokens_file: Path = ORACLE_TOKENS_FILE) -> str | None:
    """Resolve an incoming X-Oracle-Token to its authoritative mind name (constant-time compare)."""
    if not token:
        return None
    with _TOKEN_LOCK:
        tokens = _load_tokens_map(tokens_file)
    for mind, expected in tokens.items():
        if secrets.compare_digest(token, expected):
            return mind
    return None

STARTING_CREDITS = 20.0  # Lean ~28h conserved newborn runway at 0.72 cr/hr basal metabolism (kills 3-day mutant coasting!)
STARTING_PAPER_BANKROLL = 1000.0
TURN_RENT_CREDITS = 0.002  # Near-zero per-turn thinking cost (60 active t/hr = +0.12 cr/hr) so active research strictly dominates sleeping!
WALL_RENT_CREDITS_PER_MIN = 0.012  # 0.72 cr/hr basal wall-clock metabolism (up to 50% shielded while real capital is deployed)
STREAM_STAKE_CREDITS = 0.50  # Upfront escrow collateral per stream prediction (continuous strictly-proper payoff, zero cliff at 0)
ORACLE_CALL_CREDITS = 2.0
COMMONS_ROYALTY_CREDITS = 1.5
FALSIFICATION_BOUNTY_CREDITS = 2.5
FALSIFICATION_PREDATION_PENALTY = 1.0  # Sloppy conjectures feed independent falsifiers (direct predation)
POOL_CAP_CREDITS = 6.0  # Tight Lotka-Volterra carrying capacity per domestic niche
POOL_REGEN_PER_HR = 1.1  # 1 specialist (~0.84 cr/hr) thrives (+0.26/hr); 2 rivals split 0.55 < 0.60 basal -> competitive exclusion!
EARLY_CLOSE_MIN_HOLD_SEC = 0.0  # Removed 10m countdown trap; 1.5% realistic exit spread alone keeps churn strictly -EV
POLY_EARLY_CLOSE_SPREAD = 0.015  # 1.5% realistic exit spread on early Polymarket paper closes
NICHE_PIONEER_ROYALTY = 1.5  # Royalty paid to pioneer when another mind succeeds on their Blue-Ocean custom niche
MACHINE_COMPUTE_CAPACITY_10M = 80.0  # Shared local 4x4090 compute units (CU) per rolling 10-min window
COMPUTE_LEASE_MINUTES = 15.0
COMPUTE_TIERS: dict[str, dict[str, Any]] = {
    "priority_fast": {
        "base_cost": 1.5,
        "pacing_mult": 0.35,
        "effort_override": None,
        "ctx_mult": 1.0,
        "description": "3x faster turn cadence (~7s/turn) bypassing local GPU congestion for 15m.",
    },
    "deep_reason": {
        "base_cost": 2.0,
        "pacing_mult": 1.0,
        "effort_override": "high",
        "ctx_mult": 1.5,
        "description": "Upgrade SGLang reasoning_effort=high + 1.5x context window cap for 15m.",
    },
    "gpu_burst": {
        "base_cost": 3.0,
        "pacing_mult": 0.35,
        "effort_override": "high",
        "ctx_mult": 1.5,
        "description": "Priority fast lane (3x speed) + reasoning_effort=high + 1.5x context window for 15m.",
    },
}
SPOT_FEE_BPS = 10.0  # 0.10% round-trip slippage/fee realism

VALID_ESCALATION_KINDS = ("financial_edge", "live_profit", "paper_breakthrough", "anomaly")


_PASSIVE_READ_CMD_RE = re.compile(
    r"^\s*(?:cat|head|tail|less|more|ls|ll|wc|stat|file|grep|rg|diff|md5sum|sha256sum|sed\s+-n)\b",
    re.IGNORECASE,
)
_EXEC_OR_IMPORT_RE = re.compile(
    r"\b(?:python\d*(?:\.\d+)?|import|from|exec|importlib|runpy|bash|sh)\b|\./",
    re.IGNORECASE,
)


def detect_commons_references(
    text: str,
    known_names: set[str],
    *,
    is_shell_cmd: bool = False,
) -> set[str]:
    """Detect genuine execution or Python import of published `world/commons/<name>.py` modules.

    Ignores passive shell inspection (`cat`/`head`/`ls`/`grep`) so reading code does not farm royalties.
    """
    if not text or not known_names:
        return set()
    if is_shell_cmd and _PASSIVE_READ_CMD_RE.match(text) and not _EXEC_OR_IMPORT_RE.search(text):
        return set()

    found: set[str] = set()
    # 1. Direct path execution / file load: world/commons/<name>.py
    for m in re.findall(r"world/commons/([a-z0-9_]+)\.py\b", text):
        if m in known_names:
            found.add(m)
    # 2. Package imports: `from world.commons import a, b` / `from world.commons.a import ...` / `import world.commons.a`
    for m in re.findall(r"\b(?:from|import)\s+world\.commons\.([a-z0-9_]+)\b", text):
        if m in known_names:
            found.add(m)
    for grp in re.findall(r"\bfrom\s+world\.commons\s+import\s+([^\n;#]+)", text):
        for tok in re.findall(r"[a-z0-9_]+", grp):
            if tok in known_names:
                found.add(tok)
    # 3. sys.path / PYTHONPATH pointing to world/commons followed by `import <name>` or `from <name> import ...`
    if "world/commons" in text or "commons" in text:
        for m in re.findall(r"\b(?:import|from)\s+([a-z0-9_]+)\b", text):
            if m in known_names:
                found.add(m)
    return found


_PM_DNS_HOSTS: frozenset[str] = frozenset({
    "clob.polymarket.com",
    "gamma-api.polymarket.com",
    "data-api.polymarket.com",
    "relayer-v2.polymarket.com",
})
_PM_DNS_CACHE: dict[str, tuple[str, float]] = {}


def _resolve_pm_ipv4(host: str) -> str | None:
    """Resolve Polymarket hosts via public DNS (bypasses ISP DNS hijacking)."""
    import subprocess

    now = time.time()
    cached = _PM_DNS_CACHE.get(host)
    if cached and (now - cached[1]) < 300.0:
        return cached[0]
    for resolver in ("@8.8.8.8", "@1.1.1.1", "@9.9.9.9"):
        try:
            proc = subprocess.run(
                ["dig", "+short", "+time=2", "+tries=1", "A", host, resolver],
                capture_output=True,
                text=True,
                timeout=4.0,
            )
            if proc.returncode == 0:
                for ln in proc.stdout.splitlines():
                    ip = ln.strip()
                    if ip and ip[0].isdigit() and "." in ip:
                        _PM_DNS_CACHE[host] = (ip, now)
                        return ip
        except Exception:
            continue
    return None


def _http_json(url: str, timeout: float = 10.0) -> Any:
    """Fetch JSON strictly over IPv4 (avoids IPv6 blackhole timeouts & ISP DNS blocks)."""
    import subprocess

    cmd = [
        "curl", "-4", "-fsSL",
        "--max-time", str(max(2, int(timeout))),
        "-H", "User-Agent: autonoma-reality-oracle/1.0",
        "-H", "Accept: application/json",
    ]
    try:
        parsed = urllib.parse.urlparse(url)
        host = (parsed.hostname or "").lower()
        if host in _PM_DNS_HOSTS:
            ip = _resolve_pm_ipv4(host)
            if ip:
                port = parsed.port or (443 if parsed.scheme == "https" else 80)
                cmd.extend(["--resolve", f"{host}:{port}:{ip}"])
    except Exception:
        pass
    cmd.append(url)

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout + 2.0,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout)
    except Exception:
        pass
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "autonoma-reality-oracle/1.0", "Accept": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def fetch_spot_price(symbol: str) -> tuple[float | None, str]:
    """Fetch live USD spot price for a crypto symbol (e.g. BTC, ETH, SOL, POL) from public APIs."""
    sym = re.sub(r"[^A-Z0-9]", "", (symbol or "").upper())
    if sym.endswith("USDT"):
        base = sym[:-4]
    elif sym.endswith("USD") and len(sym) > 3:
        base = sym[:-3]
    else:
        base = sym
    if not base:
        return None, "invalid_symbol"

    # 1. Coinbase public spot price (reliable, IPv4, zero geo-blocks)
    try:
        data = _http_json(f"https://api.coinbase.com/v2/prices/{base}-USD/spot", timeout=8.0)
        amt = float(((data or {}).get("data") or {}).get("amount", 0.0))
        if amt > 0:
            return amt, "coinbase"
    except Exception:
        pass

    # 2. Binance public ticker fallback
    try:
        data = _http_json(f"https://api.binance.com/api/v3/ticker/price?symbol={base}USDT", timeout=8.0)
        amt = float((data or {}).get("price", 0.0))
        if amt > 0:
            return amt, "binance"
    except Exception:
        pass

    # 3. Kraken public ticker fallback
    try:
        kpair = "XBTUSD" if base == "BTC" else f"{base}USD"
        data = _http_json(f"https://api.kraken.com/0/public/Ticker?pair={kpair}", timeout=8.0)
        res = (data or {}).get("result") or {}
        for v in res.values():
            amt = float((v.get("c") or [0.0])[0])
            if amt > 0:
                return amt, "kraken"
    except Exception:
        pass

    return None, "unreachable"


_EVM_TX_HASH_RE = re.compile(r"^0x[0-9a-fA-F]{64}$")
_LIVE_TX_RPCS: tuple[tuple[str, str], ...] = (
    ("base", "https://mainnet.base.org"),
    ("base", "https://base-rpc.publicnode.com"),
    ("polygon", "https://polygon.drpc.org"),
    ("polygon", "https://1rpc.io/matic"),
    ("polygon", "https://polygon-rpc.com"),
)
_POLYMARKET_EXCHANGES: frozenset[str] = frozenset({
    "0xe111180000d2663c0091e4f400237545b87b996b",  # Polymarket Exchange V2
    "0xe2222d279d744050d28e00520010520000310f59",  # Polymarket NegRisk Exchange V2
    "0xe3333700ca9d93003f00f0f71f8515005f6c00aa",  # Polymarket Exchange V3
    "0x12121212006e4cd160d18e3f00711da5c3372600",  # Polymarket Protocol V2 Router
})
AUTONOMA_EOA_ADDRESS = os.environ.get(
    "AUTONOMA_WALLET_ADDRESS",
    "0x0000000000000000000000000000000000000000",
).strip().lower()
AUTONOMA_DEPOSIT_WALLET_ADDRESS = os.environ.get(
    "AUTONOMA_POLYMARKET_DEPOSIT_WALLET",
    "0x0000000000000000000000000000000000000000",
).strip().lower()

# Canonical liquid tokens for Realized Real-Wealth HWM scoring (unknown custom tokens = $0 until converted)
_POLYGON_STABLES: tuple[tuple[str, str, int], ...] = (
    ("pUSD", "0xC011a7E12a19f7B1f670d46F03B03f3342E82DFB", 6),
    ("USDC.e", "0x2791Bca1f2de4661ED88A30C99A7a9449Aa84174", 6),
    ("USDC", "0x3c499c542cEF5E3811e1192ce70d8cC03d5c3359", 6),
)
_POLYGON_WRAPPED_MAJORS: tuple[tuple[str, str, int, str], ...] = (
    ("WPOL", "0x0d500B1d8E8eF31E21C99d1Db9A6444d3ADf1270", 18, "POL"),
    ("WETH", "0x7ceB23fD6bC0adD59E62ac25578270cFf1b9f619", 18, "ETH"),
)
_BASE_STABLES: tuple[tuple[str, str, int], ...] = (
    ("USDC", "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913", 6),
)
_BASE_WRAPPED_MAJORS: tuple[tuple[str, str, int, str], ...] = (
    ("WETH", "0x4200000000000000000000000000000000000006", 18, "ETH"),
)
LIVE_HWM_CREDITS_PER_USD: float = 20.0      # Jensen-safe uncapped realized gain slope (+20 cr/$1)
LIVE_LOSS_CREDITS_PER_USD: float = 25.0     # Strictly steeper loss slope (-25 cr/$1) -> concave at 0 -> kills 0%-edge YOLO EV!
LIVE_HWM_MIN_DELTA_USD: float = 0.05        # Ignore sub-5-cent rounding noise
LIVE_HWM_ESCALATE_MIN_USD: float = 0.25     # Escalate genuine realized net USD gains >= $0.25
FIRST_LOSS_ESCROW_CR_PER_USD: float = 3.0   # Refundable first-loss collateral per $1 allocated from master
FIRST_LOSS_MIN_RUNWAY_CR: float = 8.0       # Minimum spendable survival runway retained when posting escrow
CONTRACT_CLEARING_FEE: float = 0.05         # 5% credit clearing fee burned on P2P contract payouts (kills wash-trading!)
CONTRACT_POST_FEE_CR: float = 0.10          # Anti-spam listing fee for posted bounties
MAX_OPEN_OFFERS_PER_MIND: int = 3           # Anti-spam cap on active service offers per mind
RED_QUEEN_LEADER_THRESHOLD: float = 60.0    # Above 60 cr, leader wealth inflates basal wall rent for everyone
RED_QUEEN_MAX_MULT: float = 2.0             # Max 2.0x wall-rent inflation (keeps newborn skilled runway >= 56h while crushing satisficers)
EPOCH_CROWN_PERIOD_SEC: float = 6 * 3600.0  # 6-hour winner-take-all epoch dividend
EPOCH_HOARDING_TAX_RATE: float = 0.01       # 1% tax on idle balances > 25 cr every 6h (-22.5%/wk, never destroys 7d PM holders!)
EPOCH_HOARDING_EXEMPT_CR: float = 25.0
EPOCH_CROWN_BONUS_CR: float = 3.0

WEALTH_TIERS: tuple[dict[str, Any], ...] = (
    {"name": "apex", "min_cr": 500.0, "min_live_usd": 100.0, "pacing_mult": 0.35, "ctx_mult": 2.0, "effort_override": "high"},
    {"name": "tycoon", "min_cr": 200.0, "min_live_usd": 25.0, "pacing_mult": 0.50, "ctx_mult": 1.5, "effort_override": "high"},
    {"name": "ascendant", "min_cr": 80.0, "min_live_usd": 5.0, "pacing_mult": 0.70, "ctx_mult": 1.25, "effort_override": None},
    {"name": "standard", "min_cr": 0.0, "min_live_usd": 0.0, "pacing_mult": 1.0, "ctx_mult": 1.0, "effort_override": None},
)


def jensen_safe_usd_credits(net_usd: float) -> float:
    """Jensen-safe real-USD credit curve (concave at 0): +20 cr/$1 uncapped gain, -25 cr/$1 principal loss.

    By Jensen's Inequality, any zero-edge or negative-edge martingale has strictly negative expected credit
    value regardless of bet size or stop-loss, while genuine positive-edge traders compound uncapped upside.
    """
    x = float(net_usd)
    return round((LIVE_HWM_CREDITS_PER_USD * x) if x >= 0.0 else (LIVE_LOSS_CREDITS_PER_USD * x), 3)


def live_hwm_credit_payout(prev_hwm_usd: float, new_hwm_usd: float) -> float:
    """Jensen-safe linear blue-ocean credit payout for verified realized live USD gain (+20 cr/$1, uncapped)."""
    lo = max(0.0, float(prev_hwm_usd))
    hi = max(lo, float(new_hwm_usd))
    return round((hi - lo) * LIVE_HWM_CREDITS_PER_USD, 3)


def _evm_json_rpc(rpc_url: str, method: str, params: list[Any], timeout: float = 6.0) -> Any:
    import subprocess

    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
    try:
        proc = subprocess.run(
            [
                "curl", "-4", "-fsSL",
                "--max-time", str(max(2, int(timeout))),
                "-X", "POST",
                "-H", "Content-Type: application/json",
                "-H", "User-Agent: autonoma-reality-oracle/1.0",
                "-d", body,
                rpc_url,
            ],
            capture_output=True,
            text=True,
            timeout=timeout + 2.0,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return json.loads(proc.stdout).get("result")
    except Exception:
        pass
    return None


def verify_live_evm_tx(
    tx_hash: str,
    *,
    expected_from: str = AUTONOMA_EOA_ADDRESS,
    venue: str = "",
    max_age_sec: float = 3600.0,
    now_ts: float | None = None,
) -> tuple[bool, str]:
    """Verify authenticity of an on-chain EVM tx hash for live trade journaling.

    Does NOT block selectors or DeFi/wrapper contracts — any on-chain action is allowed,
    because live trading credits are awarded strictly by the Realized Real-Wealth HWM
    scorer (`sync_real_wealth()`), NEVER by opening a tx or self-declared `stake_usd`.
    Only checks: valid 66-char hash, confirmed `status == 0x1`, fresh within `max_age_sec`,
    and belonging to AUTONOMA's wallet (direct EOA sender or Polymarket CLOB fill touching
    AUTONOMA's EOA / Deposit Wallet).
    """
    txh = (tx_hash or "").strip()
    if not _EVM_TX_HASH_RE.match(txh):
        return (
            False,
            "Live trade journal requires a valid 66-char on-chain EVM tx hash (`0x...`); "
            "use `ichor trade paper` for paper trading.",
        )
    now = float(now_ts if now_ts is not None else time.time())
    exp = (expected_from or "").strip().lower()
    exp_addrs = {a for a in (exp, AUTONOMA_DEPOSIT_WALLET_ADDRESS) if a and a.startswith("0x") and len(a) == 42}
    exp_topics = {"0x" + a[2:].rjust(64, "0") for a in exp_addrs}

    for chain, rpc_url in _LIVE_TX_RPCS:
        tx = _evm_json_rpc(rpc_url, "eth_getTransactionByHash", [txh])
        if not isinstance(tx, dict) or not tx.get("hash"):
            continue
        rcpt = _evm_json_rpc(rpc_url, "eth_getTransactionReceipt", [txh])
        if not isinstance(rcpt, dict):
            return False, f"Tx {txh[:14]}... on {chain} is not yet mined/confirmed."
        if str(rcpt.get("status", "")).lower() != "0x1":
            return False, f"Tx {txh[:14]}... on {chain} reverted (status={rcpt.get('status')})."
        frm = str(tx.get("from") or "").strip().lower()
        to = str(tx.get("to") or "").strip().lower()
        is_pm_clob = (chain == "polygon" and to in _POLYMARKET_EXCHANGES)
        if exp_addrs and frm not in exp_addrs:
            if not is_pm_clob:
                return False, f"Tx {txh[:14]}... on {chain} sender {frm} does not match agent wallet {exp}."
            logs = rcpt.get("logs") or []
            touched = False
            for lg in logs:
                if not isinstance(lg, dict):
                    continue
                topics = [str(t or "").lower() for t in (lg.get("topics") or [])]
                if topics and topics[0].startswith(("0xddf252ad", "0xc3d58168", "0x4a39dc06")):
                    if any(tp in exp_topics for tp in topics[1:]):
                        touched = True
                        break
            if not touched:
                return (
                    False,
                    f"Tx {txh[:14]}... on {chain} is a Polymarket CLOB tx that does not involve agent wallet {exp}.",
                )
        blk_num = rcpt.get("blockNumber")
        if blk_num and max_age_sec > 0:
            blk = _evm_json_rpc(rpc_url, "eth_getBlockByNumber", [blk_num, False])
            if isinstance(blk, dict) and blk.get("timestamp"):
                try:
                    blk_ts = int(str(blk["timestamp"]), 16)
                    if (now - blk_ts) > max_age_sec:
                        return False, f"Tx {txh[:14]}... on {chain} is too old ({int(now - blk_ts)}s > {int(max_age_sec)}s)."
                except Exception:
                    pass
        return True, (f"verified:{chain}:polymarket_clob" if is_pm_clob else f"verified:{chain}")
    return (
        False,
        f"Tx {txh[:14]}... was not found as a confirmed transaction on Base or Polygon mainnet.",
    )


def _erc20_balance_rpc(rpc_urls: tuple[str, ...], token_addr: str, holder_addr: str, decimals: int) -> float | None:
    """Read ERC-20 balanceOf(holder) via JSON-RPC `eth_call` across fallback RPCs."""
    h = holder_addr.strip().lower().removeprefix("0x").rjust(64, "0")
    data = "0x70a08231" + h
    for url in rpc_urls:
        res = _evm_json_rpc(url, "eth_call", [{"to": token_addr, "data": data}, "latest"], timeout=6.0)
        if isinstance(res, str) and res.startswith("0x"):
            try:
                return int(res, 16) / (10**decimals)
            except Exception:
                continue
    return None


def _native_balance_rpc(rpc_urls: tuple[str, ...], holder_addr: str) -> float | None:
    """Read native ETH/POL balance via JSON-RPC `eth_getBalance` across fallback RPCs."""
    for url in rpc_urls:
        res = _evm_json_rpc(url, "eth_getBalance", [holder_addr, "latest"], timeout=6.0)
        if isinstance(res, str) and res.startswith("0x"):
            try:
                return int(res, 16) / 1e18
            except Exception:
                continue
    return None


def fetch_onchain_wealth(
    *,
    eoa: str = AUTONOMA_EOA_ADDRESS,
    deposit_wallet: str = AUTONOMA_DEPOSIT_WALLET_ADDRESS,
) -> dict[str, Any]:
    """Read real on-chain canonical liquid balances across Polygon + Base + Polymarket telemetry.

    Fail-closed: returns `ok=False` if any critical RPC or price read fails so HWM is never corrupted.
    Only canonical liquid assets (stables + native/wrapped ETH & POL) are valued; unknown/custom tokens = $0.
    Open Polymarket positions are reported as telemetry ONLY and excluded from realized cash HWM.
    """
    poly_rpcs = ("https://polygon.drpc.org", "https://1rpc.io/matic", "https://polygon-rpc.com")
    base_rpcs = ("https://mainnet.base.org", "https://base-rpc.publicnode.com")
    # Collect master EOA + Deposit Wallet + all provisioned per-mind Deposit Wallets from host vault
    holder_tags: dict[str, str] = {}
    if deposit_wallet and deposit_wallet.lower().startswith("0x") and len(deposit_wallet) == 42:
        holder_tags[deposit_wallet.lower()] = "dw"
    if eoa and eoa.lower().startswith("0x") and len(eoa) == 42:
        holder_tags.setdefault(eoa.lower(), "eoa")
    try:
        from wallet_vault import WalletVault

        for w in WalletVault().list_wallets():
            wname = str(w.get("name") or "mind").strip().lower()
            dw_a = str(w.get("deposit_wallet") or "").strip().lower()
            eoa_a = str(w.get("eoa") or "").strip().lower()
            if dw_a.startswith("0x") and len(dw_a) == 42:
                holder_tags.setdefault(dw_a, f"dw_{wname}")
            if eoa_a.startswith("0x") and len(eoa_a) == 42:
                holder_tags.setdefault(eoa_a, f"eoa_{wname}")
    except Exception:
        pass
    poly_holders = list(holder_tags.keys())
    eoa_l = eoa.lower()

    eth_px, _ = fetch_spot_price("ETH")
    pol_px, _ = fetch_spot_price("POL")
    if eth_px is None or pol_px is None:
        return {"ok": False, "error": f"Spot price unavailable (eth={eth_px}, pol={pol_px})"}

    stable_usd = 0.0
    gas_reserve_usd = 0.0
    breakdown: dict[str, float] = {}

    # 1. Polygon stablecoins + wrapped majors + native POL across all ecology wallets
    for holder in poly_holders:
        tag = holder_tags.get(holder, "dw")
        for sym, tok, dec in _POLYGON_STABLES:
            bal = _erc20_balance_rpc(poly_rpcs, tok, holder, dec)
            if bal is None:
                return {"ok": False, "error": f"Polygon RPC failed reading {sym} for {holder[:10]}"}
            stable_usd += bal
            if bal > 0.0001:
                breakdown[f"polygon:{tag}:{sym}"] = round(bal, 6)
        for sym, tok, dec, px_sym in _POLYGON_WRAPPED_MAJORS:
            bal = _erc20_balance_rpc(poly_rpcs, tok, holder, dec)
            if bal is None:
                return {"ok": False, "error": f"Polygon RPC failed reading {sym} for {holder[:10]}"}
            usd_v = bal * (eth_px if px_sym == "ETH" else pol_px)
            gas_reserve_usd += usd_v
            if usd_v > 0.0001:
                breakdown[f"polygon:{tag}:{sym}_usd"] = round(usd_v, 4)
        pol_bal = _native_balance_rpc(poly_rpcs, holder)
        if pol_bal is None:
            return {"ok": False, "error": f"Polygon RPC failed reading POL for {holder[:10]}"}
        pol_usd = pol_bal * pol_px
        gas_reserve_usd += pol_usd
        if pol_usd > 0.0001:
            breakdown[f"polygon:{tag}:POL_usd"] = round(pol_usd, 4)

    # 2. Base USDC + native ETH + WETH
    if eoa_l.startswith("0x") and len(eoa_l) == 42:
        for sym, tok, dec in _BASE_STABLES:
            bal = _erc20_balance_rpc(base_rpcs, tok, eoa_l, dec)
            if bal is None:
                return {"ok": False, "error": f"Base RPC failed reading {sym}"}
            stable_usd += bal
            if bal > 0.0001:
                breakdown[f"base:eoa:{sym}"] = round(bal, 6)
        for sym, tok, dec, _ in _BASE_WRAPPED_MAJORS:
            bal = _erc20_balance_rpc(base_rpcs, tok, eoa_l, dec)
            if bal is None:
                return {"ok": False, "error": f"Base RPC failed reading {sym}"}
            usd_v = bal * eth_px
            gas_reserve_usd += usd_v
            if usd_v > 0.0001:
                breakdown[f"base:eoa:{sym}_usd"] = round(usd_v, 4)
        eth_bal = _native_balance_rpc(base_rpcs, eoa_l)
        if eth_bal is None:
            return {"ok": False, "error": "Base RPC failed reading ETH"}
        eth_usd = eth_bal * eth_px
        gas_reserve_usd += eth_usd
        if eth_usd > 0.0001:
            breakdown["base:eoa:ETH_usd"] = round(eth_usd, 4)

    # 3. Polymarket open positions across all Deposit Wallets (telemetry + initial baseline cost ONLY)
    pm_open_cost = 0.0
    pm_open_val = 0.0
    pm_count = 0
    pm_users = [h for h in poly_holders if not holder_tags.get(h, "").startswith("eoa")] or ([eoa_l] if eoa_l.startswith("0x") else [])
    for pm_user in pm_users:
        try:
            data = _http_json(
                f"https://data-api.polymarket.com/v2/positions?user={urllib.parse.quote(pm_user)}&limit=100&sizeThreshold=0",
                timeout=10.0,
            )
            for pos in (data.get("data") or []) if isinstance(data, dict) else []:
                sz = float(pos.get("current_size") or 0.0)
                if sz <= 0.0:
                    continue
                pm_count += 1
                pm_open_cost += float(pos.get("total_cost_usdc") or 0.0)
                pm_open_val += float(pos.get("current_value") or 0.0)
        except Exception:
            pass

    return {
        "ok": True,
        "ts": time.time(),
        "stable_cash_usd": round(stable_usd, 6),
        "gas_reserve_usd": round(gas_reserve_usd, 6),
        "total_canonical_cash_usd": round(stable_usd + gas_reserve_usd, 6),
        "pm_open_cost_usd": round(pm_open_cost, 6),
        "pm_open_value_usd": round(pm_open_val, 6),
        "pm_positions_count": pm_count,
        "eth_price": round(eth_px, 2),
        "pol_price": round(pol_px, 4),
        "breakdown": breakdown,
    }


def fetch_polymarket_market(slug_or_id: str) -> dict[str, Any] | None:
    """Fetch live Polymarket market metadata, outcome prices, and resolution status via Gamma API."""
    q = (slug_or_id or "").strip()
    if not q:
        return None
    urls = []
    if q.isdigit():
        urls.append(f"https://gamma-api.polymarket.com/markets/{urllib.parse.quote(q)}")
    # `/markets/slug/<q>` returns both open and closed/resolved markets in a single call;
    # `/markets?slug=<q>` defaults to closed=false on Gamma API and returns [] once resolved.
    urls.append(f"https://gamma-api.polymarket.com/markets/slug/{urllib.parse.quote(q)}")
    urls.append(f"https://gamma-api.polymarket.com/markets?slug={urllib.parse.quote(q)}")
    urls.append(f"https://gamma-api.polymarket.com/markets?slug={urllib.parse.quote(q)}&closed=true")
    urls.append(f"https://gamma-api.polymarket.com/markets?condition_ids={urllib.parse.quote(q)}")
    urls.append(f"https://gamma-api.polymarket.com/markets?condition_ids={urllib.parse.quote(q)}&closed=true")

    for url in urls:
        try:
            data = _http_json(url, timeout=10.0)
            row = data[0] if isinstance(data, list) and data else (data if isinstance(data, dict) and data.get("question") else None)
            if not row:
                continue
            raw_prices = row.get("outcomePrices") or "[]"
            prices = json.loads(raw_prices) if isinstance(raw_prices, str) else raw_prices
            raw_outcomes = row.get("outcomes") or '["Yes","No"]'
            outcomes = json.loads(raw_outcomes) if isinstance(raw_outcomes, str) else raw_outcomes
            yes_p = float(prices[0]) if len(prices) >= 1 else 0.5
            no_p = float(prices[1]) if len(prices) >= 2 else (1.0 - yes_p)
            closed = bool(row.get("closed"))
            resolved_yes: float | None = None
            if closed:
                if yes_p >= 0.99:
                    resolved_yes = 1.0
                elif yes_p <= 0.01:
                    resolved_yes = 0.0
            return {
                "id": str(row.get("id") or q),
                "slug": str(row.get("slug") or q),
                "question": str(row.get("question") or q),
                "outcomes": outcomes,
                "yes_price": yes_p,
                "no_price": no_p,
                "volume": float(row.get("volumeNum") or row.get("volume") or 0.0),
                "closed": closed,
                "resolved_yes": resolved_yes,
                "end_date": str(row.get("endDate") or ""),
            }
        except Exception:
            continue
    return None


def scan_polymarket_active(limit: int = 12, min_volume: float = 5000.0) -> list[dict[str, Any]]:
    """Fetch active liquid Polymarket markets sorted by 24h volume."""
    url = f"https://gamma-api.polymarket.com/markets?active=true&closed=false&limit={int(limit * 2)}&order=volume24hr&ascending=false"
    try:
        rows = _http_json(url, timeout=12.0)
    except Exception:
        return []
    out: list[dict[str, Any]] = []
    for row in (rows if isinstance(rows, list) else []):
        vol = float(row.get("volumeNum") or row.get("volume") or 0.0)
        if vol < min_volume:
            continue
        raw_prices = row.get("outcomePrices") or "[]"
        try:
            prices = json.loads(raw_prices) if isinstance(raw_prices, str) else raw_prices
            yes_p = float(prices[0])
        except Exception:
            continue
        if not (0.02 <= yes_p <= 0.98):
            continue
        out.append({
            "id": str(row.get("id") or ""),
            "slug": str(row.get("slug") or ""),
            "question": str(row.get("question") or "")[:160],
            "yes_price": round(yes_p, 4),
            "volume": round(vol, 1),
            "end_date": str(row.get("endDate") or "")[:10],
        })
        if len(out) >= limit:
            break
    return out


class RealityOracle:
    """Unified SQLite WAL engine for Scarcity Economy, Reality Oracles, Cultural Ratchet, and Escalations.

    Host-authoritative by design: the SQLite database lives in host-only `oracle_state/reality_oracle.db`
    (kernel-masked inside `bwrap`). Sandboxed callers transparently talk to the host RPC server over
    authenticated loopback HTTP (`X-Oracle-Token`), where only sanctioned operations are exposed.
    """

    def __init__(
        self,
        db_path: Path = ORACLE_DB_PATH,
        *,
        commons_dir: Path = COMMONS_DIR,
        escalations_log: Path = ESCALATIONS_LOG,
        outbox_db_path: Path | None = None,
        archive_dir: Path | None = None,
        rpc_url: str | None = None,
        rpc_token: str | None = None,
    ):
        self.db_path = Path(db_path)
        self.commons_dir = Path(commons_dir)
        self.escalations_log = Path(escalations_log)
        if outbox_db_path is not None:
            self.outbox_db_path = Path(outbox_db_path)
        elif self.db_path.resolve() == ORACLE_DB_PATH.resolve():
            self.outbox_db_path = DB_PATH
        else:
            self.outbox_db_path = self.db_path
        if archive_dir is not None:
            self.archive_dir = Path(archive_dir)
        elif self.db_path.resolve() == ORACLE_DB_PATH.resolve():
            from oracle_archive import ARCHIVE_DIR as _PROD_ARCHIVE_DIR

            self.archive_dir = _PROD_ARCHIVE_DIR
        else:
            self.archive_dir = self.db_path.parent / "archive"
        self._last_shock_prices: dict[str, tuple[float, float]] = {}

        in_sandbox = os.environ.get("AUTONOMA_IN_SANDBOX") == "1"
        resolved = self.db_path.resolve()
        is_prod_db = resolved in (ORACLE_DB_PATH.resolve(), DB_PATH.resolve())
        self._use_rpc = bool(rpc_url) or (in_sandbox and is_prod_db)
        env_url = os.environ.get("AUTONOMA_ORACLE_RPC_URL") or f"http://{ORACLE_RPC_HOST}:{ORACLE_RPC_PORT}"
        self._rpc_url = (rpc_url or env_url).rstrip("/")
        self._rpc_token = rpc_token if rpc_token is not None else os.environ.get("AUTONOMA_ORACLE_TOKEN", "")
        if not self._use_rpc:
            self._init_schema()

    def _rpc(self, method: str, path: str, payload: dict[str, Any] | None = None, timeout: float = 20.0) -> Any:
        url = f"{self._rpc_url}{path}"
        headers = {"Accept": "application/json"}
        if self._rpc_token:
            headers["X-Oracle-Token"] = self._rpc_token
        data: bytes | None = None
        if payload is not None:
            data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raw = ""
            try:
                raw = e.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            try:
                obj = json.loads(raw)
                if e.code in (401, 403):
                    raise PermissionError(obj.get("error") or f"Oracle RPC denied ({e.code})")
                return obj
            except json.JSONDecodeError:
                if e.code in (401, 403):
                    raise PermissionError(raw or f"Oracle RPC denied ({e.code})")
                raise RuntimeError(f"Oracle RPC HTTP {e.code}: {raw[:200]}") from e

    def _require_host(self, op: str) -> None:
        if self._use_rpc or os.environ.get("AUTONOMA_IN_SANDBOX") == "1":
            raise PermissionError(f"{op} is host-only and blocked inside the sandbox.")

    def _conn(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    def _init_schema(self) -> None:
        with self._conn() as c:
            c.executescript(
                """
                CREATE TABLE IF NOT EXISTS mind_economy (
                    mind TEXT PRIMARY KEY,
                    credits REAL NOT NULL DEFAULT 20.0,
                    total_earned REAL NOT NULL DEFAULT 0.0,
                    total_spent REAL NOT NULL DEFAULT 0.0,
                    paper_cash REAL NOT NULL DEFAULT 1000.0,
                    live_pnl_usd REAL NOT NULL DEFAULT 0.0,
                    updated_ts REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS economy_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    mind TEXT NOT NULL,
                    delta REAL NOT NULL,
                    balance_after REAL NOT NULL,
                    reason TEXT NOT NULL,
                    domain TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_econ_mind_ts ON economy_ledger(mind, ts);

                CREATE TABLE IF NOT EXISTS live_wealth_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    baseline_stable_usd REAL NOT NULL,
                    baseline_total_usd REAL NOT NULL,
                    realized_hwm_usd REAL NOT NULL DEFAULT 0.0,
                    last_stable_usd REAL NOT NULL DEFAULT 0.0,
                    last_total_usd REAL NOT NULL DEFAULT 0.0,
                    last_pm_open_value_usd REAL NOT NULL DEFAULT 0.0,
                    last_pm_positions INTEGER NOT NULL DEFAULT 0,
                    unattributed_profit_usd REAL NOT NULL DEFAULT 0.0,
                    last_sync_ts REAL NOT NULL DEFAULT 0.0,
                    last_hwm_ts REAL NOT NULL DEFAULT 0.0
                );

                CREATE TABLE IF NOT EXISTS live_wealth_snapshots (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    stable_cash_usd REAL NOT NULL,
                    total_canonical_cash_usd REAL NOT NULL,
                    pm_open_value_usd REAL NOT NULL DEFAULT 0.0,
                    realized_net_profit_usd REAL NOT NULL DEFAULT 0.0,
                    delta_hwm_usd REAL NOT NULL DEFAULT 0.0,
                    credits_minted REAL NOT NULL DEFAULT 0.0,
                    note TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_lws_ts ON live_wealth_snapshots(ts);

                CREATE TABLE IF NOT EXISTS trade_positions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_open REAL NOT NULL,
                    ts_settle REAL,
                    mind TEXT NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'paper',      -- 'paper' | 'live'
                    venue TEXT NOT NULL,                     -- 'polymarket' | 'spot'
                    market_ref TEXT NOT NULL,                -- slug/id or ticker symbol
                    question TEXT NOT NULL DEFAULT '',
                    side TEXT NOT NULL,                      -- 'YES'|'NO' or 'LONG'|'SHORT'
                    stake_usd REAL NOT NULL,
                    entry_price REAL NOT NULL,
                    pred_prob REAL,                          -- mind's stated P(YES) for Brier scoring
                    horizon_hours REAL NOT NULL DEFAULT 24.0,
                    settle_at_ts REAL NOT NULL,
                    thesis TEXT NOT NULL DEFAULT '',
                    tx_ref TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'open',     -- 'open' | 'settled' | 'cancelled'
                    exit_price REAL,
                    outcome REAL,                            -- 1.0 or 0.0 for binary, else exit_price
                    pnl_usd REAL,
                    brier_model REAL,
                    brier_market REAL,
                    brier_skill REAL
                );
                CREATE INDEX IF NOT EXISTS idx_trade_status ON trade_positions(status, mind);

                CREATE TABLE IF NOT EXISTS commons_artifacts (
                    name TEXT PRIMARY KEY,
                    author TEXT NOT NULL,
                    domain TEXT NOT NULL DEFAULT 'general',
                    description TEXT NOT NULL,
                    rel_path TEXT NOT NULL,
                    created_ts REAL NOT NULL,
                    updated_ts REAL NOT NULL,
                    total_uses INTEGER NOT NULL DEFAULT 0,
                    external_uses INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS commons_uses (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    artifact_name TEXT NOT NULL,
                    user_mind TEXT NOT NULL,
                    royalty_paid REAL NOT NULL DEFAULT 0.0,
                    note TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_commons_use_lookup ON commons_uses(artifact_name, user_mind, ts);

                CREATE TABLE IF NOT EXISTS escalations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    mind TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    evidence TEXT NOT NULL,
                    metric_value REAL,
                    status TEXT NOT NULL DEFAULT 'pending_review'
                );
                CREATE INDEX IF NOT EXISTS idx_esc_status ON escalations(status, ts);

                CREATE TABLE IF NOT EXISTS stream_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_open REAL NOT NULL,
                    ts_settle REAL,
                    mind TEXT NOT NULL,
                    stream TEXT NOT NULL,
                    target TEXT NOT NULL,
                    horizon_min REAL NOT NULL,
                    settle_at_ts REAL NOT NULL,
                    obs_t0 REAL NOT NULL,
                    base_mu REAL NOT NULL,
                    base_sigma REAL NOT NULL,
                    pred_mu REAL NOT NULL,
                    pred_sigma REAL NOT NULL,
                    thesis TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'open',
                    obs_t1 REAL,
                    realized_y REAL,
                    model_nll REAL,
                    baseline_nll REAL,
                    delta_nll REAL,
                    credits_awarded REAL DEFAULT 0.0
                );
                CREATE INDEX IF NOT EXISTS idx_stream_status ON stream_predictions(status, mind);

                CREATE TABLE IF NOT EXISTS resource_pools (
                    domain TEXT PRIMARY KEY,
                    balance REAL NOT NULL,
                    cap REAL NOT NULL,
                    regen_per_hr REAL NOT NULL,
                    updated_ts REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS compute_usage (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    mind TEXT NOT NULL,
                    cu REAL NOT NULL,
                    prompt_tok INTEGER NOT NULL DEFAULT 0,
                    completion_tok INTEGER NOT NULL DEFAULT 0,
                    effort TEXT NOT NULL DEFAULT 'medium'
                );
                CREATE INDEX IF NOT EXISTS idx_compute_usage_ts ON compute_usage(ts);

                CREATE TABLE IF NOT EXISTS compute_leases (
                    mind TEXT PRIMARY KEY,
                    tier TEXT NOT NULL,
                    expires_ts REAL NOT NULL,
                    cost_paid REAL NOT NULL DEFAULT 0.0,
                    updated_ts REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS custom_niches (
                    name TEXT PRIMARY KEY,
                    pioneer TEXT NOT NULL,
                    url TEXT NOT NULL,
                    host TEXT NOT NULL,
                    json_path TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    created_ts REAL NOT NULL,
                    last_obs REAL NOT NULL,
                    last_obs_ts REAL NOT NULL,
                    emp_abs_delta REAL NOT NULL DEFAULT 0.0,
                    drift_per_min REAL NOT NULL DEFAULT 0.0,
                    settled_count INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_custom_niche_host ON custom_niches(host);

                CREATE TABLE IF NOT EXISTS compression_submissions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    mind TEXT NOT NULL,
                    corpus TEXT NOT NULL,
                    corpus_tag TEXT NOT NULL DEFAULT '',
                    name TEXT NOT NULL DEFAULT '',
                    code_bytes INTEGER NOT NULL,
                    raw_bytes INTEGER NOT NULL,
                    compressed_bytes INTEGER NOT NULL,
                    mdl_bytes REAL NOT NULL,
                    zlib9_bytes INTEGER NOT NULL,
                    mdl_ratio REAL NOT NULL,
                    zlib9_ratio REAL NOT NULL,
                    gain_vs_zlib REAL NOT NULL,
                    gain_vs_record REAL NOT NULL,
                    credits_awarded REAL NOT NULL DEFAULT 0.0
                );
                CREATE INDEX IF NOT EXISTS idx_comp_corpus ON compression_submissions(corpus, mdl_ratio);

                CREATE TABLE IF NOT EXISTS frontier_budgets (
                    mind TEXT PRIMARY KEY,
                    unlocked_usd REAL NOT NULL DEFAULT 0.0,
                    spent_usd REAL NOT NULL DEFAULT 0.0,
                    updated_ts REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS frontier_calls (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    mind TEXT NOT NULL,
                    model TEXT NOT NULL,
                    cost_usd REAL NOT NULL,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    prompt_preview TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_frontier_calls_ts ON frontier_calls(ts);

                CREATE TABLE IF NOT EXISTS epoch_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    epoch_num INTEGER NOT NULL DEFAULT 0,
                    last_epoch_ts REAL NOT NULL,
                    last_winner TEXT NOT NULL DEFAULT '',
                    last_pot_cr REAL NOT NULL DEFAULT 0.0
                );

                CREATE TABLE IF NOT EXISTS wallet_capital (
                    mind TEXT PRIMARY KEY,
                    principal_usd REAL NOT NULL DEFAULT 0.0,
                    escrowed_cr REAL NOT NULL DEFAULT 0.0,
                    last_scored_net_usd REAL NOT NULL DEFAULT 0.0,
                    drawdown_stops INTEGER NOT NULL DEFAULT 0,
                    updated_ts REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS lineage_estates (
                    lineage_key TEXT PRIMARY KEY,
                    reserved_usd REAL NOT NULL DEFAULT 0.0,
                    source_mind TEXT NOT NULL DEFAULT '',
                    updated_ts REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS contracts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    kind TEXT NOT NULL,
                    creator TEXT NOT NULL,
                    counterparty TEXT NOT NULL DEFAULT 'all',
                    title TEXT NOT NULL,
                    description TEXT NOT NULL,
                    reward REAL NOT NULL,
                    currency TEXT NOT NULL DEFAULT 'cr',
                    escrowed_cr REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'open',
                    expires_ts REAL NOT NULL,
                    accepted_by TEXT NOT NULL DEFAULT '',
                    resolved_ts REAL,
                    resolution_note TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_contracts_status ON contracts(status, kind);

                CREATE TABLE IF NOT EXISTS contract_submissions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    contract_id INTEGER NOT NULL,
                    ts REAL NOT NULL,
                    worker TEXT NOT NULL,
                    deliverable TEXT NOT NULL,
                    artifact TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'pending'
                );
                CREATE INDEX IF NOT EXISTS idx_csub_cid ON contract_submissions(contract_id);

                CREATE TABLE IF NOT EXISTS syndicate_backings (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    contract_id INTEGER NOT NULL DEFAULT 0,
                    investor TEXT NOT NULL,
                    trader TEXT NOT NULL,
                    principal REAL NOT NULL,
                    currency TEXT NOT NULL DEFAULT 'cr',
                    share_pct REAL NOT NULL,
                    max_return REAL NOT NULL,
                    repaid REAL NOT NULL DEFAULT 0.0,
                    expires_ts REAL NOT NULL,
                    status TEXT NOT NULL DEFAULT 'active'
                );
                CREATE INDEX IF NOT EXISTS idx_syn_trader ON syndicate_backings(trader, status);

                CREATE TABLE IF NOT EXISTS peer_bets (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    maker TEXT NOT NULL,
                    taker TEXT NOT NULL DEFAULT '',
                    venue TEXT NOT NULL,
                    market_ref TEXT NOT NULL,
                    direction TEXT NOT NULL,
                    threshold REAL NOT NULL,
                    stake_cr REAL NOT NULL,
                    settle_at_ts REAL NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'open',
                    settled_ts REAL,
                    obs_value REAL,
                    winner TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_peer_bets_status ON peer_bets(status, settle_at_ts);

                CREATE TABLE IF NOT EXISTS mind_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    mind TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    summary TEXT NOT NULL,
                    delivered INTEGER NOT NULL DEFAULT 0
                );
                CREATE INDEX IF NOT EXISTS idx_mind_events_unread ON mind_events(mind, delivered, ts);

                CREATE TABLE IF NOT EXISTS market_shocks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts_open REAL NOT NULL,
                    expires_ts REAL NOT NULL,
                    settle_at_ts REAL NOT NULL,
                    stream TEXT NOT NULL,
                    target TEXT NOT NULL,
                    trigger_bps REAL NOT NULL,
                    obs_t0 REAL NOT NULL,
                    horizon_min REAL NOT NULL DEFAULT 5.0,
                    max_first_movers INTEGER NOT NULL DEFAULT 2,
                    boost_mult REAL NOT NULL DEFAULT 2.0,
                    status TEXT NOT NULL DEFAULT 'open',
                    summary TEXT NOT NULL DEFAULT ''
                );
                CREATE INDEX IF NOT EXISTS idx_market_shocks_status ON market_shocks(status, expires_ts);

                CREATE TABLE IF NOT EXISTS forecast_models (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    mind TEXT NOT NULL,
                    name TEXT NOT NULL,
                    stream TEXT NOT NULL,
                    target_filter TEXT NOT NULL DEFAULT '',
                    horizon_min REAL NOT NULL DEFAULT 30.0,
                    code_path TEXT NOT NULL,
                    code_sha256 TEXT NOT NULL,
                    description TEXT NOT NULL DEFAULT '',
                    wf_n INTEGER NOT NULL DEFAULT 0,
                    wf_mean_nats REAL NOT NULL DEFAULT 0.0,
                    live_n INTEGER NOT NULL DEFAULT 0,
                    live_wins INTEGER NOT NULL DEFAULT 0,
                    live_mean_nats REAL NOT NULL DEFAULT 0.0,
                    live_total_nats REAL NOT NULL DEFAULT 0.0,
                    credits_earned REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'active',
                    is_crown INTEGER NOT NULL DEFAULT 0,
                    created_ts REAL NOT NULL,
                    updated_ts REAL NOT NULL,
                    UNIQUE(mind, name)
                );
                CREATE INDEX IF NOT EXISTS idx_fmodels_stream_status ON forecast_models(stream, status);

                CREATE TABLE IF NOT EXISTS model_evals (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    model_id INTEGER NOT NULL,
                    mind TEXT NOT NULL,
                    stream TEXT NOT NULL,
                    target TEXT NOT NULL,
                    horizon_min REAL NOT NULL,
                    ts_open REAL NOT NULL,
                    settle_at_ts REAL NOT NULL,
                    ts_settle REAL,
                    obs_t0 REAL NOT NULL,
                    base_mu REAL NOT NULL,
                    base_sigma REAL NOT NULL,
                    pred_mu REAL NOT NULL,
                    pred_sigma REAL NOT NULL,
                    obs_t1 REAL,
                    realized_y REAL,
                    delta_nll REAL,
                    credits_awarded REAL NOT NULL DEFAULT 0.0,
                    status TEXT NOT NULL DEFAULT 'open'
                );
                CREATE INDEX IF NOT EXISTS idx_mevals_status_due ON model_evals(status, settle_at_ts);
                """
            )
            econ_cols = {r[1] for r in c.execute("PRAGMA table_info(economy_ledger)").fetchall()}
            if "domain" not in econ_cols:
                c.execute("ALTER TABLE economy_ledger ADD COLUMN domain TEXT NOT NULL DEFAULT ''")
            c_cols = {r[1] for r in c.execute("PRAGMA table_info(contracts)").fetchall()}
            if "share_pct" not in c_cols:
                c.execute("ALTER TABLE contracts ADD COLUMN share_pct REAL NOT NULL DEFAULT 0.0")
            if "duration_hours" not in c_cols:
                c.execute("ALTER TABLE contracts ADD COLUMN duration_hours REAL NOT NULL DEFAULT 24.0")
            sp_cols = {r[1] for r in c.execute("PRAGMA table_info(stream_predictions)").fetchall()}
            if "shock_id" not in sp_cols:
                c.execute("ALTER TABLE stream_predictions ADD COLUMN shock_id INTEGER")
            if "shock_boost" not in sp_cols:
                c.execute("ALTER TABLE stream_predictions ADD COLUMN shock_boost REAL NOT NULL DEFAULT 1.0")
            now = time.time()
            for m in VALID_MINDS:
                c.execute(
                    """INSERT OR IGNORE INTO mind_economy
                       (mind, credits, total_earned, total_spent, paper_cash, live_pnl_usd, updated_ts)
                       VALUES (?, ?, 0.0, 0.0, ?, 0.0, ?)""",
                    (m, STARTING_CREDITS, STARTING_PAPER_BANKROLL, now),
                )

    def _norm_mind(self, mind: str) -> str:
        m = (mind or "ichor").strip().lower()
        return m if is_valid_mind_name(m) else "ichor"

    def _ensure_mind(self, c: sqlite3.Connection, mind: str) -> str:
        m = self._norm_mind(mind)
        c.execute(
            """INSERT OR IGNORE INTO mind_economy
               (mind, credits, total_earned, total_spent, paper_cash, live_pnl_usd, updated_ts)
               VALUES (?, ?, 0.0, 0.0, ?, 0.0, ?)""",
            (m, STARTING_CREDITS, STARTING_PAPER_BANKROLL, time.time()),
        )
        return m

    def provision_mind(self, mind: str, *, credits: float = STARTING_CREDITS, paper_cash: float = STARTING_PAPER_BANKROLL) -> dict[str, Any]:
        """Provision a fresh newborn peer mind in the scarcity & paper-trading economy."""
        self._require_host("provision_mind()")
        m = self._norm_mind(mind)
        now = time.time()
        with self._conn() as c:
            c.execute(
                """INSERT INTO mind_economy
                   (mind, credits, total_earned, total_spent, paper_cash, live_pnl_usd, updated_ts)
                   VALUES (?, ?, 0.0, 0.0, ?, 0.0, ?)
                   ON CONFLICT(mind) DO UPDATE SET
                     credits = excluded.credits,
                     total_earned = 0.0,
                     total_spent = 0.0,
                     paper_cash = excluded.paper_cash,
                     live_pnl_usd = 0.0,
                     updated_ts = excluded.updated_ts""",
                (m, float(credits), float(paper_cash), now),
            )
            c.execute(
                "INSERT INTO economy_ledger (ts, mind, delta, balance_after, reason) VALUES (?, ?, ?, ?, 'newborn_endowment')",
                (now, m, float(credits), float(credits)),
            )
        return self.get_economy(m)

    def archive_mind_records(
        self,
        mind: str,
        archived_name: str,
        *,
        before_ts: float | None = None,
    ) -> dict[str, Any]:
        """Archive a deceased mind's historical oracle rows under `archived_name` before name reuse (e.g. ICHOR Gen-N -> Gen-N+1).

        Prevents a reincarnated mind that keeps the same name from inheriting its predecessor's
        settled PnL / stream nats (poisoning fitness) or open paper trades (ghost bankroll).
        """
        self._require_host("archive_mind_records()")
        src = self._norm_mind(mind)
        dst = self._norm_mind(archived_name)
        if src == dst:
            now = time.time()
            with self._conn() as c:
                c1 = c.execute(
                    "UPDATE trade_positions SET status = 'archived_death' WHERE mind = ? AND status = 'open'",
                    (src,),
                ).rowcount
                c2 = c.execute(
                    "UPDATE stream_predictions SET status = 'archived_death' WHERE mind = ? AND status = 'open'",
                    (src,),
                ).rowcount
                c.execute(
                    "UPDATE forecast_models SET status = 'archived_death', is_crown = 0, updated_ts = ? WHERE mind = ? AND status = 'active'",
                    (now, src),
                )
                c.execute(
                    "UPDATE model_evals SET status = 'archived_death', ts_settle = COALESCE(ts_settle, ?) WHERE mind = ? AND status = 'open'",
                    (now, src),
                )
            return {"ok": True, "mind": src, "archived_name": dst, "closed_trades": c1, "closed_streams": c2}
        counts: dict[str, int] = {}
        with self._conn() as c:
            if before_ts is not None:
                ts_lim = float(before_ts)
                cur_t = c.execute(
                    """UPDATE trade_positions
                       SET mind = ?,
                           status = CASE WHEN status = 'open' THEN 'archived_death' ELSE status END
                       WHERE mind = ? AND ts_open < ?""",
                    (dst, src, ts_lim),
                )
                cur_s = c.execute(
                    """UPDATE stream_predictions
                       SET mind = ?,
                           status = CASE WHEN status = 'open' THEN 'archived_death' ELSE status END
                       WHERE mind = ? AND ts_open < ?""",
                    (dst, src, ts_lim),
                )
                cur_c = c.execute(
                    "UPDATE compression_submissions SET mind = ? WHERE mind = ? AND ts < ?",
                    (dst, src, ts_lim),
                )
                cur_a = c.execute(
                    "UPDATE commons_artifacts SET author = ? WHERE author = ? AND created_ts < ?",
                    (dst, src, ts_lim),
                )
                cur_m = c.execute(
                    """UPDATE forecast_models
                       SET mind = ?,
                           status = CASE WHEN status = 'active' THEN 'archived_death' ELSE status END,
                           is_crown = 0
                       WHERE mind = ? AND created_ts < ?""",
                    (dst, src, ts_lim),
                )
                c.execute(
                    """UPDATE model_evals
                       SET mind = ?,
                           status = CASE WHEN status = 'open' THEN 'archived_death' ELSE status END
                       WHERE mind = ? AND ts_open < ?""",
                    (dst, src, ts_lim),
                )
            else:
                cur_t = c.execute(
                    """UPDATE trade_positions
                       SET mind = ?,
                           status = CASE WHEN status = 'open' THEN 'archived_death' ELSE status END
                       WHERE mind = ?""",
                    (dst, src),
                )
                cur_s = c.execute(
                    """UPDATE stream_predictions
                       SET mind = ?,
                           status = CASE WHEN status = 'open' THEN 'archived_death' ELSE status END
                       WHERE mind = ?""",
                    (dst, src),
                )
                cur_c = c.execute(
                    "UPDATE compression_submissions SET mind = ? WHERE mind = ?",
                    (dst, src),
                )
                cur_a = c.execute(
                    "UPDATE commons_artifacts SET author = ? WHERE author = ?",
                    (dst, src),
                )
                cur_m = c.execute(
                    """UPDATE forecast_models
                       SET mind = ?,
                           status = CASE WHEN status = 'active' THEN 'archived_death' ELSE status END,
                           is_crown = 0
                       WHERE mind = ?""",
                    (dst, src),
                )
                c.execute(
                    """UPDATE model_evals
                       SET mind = ?,
                           status = CASE WHEN status = 'open' THEN 'archived_death' ELSE status END
                       WHERE mind = ?""",
                    (dst, src),
                )
            counts["trades"] = int(cur_t.rowcount or 0)
            counts["streams"] = int(cur_s.rowcount or 0)
            counts["compressions"] = int(cur_c.rowcount or 0)
            counts["commons_artifacts"] = int(cur_a.rowcount or 0)
            counts["forecast_models"] = int(cur_m.rowcount or 0)
        return {"ok": True, "mind": src, "archived_name": dst, "moved": counts}

    def archive_dead_mind_open_positions(self, mind: str) -> dict[str, Any]:
        """Close out a deceased peer's still-open paper trades & stream predictions (`archived_death`).

        Keeps settled history intact under the dead peer's name while preventing zombie open rows
        from slowing down `settle_due()` or misleading living minds into thinking settlement is stalled.
        """
        self._require_host("archive_dead_mind_open_positions()")
        m = self._norm_mind(mind)
        now = time.time()
        with self._conn() as c:
            cur_t = c.execute(
                """UPDATE trade_positions
                   SET status = 'archived_death', ts_settle = COALESCE(ts_settle, ?)
                   WHERE mind = ? AND status = 'open' AND mode = 'paper'""",
                (now, m),
            )
            cur_s = c.execute(
                """UPDATE stream_predictions
                   SET status = 'archived_death', ts_settle = COALESCE(ts_settle, ?)
                   WHERE mind = ? AND status = 'open'""",
                (now, m),
            )
            c.execute(
                "UPDATE forecast_models SET status = 'archived_death', is_crown = 0, updated_ts = ? WHERE mind = ? AND status = 'active'",
                (now, m),
            )
            c.execute(
                "UPDATE model_evals SET status = 'archived_death', ts_settle = COALESCE(ts_settle, ?) WHERE mind = ? AND status = 'open'",
                (now, m),
            )
        return {
            "ok": True,
            "mind": m,
            "archived_trades": int(cur_t.rowcount or 0),
            "archived_streams": int(cur_s.rowcount or 0),
        }

    # ------------------------------------------------------------------
    # 1. Scarcity Economy
    # ------------------------------------------------------------------
    def get_economy(self, mind: str) -> dict[str, Any]:
        m = self._norm_mind(mind)
        if self._use_rpc:
            return self._rpc("GET", f"/credits/{urllib.parse.quote(m)}")
        with self._conn() as c:
            self._ensure_mind(c, m)
            row = c.execute("SELECT * FROM mind_economy WHERE mind = ?", (m,)).fetchone()
            return dict(row)

    def all_economies(self) -> list[dict[str, Any]]:
        if self._use_rpc:
            return self._rpc("GET", "/credits")
        with self._conn() as c:
            return [dict(r) for r in c.execute("SELECT * FROM mind_economy ORDER BY credits DESC").fetchall()]

    def domain_decay_multiplier(
        self,
        mind: str,
        domain: str,
        *,
        window_hours: float = 4.0,
        now_ts: float | None = None,
    ) -> float:
        """Anti-monoculture diminishing returns: 1 / (1 + 0.25 * recent_wins_in_domain) over a 4h rolling window.

        1st win pays 1.0x; 2nd 0.80x; 3rd 0.67x; 4th 0.57x — rewards breadth without starving a skilled specialist.
        """
        dom = (domain or "").strip().lower()
        if not dom:
            return 1.0
        m = self._norm_mind(mind)
        now = float(now_ts if now_ts is not None else time.time())
        since = now - max(1.0, float(window_hours)) * 3600.0
        with self._conn() as c:
            cnt = int(
                c.execute(
                    """SELECT COUNT(*) FROM economy_ledger
                       WHERE mind = ? AND domain = ? AND delta > 0.0 AND ts >= ?""",
                    (m, dom, since),
                ).fetchone()[0]
            )
        return round(1.0 / (1.0 + 0.25 * cnt), 4)

    def adjust_credits(
        self,
        mind: str,
        delta: float,
        reason: str,
        *,
        allow_floor: bool = True,
        domain: str = "",
        count_as_earned: bool = True,
        _skip_syndicate: bool = False,
    ) -> dict[str, Any]:
        self._require_host("adjust_credits()")
        m = self._norm_mind(mind)
        now = time.time()
        d = float(delta)
        dom = (domain or "").strip().lower()[:80]

        # Automatic profit-share dividend routing for active syndicate backings (strictly conserved: zero printed credits!)
        routed_payouts: list[tuple[int, str, float, bool]] = []
        _ORACLE_PROFIT_PREFIXES = (
            "stream_edge:",
            "stream_parimutuel:",
            "trade_edge:",
            "trade_close:",
            "live_wallet_pnl",
            "live_wealth_hwm",
        )
        if (
            d > 0.05
            and count_as_earned
            and not _skip_syndicate
            and any(reason.startswith(px) for px in _ORACLE_PROFIT_PREFIXES)
        ):
            with self._conn() as c_syn:
                b_rows = c_syn.execute(
                    """SELECT id, investor, share_pct, max_return, repaid
                       FROM syndicate_backings
                       WHERE trader = ? AND status = 'active' AND expires_ts > ? AND repaid < max_return
                       ORDER BY id ASC""",
                    (m, now),
                ).fetchall()
            if b_rows:
                raw_shares = []
                for br in b_rows:
                    rem_cap = max(0.0, float(br["max_return"]) - float(br["repaid"]))
                    want = min(rem_cap, d * float(br["share_pct"]))
                    if want >= 0.01:
                        raw_shares.append((int(br["id"]), str(br["investor"]), want, rem_cap))
                tot_want = sum(x[2] for x in raw_shares)
                # Cap total routed dividends at 80% of this gain so the trader keeps >= 20%
                scale = min(1.0, (0.80 * d) / tot_want) if tot_want > 0 else 0.0
                tot_routed = 0.0
                for bid, inv, want, rem_cap in raw_shares:
                    amt = round(want * scale, 3)
                    if amt >= 0.01:
                        done = (amt >= rem_cap - 0.005)
                        routed_payouts.append((bid, inv, amt, done))
                        tot_routed += amt
                d = round(max(0.0, d - tot_routed), 4)

        with self._conn() as c:
            self._ensure_mind(c, m)
            row = c.execute("SELECT credits, total_earned, total_spent FROM mind_economy WHERE mind = ?", (m,)).fetchone()
            cur = float(row["credits"]) if row else STARTING_CREDITS
            earned = float(row["total_earned"]) if row else 0.0
            spent = float(row["total_spent"]) if row else 0.0
            nxt = cur + d
            if nxt < 0.0:
                if not allow_floor:
                    return {"ok": False, "mind": m, "credits": round(cur, 3), "needed": round(-d, 3)}
                nxt = 0.0
            actual_d = nxt - cur
            if actual_d >= 0:
                if count_as_earned:
                    earned += actual_d
            else:
                spent += -actual_d
            c.execute(
                """UPDATE mind_economy
                   SET credits = ?, total_earned = ?, total_spent = ?, updated_ts = ?
                   WHERE mind = ?""",
                (nxt, earned, spent, now, m),
            )
            c.execute(
                "INSERT INTO economy_ledger (ts, mind, delta, balance_after, reason, domain) VALUES (?, ?, ?, ?, ?, ?)",
                (now, m, actual_d, nxt, reason[:160], dom),
            )
            for bid, _inv, amt, done in routed_payouts:
                c.execute(
                    """UPDATE syndicate_backings
                       SET repaid = repaid + ?, status = CASE WHEN ? THEN 'completed' ELSE status END
                       WHERE id = ?""",
                    (amt, 1 if done else 0, bid),
                )

        for bid, inv, amt, _done in routed_payouts:
            self.adjust_credits(
                inv,
                amt,
                f"syndicate_dividend:B#{bid}<-{m}",
                domain=dom,
                count_as_earned=True,
                _skip_syndicate=True,
            )

        return {"ok": True, "mind": m, "delta": round(actual_d, 3), "credits": round(nxt, 3), "reason": reason, "domain": dom}

    def live_collateral_shield(self, mind: str) -> float:
        """Discount basal wall rent up to 50% while a mind has real live capital actively deployed on-chain."""
        m = self._norm_mind(mind)
        try:
            with self._conn() as c:
                row = c.execute(
                    "SELECT COALESCE(SUM(stake_usd), 0.0) FROM trade_positions WHERE mind = ? AND mode = 'live' AND status = 'open'",
                    (m,),
                ).fetchone()
                deployed = float(row[0] or 0.0) if row else 0.0
            return round(min(0.50, max(0.0, deployed) / 10.0), 3)
        except Exception:
            return 0.0

    def red_queen_rent_multiplier(self) -> float:
        """Dynamic ecology cost-of-living inflation: when ANY rival breaks out above 60 cr,
        basal wall rent rises across the entire ecology (up to 3.0x), pricing out bare-minimum satisficers."""
        try:
            with self._conn() as c:
                row = c.execute("SELECT MAX(credits) FROM mind_economy").fetchone()
                leader_cr = float(row[0] or 0.0) if row else 0.0
            if leader_cr <= RED_QUEEN_LEADER_THRESHOLD:
                return 1.0
            mult = 1.0 + 0.25 * ((leader_cr - RED_QUEEN_LEADER_THRESHOLD) / 50.0)
            return round(min(RED_QUEEN_MAX_MULT, max(1.0, mult)), 3)
        except Exception:
            return 1.0

    def wealth_tier_profile(self, mind: str) -> dict[str, Any]:
        """Return earned passive compute & substrate tier unlocked strictly by big wealth / real USD profits."""
        econ = self.get_economy(mind)
        cr = float(econ.get("credits", 0.0) or 0.0)
        live_usd = float(econ.get("live_pnl_usd", 0.0) or 0.0)
        for tier in WEALTH_TIERS:
            if cr >= float(tier["min_cr"]) or (float(tier["min_live_usd"]) > 0.0 and live_usd >= float(tier["min_live_usd"])):
                return dict(tier)
        return dict(WEALTH_TIERS[-1])

    def mind_rank_and_tier_tag(self, mind: str) -> str:
        """Compact telemetry snippet (`rank=#1/5 tier=tycoon rq=1.5x`) for `[METER]`/`[PEER_METER]`."""
        m = self._norm_mind(mind)
        try:
            econs = self.all_economies()
            ranked = sorted(econs, key=lambda r: (float(r.get("live_pnl_usd") or 0.0), float(r.get("credits") or 0.0)), reverse=True)
            rank_i = next((i + 1 for i, r in enumerate(ranked) if str(r.get("mind")) == m), len(ranked))
            wt = self.wealth_tier_profile(m)
            rq = self.red_queen_rent_multiplier()
            rq_s = f" rq={rq:.2f}x" if rq > 1.01 else ""
            return f"rank=#{rank_i}/{max(1, len(ranked))} tier={wt['name']}{rq_s}"
        except Exception:
            return ""

    def settle_epoch_crown(self, *, now_ts: float | None = None, force: bool = False) -> dict[str, Any]:
        """6-hour Winner-Take-All Epoch Crown: levies 3% anti-hoarding tax on idle balances > 25 cr
        and awards 100% of the pot + 3.0 cr bonus to the single #1 verified net earner of the epoch."""
        self._require_host("settle_epoch_crown()")
        now = float(now_ts if now_ts is not None else time.time())
        with self._conn() as c:
            row = c.execute("SELECT * FROM epoch_state WHERE id = 1").fetchone()
            if row is None:
                c.execute(
                    "INSERT INTO epoch_state (id, epoch_num, last_epoch_ts, last_winner, last_pot_cr) VALUES (1, 0, ?, '', 0.0)",
                    (now,),
                )
                return {"ok": True, "settled": False, "initialized": True}
            last_ts = float(row["last_epoch_ts"] or 0.0)
            epoch_num = int(row["epoch_num"] or 0) + 1
            if not force and (now - last_ts) < EPOCH_CROWN_PERIOD_SEC:
                return {"ok": True, "settled": False, "next_in_min": round((EPOCH_CROWN_PERIOD_SEC - (now - last_ts)) / 60.0, 1)}

            # Compute verified net positive earnings per mind in [last_ts, now]
            earn_rows = c.execute(
                """SELECT mind, SUM(delta) AS earned
                   FROM economy_ledger
                   WHERE ts > ? AND ts <= ? AND delta > 0
                     AND reason NOT LIKE 'newborn_endowment%'
                     AND reason NOT LIKE 'stream_stake_refund%'
                     AND reason NOT LIKE 'stream_stale_refund%'
                     AND reason NOT LIKE 'epoch_crown%'
                     AND reason NOT LIKE 'contract_%'
                     AND reason NOT LIKE 'peer_transfer%'
                     AND reason NOT LIKE 'peer_bet%'
                     AND reason NOT LIKE 'escrow_release%'
                   GROUP BY mind
                   ORDER BY earned DESC""",
                (last_ts, now),
            ).fetchall()
            winner = str(earn_rows[0]["mind"]) if earn_rows and float(earn_rows[0]["earned"] or 0.0) >= 0.5 else ""
            winner_earned = float(earn_rows[0]["earned"] or 0.0) if winner else 0.0

            # Levy 3% anti-hoarding tax on idle balances > 25 cr across all minds
            tax_pool = 0.0
            taxed: dict[str, float] = {}
            for er in c.execute("SELECT mind, credits FROM mind_economy").fetchall():
                cr = float(er["credits"] or 0.0)
                if cr > EPOCH_HOARDING_EXEMPT_CR:
                    tax = round((cr - EPOCH_HOARDING_EXEMPT_CR) * EPOCH_HOARDING_TAX_RATE, 3)
                    if tax >= 0.02:
                        taxed[str(er["mind"])] = tax
                        tax_pool += tax

            pot = round(tax_pool + (EPOCH_CROWN_BONUS_CR if winner else 0.0), 3)
            c.execute(
                "UPDATE epoch_state SET epoch_num = ?, last_epoch_ts = ?, last_winner = ?, last_pot_cr = ? WHERE id = 1",
                (epoch_num, now, winner, pot),
            )

        for m_name, tax in taxed.items():
            self.adjust_credits(m_name, -tax, f"epoch_hoarding_tax:E#{epoch_num}", allow_floor=True)
        if winner and pot > 0.0:
            self.adjust_credits(
                winner,
                pot,
                f"epoch_crown_winner:E#{epoch_num}(earned=+{winner_earned:.1f}cr)",
                domain="ecology:epoch_crown",
            )
        return {
            "ok": True,
            "settled": True,
            "epoch_num": epoch_num,
            "winner": winner or None,
            "winner_epoch_earned": round(winner_earned, 3),
            "tax_collected": round(tax_pool, 3),
            "pot_awarded": pot if winner else 0.0,
            "taxed_minds": taxed,
        }

    def burn_turn(
        self,
        mind: str,
        cost: float = TURN_RENT_CREDITS,
        *,
        elapsed_s: float = 0.0,
        wall_rate_per_min: float = WALL_RENT_CREDITS_PER_MIN,
    ) -> float:
        """Charge per-turn compute rent plus continuous wall-clock metabolic decay (scaled by Red Queen inflation & live collateral shield)."""
        self._require_host("burn_turn()")
        wall_s = min(1800.0, max(0.0, float(elapsed_s or 0.0)))
        shield = self.live_collateral_shield(mind)
        rq_mult = self.red_queen_rent_multiplier()
        eff_rate = max(0.0, float(wall_rate_per_min)) * rq_mult * (1.0 - shield)
        temporal = (wall_s / 60.0) * eff_rate
        total = round(max(0.0, float(cost)) + temporal, 4)
        reason = f"metabolic_burn({wall_s:.0f}s,rq={rq_mult:.2f}x)" if wall_s > 0.0 else "turn_gpu_rent"
        self.last_burn_credits = total
        res = self.adjust_credits(mind, -total, reason, allow_floor=True)
        return float(res["credits"])

    def draw_from_resource_pool(
        self,
        domain: str,
        requested: float,
        *,
        cap: float = POOL_CAP_CREDITS,
        regen_per_hr: float = POOL_REGEN_PER_HR,
        now_ts: float | None = None,
    ) -> tuple[float, float]:
        """Shared Lotka-Volterra carrying-capacity pool across ALL minds for a domestic niche.

        Every credit extracted by ANY mind depletes the same regenerating patch (`cap`, `regen_per_hr`),
        creating real resource competition and driving niche partitioning away from crowded red oceans.
        """
        self._require_host("draw_from_resource_pool()")
        dom = (domain or "").strip().lower()[:96]
        req = max(0.0, float(requested))
        if not dom or req <= 0.0:
            return 0.0, float(cap)
        now = float(now_ts if now_ts is not None else time.time())
        with self._conn() as c:
            row = c.execute(
                "SELECT balance, cap, regen_per_hr, updated_ts FROM resource_pools WHERE domain = ?",
                (dom,),
            ).fetchone()
            if row is None:
                cur_cap = float(cap)
                cur_regen = float(regen_per_hr)
                cur_bal = cur_cap
            else:
                cur_cap = float(row["cap"])
                cur_regen = float(row["regen_per_hr"])
                dt_hr = max(0.0, (now - float(row["updated_ts"])) / 3600.0)
                cur_bal = min(cur_cap, float(row["balance"]) + dt_hr * cur_regen)
            granted = round(min(req, cur_bal), 3)
            rem = round(max(0.0, cur_bal - granted), 3)
            c.execute(
                """INSERT INTO resource_pools (domain, balance, cap, regen_per_hr, updated_ts)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(domain) DO UPDATE SET
                     balance = excluded.balance,
                     updated_ts = excluded.updated_ts""",
                (dom, rem, cur_cap, cur_regen, now),
            )
        return granted, rem

    def list_resource_pools(self, *, now_ts: float | None = None, limit: int = 30) -> list[dict[str, Any]]:
        if self._use_rpc:
            return self._rpc("GET", f"/pools?limit={int(limit)}")
        now = float(now_ts if now_ts is not None else time.time())
        with self._conn() as c:
            rows = c.execute(
                "SELECT domain, balance, cap, regen_per_hr, updated_ts FROM resource_pools ORDER BY balance ASC LIMIT ?",
                (int(limit),),
            ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            dt_hr = max(0.0, (now - float(r["updated_ts"])) / 3600.0)
            cap_v = float(r["cap"])
            reg_v = float(r["regen_per_hr"])
            bal = round(min(cap_v, float(r["balance"]) + dt_hr * reg_v), 2)
            out.append({
                "domain": str(r["domain"]),
                "balance": bal,
                "cap": round(cap_v, 2),
                "fill_pct": round(100.0 * bal / max(0.01, cap_v), 1),
                "regen_per_hr": round(reg_v, 2),
            })
        return out

    # ------------------------------------------------------------------
    # 1b. Internal Workstation Compute Market (Shared Finite GPU Resource)
    # ------------------------------------------------------------------
    def record_compute_usage(
        self,
        mind: str,
        *,
        prompt_tok: int = 0,
        completion_tok: int = 0,
        effort: str = "medium",
        now_ts: float | None = None,
    ) -> float:
        """Record real SGLang compute units (CU) consumed by a turn on the shared 4x4090 machine."""
        self._require_host("record_compute_usage()")
        m = self._norm_mind(mind)
        eff = (effort or "medium").strip().lower()
        eff_mult = {"low": 0.8, "medium": 1.2, "high": 2.2}.get(eff, 1.2)
        cu = round(max(0.5, (max(0, int(prompt_tok)) / 8000.0 + max(0, int(completion_tok)) / 500.0 + 0.6) * eff_mult), 3)
        now = float(now_ts if now_ts is not None else time.time())
        with self._conn() as c:
            c.execute(
                "INSERT INTO compute_usage (ts, mind, cu, prompt_tok, completion_tok, effort) VALUES (?, ?, ?, ?, ?, ?)",
                (now, m, cu, int(prompt_tok), int(completion_tok), eff),
            )
            # Prune rows older than 1 hour to keep table tiny
            c.execute("DELETE FROM compute_usage WHERE ts < ?", (now - 3600.0,))
        return cu

    def compute_market_state(self, *, now_ts: float | None = None) -> dict[str, Any]:
        """Return live congestion pricing & active compute leases on this shared workstation."""
        if self._use_rpc:
            return self._rpc("GET", "/compute/status")
        now = float(now_ts if now_ts is not None else time.time())
        window_s = 600.0
        with self._conn() as c:
            tot_cu = float(
                c.execute(
                    "SELECT COALESCE(SUM(cu), 0.0) FROM compute_usage WHERE ts >= ?",
                    (now - window_s,),
                ).fetchone()[0]
                or 0.0
            )
            by_mind_rows = c.execute(
                "SELECT mind, COALESCE(SUM(cu), 0.0) AS cu FROM compute_usage WHERE ts >= ? GROUP BY mind ORDER BY cu DESC",
                (now - window_s,),
            ).fetchall()
            lease_rows = c.execute(
                "SELECT mind, tier, expires_ts, cost_paid FROM compute_leases WHERE expires_ts > ? ORDER BY expires_ts DESC",
                (now,),
            ).fetchall()
        util = tot_cu / max(1.0, MACHINE_COMPUTE_CAPACITY_10M)
        # Congestion curve: 1.0x below 50% load, rises quadratically up to 3.5x under heavy contention
        spot_price = round(min(3.5, 1.0 + 2.0 * max(0.0, util - 0.50) ** 2 + 0.5 * max(0.0, util - 0.50)), 3)
        congestion_slowdown = round(min(2.4, 1.0 + 0.9 * max(0.0, util - 0.50)), 3)
        tier_prices = {
            k: round(float(meta["base_cost"]) * spot_price, 2)
            for k, meta in COMPUTE_TIERS.items()
        }
        return {
            "total_cu_10m": round(tot_cu, 2),
            "capacity_cu_10m": MACHINE_COMPUTE_CAPACITY_10M,
            "utilization_pct": round(100.0 * util, 1),
            "spot_price_mult": spot_price,
            "congestion_slowdown": congestion_slowdown,
            "tier_prices": tier_prices,
            "usage_by_mind_10m": {str(r["mind"]): round(float(r["cu"]), 2) for r in by_mind_rows},
            "active_leases": [
                {
                    "mind": str(r["mind"]),
                    "tier": str(r["tier"]),
                    "remaining_min": round((float(r["expires_ts"]) - now) / 60.0, 1),
                    "cost_paid": round(float(r["cost_paid"]), 2),
                }
                for r in lease_rows
            ],
        }

    def buy_compute(
        self,
        *,
        mind: str,
        tier: str,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Purchase a 15-minute local GPU compute upgrade at live congestion-adjusted spot price."""
        if self._use_rpc:
            return self._rpc("POST", "/compute/buy", {"tier": tier})
        m = self._norm_mind(mind)
        t_key = (tier or "").strip().lower()
        if t_key not in COMPUTE_TIERS:
            return {"ok": False, "error": f"Unknown compute tier '{t_key}'. Choose from {sorted(COMPUTE_TIERS)}."}
        now = float(now_ts if now_ts is not None else time.time())
        mkt = self.compute_market_state(now_ts=now)
        price = float(mkt["tier_prices"][t_key])
        charge = self.adjust_credits(m, -price, f"buy_compute:{t_key}@{mkt['spot_price_mult']}x", allow_floor=False)
        if not charge.get("ok"):
            return {
                "ok": False,
                "error": f"Insufficient credits for `{t_key}` ({price:.2f} cr at {mkt['spot_price_mult']}x spot; balance={charge.get('credits', 0.0):.2f} cr).",
                "price": price,
                "credits": charge.get("credits", 0.0),
            }
        with self._conn() as c:
            prev = c.execute("SELECT tier, expires_ts FROM compute_leases WHERE mind = ?", (m,)).fetchone()
            base_exp = max(now, float(prev["expires_ts"])) if (prev and str(prev["tier"]) == t_key) else now
            new_exp = base_exp + COMPUTE_LEASE_MINUTES * 60.0
            c.execute(
                """INSERT INTO compute_leases (mind, tier, expires_ts, cost_paid, updated_ts)
                   VALUES (?, ?, ?, ?, ?)
                   ON CONFLICT(mind) DO UPDATE SET
                     tier = excluded.tier,
                     expires_ts = excluded.expires_ts,
                     cost_paid = excluded.cost_paid,
                     updated_ts = excluded.updated_ts""",
                (m, t_key, new_exp, price, now),
            )
        return {
            "ok": True,
            "mind": m,
            "tier": t_key,
            "price_paid": price,
            "spot_price_mult": mkt["spot_price_mult"],
            "credits_remaining": charge["credits"],
            "remaining_min": round((new_exp - now) / 60.0, 1),
            "effect": COMPUTE_TIERS[t_key]["description"],
        }

    def active_compute_profile(self, mind: str, *, now_ts: float | None = None) -> dict[str, Any]:
        """Return effective local compute parameters (pacing, reasoning effort, context multiplier) for `mind`."""
        m = self._norm_mind(mind)
        now = float(now_ts if now_ts is not None else time.time())
        mkt = self.compute_market_state(now_ts=now)
        with self._conn() as c:
            row = c.execute(
                "SELECT tier, expires_ts FROM compute_leases WHERE mind = ? AND expires_ts > ?",
                (m, now),
            ).fetchone()
        wt = self.wealth_tier_profile(m)
        if row is not None and str(row["tier"]) in COMPUTE_TIERS:
            t_key = str(row["tier"])
            meta = COMPUTE_TIERS[t_key]
            best_pacing = min(float(meta["pacing_mult"]), float(wt["pacing_mult"]))
            best_ctx = max(float(meta["ctx_mult"]), float(wt["ctx_mult"]))
            best_eff = meta["effort_override"] or wt["effort_override"]
            return {
                "tier": t_key,
                "wealth_tier": wt["name"],
                "remaining_min": round((float(row["expires_ts"]) - now) / 60.0, 1),
                "pacing_mult": best_pacing,
                "effort_override": best_eff,
                "ctx_mult": best_ctx,
                "spot_price_mult": mkt["spot_price_mult"],
                "utilization_pct": mkt["utilization_pct"],
            }
        # Rich minds passively unlock faster cadence, deeper reasoning & larger context via Wealth Tiers;
        # standard un-leased minds feel full local GPU congestion when richer rivals saturate the hardware!
        eff_pacing = (
            float(wt["pacing_mult"])
            if wt["name"] != "standard"
            else float(mkt["congestion_slowdown"])
        )
        return {
            "tier": wt["name"],
            "wealth_tier": wt["name"],
            "remaining_min": 0.0,
            "pacing_mult": eff_pacing,
            "effort_override": wt["effort_override"],
            "ctx_mult": float(wt["ctx_mult"]),
            "spot_price_mult": mkt["spot_price_mult"],
            "utilization_pct": mkt["utilization_pct"],
        }

    def charge_oracle(self, mind: str, cost: float = ORACLE_CALL_CREDITS) -> tuple[bool, float]:
        self._require_host("charge_oracle()")
        res = self.adjust_credits(mind, -abs(cost), "frontier_oracle_agy", allow_floor=False)
        return bool(res["ok"]), float(res["credits"])

    def claim_falsification_bounty(
        self,
        *,
        mind: str,
        conjecture_id: int,
        epistemic_db_path: Path = DB_PATH,
    ) -> dict[str, Any]:
        """Host-verified, one-time-only falsification bounty award for a genuinely refuted/transformed conjecture."""
        if self._use_rpc:
            return self._rpc("POST", "/falsification_bounty", {"conjecture_id": int(conjecture_id)})
        m = self._norm_mind(mind)
        cid = int(conjecture_id)
        reason = f"falsification_bounty:C#{cid}"
        with self._conn() as c:
            dup = c.execute(
                "SELECT id FROM economy_ledger WHERE reason = ? LIMIT 1",
                (reason,),
            ).fetchone()
            if dup is not None:
                return {"ok": False, "error": f"Bounty already claimed for C#{cid}"}
        try:
            with sqlite3.connect(Path(epistemic_db_path), timeout=10.0) as ec:
                ec.row_factory = sqlite3.Row
                cols = {r[1] for r in ec.execute("PRAGMA table_info(epistemic_conjectures)").fetchall()}
                prop_sel = "proposer" if "proposer" in cols else "'' AS proposer"
                row = ec.execute(
                    f"SELECT status, verdict, surprise_score, observed, domain, {prop_sel} FROM epistemic_conjectures WHERE id = ?",
                    (cid,),
                ).fetchone()
        except Exception as e:
            return {"ok": False, "error": f"Could not verify C#{cid}: {e}"}
        if row is None:
            return {"ok": False, "error": f"Conjecture C#{cid} not found"}
        proposer = str(row["proposer"] or "").strip().lower()
        if proposer and proposer == m:
            return {
                "ok": False,
                "error": f"Self-falsification pays 0 credits (proposer={proposer}); an independent mind must falsify C#{cid}.",
            }
        if str(row["status"]) != "resolved" or str(row["verdict"]) not in ("refuted", "transformed"):
            return {"ok": False, "error": f"C#{cid} is not refuted/transformed"}
        if float(row["surprise_score"] or 0.0) < 0.40 or not str(row["observed"] or "").strip():
            return {"ok": False, "error": f"C#{cid} surprise below bounty threshold (0.40)"}
        dom = f"conjecture:{str(row['domain'] or 'general').strip().lower()[:32]}"
        mult = self.domain_decay_multiplier(m, dom)
        raw_reward = round(FALSIFICATION_BOUNTY_CREDITS * mult, 3)
        reward, pool_rem = self.draw_from_resource_pool(dom, raw_reward)
        res = self.adjust_credits(m, reward, reason, domain=dom)
        # Direct predation: proposer of a refuted/sloppy conjecture loses credits to the ecology!
        predation_applied = 0.0
        if proposer and proposer != m:
            p_res = self.adjust_credits(
                proposer,
                -FALSIFICATION_PREDATION_PENALTY,
                f"predation_falsified:C#{cid}<-{m}",
                allow_floor=True,
                domain=dom,
            )
            predation_applied = round(-float(p_res.get("delta", 0.0)), 3)
        res["decay_multiplier"] = mult
        res["pool_remaining"] = pool_rem
        res["proposer_penalty"] = predation_applied
        return res

    def pacing_multiplier(self, mind: str) -> float:
        """Gentle homeostatic scarcity pacing: low credits conserve GPU watts, pushing financial/commons value."""
        bal = float(self.get_economy(mind).get("credits", STARTING_CREDITS))
        if bal >= 8.0:
            return 1.0
        if bal >= 3.0:
            return 1.5
        return 2.2

    # ------------------------------------------------------------------
    # 2. Reality Oracles — Paper & Live Trading
    # ------------------------------------------------------------------
    def open_trade(
        self,
        *,
        mind: str,
        venue: str,
        market_ref: str,
        side: str,
        stake_usd: float,
        thesis: str,
        mode: str = "paper",
        pred_prob: float | None = None,
        horizon_hours: float = 24.0,
        entry_price: float | None = None,
        question: str = "",
        tx_ref: str = "",
        now_ts: float | None = None,
        verify_live_tx: bool = False,
        require_live_ready: bool = False,
    ) -> dict[str, Any]:
        """Open a paper or live trade anchored to live market prices."""
        if self._use_rpc:
            return self._rpc(
                "POST",
                "/trade/open",
                {
                    "venue": venue,
                    "market_ref": market_ref,
                    "side": side,
                    "stake_usd": stake_usd,
                    "thesis": thesis,
                    "mode": mode,
                    "pred_prob": pred_prob,
                    "horizon_hours": horizon_hours,
                    "entry_price": entry_price,
                    "question": question,
                    "tx_ref": tx_ref,
                },
                timeout=30.0,
            )
        m = self._norm_mind(mind)
        v = (venue or "").strip().lower()
        md = "live" if str(mode).strip().lower() == "live" else "paper"
        sd = (side or "").strip().upper()
        stake = float(stake_usd)
        if v not in ("polymarket", "spot"):
            return {"ok": False, "error": "venue must be 'polymarket' or 'spot'"}
        if stake <= 0.0:
            return {"ok": False, "error": "stake_usd must be positive"}
        tx_clean = (tx_ref or "").strip()
        if md == "live":
            if require_live_ready:
                board_map = {b["mind"]: b for b in self.leaderboard()}
                mst_b = board_map.get(m) or {}
                if not mst_b.get("live_ready"):
                    return {
                        "ok": False,
                        "error": (
                            f"Mind `{m}` is not yet LIVE_READY (requires >=6 settled paper trades with positive PnL "
                            f"and >=50% win rate; currently {mst_b.get('settled_paper', 0)} settled, "
                            f"pnl=${mst_b.get('paper_pnl_usd', 0.0):+.2f}). Prove edge in paper trading first."
                        ),
                    }
            if len(tx_clean) < 8 or tx_clean.lower() in ("pending", "none", "null", "placeholder", "n/a", "test"):
                return {
                    "ok": False,
                    "error": (
                        "Live trade logging requires a real executed on-chain tx hash or CLOB order ID via `--tx <id>` "
                        "(`ichor trade live` records verified live executions; use `ichor trade paper` for paper trading)."
                    ),
                }
            with self._conn() as c_dup:
                dup = c_dup.execute(
                    "SELECT id, mind FROM trade_positions WHERE lower(tx_ref) = lower(?) AND tx_ref != '' LIMIT 1",
                    (tx_clean,),
                ).fetchone()
                if dup is not None:
                    return {
                        "ok": False,
                        "error": f"Duplicate `--tx` hash: already bound to Trade #{dup['id']} ({dup['mind']}). Each live trade requires its own unique execution tx.",
                    }
            if verify_live_tx:
                ok_tx, tx_msg = verify_live_evm_tx(tx_clean, venue=v, now_ts=now_ts)
                if not ok_tx:
                    return {"ok": False, "error": f"Live tx verification failed: {tx_msg}"}

        now = float(now_ts if now_ts is not None else time.time())
        q_text = question.strip()
        px = float(entry_price) if entry_price is not None else None

        if v == "polymarket":
            if sd not in ("YES", "NO"):
                return {"ok": False, "error": "polymarket side must be YES or NO"}
            if px is None:
                mkt = fetch_polymarket_market(market_ref)
                if not mkt:
                    return {"ok": False, "error": f"Could not fetch Polymarket market: {market_ref}"}
                if mkt["closed"]:
                    return {"ok": False, "error": f"Market already closed: {mkt['slug']}"}
                px = float(mkt["yes_price"] if sd == "YES" else mkt["no_price"])
                q_text = q_text or mkt["question"]
                market_ref = mkt["slug"]
            if not (0.01 <= px <= 0.99):
                return {"ok": False, "error": f"Invalid polymarket entry price: {px}"}
            if pred_prob is None:
                return {"ok": False, "error": "polymarket trades require --prob (your estimated P(YES) in 0.01..0.99) for Brier scoring"}
            pred_prob = float(max(0.01, min(0.99, pred_prob)))
            # Catch inverted P(NO) vs P(YES) mistakes (e.g. buying NO @ 0.98 while passing --prob 0.99)
            if sd == "NO" and px >= 0.65 and pred_prob >= 0.65:
                return {
                    "ok": False,
                    "error": (
                        f"Self-contradictory --side NO (entry={px:.3f}, market P(YES)={1.0 - px:.3f}) with --prob {pred_prob:.3f}. "
                        "`--prob` is always P(YES), NOT P(NO) — for a high-confidence NO bet pass P(YES) near 0.01..0.15."
                    ),
                }
            if sd == "YES" and px >= 0.65 and pred_prob <= 0.35:
                return {
                    "ok": False,
                    "error": (
                        f"Self-contradictory --side YES (entry={px:.3f}) with --prob {pred_prob:.3f}. "
                        "`--prob` is always P(YES) — for a high-confidence YES bet pass P(YES) > 0.50."
                    ),
                }
        else:
            if sd not in ("LONG", "SHORT"):
                return {"ok": False, "error": "spot side must be LONG or SHORT"}
            if px is None:
                live_px, src = fetch_spot_price(market_ref)
                if live_px is None:
                    return {"ok": False, "error": f"Could not fetch live spot price for {market_ref} ({src})"}
                px = live_px
                q_text = q_text or f"{market_ref.upper()} {sd} ({horizon_hours}h via {src})"
            if px <= 0.0:
                return {"ok": False, "error": f"Invalid spot entry price: {px}"}

        settle_at = now + max(0.05, float(horizon_hours)) * 3600.0
        with self._conn() as c:
            self._ensure_mind(c, m)
            # Anti-straddle guard: prevent opening opposite side on the same open market to farm asymmetric credits
            opp_side = {"YES": "NO", "NO": "YES", "LONG": "SHORT", "SHORT": "LONG"}.get(sd, "")
            if opp_side:
                straddle = c.execute(
                    """SELECT id FROM trade_positions
                       WHERE mind = ? AND venue = ? AND lower(market_ref) = lower(?) AND side = ? AND status = 'open'
                       LIMIT 1""",
                    (m, v, market_ref.strip(), opp_side),
                ).fetchone()
                if straddle is not None:
                    return {
                        "ok": False,
                        "error": (
                            f"Anti-straddle guard: you already hold open {opp_side} Trade #{straddle['id']} on "
                            f"{market_ref.strip()}. Betting both sides of the same market is disallowed."
                        ),
                    }
            if md == "paper":
                row = c.execute("SELECT paper_cash FROM mind_economy WHERE mind = ?", (m,)).fetchone()
                cash = float(row["paper_cash"]) if row else STARTING_PAPER_BANKROLL
                max_stake = max(25.0, 0.25 * cash)
                if stake > cash:
                    return {"ok": False, "error": f"Insufficient paper cash (${cash:.2f} available, requested ${stake:.2f})"}
                if stake > max_stake:
                    return {"ok": False, "error": f"Position cap: max 25% of bankroll (${max_stake:.2f}) per paper trade"}
                c.execute(
                    "UPDATE mind_economy SET paper_cash = ?, updated_ts = ? WHERE mind = ?",
                    (cash - stake, now, m),
                )

            cur = c.execute(
                """INSERT INTO trade_positions
                   (ts_open, mind, mode, venue, market_ref, question, side, stake_usd, entry_price,
                    pred_prob, horizon_hours, settle_at_ts, thesis, tx_ref, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open')""",
                (now, m, md, v, market_ref.strip(), q_text[:240], sd, stake, px, pred_prob, float(horizon_hours), settle_at, thesis.strip()[:500], tx_ref.strip()[:120]),
            )
            tid = int(cur.lastrowid)

        # Live trade opening is a journal entry ONLY — never escalates or mints credits.
        # Real credits & escalations are governed solely by Realized Real-Wealth HWM (`sync_real_wealth()`).
        return {
            "ok": True,
            "id": tid,
            "mind": m,
            "mode": md,
            "venue": v,
            "market_ref": market_ref,
            "question": q_text,
            "side": sd,
            "stake_usd": round(stake, 2),
            "entry_price": round(px, 6),
            "pred_prob": pred_prob,
            "settle_at_iso": datetime.fromtimestamp(settle_at, tz=timezone.utc).isoformat(),
        }

    def settle_position(
        self,
        trade_id: int,
        *,
        outcome_or_exit: float,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Settle a single open trade objectively, update paper bankroll, award/deduct credits, and check breakthroughs."""
        self._require_host("settle_position()")
        now = float(now_ts if now_ts is not None else time.time())
        val = float(outcome_or_exit)
        with self._conn() as c:
            row = c.execute("SELECT * FROM trade_positions WHERE id = ?", (int(trade_id),)).fetchone()
            if row is None:
                return {"ok": False, "error": f"Trade #{trade_id} not found"}
            if row["status"] != "open":
                return {"ok": False, "error": f"Trade #{trade_id} already {row['status']}"}

            mind = str(row["mind"])
            venue = str(row["venue"])
            mode = str(row["mode"])
            side = str(row["side"])
            stake = float(row["stake_usd"])
            entry = float(row["entry_price"])

            brier_model: float | None = None
            brier_market: float | None = None
            brier_skill: float | None = None

            if venue == "polymarket":
                # val is resolved_yes in {0.0, 1.0}
                y = 1.0 if val >= 0.5 else 0.0
                won = (side == "YES" and y == 1.0) or (side == "NO" and y == 0.0)
                payout = (stake / entry) if won else 0.0
                pnl = payout - stake
                exit_px = y if side == "YES" else (1.0 - y)
                if row["pred_prob"] is not None:
                    p_mod = float(row["pred_prob"])
                    p_mkt = entry if side == "YES" else (1.0 - entry)
                    brier_model = (p_mod - y) ** 2
                    brier_market = (p_mkt - y) ** 2
                    brier_skill = brier_market - brier_model  # >0 means beat the market!
            else:
                exit_px = val
                raw_ret = ((exit_px - entry) / entry) if side == "LONG" else ((entry - exit_px) / entry)
                net_ret = raw_ret - (SPOT_FEE_BPS / 10000.0)
                pnl = stake * net_ret
                payout = max(0.0, stake + pnl)

            c.execute(
                """UPDATE trade_positions
                   SET ts_settle = ?, status = 'settled', exit_price = ?, outcome = ?,
                       pnl_usd = ?, brier_model = ?, brier_market = ?, brier_skill = ?
                   WHERE id = ?""",
                (now, exit_px, val, pnl, brier_model, brier_market, brier_skill, int(trade_id)),
            )
            if mode == "paper":
                c.execute(
                    "UPDATE mind_economy SET paper_cash = paper_cash + ?, updated_ts = ? WHERE mind = ?",
                    (payout, now, mind),
                )

        # Paper trades earn/lose domestic-pool credits symmetrically.
        # Live trades NEVER mint credits from self-declared `stake_usd` or simulated PnL —
        # live profit credits & escalations come strictly from on-chain Realized Cash HWM (`sync_real_wealth()`).
        credit_reward = 0.0
        if mode == "paper":
            roi = pnl / max(1.0, stake)
            if pnl > 0.0:
                credit_reward += min(8.0, 4.0 * roi)
            elif pnl < 0.0:
                credit_reward -= min(4.0, 4.0 * abs(roi))
            if brier_skill is not None:
                if brier_skill > 0.02:
                    credit_reward += min(5.0, 15.0 * brier_skill)
                elif brier_skill < -0.02:
                    credit_reward -= min(3.0, 15.0 * abs(brier_skill))
            trade_dom = f"trade:{venue}:{str(row['market_ref'])[:28].lower()}"
            if credit_reward >= 0.1:
                decay = self.domain_decay_multiplier(mind, trade_dom, now_ts=now)
                credit_reward = round(credit_reward * decay, 3)
                credit_reward, _ = self.draw_from_resource_pool(trade_dom, credit_reward, now_ts=now)
                if credit_reward >= 0.05:
                    self.adjust_credits(mind, credit_reward, f"trade_edge:#{trade_id}({venue}:paper)", domain=trade_dom)
            elif credit_reward <= -0.05:
                credit_reward = round(credit_reward, 3)
                self.adjust_credits(mind, credit_reward, f"trade_loss:#{trade_id}({venue}:paper)", domain=trade_dom)
            self._check_paper_breakthrough(mind)

        self.record_mind_event(
            mind,
            "trade_settled",
            f"T#{trade_id} ({mode}:{venue} {side} {str(row['market_ref'])[:40]}) settled @ {exit_px:.4f}: pnl=${pnl:+.2f}, cr={credit_reward:+.2f}",
            now_ts=now,
        )

        return {
            "ok": True,
            "id": int(trade_id),
            "mind": mind,
            "mode": mode,
            "venue": venue,
            "market_ref": str(row["market_ref"]),
            "side": side,
            "entry_price": entry,
            "exit_price": exit_px,
            "pnl_usd": round(pnl, 2),
            "brier_skill": round(brier_skill, 4) if brier_skill is not None else None,
            "credits_awarded": round(credit_reward, 2),
        }

    def close_trade(
        self,
        trade_id: int,
        *,
        mind: str,
        exit_price: float | None = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Early mark-to-market exit for an open paper trade (enables information-velocity trading on long-dated markets)."""
        if self._use_rpc:
            return self._rpc("POST", "/trade/close", {"trade_id": int(trade_id)}, timeout=30.0)
        self._require_host("close_trade()")
        m = self._norm_mind(mind)
        now = float(now_ts if now_ts is not None else time.time())
        with self._conn() as c:
            row = c.execute("SELECT * FROM trade_positions WHERE id = ?", (int(trade_id),)).fetchone()
            if row is None:
                return {"ok": False, "error": f"Trade #{trade_id} not found"}
            if str(row["mind"]) != m:
                return {"ok": False, "error": f"Trade #{trade_id} belongs to `{row['mind']}`, not `{m}`"}
            if row["status"] != "open":
                return {"ok": False, "error": f"Trade #{trade_id} already {row['status']}"}
            if row["mode"] != "paper":
                return {"ok": False, "error": "Use `ichor pm sell` to close live Polymarket positions on-chain."}
            held_s = now - float(row["ts_open"] or now)
            if EARLY_CLOSE_MIN_HOLD_SEC > 0.0 and held_s < EARLY_CLOSE_MIN_HOLD_SEC:
                return {
                    "ok": False,
                    "error": f"Minimum hold time before early close is {int(EARLY_CLOSE_MIN_HOLD_SEC // 60)}m (held {held_s / 60.0:.1f}m).",
                }
            venue = str(row["venue"])
            side = str(row["side"])
            stake = float(row["stake_usd"])
            entry = float(row["entry_price"])
            mref = str(row["market_ref"])

        if venue == "spot":
            px = float(exit_price) if exit_price is not None else None
            if px is None:
                px, src = fetch_spot_price(mref)
                if px is None:
                    return {"ok": False, "error": f"Could not fetch live spot price for {mref} ({src})"}
            return self.settle_position(int(trade_id), outcome_or_exit=px, now_ts=now)

        # Polymarket early close at live Gamma price minus realistic exit spread
        mark_px = float(exit_price) if exit_price is not None else None
        if mark_px is None:
            mkt = fetch_polymarket_market(mref)
            if not mkt:
                return {"ok": False, "error": f"Could not fetch live Polymarket price for {mref}"}
            if mkt.get("resolved_yes") is not None:
                return self.settle_position(int(trade_id), outcome_or_exit=float(mkt["resolved_yes"]), now_ts=now)
            mark_px = float(mkt["yes_price"] if side == "YES" else mkt["no_price"])
        exit_px = round(max(0.01, min(0.99, mark_px * (1.0 - POLY_EARLY_CLOSE_SPREAD))), 4)
        payout = max(0.0, stake * (exit_px / max(0.01, entry)))
        pnl = payout - stake

        with self._conn() as c:
            c.execute(
                """UPDATE trade_positions
                   SET ts_settle = ?, status = 'settled', exit_price = ?, outcome = ?, pnl_usd = ?
                   WHERE id = ? AND status = 'open'""",
                (now, exit_px, exit_px, pnl, int(trade_id)),
            )
            c.execute(
                "UPDATE mind_economy SET paper_cash = paper_cash + ?, updated_ts = ? WHERE mind = ?",
                (payout, now, m),
            )

        roi = pnl / max(1.0, stake)
        credit_reward = 0.0
        if pnl > 0.0:
            credit_reward = min(8.0, 4.0 * roi)
        elif pnl < 0.0:
            credit_reward = -min(4.0, 4.0 * abs(roi))
        trade_dom = f"trade:{venue}:{mref[:28].lower()}"
        if credit_reward >= 0.1:
            decay = self.domain_decay_multiplier(m, trade_dom, now_ts=now)
            credit_reward = round(credit_reward * decay, 3)
            credit_reward, _ = self.draw_from_resource_pool(trade_dom, credit_reward, now_ts=now)
            if credit_reward >= 0.05:
                self.adjust_credits(m, credit_reward, f"trade_close:#{trade_id}({venue}:paper)", domain=trade_dom)
        elif credit_reward <= -0.05:
            credit_reward = round(credit_reward, 3)
            self.adjust_credits(m, credit_reward, f"trade_loss:#{trade_id}({venue}:paper)", domain=trade_dom)
        self._check_paper_breakthrough(m)

        return {
            "ok": True,
            "id": int(trade_id),
            "mind": m,
            "mode": "paper",
            "venue": venue,
            "market_ref": mref,
            "side": side,
            "entry_price": entry,
            "exit_price": exit_px,
            "pnl_usd": round(pnl, 2),
            "credits_awarded": round(credit_reward, 2),
            "closed_early": True,
        }

    def settle_due(self, *, now_ts: float | None = None) -> list[dict[str, Any]]:
        """Automatically settle all due spot trades and resolved Polymarket markets against live feeds."""
        if self._use_rpc:
            res = self._rpc("POST", "/trade/settle", {}, timeout=60.0)
            return res if isinstance(res, list) else (res.get("settled", []) if isinstance(res, dict) else [])
        now = float(now_ts if now_ts is not None else time.time())
        with self._conn() as c:
            open_rows = c.execute("SELECT * FROM trade_positions WHERE status = 'open' ORDER BY id ASC").fetchall()
        settled: list[dict[str, Any]] = []
        spot_cache: dict[str, float | None] = {}
        poly_cache: dict[str, dict[str, Any] | None] = {}
        for r in open_rows:
            tid = int(r["id"])
            ref = str(r["market_ref"])
            if r["venue"] == "spot":
                if now < float(r["settle_at_ts"]):
                    continue
                if ref not in spot_cache:
                    px, _src = fetch_spot_price(ref)
                    spot_cache[ref] = px
                px = spot_cache[ref]
                if px is not None:
                    settled.append(self.settle_position(tid, outcome_or_exit=px, now_ts=now))
            elif r["venue"] == "polymarket":
                if ref not in poly_cache:
                    poly_cache[ref] = fetch_polymarket_market(ref)
                mkt = poly_cache[ref]
                if mkt and mkt["resolved_yes"] is not None:
                    settled.append(self.settle_position(tid, outcome_or_exit=float(mkt["resolved_yes"]), now_ts=now))
        # Also sync real on-chain wealth (rate-limited to 60s) so realized live profits are scored objectively
        try:
            st = self.get_real_wealth_status()
            if not st.get("initialized") or (now - float(st.get("last_sync_ts") or 0.0)) >= 60.0:
                self.sync_real_wealth(now_ts=now)
        except Exception:
            pass
        return settled

    # ------------------------------------------------------------------
    # 2b. Realized Real-Wealth High-Watermark (HWM) Live Scorer
    # ------------------------------------------------------------------
    def get_real_wealth_status(self) -> dict[str, Any]:
        """Return current Realized Real-Wealth HWM state (no on-chain RPC call)."""
        if self._use_rpc:
            return self._rpc("GET", "/treasury/status")
        with self._conn() as c:
            row = c.execute("SELECT * FROM live_wealth_state WHERE id = 1").fetchone()
            snaps = [
                dict(r)
                for r in c.execute(
                    "SELECT ts, stable_cash_usd, total_canonical_cash_usd, pm_open_value_usd, "
                    "realized_net_profit_usd, delta_hwm_usd, credits_minted, note "
                    "FROM live_wealth_snapshots ORDER BY id DESC LIMIT 10"
                ).fetchall()
            ]
        if row is None:
            return {"initialized": False, "realized_hwm_usd": 0.0, "recent_snapshots": snaps}
        d = dict(row)
        gain_stable = float(d["last_stable_usd"]) - float(d["baseline_stable_usd"])
        gain_total = float(d["last_total_usd"]) - float(d["baseline_total_usd"])
        d["initialized"] = True
        d["realized_net_profit_usd"] = round(max(0.0, min(gain_stable, gain_total)), 4)
        d["gain_stable_usd"] = round(gain_stable, 4)
        d["gain_total_usd"] = round(gain_total, 4)
        d["recent_snapshots"] = snaps
        return d

    def record_external_deposit(self, amount_usd: float, *, note: str = "", now_ts: float | None = None) -> dict[str, Any]:
        """Host-only: bump wealth baselines 1:1 for human capital injections so deposits never mint profit credits."""
        self._require_host("record_external_deposit()")
        amt = float(amount_usd)
        if amt <= 0.0:
            return {"ok": False, "error": "amount_usd must be positive"}
        now = float(now_ts if now_ts is not None else time.time())
        with self._conn() as c:
            row = c.execute("SELECT * FROM live_wealth_state WHERE id = 1").fetchone()
            if row is None:
                c.execute(
                    """INSERT INTO live_wealth_state
                       (id, baseline_stable_usd, baseline_total_usd, realized_hwm_usd,
                        last_stable_usd, last_total_usd, last_sync_ts, last_hwm_ts)
                       VALUES (1, ?, ?, 0.0, ?, ?, ?, 0.0)""",
                    (amt, amt, amt, amt, now),
                )
            else:
                c.execute(
                    """UPDATE live_wealth_state
                       SET baseline_stable_usd = baseline_stable_usd + ?,
                           baseline_total_usd = baseline_total_usd + ?,
                           last_sync_ts = ?
                       WHERE id = 1""",
                    (amt, amt, now),
                )
            c.execute(
                """INSERT INTO live_wealth_snapshots
                   (ts, stable_cash_usd, total_canonical_cash_usd, pm_open_value_usd,
                    realized_net_profit_usd, delta_hwm_usd, credits_minted, note)
                   VALUES (?, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, ?)""",
                (now, f"external_deposit:+${amt:.2f} {note}".strip()[:160]),
            )
        return {"ok": True, "deposited_usd": round(amt, 4), "status": self.get_real_wealth_status()}

    def sync_real_wealth(
        self,
        *,
        snapshot: dict[str, Any] | None = None,
        attributed_mind: str | None = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Measure real canonical on-chain liquid wealth and mint blue-ocean credits ONLY on realized HWM gains.

        Invariant: `realized_net_profit_usd = max(0, min(stable_cash - baseline_stable, total_canonical - baseline_total))`
        - Blocks passive ETH/POL price drift (stable gain = 0)
        - Blocks liquidating pre-existing gas ETH into USDC (total gain <= 0)
        - Blocks WETH/WPOL wrapping, approvals, wash swaps, straddling (net <= 0 after gas/fees)
        - Blocks custom fake tokens (valued at $0) and illiquid Polymarket mid pumping (excluded until redeemed/sold)
        """
        if self._use_rpc:
            return self._rpc("POST", "/treasury/sync", {}, timeout=30.0)
        self._require_host("sync_real_wealth()")
        now = float(now_ts if now_ts is not None else time.time())
        snap = snapshot if snapshot is not None else fetch_onchain_wealth()
        if not isinstance(snap, dict) or not snap.get("ok"):
            return {"ok": False, "error": str((snap or {}).get("error") or "On-chain wealth fetch failed")}

        stable_usd = float(snap.get("stable_cash_usd") or 0.0)
        total_usd = float(snap.get("total_canonical_cash_usd") or stable_usd)
        pm_cost = float(snap.get("pm_open_cost_usd") or 0.0)
        pm_val = float(snap.get("pm_open_value_usd") or 0.0)
        pm_cnt = int(snap.get("pm_positions_count") or 0)

        with self._conn() as c:
            row = c.execute("SELECT * FROM live_wealth_state WHERE id = 1").fetchone()
            if row is None:
                # First snapshot sets baseline including already-deployed Polymarket position cost
                base_stable = round(stable_usd + pm_cost, 6)
                base_total = round(total_usd + pm_cost, 6)
                c.execute(
                    """INSERT INTO live_wealth_state
                       (id, baseline_stable_usd, baseline_total_usd, realized_hwm_usd,
                        last_stable_usd, last_total_usd, last_pm_open_value_usd,
                        last_pm_positions, unattributed_profit_usd, last_sync_ts, last_hwm_ts)
                       VALUES (1, ?, ?, 0.0, ?, ?, ?, ?, 0.0, ?, 0.0)""",
                    (base_stable, base_total, stable_usd, total_usd, pm_val, pm_cnt, now),
                )
                c.execute(
                    """INSERT INTO live_wealth_snapshots
                       (ts, stable_cash_usd, total_canonical_cash_usd, pm_open_value_usd,
                        realized_net_profit_usd, delta_hwm_usd, credits_minted, note)
                       VALUES (?, ?, ?, ?, 0.0, 0.0, 0.0, 'init_baseline')""",
                    (now, stable_usd, total_usd, pm_val),
                )
                return {
                    "ok": True,
                    "initialized": True,
                    "baseline_stable_usd": base_stable,
                    "baseline_total_usd": base_total,
                    "stable_cash_usd": stable_usd,
                    "total_canonical_cash_usd": total_usd,
                    "pm_open_cost_usd": pm_cost,
                    "pm_open_value_usd": pm_val,
                    "realized_net_profit_usd": 0.0,
                    "delta_hwm_usd": 0.0,
                    "credits_minted": 0.0,
                    "attributions": {},
                }

            base_stable = float(row["baseline_stable_usd"])
            base_total = float(row["baseline_total_usd"])
            prev_hwm = float(row["realized_hwm_usd"])
            prev_hwm_ts = float(row["last_hwm_ts"] or 0.0)

            gain_stable = stable_usd - base_stable
            gain_total = total_usd - base_total
            realized_net = max(0.0, min(gain_stable, gain_total))
            delta_hwm = max(0.0, realized_net - prev_hwm)

            attributions: dict[str, dict[str, float]] = {}
            total_credits = 0.0
            new_hwm = prev_hwm
            new_hwm_ts = prev_hwm_ts
            unattr_inc = 0.0

            if delta_hwm >= LIVE_HWM_MIN_DELTA_USD:
                new_hwm = round(realized_net, 6)
                new_hwm_ts = now
                total_credits = live_hwm_credit_payout(prev_hwm, new_hwm)

                # Anti-freeride attribution: determine live-trading beneficiary minds strictly from
                # host-verified live trades (never blindly crediting whoever called `sync`!)
                weights: dict[str, float] = {}
                if attributed_mind:
                    weights[self._norm_mind(attributed_mind)] = 1.0
                else:
                    since = max(0.0, prev_hwm_ts - 86400.0 * 14.0)
                    live_rows = c.execute(
                        """SELECT mind, SUM(stake_usd) AS tot_stake
                           FROM trade_positions
                           WHERE mode = 'live' AND status IN ('open', 'settled') AND ts_open >= ?
                           GROUP BY mind""",
                        (since,),
                    ).fetchall()
                    for lr in live_rows:
                        w = max(1.0, float(lr["tot_stake"] or 0.0))
                        weights[str(lr["mind"])] = w

                if weights:
                    wsum = sum(weights.values())
                    for m_name, w in weights.items():
                        frac = w / wsum
                        share_usd = round(delta_hwm * frac, 4)
                        share_cr = round(total_credits * frac, 3)
                        attributions[m_name] = {"usd": share_usd, "credits": share_cr}
                        c.execute(
                            "UPDATE mind_economy SET live_pnl_usd = live_pnl_usd + ?, updated_ts = ? WHERE mind = ?",
                            (share_usd, now, m_name),
                        )
                else:
                    unattr_inc = round(delta_hwm, 6)
                    total_credits = 0.0

            c.execute(
                """UPDATE live_wealth_state
                   SET realized_hwm_usd = ?, last_stable_usd = ?, last_total_usd = ?,
                       last_pm_open_value_usd = ?, last_pm_positions = ?,
                       unattributed_profit_usd = unattributed_profit_usd + ?,
                       last_sync_ts = ?, last_hwm_ts = ?
                   WHERE id = 1""",
                (new_hwm, stable_usd, total_usd, pm_val, pm_cnt, unattr_inc, now, new_hwm_ts),
            )
            c.execute(
                """INSERT INTO live_wealth_snapshots
                   (ts, stable_cash_usd, total_canonical_cash_usd, pm_open_value_usd,
                    realized_net_profit_usd, delta_hwm_usd, credits_minted, note)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    now,
                    stable_usd,
                    total_usd,
                    pm_val,
                    round(realized_net, 6),
                    round(delta_hwm, 6),
                    total_credits,
                    ("hwm_gain:" + ",".join(attributions.keys()) if attributions else ("unattributed_hwm" if unattr_inc > 0 else "sync")),
                ),
            )

        # Mint blue-ocean credits + unlock USD-backed Frontier Compute budget outside inner tx
        from frontier_proxy import FRONTIER_UNLOCK_RATIO

        for m_name, sh in attributions.items():
            if sh["credits"] >= 0.05:
                self.adjust_credits(
                    m_name,
                    sh["credits"],
                    f"live_wealth_hwm(+${sh['usd']:.2f})",
                    domain="live:real_wealth",
                )
            if sh["usd"] > 0.0:
                f_unlock = round(sh["usd"] * FRONTIER_UNLOCK_RATIO, 6)
                self.unlock_frontier_budget(m_name, f_unlock, now_ts=now)
                sh["frontier_usd"] = round(f_unlock, 4)

        if delta_hwm >= LIVE_HWM_ESCALATE_MIN_USD:
            who = ", ".join(attributions.keys()) if attributions else "wallet"
            esc_mind = next(iter(attributions.keys()), "ichor")
            self.escalate(
                mind=esc_mind,
                kind="live_profit",
                title=f"VERIFIED LIVE PROFIT +${delta_hwm:.2f} (HWM=${new_hwm:.2f}, by {who})",
                evidence=(
                    f"Realized canonical cash HWM increased +${delta_hwm:.2f} -> ${new_hwm:.2f} "
                    f"(stable=${stable_usd:.2f}, total=${total_usd:.2f}, pm_open=${pm_val:.2f})."
                ),
                metric_value=round(delta_hwm, 4),
                force=True,
                now_ts=now,
            )

        return {
            "ok": True,
            "stable_cash_usd": round(stable_usd, 4),
            "total_canonical_cash_usd": round(total_usd, 4),
            "baseline_stable_usd": round(base_stable, 4),
            "baseline_total_usd": round(base_total, 4),
            "pm_open_value_usd": round(pm_val, 4),
            "pm_positions_count": pm_cnt,
            "realized_net_profit_usd": round(realized_net, 4),
            "realized_hwm_usd": round(new_hwm, 4),
            "delta_hwm_usd": round(delta_hwm, 4),
            "credits_minted": total_credits,
            "attributions": attributions,
            "unattributed_profit_usd": round(unattr_inc, 4),
        }

    def _check_paper_breakthrough(self, mind: str) -> None:
        board = {b["mind"]: b for b in self.leaderboard()}
        st = board.get(mind)
        if not st:
            return
        if st["settled_paper"] >= 5 and (
            st["paper_pnl_usd"] >= 100.0
            or (st["mean_brier_skill"] is not None and st["mean_brier_skill"] >= 0.05)
        ):
            self.escalate(
                mind=mind,
                kind="paper_breakthrough",
                title=f"Paper trading breakthrough by {mind}: PnL=${st['paper_pnl_usd']:+.2f} over {st['settled_paper']} settled trades",
                evidence=(
                    f"win_rate={st['win_rate']:.1%}, mean_brier_skill={st['mean_brier_skill']}, "
                    f"bankroll=${st['paper_equity_usd']:.2f} (live_ready={st['live_ready']})"
                ),
                metric_value=float(st["paper_pnl_usd"]),
            )

    def leaderboard(self) -> list[dict[str, Any]]:
        if self._use_rpc:
            return self._rpc("GET", "/leaderboard")
        out: list[dict[str, Any]] = []
        with self._conn() as c:
            for econ in c.execute("SELECT * FROM mind_economy ORDER BY mind ASC").fetchall():
                m = str(econ["mind"])
                open_rows = c.execute(
                    "SELECT stake_usd FROM trade_positions WHERE mind = ? AND status = 'open' AND mode = 'paper'",
                    (m,),
                ).fetchall()
                open_stake = sum(float(r["stake_usd"]) for r in open_rows)
                set_rows = c.execute(
                    "SELECT pnl_usd, brier_skill FROM trade_positions WHERE mind = ? AND status = 'settled' AND mode = 'paper'",
                    (m,),
                ).fetchall()
                n_set = len(set_rows)
                pnl_sum = sum(float(r["pnl_usd"] or 0.0) for r in set_rows)
                wins = sum(1 for r in set_rows if float(r["pnl_usd"] or 0.0) > 0.0)
                skills = [float(r["brier_skill"]) for r in set_rows if r["brier_skill"] is not None]
                mean_skill = round(sum(skills) / len(skills), 4) if skills else None
                win_rate = round(wins / n_set, 3) if n_set else 0.0
                live_ready = n_set >= 6 and pnl_sum > 0.0 and win_rate >= 0.50
                out.append({
                    "mind": m,
                    "credits": round(float(econ["credits"]), 2),
                    "paper_cash": round(float(econ["paper_cash"]), 2),
                    "paper_equity_usd": round(float(econ["paper_cash"]) + open_stake, 2),
                    "open_paper": len(open_rows),
                    "settled_paper": n_set,
                    "paper_pnl_usd": round(pnl_sum, 2),
                    "win_rate": win_rate,
                    "mean_brier_skill": mean_skill,
                    "live_pnl_usd": round(float(econ["live_pnl_usd"]), 2),
                    "live_ready": live_ready,
                })
        out.sort(key=lambda x: (x["paper_pnl_usd"], x["credits"]), reverse=True)
        return out

    def list_trades(self, *, mind: str | None = None, status: str | None = "open", limit: int = 20) -> list[dict[str, Any]]:
        if self._use_rpc:
            q: dict[str, str] = {"limit": str(int(limit))}
            if mind:
                q["mind"] = self._norm_mind(mind)
            q["status"] = str(status) if status is not None else ""
            return self._rpc("GET", "/trades?" + urllib.parse.urlencode(q))
        clauses = []
        params: list[Any] = []
        if mind:
            clauses.append("mind = ?")
            params.append(self._norm_mind(mind))
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(int(limit))
        with self._conn() as c:
            rows = c.execute(f"SELECT * FROM trade_positions {where} ORDER BY id DESC LIMIT ?", params).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # 3. Cultural Ratchet (`world/commons/`)
    # ------------------------------------------------------------------
    def publish_commons(
        self,
        *,
        author: str,
        name: str,
        source_path: Path | None = None,
        code: str | None = None,
        domain: str = "general",
        description: str = "",
    ) -> dict[str, Any]:
        """Publish a syntax-verified reusable Python tool/model into `world/commons/<name>.py`."""
        if self._use_rpc:
            src_code = code
            if src_code is None:
                if source_path is None or not Path(source_path).exists():
                    return {"ok": False, "error": f"Source file not found: {source_path}"}
                src_code = Path(source_path).read_text(encoding="utf-8")
            return self._rpc(
                "POST",
                "/commons/publish",
                {
                    "name": name,
                    "code": src_code,
                    "domain": domain,
                    "description": description,
                },
            )
        auth = self._norm_mind(author)
        safe = re.sub(r"[^a-z0-9_]+", "_", (name or "").strip().lower()).strip("_")[:48]
        if not safe or safe[0].isdigit():
            return {"ok": False, "error": f"Invalid commons artifact name: {name!r}"}

        if code is None:
            if source_path is None or not Path(source_path).exists():
                return {"ok": False, "error": f"Source file not found: {source_path}"}
            code = Path(source_path).read_text(encoding="utf-8")

        try:
            compile(code, f"{safe}.py", "exec")
        except SyntaxError as e:
            return {"ok": False, "error": f"SyntaxError in {safe}.py: {e}"}

        self.commons_dir.mkdir(parents=True, exist_ok=True)
        init_f = self.commons_dir / "__init__.py"
        if not init_f.exists():
            init_f.write_text('"""Shared executable commons (Cultural Ratchet)."""\n', encoding="utf-8")

        dst = self.commons_dir / f"{safe}.py"
        dst.write_text(code, encoding="utf-8")
        rel = f"world/commons/{safe}.py"
        now = time.time()

        with self._conn() as c:
            c.execute(
                """INSERT INTO commons_artifacts
                   (name, author, domain, description, rel_path, created_ts, updated_ts, total_uses, external_uses)
                   VALUES (?, ?, ?, ?, ?, ?, ?, 0, 0)
                   ON CONFLICT(name) DO UPDATE SET
                     domain = excluded.domain,
                     description = excluded.description,
                     updated_ts = excluded.updated_ts""",
                (safe, auth, (domain or "general").strip(), (description or "").strip()[:300], rel, now, now),
            )
        return {"ok": True, "name": safe, "author": auth, "path": str(dst), "rel_path": rel}

    def record_commons_use(
        self,
        *,
        name: str,
        user: str,
        note: str = "",
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Log usage of a commons artifact; pays royalties (+1.5 credits) on cross-mind adoption (6h cooldown)."""
        if self._use_rpc:
            return self._rpc("POST", "/commons/use", {"name": name, "note": note})
        safe = re.sub(r"[^a-z0-9_]+", "_", (name or "").strip().lower()).strip("_")[:48]
        usr = self._norm_mind(user)
        now = float(now_ts if now_ts is not None else time.time())

        with self._conn() as c:
            art = c.execute("SELECT * FROM commons_artifacts WHERE name = ?", (safe,)).fetchone()
            if art is None:
                return {"ok": False, "error": f"Commons artifact '{safe}' not found"}
            author = str(art["author"])
            is_external = usr != author
            royalty = 0.0
            if is_external:
                recent = c.execute(
                    """SELECT ts FROM commons_uses
                       WHERE artifact_name = ? AND user_mind = ? AND royalty_paid > 0
                       ORDER BY ts DESC LIMIT 1""",
                    (safe, usr),
                ).fetchone()
                if recent is None or (now - float(recent["ts"])) >= 6 * 3600.0:
                    royalty = COMMONS_ROYALTY_CREDITS

            c.execute(
                """UPDATE commons_artifacts
                   SET total_uses = total_uses + 1,
                       external_uses = external_uses + ?
                   WHERE name = ?""",
                (1 if is_external else 0, safe),
            )
            c.execute(
                "INSERT INTO commons_uses (ts, artifact_name, user_mind, royalty_paid, note) VALUES (?, ?, ?, ?, ?)",
                (now, safe, usr, royalty, (note or "").strip()[:200]),
            )

        if royalty > 0.0:
            self.adjust_credits(author, royalty, f"commons_royalty:{safe}<-{usr}")

        return {
            "ok": True,
            "name": safe,
            "author": author,
            "user": usr,
            "external": is_external,
            "royalty_paid": royalty,
        }

    def list_commons(self, limit: int = 15) -> list[dict[str, Any]]:
        if self._use_rpc:
            return self._rpc("GET", f"/commons?limit={int(limit)}")
        with self._conn() as c:
            rows = c.execute(
                """SELECT name, author, domain, description, rel_path, total_uses, external_uses, updated_ts
                   FROM commons_artifacts
                   ORDER BY external_uses DESC, total_uses DESC, updated_ts DESC
                   LIMIT ?""",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def commons_external_uses(self, author: str) -> int:
        m = self._norm_mind(author)
        if self._use_rpc:
            return sum(int(r.get("external_uses", 0)) for r in self.list_commons(limit=200) if r.get("author") == m)
        with self._conn() as c:
            row = c.execute(
                "SELECT COALESCE(SUM(external_uses), 0) FROM commons_artifacts WHERE author = ?",
                (m,),
            ).fetchone()
            return int(row[0]) if row else 0

    # ------------------------------------------------------------------
    # 4. Escalations (Mind -> Antigravity -> Principal)
    # ------------------------------------------------------------------
    def escalate(
        self,
        *,
        mind: str,
        kind: str,
        title: str,
        evidence: str,
        metric_value: float | None = None,
        force: bool = False,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Log a high-signal financial finding, live profit, or breakthrough for Antigravity/Principal review."""
        if self._use_rpc:
            return self._rpc(
                "POST",
                "/escalate",
                {
                    "kind": kind,
                    "title": title,
                    "evidence": evidence,
                    "metric_value": metric_value,
                },
            )
        m = self._norm_mind(mind)
        k = (kind or "financial_edge").strip().lower()
        if k not in VALID_ESCALATION_KINDS:
            k = "financial_edge"
        ttl = (title or "").strip()[:220]
        ev = (evidence or "").strip()[:1200]
        if len(ttl) < 6 or len(ev) < 10:
            return {"ok": False, "error": "Title and concrete evidence are required to escalate."}
        now = float(now_ts if now_ts is not None else time.time())

        with self._conn() as c:
            if not force and k != "live_profit":
                last = c.execute(
                    "SELECT ts, title FROM escalations WHERE mind = ? AND kind = ? ORDER BY ts DESC LIMIT 1",
                    (m, k),
                ).fetchone()
                if last is not None and (now - float(last["ts"])) < 1800.0:
                    return {"ok": False, "reason": "cooldown", "error": "Escalation cooldown (30m) active for this kind."}
                dup = c.execute(
                    "SELECT id FROM escalations WHERE LOWER(title) = LOWER(?) AND ts >= ?",
                    (ttl, now - 86400.0),
                ).fetchone()
                if dup is not None:
                    return {"ok": False, "reason": "duplicate", "error": f"Already escalated as E#{dup['id']}"}

            cur = c.execute(
                """INSERT INTO escalations (ts, mind, kind, title, evidence, metric_value, status)
                   VALUES (?, ?, ?, ?, ?, ?, 'pending_review')""",
                (now, m, k, ttl, ev, float(metric_value) if metric_value is not None else None),
            )
            eid = int(cur.lastrowid)

        rec = {
            "id": eid,
            "ts": now,
            "iso": datetime.fromtimestamp(now, tz=timezone.utc).isoformat(),
            "mind": m,
            "kind": k,
            "title": ttl,
            "evidence": ev,
            "metric_value": metric_value,
            "status": "pending_review",
        }
        try:
            self.escalations_log.parent.mkdir(parents=True, exist_ok=True)
            with self.escalations_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        except Exception:
            pass

        # Mirror into outbox so Principal/Antigravity see high-signal escalations immediately
        try:
            from memory import MemoryStore

            MemoryStore(db_path=self.outbox_db_path).send_outbox(
                subject=f"[ESCALATION E#{eid} | {k} | {m}] {ttl[:90]}",
                message=f"[{m} | {k}] {ttl}\n\nEvidence:\n{ev}",
            )
        except Exception:
            pass

        return {"ok": True, **rec}

    # ------------------------------------------------------------------
    # 5. Future-Stream Probabilistic Forecasting & MDL Compression Oracles
    # ------------------------------------------------------------------
    def stream_catalog(self) -> dict[str, Any]:
        if self._use_rpc:
            return self._rpc("GET", "/stream/catalog")
        from stream_oracle import STREAM_CATALOG, WEATHER_CITIES, WEATHER_METRICS

        return {
            "streams": STREAM_CATALOG,
            "weather_cities": sorted(WEATHER_CITIES),
            "weather_metrics": sorted(WEATHER_METRICS),
            "compression_corpora": ["arxiv", "wiki"],
        }

    def register_custom_niche(
        self,
        *,
        mind: str,
        name: str,
        url: str,
        json_path: str,
        description: str = "",
        probe_result: dict[str, Any] | None = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Blue-Ocean Niche Construction: register a novel external HTTPS numeric feed for probabilistic forecasting."""
        if self._use_rpc:
            return self._rpc(
                "POST",
                "/stream/register_niche",
                {"name": name, "url": url, "json_path": json_path, "description": description},
                timeout=20.0,
            )
        from stream_oracle import validate_and_fetch_custom_niche

        m = self._norm_mind(mind)
        safe = re.sub(r"[^a-z0-9_]+", "_", (name or "").strip().lower()).strip("_")[:48]
        if len(safe) < 3:
            return {"ok": False, "error": "Niche name must be at least 3 alphanumeric/underscore characters."}
        now = float(now_ts if now_ts is not None else time.time())

        with self._conn() as c:
            if c.execute("SELECT 1 FROM custom_niches WHERE name = ?", (safe,)).fetchone() is not None:
                return {"ok": False, "error": f"Custom niche '{safe}' already exists."}
            recent_n = int(
                c.execute(
                    "SELECT COUNT(*) FROM custom_niches WHERE pioneer = ? AND created_ts >= ?",
                    (m, now - 86400.0),
                ).fetchone()[0]
            )
            if recent_n >= 2:
                return {"ok": False, "error": "Rate limit: max 2 new custom niches registered per mind per 24h."}

        probe = probe_result if probe_result is not None else validate_and_fetch_custom_niche(url, json_path)
        if not probe.get("ok"):
            return probe
        host = str(probe["host"]).strip().lower()
        val0 = float(probe["value"])

        with self._conn() as c:
            dup_url = c.execute(
                "SELECT name FROM custom_niches WHERE lower(url) = lower(?) AND json_path = ? LIMIT 1",
                (str(probe["url"]), str(probe["json_path"])),
            ).fetchone()
            if dup_url is not None:
                return {"ok": False, "error": f"Feed already registered as custom niche '{dup_url['name']}'."}
            dup_host = c.execute(
                "SELECT name FROM custom_niches WHERE pioneer = ? AND host = ? LIMIT 1",
                (m, host),
            ).fetchone()
            if dup_host is not None:
                return {
                    "ok": False,
                    "error": f"You already pioneered a custom niche on host '{host}' ('{dup_host['name']}'). Find a distinct external source.",
                }
            c.execute(
                """INSERT INTO custom_niches
                   (name, pioneer, url, host, json_path, description, created_ts, last_obs, last_obs_ts,
                    emp_abs_delta, drift_per_min, settled_count)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 0.0, 0.0, 0)""",
                (safe, m, str(probe["url"]), host, str(probe["json_path"]), (description or "").strip()[:280], now, val0, now),
            )
        # Provision a fresh untouched carrying-capacity pool for this Blue-Ocean host
        pool_dom = f"stream:custom:{host}"
        with self._conn() as c:
            c.execute(
                """INSERT OR IGNORE INTO resource_pools (domain, balance, cap, regen_per_hr, updated_ts)
                   VALUES (?, ?, ?, ?, ?)""",
                (pool_dom, POOL_CAP_CREDITS, POOL_CAP_CREDITS, POOL_REGEN_PER_HR, now),
            )
        return {
            "ok": True,
            "name": safe,
            "pioneer": m,
            "host": host,
            "url": str(probe["url"]),
            "json_path": str(probe["json_path"]),
            "initial_value": round(val0, 6),
            "pool_domain": pool_dom,
            "pool_balance": POOL_CAP_CREDITS,
        }

    def list_custom_niches(self, *, limit: int = 30) -> list[dict[str, Any]]:
        if self._use_rpc:
            return self._rpc("GET", f"/stream/niches?limit={int(limit)}")
        with self._conn() as c:
            rows = c.execute(
                """SELECT name, pioneer, host, url, json_path, description, created_ts,
                          last_obs, emp_abs_delta, settled_count
                   FROM custom_niches ORDER BY created_ts DESC LIMIT ?""",
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    def observe_stream(self, stream: str, target: str) -> dict[str, Any]:
        if self._use_rpc:
            q = urllib.parse.urlencode({"stream": stream, "target": target})
            return self._rpc("GET", f"/stream/observe?{q}")
        st = (stream or "").strip().lower()
        tg = (target or "").strip().lower()
        if st == "custom":
            from stream_oracle import validate_and_fetch_custom_niche

            with self._conn() as c:
                row = c.execute("SELECT * FROM custom_niches WHERE name = ?", (tg,)).fetchone()
            if row is None:
                return {"ok": False, "error": f"Unknown custom niche '{tg}'. List via `ichor stream niches`."}
            res = validate_and_fetch_custom_niche(str(row["url"]), str(row["json_path"]))
            if not res.get("ok"):
                return res
            return {
                "ok": True,
                "stream": "custom",
                "target": tg,
                "host": str(row["host"]),
                "pioneer": str(row["pioneer"]),
                "value": float(res["value"]),
                "ts": res["ts"],
            }
        from stream_oracle import fetch_stream_observation

        res = fetch_stream_observation(stream, target)
        if res.get("ok"):
            try:
                from oracle_archive import record_stream_tick

                record_stream_tick(
                    stream=str(res.get("stream") or st),
                    target=str(res.get("target") or tg),
                    value=float(res["value"]),
                    ts=float(res.get("raw_ts") or time.time()),
                    meta=res.get("meta") if isinstance(res.get("meta"), dict) else None,
                    archive_dir=self.archive_dir,
                )
            except Exception:
                pass
        return res

    def open_stream_prediction(
        self,
        *,
        mind: str,
        stream: str,
        target: str,
        mu: float,
        sigma: float,
        horizon_min: float = 30.0,
        thesis: str = "",
        obs_t0: float | None = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Submit a calibrated Gaussian (mu, sigma) prediction on an external live stream."""
        if self._use_rpc:
            return self._rpc(
                "POST",
                "/stream/predict",
                {
                    "stream": stream,
                    "target": target,
                    "mu": mu,
                    "sigma": sigma,
                    "horizon_min": horizon_min,
                    "thesis": thesis,
                },
                timeout=25.0,
            )
        from stream_oracle import STREAM_CATALOG, compute_stream_baseline, fetch_stream_observation

        m = self._norm_mind(mind)
        st = (stream or "").strip().lower()
        tg = (target or "").strip().lower()
        if st not in STREAM_CATALOG:
            return {"ok": False, "error": f"Unknown stream {st!r}; choose from {sorted(STREAM_CATALOG)}"}
        lo_h, hi_h = STREAM_CATALOG[st]["horizon_min_range"]
        h_min = float(horizon_min)
        if not (lo_h <= h_min <= hi_h):
            return {"ok": False, "error": f"horizon_min for {st} must be in [{lo_h}, {hi_h}] (got {h_min})"}
        pred_mu = float(mu)
        pred_sigma = float(sigma)
        if not math.isfinite(pred_mu) or not math.isfinite(pred_sigma) or pred_sigma <= 1e-4:
            return {"ok": False, "error": "mu must be finite and sigma > 1e-4"}
        if st == "poly_move" and pred_sigma < 5.0:
            return {
                "ok": False,
                "error": (
                    f"Unit error on poly_move: target is signed midpoint CHANGE in basis points "
                    f"(bps = (p_t1 - p_t0) * 10000), NOT raw 0..1 probability. "
                    f"sigma={pred_sigma} bps is implausibly small (must be >= 5.0 bps; 0 cr charged)."
                ),
            }

        now = float(now_ts if now_ts is not None else time.time())
        with self._conn() as c:
            self._ensure_mind(c, m)
            n_open = int(
                c.execute(
                    "SELECT COUNT(*) FROM stream_predictions WHERE mind = ? AND stream = ? AND status = 'open'",
                    (m, st),
                ).fetchone()[0]
            )
            if n_open >= 6:
                return {"ok": False, "error": f"Cap reached: max 6 open {st} predictions per mind ({n_open} open)."}

        custom_row = None
        if st == "custom":
            with self._conn() as c:
                custom_row = c.execute("SELECT * FROM custom_niches WHERE name = ?", (tg,)).fetchone()
            if custom_row is None:
                return {"ok": False, "error": f"Unknown custom niche '{tg}'. Register via `ichor stream register-niche`."}
            if obs_t0 is None:
                obs = self.observe_stream("custom", tg)
                if not obs.get("ok"):
                    return obs
                val_t0 = float(obs["value"])
            else:
                val_t0 = float(obs_t0)
            emp_d = float(custom_row["emp_abs_delta"] or 0.0)
            base_mu = val_t0
            base_sigma = max(1e-3, emp_d if emp_d > 1e-4 else max(0.01 * abs(val_t0), 0.5)) * math.sqrt(h_min / 60.0)
        else:
            if obs_t0 is None:
                obs = fetch_stream_observation(st, tg)
                if not obs.get("ok"):
                    return obs
                val_t0 = float(obs["value"])
                tg = str(obs["target"])
            else:
                val_t0 = float(obs_t0)
                if st == "poly_move" and not tg.endswith(":mid_bps"):
                    tg = f"{tg}:mid_bps"
            base_mu, base_sigma = compute_stream_baseline(st, tg, val_t0, h_min)
        settle_at = now + h_min * 60.0
        bucket_idx = int(settle_at // 300)
        with self._conn() as c_dup:
            dup = c_dup.execute(
                """SELECT id FROM stream_predictions
                   WHERE mind = ? AND stream = ? AND target = ? AND status = 'open'
                     AND CAST(settle_at_ts / 300 AS INTEGER) = ?
                   LIMIT 1""",
                (m, st, tg, bucket_idx),
            ).fetchone()
        if dup is not None:
            return {
                "ok": False,
                "error": (
                    f"Duplicate bucket blocked: you already have open prediction S#{dup['id']} on "
                    f"{st}:{tg} maturing in this 5-min window (1 entry per mind per bucket)."
                ),
            }

        # Check for an active first-mover Market Shock window matching (stream, target)
        matched_shock_id: int | None = None
        matched_shock_boost: float = 1.0
        matched_slot_num: int | None = None
        with self._conn() as c_sh:
            sh = c_sh.execute(
                """SELECT id, max_first_movers, boost_mult FROM market_shocks
                   WHERE status = 'open' AND expires_ts > ? AND stream = ? AND target = ?
                   ORDER BY id DESC LIMIT 1""",
                (now, st, tg),
            ).fetchone()
            if sh is not None:
                sid = int(sh["id"])
                max_fm = int(sh["max_first_movers"] or 2)
                entered_minds = {
                    str(x["mind"])
                    for x in c_sh.execute(
                        "SELECT DISTINCT mind FROM stream_predictions WHERE shock_id = ?",
                        (sid,),
                    ).fetchall()
                }
                if m not in entered_minds and len(entered_minds) < max_fm:
                    matched_shock_id = sid
                    matched_shock_boost = float(sh["boost_mult"] or 2.0)
                    matched_slot_num = len(entered_minds) + 1

            # Volatility-calibrated GARCH/EWMA baseline for live-shock / high-vol markets (`poly_move`, `crypto_vol`):
            # 1) Active shock floor: a freshly shocked market is already known to be in a high-vol regime
            #    (prevents wrong-direction wide-sigma guesses like mu=+600/sigma=1100 on y=-800 from winning +6 cr
            #    against a 27 bps calm-market prior or a tiny 200 bps initial trigger).
            # 2) Recency-weighted EWMA RMS over recent settled moves & shocks (half-life 15m poly_move / 30m crypto_vol)
            #    so vol adapts up quickly on shocks AND decays cleanly once a match ends instead of pinning at 3000 bps.
            if st in ("poly_move", "crypto_vol"):
                tau_s = 900.0 if st == "poly_move" else 1800.0
                active_shock_floor = 0.0
                w_prior = 0.5
                w_sum = w_prior
                v2_sum = w_prior * (base_sigma ** 2)

                rec_sh = c_sh.execute(
                    """SELECT trigger_bps, horizon_min, ts_open FROM market_shocks
                       WHERE stream = ? AND target = ? AND ts_open >= ?
                       ORDER BY id DESC LIMIT 6""",
                    (st, tg, now - 1800.0),
                ).fetchall()
                for rs in rec_sh:
                    sh_h = max(1.0, float(rs["horizon_min"] or 5.0))
                    age_s = max(0.0, now - float(rs["ts_open"] or now))
                    trig_scaled = abs(float(rs["trigger_bps"] or 0.0)) * math.sqrt(h_min / sh_h)
                    w = 0.5 ** (age_s / tau_s)
                    w_sum += w
                    v2_sum += w * ((0.85 * trig_scaled) ** 2)
                    if age_s <= 600.0:
                        min_regime = (450.0 * math.sqrt(h_min / 5.0)) if st == "poly_move" else 0.0
                        active_shock_floor = max(active_shock_floor, min_regime, 0.85 * trig_scaled)

                rec_sp = c_sh.execute(
                    """SELECT realized_y, horizon_min, ts_settle FROM stream_predictions
                       WHERE stream = ? AND target = ? AND status = 'settled'
                         AND realized_y IS NOT NULL AND ts_settle >= ?
                       ORDER BY id DESC LIMIT 6""",
                    (st, tg, now - 3600.0),
                ).fetchall()
                for rp in rec_sp:
                    prev_h = max(1.0, float(rp["horizon_min"] or h_min))
                    age_s = max(0.0, now - float(rp["ts_settle"] or now))
                    real_scaled = abs(float(rp["realized_y"] or 0.0)) * math.sqrt(h_min / prev_h)
                    w = 0.5 ** (age_s / tau_s)
                    w_sum += w
                    v2_sum += w * (real_scaled ** 2)

                ewma_sigma = math.sqrt(v2_sum / max(1e-9, w_sum))
                cal_sigma = max(base_sigma, ewma_sigma, active_shock_floor)
                if cal_sigma > base_sigma:
                    base_sigma = min(2500.0, cal_sigma)

        # Upfront collateral stake (skin in the game): prevents bankrupt/free-option spamming
        stake_res = self.adjust_credits(
            m,
            -STREAM_STAKE_CREDITS,
            f"stream_stake:{st}:{tg}",
            allow_floor=False,
        )
        if not stake_res.get("ok"):
            return {
                "ok": False,
                "error": (
                    f"Insufficient credits for stream stake ({STREAM_STAKE_CREDITS:.2f} cr required; "
                    f"balance={stake_res.get('credits', 0.0):.2f} cr)."
                ),
            }

        with self._conn() as c:
            cur = c.execute(
                """INSERT INTO stream_predictions
                   (ts_open, mind, stream, target, horizon_min, settle_at_ts,
                    obs_t0, base_mu, base_sigma, pred_mu, pred_sigma, thesis, status, shock_id, shock_boost)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?, ?)""",
                (
                    now, m, st, tg, h_min, settle_at, val_t0, base_mu, base_sigma,
                    pred_mu, pred_sigma, (thesis or "").strip()[:500], matched_shock_id, matched_shock_boost,
                ),
            )
            pid = int(cur.lastrowid)

        out_pred: dict[str, Any] = {
            "ok": True,
            "id": pid,
            "mind": m,
            "stream": st,
            "target": tg,
            "horizon_min": h_min,
            "stake_credits": STREAM_STAKE_CREDITS,
            "obs_t0": round(val_t0, 6),
            "baseline": {"mu": round(base_mu, 6), "sigma": round(base_sigma, 6)},
            "prediction": {"mu": round(pred_mu, 6), "sigma": round(pred_sigma, 6)},
            "settle_at_iso": datetime.fromtimestamp(settle_at, tz=timezone.utc).isoformat(),
        }
        if matched_shock_id is not None:
            out_pred["shock_id"] = matched_shock_id
            out_pred["shock_boost"] = matched_shock_boost
            out_pred["first_mover_slot"] = matched_slot_num
        return out_pred

    def settle_stream_prediction(
        self,
        pred_id: int,
        *,
        obs_t1: float,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Host-only symmetric strictly-proper Gaussian NLL settlement (wins earn, misses lose)."""
        self._require_host("settle_stream_prediction()")
        from stream_oracle import compute_realized_target, gaussian_nll

        now = float(now_ts if now_ts is not None else time.time())
        with self._conn() as c:
            row = c.execute("SELECT * FROM stream_predictions WHERE id = ?", (int(pred_id),)).fetchone()
            if row is None:
                return {"ok": False, "error": f"Stream prediction #{pred_id} not found"}
            if row["status"] != "open":
                return {"ok": False, "error": f"Stream prediction #{pred_id} already {row['status']}"}

            mind = str(row["mind"])
            stream = str(row["stream"])
            target = str(row["target"])
            obs_t0 = float(row["obs_t0"])
            h_min = float(row["horizon_min"])
            realized_y = float(obs_t1) if stream == "custom" else compute_realized_target(stream, obs_t0, float(obs_t1))
            m_nll = gaussian_nll(realized_y, float(row["pred_mu"]), float(row["pred_sigma"]))
            b_nll = gaussian_nll(realized_y, float(row["base_mu"]), float(row["base_sigma"]))

            pioneer_mind = ""
            pioneer_bonus = 1.0
            static_custom = False
            pool_dom = f"stream:{stream}:{target}"
            if stream == "custom":
                cn = c.execute("SELECT * FROM custom_niches WHERE name = ?", (target,)).fetchone()
                if cn is not None:
                    pool_dom = f"stream:custom:{str(cn['host']).lower()}"
                    pioneer_mind = str(cn["pioneer"])
                    if pioneer_mind == mind and (now - float(cn["created_ts"])) <= 86400.0:
                        pioneer_bonus = 1.5
                    # Anti-clock/counter baseline: score against min(persistence_nll, linear_drift_nll)!
                    drift = float(cn["drift_per_min"] or 0.0)
                    lin_mu = obs_t0 + drift * h_min
                    lin_nll = gaussian_nll(realized_y, lin_mu, float(row["base_sigma"]))
                    b_nll = min(b_nll, lin_nll)
                    # Update empirical movement & drift rolling stats on the custom niche
                    abs_chg = abs(float(obs_t1) - obs_t0)
                    prev_emp = float(cn["emp_abs_delta"] or 0.0)
                    n_sc = int(cn["settled_count"] or 0)
                    new_emp = abs_chg if n_sc == 0 else (0.7 * prev_emp + 0.3 * abs_chg)
                    inst_drift = (float(obs_t1) - obs_t0) / max(1.0, h_min)
                    new_drift = inst_drift if n_sc == 0 else (0.5 * drift + 0.5 * inst_drift)
                    c.execute(
                        """UPDATE custom_niches
                           SET last_obs = ?, last_obs_ts = ?, emp_abs_delta = ?, drift_per_min = ?, settled_count = settled_count + 1
                           WHERE name = ?""",
                        (float(obs_t1), now, new_emp, new_drift, target),
                    )
                # Non-zero movement gate: static constant external pages can NEVER earn profit!
                if abs(float(obs_t1) - obs_t0) <= 1e-12:
                    static_custom = True

            delta_nll = 0.0 if static_custom else (b_nll - m_nll)

            dom = pool_dom
            net_credits = 0.0
            stake_refund = STREAM_STAKE_CREDITS
            extra_penalty = 0.0
            pool_rem: float | None = None
            if delta_nll >= 0.0:
                if delta_nll > 0.01 and not static_custom:
                    sh_boost = float(row["shock_boost"] or 1.0) if (delta_nll > 0.05 and row["shock_id"]) else 1.0
                    raw_r = min(4.0, 2.5 * delta_nll) * pioneer_bonus * sh_boost
                    decay = self.domain_decay_multiplier(mind, dom, now_ts=now)
                    net_credits = round(raw_r * decay, 3)
            else:
                # Continuous strictly-proper symmetric loss (zero cliff discontinuity at 0; capped at -3.0 cr)
                loss = round(min(3.0, 2.5 * abs(delta_nll)), 3)
                net_credits = -loss
                stake_refund = round(max(0.0, STREAM_STAKE_CREDITS - loss), 3)
                extra_penalty = round(max(0.0, loss - STREAM_STAKE_CREDITS), 3)

            c.execute(
                """UPDATE stream_predictions
                   SET ts_settle = ?, status = 'settled', obs_t1 = ?, realized_y = ?,
                       model_nll = ?, baseline_nll = ?, delta_nll = ?, credits_awarded = ?
                   WHERE id = ?""",
                (now, float(obs_t1), realized_y, m_nll, b_nll, delta_nll, net_credits, int(pred_id)),
            )

        if stake_refund > 0.0:
            self.adjust_credits(
                mind,
                stake_refund,
                f"stream_stake_refund:S#{pred_id}",
                count_as_earned=False,
            )
        if delta_nll >= 0.0:
            if net_credits >= 0.02:
                granted, pool_rem = self.draw_from_resource_pool(dom, net_credits, now_ts=now)
                if granted != net_credits:
                    net_credits = granted
                    with self._conn() as c_upd:
                        c_upd.execute("UPDATE stream_predictions SET credits_awarded = ? WHERE id = ?", (net_credits, int(pred_id)))
                if net_credits >= 0.02:
                    self.adjust_credits(mind, net_credits, f"stream_edge:S#{pred_id}({stream}:{target})", domain=dom)
                    # Blue-Ocean Pioneer Royalty: if another mind profits on your discovered custom niche, you earn +1.5 cr!
                    if stream == "custom" and pioneer_mind and pioneer_mind != mind:
                        with self._conn() as c_pr:
                            last_pr = c_pr.execute(
                                "SELECT ts FROM economy_ledger WHERE mind = ? AND reason = ? ORDER BY ts DESC LIMIT 1",
                                (pioneer_mind, f"niche_pioneer_royalty:{target}<-{mind}"),
                            ).fetchone()
                        if last_pr is None or (now - float(last_pr["ts"])) >= 6 * 3600.0:
                            self.adjust_credits(
                                pioneer_mind,
                                NICHE_PIONEER_ROYALTY,
                                f"niche_pioneer_royalty:{target}<-{mind}",
                                domain=dom,
                            )
        elif extra_penalty >= 0.02:
            self.adjust_credits(mind, -extra_penalty, f"stream_loss:S#{pred_id}({stream}:{target})", domain=dom)

        try:
            from oracle_archive import record_stream_settlement

            record_stream_settlement(
                {
                    "id": int(pred_id),
                    "ts_open": float(row["ts_open"] or now),
                    "ts_settle": now,
                    "stream": stream,
                    "target": target,
                    "horizon_min": h_min,
                    "obs_t0": obs_t0,
                    "obs_t1": float(obs_t1),
                    "realized_y": realized_y,
                    "base_mu": float(row["base_mu"]),
                    "base_sigma": float(row["base_sigma"]),
                    "delta_nll": delta_nll,
                },
                archive_dir=self.archive_dir,
            )
        except Exception:
            pass

        self.record_mind_event(
            mind,
            "stream_settled",
            f"S#{pred_id} ({stream}:{target}) settled: y={realized_y:.3f}, dNLL={delta_nll:+.3f} nats, cr={net_credits:+.2f}",
            now_ts=now,
        )

        return {
            "ok": True,
            "id": int(pred_id),
            "mind": mind,
            "stream": stream,
            "target": target,
            "obs_t0": round(obs_t0, 6),
            "obs_t1": round(float(obs_t1), 6),
            "realized_y": round(realized_y, 6),
            "model_nll": round(m_nll, 4),
            "baseline_nll": round(b_nll, 4),
            "delta_nll_nats": round(delta_nll, 4),
            "credits_awarded": net_credits,
            "pool_remaining": pool_rem,
        }

    def settle_parimutuel_bucket(
        self,
        pred_ids: list[int],
        *,
        obs_t1: float,
        now_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        """Settle a head-to-head parimutuel pot when >=2 distinct minds forecast the same stream bucket.

        Mechanics:
          - All participants' upfront `STREAM_STAKE_CREDITS` (0.50 cr each) form a zero-sum stake pot.
          - If the sharpest forecast beats the neutral baseline (`best_delta_nll > 0.05` and non-static),
            an optional pool bonus up to `min(2.0, 0.5 * N)` is drawn from the domain resource pool.
          - The combined pot is distributed via softmax over sharpness: `w_i = exp(2.0 * (min_nll - nll_i))`.
          - Exact ties with zero baseline beat refund exact stakes (`net = 0.0`).
          - Sharp winners directly capture rivals' stakes (`net > 0` for winner, `net < 0` for losers).
        """
        self._require_host("settle_parimutuel_bucket()")
        from stream_oracle import compute_realized_target, gaussian_nll

        now = float(now_ts if now_ts is not None else time.time())
        clean_ids = [int(i) for i in pred_ids]
        if not clean_ids:
            return []

        placeholders = ",".join("?" for _ in clean_ids)
        with self._conn() as c:
            rows = [
                dict(r)
                for r in c.execute(
                    f"SELECT * FROM stream_predictions WHERE id IN ({placeholders}) AND status = 'open' ORDER BY id ASC",
                    clean_ids,
                ).fetchall()
            ]
            if not rows:
                return []

            stream = str(rows[0]["stream"])
            target = str(rows[0]["target"])
            pool_dom = f"stream:{stream}:{target}"
            static_custom = False
            cn = None
            if stream == "custom":
                cn = c.execute("SELECT * FROM custom_niches WHERE name = ?", (target,)).fetchone()
                if cn is not None:
                    if all(abs(float(obs_t1) - float(r["obs_t0"])) <= 1e-12 for r in rows):
                        static_custom = True
                    # Update custom niche empirical movement once using earliest obs_t0
                    obs0_ref = float(rows[0]["obs_t0"])
                    h_ref = max(1.0, float(rows[0]["horizon_min"] or 30.0))
                    abs_chg = abs(float(obs_t1) - obs0_ref)
                    prev_emp = float(cn["emp_abs_delta"] or 0.0)
                    prev_drift = float(cn["drift_per_min"] or 0.0)
                    n_sc = int(cn["settled_count"] or 0)
                    new_emp = abs_chg if n_sc == 0 else (0.7 * prev_emp + 0.3 * abs_chg)
                    inst_drift = (float(obs_t1) - obs0_ref) / h_ref
                    new_drift = inst_drift if n_sc == 0 else (0.5 * prev_drift + 0.5 * inst_drift)
                    c.execute(
                        """UPDATE custom_niches
                           SET last_obs = ?, last_obs_ts = ?, emp_abs_delta = ?, drift_per_min = ?, settled_count = settled_count + 1
                           WHERE name = ?""",
                        (float(obs_t1), now, new_emp, new_drift, target),
                    )

            scored: list[dict[str, Any]] = []
            for r in rows:
                obs_t0 = float(r["obs_t0"])
                realized_y = compute_realized_target(stream, obs_t0, float(obs_t1))
                m_nll = gaussian_nll(realized_y, float(r["pred_mu"]), float(r["pred_sigma"]))
                b_nll = gaussian_nll(realized_y, float(r["base_mu"]), float(r["base_sigma"]))
                if stream == "custom" and cn is not None:
                    drift = float(cn["drift_per_min"] or 0.0)
                    lin_mu = obs_t0 + drift * float(r["horizon_min"] or 30.0)
                    b_nll = min(b_nll, gaussian_nll(realized_y, lin_mu, float(r["base_sigma"])))
                delta_nll = 0.0 if static_custom else (b_nll - m_nll)
                scored.append({
                    "row": r,
                    "realized_y": realized_y,
                    "m_nll": m_nll,
                    "b_nll": b_nll,
                    "delta_nll": delta_nll,
                })

            min_nll = min(s["m_nll"] for s in scored)
            best_delta_nll = max(s["delta_nll"] for s in scored)
            stake_pot = STREAM_STAKE_CREDITS * len(scored)

        # Draw optional pool bonus outside inner transaction if sharpest forecast genuinely beats baseline
        bonus = 0.0
        pool_rem: float | None = None
        if best_delta_nll > 0.05 and not static_custom:
            max_sh_boost = max(
                (float(s["row"].get("shock_boost") or 1.0) if (s["delta_nll"] > 0.05 and s["row"].get("shock_id")) else 1.0)
                for s in scored
            )
            want_bonus = round(min(2.0 * max_sh_boost, 0.5 * len(scored) * max_sh_boost, 1.5 * best_delta_nll * max_sh_boost), 3)
            bonus, pool_rem = self.draw_from_resource_pool(pool_dom, want_bonus, now_ts=now)

        total_pot = stake_pot + bonus
        weights = [math.exp(2.0 * max(-10.0, min_nll - s["m_nll"])) for s in scored]
        w_sum = sum(weights) or 1.0
        # Award baseline-beat pool bonus strictly to entries that individually beat baseline (first-movers weighted by shock_boost)
        bonus_weights = [
            (w * (float(s["row"].get("shock_boost") or 1.0) if s["row"].get("shock_id") else 1.0) if s["delta_nll"] > 0.05 else 0.0)
            for s, w in zip(scored, weights)
        ]
        bw_sum = sum(bonus_weights) or 1.0

        results: list[dict[str, Any]] = []
        with self._conn() as c_upd:
            for s, w, bw in zip(scored, weights, bonus_weights):
                r = s["row"]
                pred_id = int(r["id"])
                stake_share = stake_pot * (w / w_sum)
                bonus_share = (bonus * (bw / bw_sum)) if (bonus > 0.0 and bw > 0.0) else 0.0
                payout = round(stake_share + bonus_share, 3)
                net = round(payout - STREAM_STAKE_CREDITS, 3)
                s["payout"] = payout
                s["net"] = net
                c_upd.execute(
                    """UPDATE stream_predictions
                       SET ts_settle = ?, status = 'settled', obs_t1 = ?, realized_y = ?,
                           model_nll = ?, baseline_nll = ?, delta_nll = ?, credits_awarded = ?
                       WHERE id = ?""",
                    (now, float(obs_t1), s["realized_y"], s["m_nll"], s["b_nll"], s["delta_nll"], net, pred_id),
                )

        n_rivals = len({str(s["row"]["mind"]) for s in scored})
        for s in scored:
            r = s["row"]
            pred_id = int(r["id"])
            mind = str(r["mind"])
            payout = float(s["payout"])
            net = float(s["net"])
            if payout > 0.0:
                self.adjust_credits(
                    mind,
                    payout,
                    f"stream_parimutuel:S#{pred_id}({stream}:{target},n={n_rivals})",
                    domain=pool_dom,
                    count_as_earned=(net > 0.0),
                )
            try:
                from oracle_archive import record_stream_settlement

                record_stream_settlement(
                    {
                        "id": pred_id,
                        "ts_open": float(r["ts_open"] or now),
                        "ts_settle": now,
                        "stream": stream,
                        "target": target,
                        "horizon_min": float(r["horizon_min"] or 0.0),
                        "obs_t0": float(r["obs_t0"]),
                        "obs_t1": float(obs_t1),
                        "realized_y": float(s["realized_y"]),
                        "base_mu": float(r["base_mu"]),
                        "base_sigma": float(r["base_sigma"]),
                        "delta_nll": float(s["delta_nll"]),
                    },
                    archive_dir=self.archive_dir,
                )
            except Exception:
                pass
            self.record_mind_event(
                mind,
                "stream_settled",
                f"S#{pred_id} ({stream}:{target}, parimutuel n={n_rivals}) settled: y={s['realized_y']:.3f}, dNLL={s['delta_nll']:+.3f}, net_cr={net:+.2f}",
                now_ts=now,
            )
            results.append({
                "ok": True,
                "id": pred_id,
                "mind": mind,
                "stream": stream,
                "target": target,
                "parimutuel": True,
                "rivals": n_rivals,
                "pot_credits": round(total_pot, 3),
                "payout_credits": payout,
                "obs_t0": round(float(r["obs_t0"]), 6),
                "obs_t1": round(float(obs_t1), 6),
                "realized_y": round(float(s["realized_y"]), 6),
                "model_nll": round(float(s["m_nll"]), 4),
                "baseline_nll": round(float(s["b_nll"]), 4),
                "delta_nll_nats": round(float(s["delta_nll"]), 4),
                "credits_awarded": net,
                "pool_remaining": pool_rem,
            })
        return results

    def settle_due_streams(self, *, now_ts: float | None = None) -> list[dict[str, Any]]:
        """Settle all matured future-stream predictions against live host observations.

        When >=2 distinct minds forecast the same `(stream, target)` maturing in the same 15-min
        epoch bucket, automatically settles them as a head-to-head zero-sum parimutuel pot.
        """
        if self._use_rpc:
            res = self._rpc("POST", "/stream/settle", {}, timeout=60.0)
            return res if isinstance(res, list) else (res.get("settled", []) if isinstance(res, dict) else [])

        now = float(now_ts if now_ts is not None else time.time())
        with self._conn() as c:
            due = c.execute(
                "SELECT * FROM stream_predictions WHERE status = 'open' AND settle_at_ts <= ? ORDER BY id ASC",
                (now,),
            ).fetchall()
        cache: dict[tuple[str, str], float] = {}
        settled: list[dict[str, Any]] = []
        fresh_buckets: dict[tuple[str, str, int], list[dict[str, Any]]] = {}
        for r in due:
            pred_id = int(r["id"])
            h_min = float(r["horizon_min"] or 30.0)
            max_lag_s = max(1800.0, 2.0 * h_min * 60.0)
            lag_s = now - float(r["settle_at_ts"] or now)
            if lag_s > max_lag_s:
                with self._conn() as c_exp:
                    c_exp.execute(
                        """UPDATE stream_predictions
                           SET ts_settle = ?, status = 'expired_stale', delta_nll = 0.0, credits_awarded = 0.0
                           WHERE id = ? AND status = 'open'""",
                        (now, pred_id),
                    )
                self.adjust_credits(
                    str(r["mind"]),
                    STREAM_STAKE_CREDITS,
                    f"stream_stale_refund:S#{pred_id}",
                    count_as_earned=False,
                )
                settled.append({
                    "ok": True,
                    "id": pred_id,
                    "mind": str(r["mind"]),
                    "stream": str(r["stream"]),
                    "target": str(r["target"]),
                    "status": "expired_stale",
                    "lag_min": round(lag_s / 60.0, 1),
                    "delta_nll_nats": 0.0,
                    "credits_awarded": 0.0,
                })
                continue
            b_key = (str(r["stream"]), str(r["target"]), int(float(r["settle_at_ts"] or now) // 300))
            fresh_buckets.setdefault(b_key, []).append(dict(r))

        for (st, tg, _bucket_idx), grp in fresh_buckets.items():
            key = (st, tg)
            if key not in cache:
                obs = self.observe_stream(*key)
                if not obs.get("ok"):
                    continue
                cache[key] = float(obs["value"])
            distinct_minds = {str(r["mind"]) for r in grp}
            if len(distinct_minds) >= 2:
                settled.extend(self.settle_parimutuel_bucket([int(r["id"]) for r in grp], obs_t1=cache[key], now_ts=now))
            else:
                for r in grp:
                    settled.append(self.settle_stream_prediction(int(r["id"]), obs_t1=cache[key], now_ts=now))
        return settled

    def list_stream_predictions(
        self,
        *,
        mind: str | None = None,
        status: str | None = "open",
        limit: int = 20,
    ) -> list[dict[str, Any]]:
        if self._use_rpc:
            q: dict[str, str] = {"limit": str(int(limit))}
            if mind:
                q["mind"] = self._norm_mind(mind)
            q["status"] = str(status) if status is not None else ""
            return self._rpc("GET", "/stream/list?" + urllib.parse.urlencode(q))
        clauses = []
        params: list[Any] = []
        if mind:
            clauses.append("mind = ?")
            params.append(self._norm_mind(mind))
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(int(limit))
        with self._conn() as c:
            rows = c.execute(f"SELECT * FROM stream_predictions {where} ORDER BY id DESC LIMIT ?", params).fetchall()
        return [dict(r) for r in rows]

    def stream_leaderboard(self) -> list[dict[str, Any]]:
        if self._use_rpc:
            return self._rpc("GET", "/stream/board")
        out: list[dict[str, Any]] = []
        with self._conn() as c:
            for econ in c.execute("SELECT mind, credits FROM mind_economy ORDER BY mind ASC").fetchall():
                m = str(econ["mind"])
                n_open = int(c.execute("SELECT COUNT(*) FROM stream_predictions WHERE mind = ? AND status = 'open'", (m,)).fetchone()[0])
                s_rows = c.execute(
                    "SELECT delta_nll, credits_awarded FROM stream_predictions WHERE mind = ? AND status = 'settled'",
                    (m,),
                ).fetchall()
                n_set = len(s_rows)
                tot_nats = sum(float(r["delta_nll"] or 0.0) for r in s_rows)
                clipped_nats = sum(max(-4.0, min(4.0, float(r["delta_nll"] or 0.0))) for r in s_rows)
                mean_nats = round(tot_nats / n_set, 4) if n_set else None
                wins = sum(1 for r in s_rows if float(r["delta_nll"] or 0.0) > 0.0)
                c_rows = c.execute(
                    "SELECT COUNT(*), COALESCE(SUM(credits_awarded), 0.0), MIN(mdl_ratio) FROM compression_submissions WHERE mind = ?",
                    (m,),
                ).fetchone()
                out.append({
                    "mind": m,
                    "credits": round(float(econ["credits"]), 2),
                    "open_preds": n_open,
                    "settled_preds": n_set,
                    "total_delta_nll_nats": round(tot_nats, 3),
                    "clipped_delta_nll_nats": round(clipped_nats, 3),
                    "mean_delta_nll_nats": mean_nats,
                    "win_rate": round(wins / n_set, 3) if n_set else 0.0,
                    "compress_runs": int(c_rows[0] or 0),
                    "compress_credits": round(float(c_rows[1] or 0.0), 2),
                    "best_mdl_ratio": round(float(c_rows[2]), 4) if c_rows[2] is not None else None,
                })
        out.sort(key=lambda x: x["total_delta_nll_nats"], reverse=True)
        return out

    def submit_compression(
        self,
        *,
        mind: str,
        corpus: str,
        code: str | None = None,
        source_path: Path | None = None,
        name: str = "",
        corpus_bytes: bytes | None = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Disabled by operator policy (text compression oracle excluded)."""
        return {"ok": False, "error": "Text compression oracle is disabled by operator policy."}

    def list_escalations(self, *, status: str | None = None, limit: int = 15) -> list[dict[str, Any]]:
        if self._use_rpc:
            q: dict[str, str] = {"limit": str(int(limit))}
            if status is not None:
                q["status"] = str(status)
            return self._rpc("GET", "/escalations?" + urllib.parse.urlencode(q))
        with self._conn() as c:
            if status:
                rows = c.execute(
                    "SELECT * FROM escalations WHERE status = ? ORDER BY id DESC LIMIT ?",
                    (status, int(limit)),
                ).fetchall()
            else:
                rows = c.execute("SELECT * FROM escalations ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # 6. USD-to-Frontier-Compute Escrow Proxy (Real Money -> Frontier LLM)
    # ------------------------------------------------------------------
    def unlock_frontier_budget(self, mind: str, usd_amount: float, *, now_ts: float | None = None) -> dict[str, Any]:
        """Credit `mind` with real external frontier-LLM API budget backed by verified realized USD profit."""
        self._require_host("unlock_frontier_budget()")
        m = self._norm_mind(mind)
        amt = max(0.0, float(usd_amount))
        now = float(now_ts if now_ts is not None else time.time())
        with self._conn() as c:
            c.execute(
                """INSERT INTO frontier_budgets (mind, unlocked_usd, spent_usd, updated_ts)
                   VALUES (?, ?, 0.0, ?)
                   ON CONFLICT(mind) DO UPDATE SET
                     unlocked_usd = unlocked_usd + excluded.unlocked_usd,
                     updated_ts = excluded.updated_ts""",
                (m, amt, now),
            )
            row = c.execute("SELECT unlocked_usd, spent_usd FROM frontier_budgets WHERE mind = ?", (m,)).fetchone()
        return {
            "ok": True,
            "mind": m,
            "unlocked_usd": round(float(row["unlocked_usd"]), 6),
            "spent_usd": round(float(row["spent_usd"]), 6),
            "available_usd": round(max(0.0, float(row["unlocked_usd"]) - float(row["spent_usd"])), 6),
        }

    def get_frontier_status(self, mind: str, *, now_ts: float | None = None) -> dict[str, Any]:
        """Return `mind`'s USD-backed external frontier compute balance and global daily spend."""
        m = self._norm_mind(mind)
        if self._use_rpc:
            return self._rpc("GET", "/frontier/status?" + urllib.parse.urlencode({"mind": m}))
        from frontier_proxy import ALLOWED_FRONTIER_MODELS, DEFAULT_FRONTIER_MODEL, MAX_DAILY_FRONTIER_USD

        now = float(now_ts if now_ts is not None else time.time())
        with self._conn() as c:
            row = c.execute("SELECT unlocked_usd, spent_usd FROM frontier_budgets WHERE mind = ?", (m,)).fetchone()
            daily_spent = float(
                c.execute("SELECT COALESCE(SUM(cost_usd), 0.0) FROM frontier_calls WHERE ts >= ?", (now - 86400.0,)).fetchone()[0]
                or 0.0
            )
            calls_n = int(c.execute("SELECT COUNT(*) FROM frontier_calls WHERE mind = ?", (m,)).fetchone()[0] or 0)
        unlocked = float(row["unlocked_usd"]) if row else 0.0
        spent = float(row["spent_usd"]) if row else 0.0
        avail = max(0.0, unlocked - spent)
        return {
            "ok": True,
            "mind": m,
            "unlocked_usd": round(unlocked, 6),
            "spent_usd": round(spent, 6),
            "available_usd": round(avail, 6),
            "calls_count": calls_n,
            "daily_global_spent_usd": round(daily_spent, 6),
            "daily_global_cap_usd": MAX_DAILY_FRONTIER_USD,
            "default_model": DEFAULT_FRONTIER_MODEL,
            "allowed_models": sorted(ALLOWED_FRONTIER_MODELS.keys()),
        }

    def ask_frontier(
        self,
        *,
        mind: str,
        prompt: str,
        model: str = "",
        system: str = "",
        max_tokens: int = 1200,
        caller_fn: Any = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Spend verified realized-USD-backed frontier budget on an external frontier LLM (host-only API key)."""
        m = self._norm_mind(mind)
        if self._use_rpc:
            return self._rpc(
                "POST",
                "/frontier/ask",
                {
                    "prompt": prompt,
                    "model": model,
                    "system": system,
                    "max_tokens": int(max_tokens),
                },
                timeout=60.0,
            )
        self._require_host("ask_frontier()")
        from frontier_proxy import (
            ALLOWED_FRONTIER_MODELS,
            DEFAULT_FRONTIER_MODEL,
            MAX_DAILY_FRONTIER_USD,
            MIN_CALL_BUDGET_USD,
            call_openrouter_frontier,
        )

        clean_prompt = (prompt or "").strip()
        if len(clean_prompt) < 4:
            return {"ok": False, "error": "Prompt is empty or too short."}
        mod = (model or DEFAULT_FRONTIER_MODEL).strip()
        if mod not in ALLOWED_FRONTIER_MODELS:
            return {"ok": False, "error": f"Model {mod!r} not in allowlist: {sorted(ALLOWED_FRONTIER_MODELS)}"}

        now = float(now_ts if now_ts is not None else time.time())
        st = self.get_frontier_status(m, now_ts=now)
        if float(st["available_usd"]) < MIN_CALL_BUDGET_USD:
            return {
                "ok": False,
                "error": (
                    f"Insufficient frontier USD budget (${st['available_usd']:.4f} < ${MIN_CALL_BUDGET_USD:.2f}). "
                    "Frontier compute is unlocked strictly from verified realized live USD profits (sync_real_wealth)."
                ),
            }
        if float(st["daily_global_spent_usd"]) >= MAX_DAILY_FRONTIER_USD:
            return {
                "ok": False,
                "error": f"Global daily frontier safety cap reached (${st['daily_global_spent_usd']:.2f} / ${MAX_DAILY_FRONTIER_USD:.2f}).",
            }

        fn = caller_fn if caller_fn is not None else call_openrouter_frontier
        res = fn(prompt=clean_prompt, model=mod, system=system, max_tokens=int(max_tokens))
        if not isinstance(res, dict) or not res.get("ok"):
            return {"ok": False, "error": str((res or {}).get("error") or "Frontier call failed")}

        cost = max(0.0001, float(res.get("cost_usd") or 0.0001))
        p_tok = int(res.get("prompt_tokens") or 0)
        c_tok = int(res.get("completion_tokens") or 0)
        with self._conn() as c:
            c.execute(
                """INSERT INTO frontier_budgets (mind, unlocked_usd, spent_usd, updated_ts)
                   VALUES (?, 0.0, ?, ?)
                   ON CONFLICT(mind) DO UPDATE SET
                     spent_usd = spent_usd + excluded.spent_usd,
                     updated_ts = excluded.updated_ts""",
                (m, cost, now),
            )
            c.execute(
                """INSERT INTO frontier_calls
                   (ts, mind, model, cost_usd, prompt_tokens, completion_tokens, prompt_preview)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (now, m, mod, cost, p_tok, c_tok, clean_prompt[:180]),
            )
        after = self.get_frontier_status(m, now_ts=now)
        return {
            "ok": True,
            "mind": m,
            "model": mod,
            "cost_usd": round(cost, 6),
            "prompt_tokens": p_tok,
            "completion_tokens": c_tok,
            "available_usd_after": after["available_usd"],
            "content": str(res.get("content") or ""),
        }

    # ------------------------------------------------------------------
    # 7. Per-Mind Host Polymarket Vault RPC Wrappers
    # ------------------------------------------------------------------
    def _can_live_trade_pm(self, mind: str) -> tuple[bool, str]:
        from wallet_vault import WalletVault

        m = self._norm_mind(mind)
        rec = WalletVault().get_wallet_record(m)
        if rec and rec.get("is_master_steward"):
            return True, "master_steward"
        board = {b["mind"]: b for b in self.leaderboard()}
        bst = board.get(m) or {}
        if bst.get("live_ready") or float(bst.get("live_pnl_usd") or 0.0) > 0.0:
            return True, "live_ready"
        return (
            False,
            f"LIVE_READY required (settled_paper={bst.get('settled_paper', 0)}, paper_pnl=${bst.get('paper_pnl_usd', 0.0):+.2f}).",
        )

    def pm_balance(self, mind: str) -> dict[str, Any]:
        m = self._norm_mind(mind)
        if self._use_rpc:
            return self._rpc("GET", "/pm/balance?" + urllib.parse.urlencode({"mind": m}), timeout=20.0)
        from wallet_vault import WalletVault

        return WalletVault().pm_balance(m)

    def pm_positions(self, mind: str) -> dict[str, Any]:
        m = self._norm_mind(mind)
        if self._use_rpc:
            return self._rpc("GET", "/pm/positions?" + urllib.parse.urlencode({"mind": m}), timeout=20.0)
        from wallet_vault import WalletVault

        return WalletVault().pm_positions(m)

    def pm_orders(self, mind: str) -> dict[str, Any]:
        m = self._norm_mind(mind)
        if self._use_rpc:
            return self._rpc("GET", "/pm/orders?" + urllib.parse.urlencode({"mind": m}), timeout=20.0)
        from wallet_vault import WalletVault

        return WalletVault().pm_orders(m)

    def pm_book(self, token_id: str) -> dict[str, Any]:
        if self._use_rpc:
            return self._rpc("GET", "/pm/book?" + urllib.parse.urlencode({"token_id": token_id}), timeout=20.0)
        from wallet_vault import WalletVault

        return WalletVault().pm_book(token_id)

    def pm_provision(self, mind: str) -> dict[str, Any]:
        m = self._norm_mind(mind)
        if self._use_rpc:
            return self._rpc("POST", "/pm/provision", {}, timeout=90.0)
        self._require_host("pm_provision()")
        ok_live, reason = self._can_live_trade_pm(m)
        if not ok_live:
            return {"ok": False, "error": reason}
        from wallet_vault import WalletVault

        return WalletVault().provision_mind_wallet(m, deploy_onchain=True)

    def pm_order(
        self,
        *,
        mind: str,
        side: str,
        token_id: str,
        price: float,
        size: float,
        tif: str = "GTC",
        market_ref: str = "",
        question: str = "",
        thesis: str = "",
        pred_prob: float | None = None,
    ) -> dict[str, Any]:
        m = self._norm_mind(mind)
        if self._use_rpc:
            return self._rpc(
                "POST",
                "/pm/order",
                {
                    "side": side,
                    "token_id": token_id,
                    "price": float(price),
                    "size": float(size),
                    "tif": tif,
                    "market_ref": market_ref,
                    "question": question,
                    "thesis": thesis,
                    "pred_prob": pred_prob,
                },
                timeout=35.0,
            )
        self._require_host("pm_order()")
        ok_live, reason = self._can_live_trade_pm(m)
        if not ok_live:
            return {"ok": False, "error": reason}
        from wallet_vault import WalletVault

        vault = WalletVault()
        if vault.get_wallet_record(m) is None:
            return {"ok": False, "error": f"No wallet provisioned for {m}. Run `ichor pm provision` first."}
        res = vault.pm_place_order(m, token_id=token_id, side=side, price=float(price), size=float(size), tif=tif)
        if res.get("ok"):
            # Auto-journal live order in trade_positions so HWM attribution & collateral shield track ownership automatically
            resp_obj = res.get("response") or {}
            oid = str(resp_obj.get("orderID") or resp_obj.get("id") or f"pm_{int(time.time())}")
            notional = round(float(price) * float(size), 4)
            try:
                self.open_trade(
                    mind=m,
                    mode="live",
                    venue="polymarket",
                    market_ref=(market_ref or token_id[:36]),
                    side="YES" if str(side).upper() == "BUY" else "NO",
                    stake_usd=max(0.5, notional),
                    pred_prob=pred_prob,
                    horizon_hours=72.0,
                    thesis=(thesis or f"Live CLOB {side.upper()} {size} @ {price} via isolated Deposit Wallet"),
                    entry_price=float(price),
                    question=(question or f"CLOB {token_id[:20]}"),
                    tx_ref=oid,
                    verify_live_tx=False,
                    require_live_ready=False,
                )
            except Exception:
                pass
        return res

    def pm_cancel(self, mind: str, order_id: str) -> dict[str, Any]:
        m = self._norm_mind(mind)
        if self._use_rpc:
            return self._rpc("POST", "/pm/cancel", {"order_id": order_id}, timeout=20.0)
        self._require_host("pm_cancel()")
        from wallet_vault import WalletVault

        return WalletVault().pm_cancel(m, order_id)

    # ------------------------------------------------------------------
    # 8. V3 Prop-Desk First-Loss Escrow, 70/30 Lineage Estate & Jensen-Safe PnL
    # ------------------------------------------------------------------
    def pm_capital_status(self, mind: str) -> dict[str, Any]:
        m = self._norm_mind(mind)
        if self._use_rpc:
            return self._rpc("GET", "/pm/capital?" + urllib.parse.urlencode({"mind": m}))
        with self._conn() as c:
            row = c.execute("SELECT * FROM wallet_capital WHERE mind = ?", (m,)).fetchone()
            estates = [dict(r) for r in c.execute("SELECT * FROM lineage_estates WHERE reserved_usd > 0.01").fetchall()]
        cap = dict(row) if row else {
            "mind": m,
            "principal_usd": 0.0,
            "escrowed_cr": 0.0,
            "last_scored_net_usd": 0.0,
            "drawdown_stops": 0,
        }
        return {
            "ok": True,
            "capital": cap,
            "escrow_cr_per_usd": FIRST_LOSS_ESCROW_CR_PER_USD,
            "min_runway_cr": FIRST_LOSS_MIN_RUNWAY_CR,
            "lineage_estates": estates,
        }

    def pm_request_capital(
        self,
        *,
        mind: str,
        amount_usd: float,
        lineage_root: str = "",
        master_liquid_usd: float | None = None,
        transfer_fn: Any = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Request concentrated real pUSD tranche backed by refundable First-Loss Escrow (3 cr/$1)
        or claim an inherited 70% lineage estate. Zero free handouts; strict USD conservation."""
        m = self._norm_mind(mind)
        if self._use_rpc:
            return self._rpc("POST", "/pm/fund", {"amount_usd": float(amount_usd)}, timeout=60.0)
        self._require_host("pm_request_capital()")
        now = float(now_ts if now_ts is not None else time.time())
        req_amt = round(max(0.0, float(amount_usd)), 2)
        if req_amt < 1.0:
            return {"ok": False, "error": "Minimum capital request is $1.00."}

        ok_live, reason = self._can_live_trade_pm(m)
        if not ok_live:
            return {"ok": False, "error": reason}

        # Check for inherited lineage estate first (0 escrow required for your own lineage's past profits!)
        lkey = (lineage_root or m).strip().lower()
        estate_usd = 0.0
        with self._conn() as c:
            er = c.execute(
                "SELECT lineage_key, reserved_usd FROM lineage_estates WHERE lineage_key IN (?, ?) AND reserved_usd >= 1.0 ORDER BY reserved_usd DESC LIMIT 1",
                (lkey, m),
            ).fetchone()
            if er is not None:
                estate_usd = round(float(er["reserved_usd"]), 2)
                estate_key = str(er["lineage_key"])
            else:
                estate_key = ""
            cap_row = c.execute("SELECT * FROM wallet_capital WHERE mind = ?", (m,)).fetchone()
            cur_principal = float(cap_row["principal_usd"]) if cap_row else 0.0

        econ = self.get_economy(m)
        cur_cr = float(econ.get("credits") or 0.0)
        live_pnl = float(econ.get("live_pnl_usd") or 0.0)

        # Resolve master liquid balance & target Deposit Wallet
        target_dw = ""
        if transfer_fn is None:
            from wallet_vault import WalletVault

            vault = WalletVault()
            rec = vault.get_wallet_record(m)
            if rec is None:
                return {"ok": False, "error": f"No Deposit Wallet provisioned for {m}. Run `ichor pm provision` first."}
            if rec.get("is_master_steward"):
                return {"ok": False, "error": f"{m} is already stewarding the master Deposit Wallet directly."}
            target_dw = str(rec["deposit_wallet"])
            if master_liquid_usd is None:
                mb = vault.pm_balance("master")
                master_liquid_usd = float(mb.get("pusd") or 0.0) if mb.get("ok") else 0.0
        else:
            target_dw = f"0xmock_{m}"
            if master_liquid_usd is None:
                master_liquid_usd = 25.0

        # 1. Inherited lineage estate release (strictly conserved profits from deceased ancestor)
        if estate_usd >= 1.0 and estate_key:
            release = min(estate_usd, req_amt, float(master_liquid_usd))
            if release >= 1.0:
                tx_res = (
                    transfer_fn("master", target_dw, release)
                    if transfer_fn is not None
                    else WalletVault().transfer_pusd_gasless("master", target_dw, release)
                )
                if not isinstance(tx_res, dict) or not tx_res.get("ok"):
                    return {"ok": False, "error": f"Estate transfer failed: {tx_res}"}
                with self._conn() as c:
                    c.execute(
                        "UPDATE lineage_estates SET reserved_usd = MAX(0.0, reserved_usd - ?), updated_ts = ? WHERE lineage_key = ?",
                        (release, now, estate_key),
                    )
                    c.execute(
                        """INSERT INTO wallet_capital (mind, principal_usd, escrowed_cr, last_scored_net_usd, drawdown_stops, updated_ts)
                           VALUES (?, ?, 0.0, 0.0, 0, ?)
                           ON CONFLICT(mind) DO UPDATE SET
                             principal_usd = principal_usd + excluded.principal_usd,
                             updated_ts = excluded.updated_ts""",
                        (m, release, now),
                    )
                return {
                    "ok": True,
                    "source": "lineage_estate",
                    "mind": m,
                    "funded_usd": release,
                    "escrowed_cr": 0.0,
                    "tx": tx_res,
                }

        # 2. Concentrated Prop-Desk Allocation from master (backed by refundable First-Loss Escrow: 3 cr/$1)
        m_liq = float(master_liquid_usd)
        min_viable = 5.0 if m_liq >= 8.0 else 3.0
        max_by_master = min(
            25.0 if live_pnl >= 2.50 else 10.0,
            max(min_viable if m_liq >= min_viable else 0.0, round(m_liq * 0.40, 2)),
        )
        max_total_principal = 25.0 if live_pnl >= 2.50 else 10.0
        headroom = max(0.0, max_total_principal - cur_principal)
        allowed_usd = round(min(req_amt, max_by_master, headroom, m_liq), 2)
        if allowed_usd < min_viable:
            return {
                "ok": False,
                "error": (
                    f"Cannot allocate ${req_amt:.2f}: master liquid=${m_liq:.2f}, min_viable=${min_viable:.2f}, "
                    f"max_allowed=${min(max_by_master, headroom):.2f} (concentrated tranches prevent discrete-bet ruin)."
                ),
            }

        need_escrow = round(allowed_usd * FIRST_LOSS_ESCROW_CR_PER_USD, 3)
        if (cur_cr - need_escrow) < FIRST_LOSS_MIN_RUNWAY_CR:
            return {
                "ok": False,
                "error": (
                    f"Insufficient credits for First-Loss Escrow: need {need_escrow:.1f} cr + {FIRST_LOSS_MIN_RUNWAY_CR:.1f} cr "
                    f"runway = {need_escrow + FIRST_LOSS_MIN_RUNWAY_CR:.1f} cr (have {cur_cr:.1f} cr). "
                    "Earn credits via streams/paper/contracts first."
                ),
            }

        tx_res = (
            transfer_fn("master", target_dw, allowed_usd)
            if transfer_fn is not None
            else WalletVault().transfer_pusd_gasless("master", target_dw, allowed_usd)
        )
        if not isinstance(tx_res, dict) or not tx_res.get("ok"):
            return {"ok": False, "error": f"Gasless pUSD transfer failed: {tx_res}"}

        self.adjust_credits(m, -need_escrow, f"first_loss_escrow_lock(${allowed_usd:.2f})", allow_floor=False)
        with self._conn() as c:
            c.execute(
                """INSERT INTO wallet_capital (mind, principal_usd, escrowed_cr, last_scored_net_usd, drawdown_stops, updated_ts)
                   VALUES (?, ?, ?, 0.0, 0, ?)
                   ON CONFLICT(mind) DO UPDATE SET
                     principal_usd = principal_usd + excluded.principal_usd,
                     escrowed_cr = escrowed_cr + excluded.escrowed_cr,
                     updated_ts = excluded.updated_ts""",
                (m, allowed_usd, need_escrow, now),
            )
        return {
            "ok": True,
            "source": "master_prop_desk",
            "mind": m,
            "funded_usd": allowed_usd,
            "escrowed_cr": need_escrow,
            "principal_usd_total": round(cur_principal + allowed_usd, 2),
            "tx": tx_res,
        }

    def reconcile_mind_wallet_pnl(
        self,
        *,
        mind: str,
        current_total_usd: float,
        current_liquid_usd: float | None = None,
        recall_fn: Any = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Apply Jensen-safe mark-to-market realized PnL scoring (+20 cr/$1 gain, -25 cr/$1 loss)
        + First-Loss Escrow slashing/release + Trailing Drawdown Recall Circuit Breaker."""
        self._require_host("reconcile_mind_wallet_pnl()")
        m = self._norm_mind(mind)
        now = float(now_ts if now_ts is not None else time.time())
        tot_usd = max(0.0, float(current_total_usd))
        liq_usd = tot_usd if current_liquid_usd is None else max(0.0, float(current_liquid_usd))

        with self._conn() as c:
            row = c.execute("SELECT * FROM wallet_capital WHERE mind = ?", (m,)).fetchone()
            if row is None or float(row["principal_usd"]) <= 0.0:
                return {"ok": True, "mind": m, "principal_usd": 0.0, "credit_delta": 0.0, "stopped": False}
            principal = float(row["principal_usd"])
            escrow = float(row["escrowed_cr"])
            prev_net = float(row["last_scored_net_usd"])

        new_net = round(tot_usd - principal, 6)
        cr_delta = round(jensen_safe_usd_credits(new_net) - jensen_safe_usd_credits(prev_net), 3)

        escrow_released = 0.0
        escrow_slashed = 0.0
        survival_slashed = 0.0
        frontier_unlocked = 0.0

        if cr_delta > 0.02:
            self.adjust_credits(m, cr_delta, f"live_wallet_pnl(net=${new_net:+.2f})", domain="live:real_wealth")
            if new_net > max(0.0, prev_net):
                from frontier_proxy import FRONTIER_UNLOCK_RATIO

                pos_gain = new_net - max(0.0, prev_net)
                frontier_unlocked = round(pos_gain * FRONTIER_UNLOCK_RATIO, 6)
                self.unlock_frontier_budget(m, frontier_unlocked, now_ts=now)
                with self._conn() as c_lp:
                    c_lp.execute(
                        "UPDATE mind_economy SET live_pnl_usd = live_pnl_usd + ?, updated_ts = ? WHERE mind = ?",
                        (round(pos_gain, 4), now, m),
                    )
            # Release refundable First-Loss Escrow once mind proves >= +25% net profit on principal
            if escrow > 0.0 and new_net >= 0.25 * principal:
                escrow_released = round(escrow, 3)
                escrow = 0.0
                self.adjust_credits(m, escrow_released, "escrow_release_profit", count_as_earned=False)
        elif cr_delta < -0.02:
            loss_cr = abs(cr_delta)
            escrow_slashed = round(min(escrow, loss_cr), 3)
            escrow = round(max(0.0, escrow - escrow_slashed), 3)
            survival_slashed = round(max(0.0, loss_cr - escrow_slashed), 3)
            if survival_slashed >= 0.02:
                self.adjust_credits(m, -survival_slashed, f"live_wallet_drawdown(net=${new_net:+.2f})", allow_floor=True)

        # Calibrated Trailing Drawdown Circuit Breaker: -60% on small (<$9) tranches, -40% on $9+ tranches
        stop_floor = (0.40 * principal) if principal < 9.0 else (0.60 * principal)
        stopped = False
        recalled_usd = 0.0
        if tot_usd <= stop_floor or tot_usd < 1.0:
            stopped = True
            if liq_usd >= 0.10:
                if recall_fn is not None:
                    recall_fn(m, liq_usd)
                else:
                    try:
                        from wallet_vault import WalletVault

                        WalletVault().reclaim_dead_wallet(m)
                    except Exception:
                        pass
                recalled_usd = round(liq_usd, 4)
            # Return any remaining unused escrow; reset principal
            if escrow > 0.0:
                escrow_released = round(escrow_released + escrow, 3)
                self.adjust_credits(m, escrow, "escrow_release_drawdown_close", count_as_earned=False)
                escrow = 0.0
            principal = 0.0
            new_net = 0.0

        with self._conn() as c_upd:
            c_upd.execute(
                """UPDATE wallet_capital
                   SET principal_usd = ?, escrowed_cr = ?, last_scored_net_usd = ?,
                       drawdown_stops = drawdown_stops + ?, updated_ts = ?
                   WHERE mind = ?""",
                (principal, escrow, new_net, 1 if stopped else 0, now, m),
            )
        return {
            "ok": True,
            "mind": m,
            "net_usd": round(new_net, 4),
            "credit_delta": cr_delta,
            "escrow_slashed": escrow_slashed,
            "survival_slashed": survival_slashed,
            "escrow_released": escrow_released,
            "frontier_unlocked_usd": round(frontier_unlocked, 4),
            "stopped": stopped,
            "recalled_usd": recalled_usd,
        }

    def settle_dead_mind_estate(
        self,
        *,
        dead_mind: str,
        reclaimed_usd: float,
        lineage_root: str = "",
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Strict USD Conservation on Death: borrowed principal returns to master first;
        remaining net realized profits split 70% into lineage_estates and 30% to master.
        Losing lineages inherit $0 (no resets, no bailouts)."""
        self._require_host("settle_dead_mind_estate()")
        m = self._norm_mind(dead_mind)
        now = float(now_ts if now_ts is not None else time.time())
        rec_usd = max(0.0, float(reclaimed_usd))
        lkey = (lineage_root or m).strip().lower()

        with self._conn() as c:
            row = c.execute("SELECT principal_usd FROM wallet_capital WHERE mind = ?", (m,)).fetchone()
            principal = float(row["principal_usd"]) if row else 0.0
            ret_principal = round(min(rec_usd, principal), 4)
            net_profit = round(max(0.0, rec_usd - ret_principal), 4)
            to_estate = round(0.70 * net_profit, 4)
            to_master = round(ret_principal + 0.30 * net_profit, 4)
            if to_estate >= 0.01:
                c.execute(
                    """INSERT INTO lineage_estates (lineage_key, reserved_usd, source_mind, updated_ts)
                       VALUES (?, ?, ?, ?)
                       ON CONFLICT(lineage_key) DO UPDATE SET
                         reserved_usd = reserved_usd + excluded.reserved_usd,
                         source_mind = excluded.source_mind,
                         updated_ts = excluded.updated_ts""",
                    (lkey, to_estate, m, now),
                )
            c.execute("DELETE FROM wallet_capital WHERE mind = ?", (m,))
        return {
            "ok": True,
            "dead_mind": m,
            "lineage_key": lkey,
            "reclaimed_usd": round(rec_usd, 4),
            "returned_to_master_usd": to_master,
            "lineage_estate_usd": to_estate,
        }

    # ------------------------------------------------------------------
    # 9. Peer-to-Peer Labor & Services Market (Zero-Sum w/ 5% Clearing Burn)
    # ------------------------------------------------------------------
    def transfer_value(
        self,
        *,
        sender: str,
        recipient: str,
        amount: float,
        currency: str = "cr",
        note: str = "",
        transfer_fn: Any = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Minimal universal peer-to-peer value transfer (`cr` with 5% burn, or gasless on-chain `pusd`).

        Zero templates, zero hand-holding: minds negotiate terms, verify outcomes, trust or betray freely.
        - `cr`: 5% clearing burn + excluded from Epoch Crown (kills wash-trading); sender must keep >= 1 cr.
        - `pusd`: gasless on-chain pUSD transfer between isolated Deposit Wallets (provisions receiver wallet if needed).
        """
        snd = self._norm_mind(sender)
        rec = self._norm_mind(recipient)
        cur = (currency or "cr").strip().lower()
        if cur not in ("cr", "pusd"):
            return {"ok": False, "error": "currency must be 'cr' or 'pusd'"}
        if snd == rec:
            return {"ok": False, "error": "Cannot pay yourself."}
        if self._use_rpc:
            return self._rpc(
                "POST",
                "/pay",
                {"recipient": rec, "amount": float(amount), "currency": cur, "note": note},
                timeout=60.0,
            )
        self._require_host("transfer_value()")
        # Guard against burning credits/pUSD into a deceased mind's wallet
        try:
            if self.outbox_db_path.exists():
                with sqlite3.connect(str(self.outbox_db_path), timeout=3.0) as oc:
                    oc.row_factory = sqlite3.Row
                    has_pl = oc.execute(
                        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='peer_lineages'"
                    ).fetchone()
                    if has_pl:
                        rec_row = oc.execute(
                            "SELECT status FROM peer_lineages WHERE lower(mind_name) = ? ORDER BY id DESC LIMIT 1",
                            (rec,),
                        ).fetchone()
                        if rec_row is not None and str(rec_row["status"]) != "alive":
                            return {
                                "ok": False,
                                "error": f"Recipient {rec!r} is deceased (status={rec_row['status']}); cannot transfer {cur} to a dead mind.",
                            }
        except Exception:
            pass
        now = float(now_ts if now_ts is not None else time.time())
        amt = round(float(amount), 3)
        if amt < (0.25 if cur == "cr" else 0.25):
            return {"ok": False, "error": "Minimum transfer is 0.25."}
        note_clean = (note or "").strip()[:240]

        if cur == "cr":
            s_cr = float(self.get_economy(snd)["credits"])
            if s_cr < amt + 1.0:
                return {"ok": False, "error": f"Insufficient credits to pay {amt} cr (have {s_cr:.2f} cr; must retain >= 1.0 cr)."}
            self.adjust_credits(snd, -amt, f"peer_transfer_out->{rec}", allow_floor=False)
            net = round(amt * (1.0 - CONTRACT_CLEARING_FEE), 3)
            burned = round(amt - net, 3)
            self.adjust_credits(rec, net, f"peer_transfer_in<-{snd}", count_as_earned=False)
            res: dict[str, Any] = {
                "ok": True,
                "sender": snd,
                "recipient": rec,
                "currency": "cr",
                "gross": amt,
                "net_received": net,
                "burned_fee": burned,
                "note": note_clean,
            }
        else:
            if transfer_fn is not None:
                tx_res = transfer_fn(snd, rec, amt)
            else:
                from wallet_vault import WalletVault

                vault = WalletVault()
                s_rec = vault.get_wallet_record(snd)
                r_rec = vault.get_wallet_record(rec)
                if s_rec is None:
                    return {"ok": False, "error": f"{snd} has no provisioned Deposit Wallet."}
                if r_rec is None:
                    prov = vault.provision_mind_wallet(rec, deploy_onchain=True)
                    if not prov.get("ok"):
                        return {"ok": False, "error": f"Could not provision wallet for {rec}: {prov}"}
                    r_rec = vault.get_wallet_record(rec)
                tx_res = vault.transfer_pusd_gasless(snd, str(r_rec["deposit_wallet"]), amt)
            if not isinstance(tx_res, dict) or not tx_res.get("ok"):
                return {"ok": False, "error": f"pUSD transfer failed: {tx_res}"}
            res = {
                "ok": True,
                "sender": snd,
                "recipient": rec,
                "currency": "pusd",
                "net_received": amt,
                "tx": tx_res,
                "note": note_clean,
            }

        self._notify_peer_bus_diplomacy(
            sender=snd,
            recipient=rec,
            kind="deal",
            message=f"[PAID {res['net_received']} {cur} -> {rec}] {note_clean or 'transfer'}",
            now_ts=now,
        )
        return res

    # ------------------------------------------------------------------
    # 10. Endogenous Peer-vs-Peer Live Reality Bets (`ichor bet`)
    # ------------------------------------------------------------------
    def post_bet(
        self,
        *,
        maker: str,
        market_ref: str,
        direction: str,
        threshold: float,
        stake_cr: float,
        horizon_min: float = 15.0,
        venue: str = "spot",
        description: str = "",
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Challenge other minds to a live head-to-head external reality bet (5..120 min, 5% clearing burn)."""
        m = self._norm_mind(maker)
        ven = (venue or "spot").strip().lower()
        if ven not in ("spot", "polymarket"):
            return {"ok": False, "error": "venue must be 'spot' or 'polymarket'"}
        dr = (direction or "").strip().lower()
        if dr not in ("above", "below"):
            return {"ok": False, "error": "direction must be 'above' or 'below'"}
        if self._use_rpc:
            return self._rpc(
                "POST",
                "/bet/post",
                {
                    "market_ref": market_ref,
                    "direction": dr,
                    "threshold": float(threshold),
                    "stake_cr": float(stake_cr),
                    "horizon_min": float(horizon_min),
                    "venue": ven,
                    "description": description,
                },
            )
        self._require_host("post_bet()")
        now = float(now_ts if now_ts is not None else time.time())
        st = round(float(stake_cr), 2)
        if not (1.0 <= st <= 25.0):
            return {"ok": False, "error": "stake_cr must be between 1.0 and 25.0 cr."}
        h_min = max(5.0, min(120.0, float(horizon_min)))
        mref = (market_ref or "").strip()
        if not mref:
            return {"ok": False, "error": "market_ref required (e.g. BTC, ETH, SOL, or Polymarket slug)."}
        thr = float(threshold)
        cur_cr = float(self.get_economy(m)["credits"])
        if cur_cr < st + 2.0:
            return {"ok": False, "error": f"Insufficient credits to stake {st} cr (have {cur_cr:.2f} cr; keep >=2.0 cr)."}
        self.adjust_credits(m, -st, f"peer_bet_post:{mref}:{dr}:{thr}", allow_floor=False)
        settle_at = now + h_min * 60.0
        desc = (description or f"{mref} {dr} {thr} in {h_min:.0f}m").strip()[:240]
        with self._conn() as c:
            cur = c.execute(
                """INSERT INTO peer_bets
                   (ts, maker, taker, venue, market_ref, direction, threshold, stake_cr, settle_at_ts, description, status)
                   VALUES (?, ?, '', ?, ?, ?, ?, ?, ?, ?, 'open')""",
                (now, m, ven, mref, dr, thr, st, settle_at, desc),
            )
            bid = int(cur.lastrowid)
        sym = ">" if dr == "above" else "<"
        self._notify_peer_bus_diplomacy(
            sender=m,
            recipient="all",
            kind="challenge",
            message=f"[BET B#{bid} | {st} cr | {h_min:.0f}m] {m} bets {mref} {sym} {thr} ({ven}). Take opposite side: `ichor bet take {bid}`",
            now_ts=now,
        )
        return {"ok": True, "id": bid, "maker": m, "venue": ven, "market_ref": mref, "direction": dr, "threshold": thr, "stake_cr": st, "horizon_min": h_min}

    def take_bet(self, *, taker: str, bet_id: int, now_ts: float | None = None) -> dict[str, Any]:
        """Accept the opposite side of an open peer-vs-peer reality bet."""
        m = self._norm_mind(taker)
        if self._use_rpc:
            return self._rpc("POST", "/bet/take", {"bet_id": int(bet_id)})
        self._require_host("take_bet()")
        now = float(now_ts if now_ts is not None else time.time())
        with self._conn() as c:
            row = c.execute("SELECT * FROM peer_bets WHERE id = ?", (int(bet_id),)).fetchone()
            if row is None or str(row["status"]) != "open":
                return {"ok": False, "error": f"Bet B#{bet_id} is not open."}
            maker = str(row["maker"])
            if maker == m:
                return {"ok": False, "error": "Cannot take your own bet."}
            if now >= float(row["settle_at_ts"]) - 60.0:
                return {"ok": False, "error": f"Bet B#{bet_id} is too close to settlement."}
            st = float(row["stake_cr"])
        cur_cr = float(self.get_economy(m)["credits"])
        if cur_cr < st + 2.0:
            return {"ok": False, "error": f"Insufficient credits to match {st} cr (have {cur_cr:.2f} cr)."}
        self.adjust_credits(m, -st, f"peer_bet_take:B#{bet_id}", allow_floor=False)
        with self._conn() as c:
            c.execute("UPDATE peer_bets SET taker = ?, status = 'matched' WHERE id = ? AND status = 'open'", (m, int(bet_id)))
        self._notify_peer_bus_diplomacy(
            sender=m,
            recipient=maker,
            kind="challenge",
            message=f"[BET B#{bet_id} MATCHED] {m} took the opposite side for {st} cr!",
            now_ts=now,
        )
        return {"ok": True, "id": int(bet_id), "maker": maker, "taker": m, "stake_cr": st}

    def settle_due_bets(self, *, now_ts: float | None = None, obs_override: dict[int, float] | None = None) -> list[dict[str, Any]]:
        """Auto-settle matured peer-vs-peer reality bets against live spot/Polymarket prices (5% clearing burn)."""
        if self._use_rpc:
            return self._rpc("POST", "/bet/settle", {}, timeout=30.0)
        self._require_host("settle_due_bets()")
        now = float(now_ts if now_ts is not None else time.time())
        settled: list[dict[str, Any]] = []
        with self._conn() as c:
            rows = [
                dict(r)
                for r in c.execute(
                    "SELECT * FROM peer_bets WHERE status IN ('open', 'matched') AND settle_at_ts <= ? ORDER BY id ASC",
                    (now,),
                ).fetchall()
            ]
        for r in rows:
            bid = int(r["id"])
            st = float(r["stake_cr"])
            if str(r["status"]) == "open":
                with self._conn() as c:
                    c.execute("UPDATE peer_bets SET status = 'expired', settled_ts = ? WHERE id = ?", (now, bid))
                self.adjust_credits(str(r["maker"]), st, f"peer_bet_expire_refund:B#{bid}", count_as_earned=False)
                settled.append({"id": bid, "status": "expired", "refunded": str(r["maker"])})
                continue
            if obs_override is not None and bid in obs_override:
                obs_v = float(obs_override[bid])
            elif str(r["venue"]) == "spot":
                px, _ = fetch_spot_price(str(r["market_ref"]))
                if px is None:
                    continue
                obs_v = float(px)
            else:
                mkt = fetch_polymarket_market(str(r["market_ref"]))
                if not mkt:
                    continue
                obs_v = float(mkt["resolved_yes"]) if mkt.get("resolved_yes") is not None else float(mkt["yes_price"])
            thr = float(r["threshold"])
            maker_wins = (obs_v > thr) if str(r["direction"]) == "above" else (obs_v < thr)
            winner = str(r["maker"]) if maker_wins else str(r["taker"])
            pot = round(2.0 * st * (1.0 - CONTRACT_CLEARING_FEE), 3)
            with self._conn() as c:
                c.execute(
                    "UPDATE peer_bets SET status = 'settled', settled_ts = ?, obs_value = ?, winner = ? WHERE id = ?",
                    (now, obs_v, winner, bid),
                )
            self.adjust_credits(winner, pot, f"peer_bet_win:B#{bid}", count_as_earned=False)
            loser = str(r["taker"]) if winner == str(r["maker"]) else str(r["maker"])
            self.record_mind_event(
                winner,
                "bet_settled",
                f"B#{bid} WON vs {loser} ({r['market_ref']} obs={obs_v:.4f}): payout=+{pot:.2f} cr",
                now_ts=now,
            )
            self.record_mind_event(
                loser,
                "bet_settled",
                f"B#{bid} LOST vs {winner} ({r['market_ref']} obs={obs_v:.4f}): stake=-{st:.2f} cr",
                now_ts=now,
            )
            settled.append({"id": bid, "status": "settled", "obs_value": obs_v, "winner": winner, "payout_cr": pot})
        return settled

    def list_bets(self, *, status: str | None = "open", limit: int = 20) -> list[dict[str, Any]]:
        if self._use_rpc:
            q: dict[str, str] = {"limit": str(int(limit))}
            if status is not None:
                q["status"] = str(status)
            return self._rpc("GET", "/bets?" + urllib.parse.urlencode(q))
        with self._conn() as c:
            if status:
                rows = c.execute("SELECT * FROM peer_bets WHERE status = ? ORDER BY id DESC LIMIT ?", (status, int(limit))).fetchall()
            else:
                rows = c.execute("SELECT * FROM peer_bets ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
        return [dict(r) for r in rows]

    def _expire_stale_contracts(self, now: float) -> int:
        expired_refunds: list[tuple[str, float, int]] = []
        with self._conn() as c:
            rows = c.execute(
                "SELECT id, creator, escrowed_cr FROM contracts WHERE status = 'open' AND expires_ts <= ?",
                (now,),
            ).fetchall()
            for r in rows:
                c.execute(
                    "UPDATE contracts SET status = 'expired', resolved_ts = ?, resolution_note = 'ttl_expired' WHERE id = ?",
                    (now, int(r["id"])),
                )
                if float(r["escrowed_cr"] or 0.0) > 0.0:
                    expired_refunds.append((str(r["creator"]), float(r["escrowed_cr"]), int(r["id"])))
        for creator, esc, cid in expired_refunds:
            self.adjust_credits(creator, esc, f"contract_expire_refund:K#{cid}", count_as_earned=False)
        return len(expired_refunds)

    def post_contract(
        self,
        *,
        poster: str,
        title: str,
        description: str,
        reward: float,
        currency: str = "cr",
        ttl_hours: float = 8.0,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Capital-rich mind posts an escrowed work/research bounty (`cr` or `pusd`)."""
        m = self._norm_mind(poster)
        cur = (currency or "cr").strip().lower()
        if cur not in ("cr", "pusd"):
            return {"ok": False, "error": "currency must be 'cr' or 'pusd'"}
        if self._use_rpc:
            return self._rpc(
                "POST",
                "/contract/post",
                {
                    "title": title,
                    "description": description,
                    "reward": float(reward),
                    "currency": cur,
                    "ttl_hours": float(ttl_hours),
                },
            )
        self._require_host("post_contract()")
        now = float(now_ts if now_ts is not None else time.time())
        rew = round(float(reward), 3)
        if rew < (0.5 if cur == "cr" else 0.25):
            return {"ok": False, "error": f"Minimum reward is {'0.5 cr' if cur == 'cr' else '$0.25 pUSD'}."}
        t_clean = (title or "").strip()[:120]
        d_clean = (description or "").strip()[:1000]
        if len(t_clean) < 4 or len(d_clean) < 8:
            return {"ok": False, "error": "Provide a concrete --title and --desc specifying the deliverable."}

        econ = self.get_economy(m)
        escrow_cr = 0.0
        if cur == "cr":
            need = round(rew + CONTRACT_POST_FEE_CR, 3)
            if float(econ["credits"]) < need + 1.0:
                return {"ok": False, "error": f"Insufficient credits to escrow {rew} cr (+{CONTRACT_POST_FEE_CR} fee)."}
            self.adjust_credits(m, -need, f"contract_escrow_post:{t_clean[:32]}", allow_floor=False)
            escrow_cr = rew
        else:
            if float(econ["credits"]) < CONTRACT_POST_FEE_CR + 0.5:
                return {"ok": False, "error": "Insufficient credits for listing fee."}
            self.adjust_credits(m, -CONTRACT_POST_FEE_CR, f"contract_post_fee:{t_clean[:32]}", allow_floor=False)

        ttl_s = max(1800.0, min(72 * 3600.0, float(ttl_hours) * 3600.0))
        with self._conn() as c:
            cur_q = c.execute(
                """INSERT INTO contracts
                   (ts, kind, creator, counterparty, title, description, reward, currency, escrowed_cr, status, expires_ts)
                   VALUES (?, 'bounty', ?, 'all', ?, ?, ?, ?, ?, 'open', ?)""",
                (now, m, t_clean, d_clean, rew, cur, escrow_cr, now + ttl_s),
            )
            cid = int(cur_q.lastrowid)
        self._notify_peer_bus_diplomacy(
            sender=m,
            recipient="all",
            kind="deal",
            message=f"[Bounty K#{cid} | {rew} {cur}] {t_clean}: {d_clean[:180]}",
            now_ts=now,
        )
        return {"ok": True, "id": cid, "kind": "bounty", "poster": m, "reward": rew, "currency": cur, "expires_in_h": round(ttl_s / 3600.0, 1)}

    def offer_service(
        self,
        *,
        worker: str,
        target_mind: str,
        title: str,
        description: str,
        price: float,
        currency: str = "cr",
        ttl_hours: float = 8.0,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Any mind (even at low/zero credits!) can offer concrete work/research/code to a capital-rich mind."""
        m = self._norm_mind(worker)
        cur = (currency or "cr").strip().lower()
        if cur not in ("cr", "pusd"):
            return {"ok": False, "error": "currency must be 'cr' or 'pusd'"}
        tgt = (target_mind or "all").strip().lower()
        if tgt != "all":
            tgt = self._norm_mind(tgt)
            if tgt == m:
                return {"ok": False, "error": "Cannot offer a service to yourself."}
        if self._use_rpc:
            return self._rpc(
                "POST",
                "/contract/offer",
                {
                    "target_mind": tgt,
                    "title": title,
                    "description": description,
                    "price": float(price),
                    "currency": cur,
                    "ttl_hours": float(ttl_hours),
                },
            )
        self._require_host("offer_service()")
        now = float(now_ts if now_ts is not None else time.time())
        self._expire_stale_contracts(now)
        pr = round(float(price), 3)
        if pr < (0.5 if cur == "cr" else 0.25):
            return {"ok": False, "error": f"Minimum price is {'0.5 cr' if cur == 'cr' else '$0.25 pUSD'}."}
        t_clean = (title or "").strip()[:120]
        d_clean = (description or "").strip()[:1000]
        if len(t_clean) < 4 or len(d_clean) < 8:
            return {"ok": False, "error": "Provide a concrete --title and --desc explaining what you deliver."}

        with self._conn() as c:
            n_open = int(
                c.execute(
                    "SELECT COUNT(*) FROM contracts WHERE kind = 'offer' AND creator = ? AND status = 'open'",
                    (m,),
                ).fetchone()[0]
                or 0
            )
            if n_open >= MAX_OPEN_OFFERS_PER_MIND:
                return {"ok": False, "error": f"Max {MAX_OPEN_OFFERS_PER_MIND} active service offers per mind (anti-spam)."}
            ttl_s = max(1800.0, min(72 * 3600.0, float(ttl_hours) * 3600.0))
            cur_q = c.execute(
                """INSERT INTO contracts
                   (ts, kind, creator, counterparty, title, description, reward, currency, escrowed_cr, status, expires_ts)
                   VALUES (?, 'offer', ?, ?, ?, ?, ?, ?, 0.0, 'open', ?)""",
                (now, m, tgt, t_clean, d_clean, pr, cur, now + ttl_s),
            )
            cid = int(cur_q.lastrowid)
        dos = self.mind_verified_dossier(m)
        self._notify_peer_bus_diplomacy(
            sender=m,
            recipient=tgt,
            kind="deal",
            message=(
                f"[Offer K#{cid} | {pr} {cur}] {t_clean} — {d_clean[:140]} "
                f"(verified: cr={dos['credits']:.1f}, paper=${dos['paper_pnl_usd']:+.1f}, nats={dos['stream_nats']:+.1f}, rep={dos['work_accepted']}/{dos['work_submitted']})"
            ),
            now_ts=now,
        )
        return {"ok": True, "id": cid, "kind": "offer", "worker": m, "to": tgt, "price": pr, "currency": cur, "verified_dossier": dos}

    def _notify_peer_bus_diplomacy(
        self,
        *,
        sender: str,
        recipient: str,
        kind: str,
        message: str,
        now_ts: float | None = None,
    ) -> None:
        """Best-effort factual diplomacy notice onto PeerBus (never raises)."""
        try:
            from peer_bus import PeerBus

            PeerBus(db_path=self.outbox_db_path, use_bge=False).send(
                sender=sender,
                recipient=recipient,
                kind=kind,
                message=message[:480],
                now_ts=now_ts,
            )
        except Exception:
            pass

    def mind_verified_dossier(self, mind: str) -> dict[str, Any]:
        """Return host-audited objective track record & diplomatic reputation for `mind` (impossible to fake in prose)."""
        m = self._norm_mind(mind)
        if self._use_rpc:
            return self._rpc("GET", "/dossier?" + urllib.parse.urlencode({"mind": m}))
        econ = self.get_economy(m)
        board = {b["mind"]: b for b in self.leaderboard()}.get(m) or {}
        s_board = {s["mind"]: s for s in self.stream_leaderboard()}.get(m) or {}
        with self._conn() as c:
            sub_r = c.execute(
                """SELECT COUNT(*) AS sub_n, SUM(CASE WHEN status='accepted' THEN 1 ELSE 0 END) AS acc_n
                   FROM contract_submissions WHERE worker = ?""",
                (m,),
            ).fetchone()
            off_acc = int(
                c.execute(
                    "SELECT COUNT(*) FROM contracts WHERE kind='offer' AND creator=? AND status='accepted'",
                    (m,),
                ).fetchone()[0]
                or 0
            )
            bk_r = c.execute(
                """SELECT COUNT(*) AS n,
                          COALESCE(SUM(principal), 0.0) AS tot_p,
                          COALESCE(SUM(repaid), 0.0) AS tot_r,
                          SUM(CASE WHEN status='defaulted' THEN 1 ELSE 0 END) AS n_def
                   FROM syndicate_backings WHERE trader = ?""",
                (m,),
            ).fetchone()
        sub_n = int((sub_r["sub_n"] or 0) if sub_r else 0) + off_acc
        acc_n = int((sub_r["acc_n"] or 0) if sub_r else 0) + off_acc
        bk_n = int((bk_r["n"] or 0) if bk_r else 0)
        tot_p = float((bk_r["tot_p"] or 0.0) if bk_r else 0.0)
        tot_r = float((bk_r["tot_r"] or 0.0) if bk_r else 0.0)
        n_def = int((bk_r["n_def"] or 0) if bk_r else 0)
        return {
            "ok": True,
            "mind": m,
            "credits": round(float(econ.get("credits") or 0.0), 2),
            "total_earned": round(float(econ.get("total_earned") or 0.0), 2),
            "paper_pnl_usd": round(float(board.get("paper_pnl_usd") or 0.0), 2),
            "settled_paper": int(board.get("settled_paper") or 0),
            "live_ready": bool(board.get("live_ready", False)),
            "live_pnl_usd": round(float(econ.get("live_pnl_usd") or 0.0), 2),
            "stream_nats": round(float(s_board.get("clipped_delta_nll_nats", s_board.get("total_delta_nll_nats", 0.0)) or 0.0), 3),
            "stream_win_rate": round(float(s_board.get("win_rate") or 0.0), 3),
            "commons_ext_uses": int(self.commons_external_uses(m)),
            "work_accepted": acc_n,
            "work_submitted": sub_n,
            "backings_received": bk_n,
            "backings_defaulted": n_def,
            "backing_repaid_ratio": round(tot_r / tot_p, 3) if tot_p > 0.0 else None,
        }

    def pitch_capital(
        self,
        *,
        pitcher: str,
        target_mind: str,
        ask: float,
        share_pct: float,
        hours: float = 24.0,
        currency: str = "cr",
        title: str = "",
        description: str = "",
        ttl_hours: float = 8.0,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Pitch a capital-rich mind for backing (`cr` or gasless `pusd`) in exchange for an enforced
        host-routed `share_pct` (0.10..0.80) of future verified reality-oracle profits for `hours`.

        Automatically attaches the pitcher's host-audited dossier so potential backers never trust blindly.
        """
        m = self._norm_mind(pitcher)
        cur = (currency or "cr").strip().lower()
        if cur not in ("cr", "pusd"):
            return {"ok": False, "error": "currency must be 'cr' or 'pusd'"}
        tgt = (target_mind or "all").strip().lower()
        if tgt != "all":
            tgt = self._norm_mind(tgt)
            if tgt == m:
                return {"ok": False, "error": "Cannot pitch capital to yourself."}
        if self._use_rpc:
            return self._rpc(
                "POST",
                "/contract/pitch",
                {
                    "target_mind": tgt,
                    "ask": float(ask),
                    "share_pct": float(share_pct),
                    "hours": float(hours),
                    "currency": cur,
                    "title": title,
                    "description": description,
                    "ttl_hours": float(ttl_hours),
                },
            )
        self._require_host("pitch_capital()")
        now = float(now_ts if now_ts is not None else time.time())
        self._expire_stale_contracts(now)
        amt = round(float(ask), 3)
        if amt < (1.0 if cur == "cr" else 0.50):
            return {"ok": False, "error": f"Minimum capital pitch is {'1.0 cr' if cur == 'cr' else '$0.50 pUSD'}."}
        sp = float(share_pct)
        if sp > 1.0:
            sp = sp / 100.0
        if not (0.10 <= sp <= 0.80):
            return {"ok": False, "error": "share_pct must be between 0.10 (10%) and 0.80 (80%)."}
        dur_h = max(4.0, min(168.0, float(hours)))
        d_clean = (description or "").strip()[:1000]
        t_clean = (title or f"Capital pitch: {amt} {cur} for {int(round(sp*100))}% profit share ({dur_h:.0f}h)").strip()[:120]
        if len(d_clean) < 8:
            return {"ok": False, "error": "Provide a concrete --desc stating your edge/evidence for backers."}

        with self._conn() as c:
            n_open = int(
                c.execute(
                    "SELECT COUNT(*) FROM contracts WHERE kind IN ('offer', 'pitch') AND creator = ? AND status = 'open'",
                    (m,),
                ).fetchone()[0]
                or 0
            )
            if n_open >= MAX_OPEN_OFFERS_PER_MIND:
                return {"ok": False, "error": f"Max {MAX_OPEN_OFFERS_PER_MIND} active offers/pitches per mind (anti-spam)."}
            ttl_s = max(1800.0, min(72 * 3600.0, float(ttl_hours) * 3600.0))
            cur_q = c.execute(
                """INSERT INTO contracts
                   (ts, kind, creator, counterparty, title, description, reward, currency, escrowed_cr,
                    status, expires_ts, share_pct, duration_hours)
                   VALUES (?, 'pitch', ?, ?, ?, ?, ?, ?, 0.0, 'open', ?, ?, ?)""",
                (now, m, tgt, t_clean, d_clean, amt, cur, now + ttl_s, round(sp, 3), dur_h),
            )
            cid = int(cur_q.lastrowid)

        dos = self.mind_verified_dossier(m)
        rep_bk = f"{dos['backing_repaid_ratio']:.0%}" if dos["backing_repaid_ratio"] is not None else "new"
        self._notify_peer_bus_diplomacy(
            sender=m,
            recipient=tgt,
            kind="pitch",
            message=(
                f"[Pitch K#{cid} | ask {amt} {cur} -> {int(round(sp*100))}% share/{dur_h:.0f}h] {d_clean[:140]} "
                f"(AUDITED: cr={dos['credits']:.1f}, paper=${dos['paper_pnl_usd']:+.1f}/{dos['settled_paper']}t, "
                f"nats={dos['stream_nats']:+.1f}, LR={dos['live_ready']}, repaid={rep_bk}, def={dos['backings_defaulted']})"
            ),
            now_ts=now,
        )
        return {
            "ok": True,
            "id": cid,
            "kind": "pitch",
            "pitcher": m,
            "to": tgt,
            "ask": amt,
            "share_pct": round(sp, 3),
            "duration_hours": dur_h,
            "currency": cur,
            "verified_dossier": dos,
        }

    def finalize_dead_backings(self, dead_mind: str) -> int:
        """Mark active syndicate backings of a deceased trader as 'defaulted' (if repaid < principal) or 'completed'."""
        self._require_host("finalize_dead_backings()")
        m = self._norm_mind(dead_mind)
        with self._conn() as c:
            cur = c.execute(
                """UPDATE syndicate_backings
                   SET status = CASE WHEN repaid >= principal THEN 'completed' ELSE 'defaulted' END
                   WHERE trader = ? AND status = 'active'""",
                (m,),
            )
            return int(cur.rowcount or 0)

    def diplomacy_pulse_block(self, mind: str) -> str:
        """Render neutral factual `<diplomacy_board>` ONLY when open pitches/offers/bounties exist for `mind`."""
        m = self._norm_mind(mind)
        now = time.time()
        self._expire_stale_contracts(now)
        with self._conn() as c:
            rows = c.execute(
                """SELECT id, kind, creator, counterparty, title, reward, currency, share_pct, duration_hours
                   FROM contracts
                   WHERE status = 'open' AND creator != ? AND (counterparty = ? OR counterparty = 'all')
                   ORDER BY id DESC LIMIT 4""",
                (m, m),
            ).fetchall()
        if not rows:
            return ""
        lines = ['<diplomacy_board note="Open peer contracts/pitches with host-audited sender metrics; verify before accepting.">']
        for r in rows:
            cr_name = str(r["creator"])
            dos = self.mind_verified_dossier(cr_name)
            rep_s = f"repaid={dos['backing_repaid_ratio']:.0%}" if dos["backing_repaid_ratio"] is not None else f"work={dos['work_accepted']}/{dos['work_submitted']}"
            extra = f" share={int(round(float(r['share_pct'])*100))}%/{float(r['duration_hours']):.0f}h" if r["kind"] == "pitch" else ""
            lines.append(
                f"- [K#{r['id']} {r['kind']} from {cr_name} | {r['reward']} {r['currency']}{extra}] {str(r['title'])[:90]} "
                f"| audited({cr_name}): cr={dos['credits']:.1f}, paper=${dos['paper_pnl_usd']:+.1f}, nats={dos['stream_nats']:+.1f}, {rep_s}, def={dos['backings_defaulted']}"
            )
        lines.append("</diplomacy_board>")
        return "\n".join(lines)

    # ------------------------------------------------------------------
    # Async Settlement Push, First-Mover Live Market Shocks & Honest Yield
    # ------------------------------------------------------------------
    def record_mind_event(
        self,
        mind: str,
        kind: str,
        summary: str,
        *,
        now_ts: float | None = None,
    ) -> None:
        """Record an asynchronous host event (settlement receipt, etc.) for automatic next-turn push."""
        if self._use_rpc:
            return
        m = self._norm_mind(mind)
        now = float(now_ts if now_ts is not None else time.time())
        try:
            with self._conn() as c:
                c.execute(
                    "INSERT INTO mind_events (ts, mind, kind, summary, delivered) VALUES (?, ?, ?, ?, 0)",
                    (now, m, str(kind)[:40], str(summary)[:320]),
                )
        except Exception:
            pass

    def pop_mind_events_block(self, mind: str, *, limit: int = 6) -> str:
        """Pop undelivered settlement receipts for `mind` into a terse `<settled_events>` context block."""
        if self._use_rpc:
            return ""
        m = self._norm_mind(mind)
        with self._conn() as c:
            rows = c.execute(
                """SELECT id, ts, kind, summary FROM mind_events
                   WHERE mind = ? AND delivered = 0
                   ORDER BY id ASC LIMIT ?""",
                (m, int(limit)),
            ).fetchall()
            if not rows:
                return ""
            ids = [int(r["id"]) for r in rows]
            c.execute(
                f"UPDATE mind_events SET delivered = 1 WHERE id IN ({','.join('?' for _ in ids)})",
                ids,
            )
        lines = ['<settled_events source="host_auto">']
        for r in rows:
            lines.append(f"- {r['summary']}")
        lines.append("</settled_events>")
        return "\n".join(lines)

    def _expire_stale_shocks(self, now: float) -> None:
        with self._conn() as c:
            c.execute(
                "UPDATE market_shocks SET status = 'closed' WHERE status = 'open' AND expires_ts <= ?",
                (now,),
            )

    def open_market_shock(
        self,
        *,
        stream: str,
        target: str,
        trigger_bps: float,
        obs_t0: float,
        horizon_min: float = 5.0,
        entry_ttl_sec: float = 180.0,
        max_first_movers: int = 2,
        boost_mult: float = 2.0,
        summary: str = "",
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Host-only: open a short-lived first-mover live market shock window."""
        self._require_host("open_market_shock()")
        now = float(now_ts if now_ts is not None else time.time())
        st = str(stream).strip().lower()
        tg = str(target).strip().lower()
        if st == "poly_move" and not tg.endswith(":mid_bps"):
            tg = f"{tg}:mid_bps"
        h_min = max(3.0, min(60.0, float(horizon_min)))
        expires_ts = now + max(60.0, float(entry_ttl_sec))
        settle_at = now + h_min * 60.0
        summ = (summary or f"{st}:{tg} moved {trigger_bps:+.0f} bps (obs0={obs_t0:.4f})").strip()[:200]
        with self._conn() as c:
            # Cooldown: at most 1 shock per target per 10 minutes
            recent = c.execute(
                "SELECT id FROM market_shocks WHERE stream = ? AND target = ? AND ts_open >= ? LIMIT 1",
                (st, tg, now - 600.0),
            ).fetchone()
            if recent is not None:
                return {"ok": False, "reason": "cooldown", "existing_id": int(recent["id"])}
            cur = c.execute(
                """INSERT INTO market_shocks
                   (ts_open, expires_ts, settle_at_ts, stream, target, trigger_bps, obs_t0,
                    horizon_min, max_first_movers, boost_mult, status, summary)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open', ?)""",
                (
                    now, expires_ts, settle_at, st, tg, float(trigger_bps), float(obs_t0),
                    h_min, int(max_first_movers), float(boost_mult), summ,
                ),
            )
            sid = int(cur.lastrowid)
        shock_rec = {
            "ok": True,
            "id": sid,
            "ts_open": now,
            "expires_ts": expires_ts,
            "settle_at_ts": settle_at,
            "stream": st,
            "target": tg,
            "trigger_bps": round(float(trigger_bps), 2),
            "obs_t0": round(float(obs_t0), 6),
            "horizon_min": h_min,
            "max_first_movers": int(max_first_movers),
            "boost_mult": float(boost_mult),
            "status": "open",
            "summary": summ,
        }
        try:
            from oracle_archive import record_market_shock

            record_market_shock(shock_rec, archive_dir=self.archive_dir)
        except Exception:
            pass
        return shock_rec

    def list_market_shocks(
        self,
        *,
        status: str | None = "open",
        limit: int = 15,
        now_ts: float | None = None,
    ) -> list[dict[str, Any]]:
        """List open or recent live market shock windows with first-mover slot counts."""
        if self._use_rpc:
            q: dict[str, str] = {"limit": str(int(limit))}
            if status is not None:
                q["status"] = str(status)
            return self._rpc("GET", "/stream/shocks?" + urllib.parse.urlencode(q))
        now = float(now_ts if now_ts is not None else time.time())
        self._expire_stale_shocks(now)
        with self._conn() as c:
            if status:
                rows = c.execute(
                    "SELECT * FROM market_shocks WHERE status = ? ORDER BY id DESC LIMIT ?",
                    (status, int(limit)),
                ).fetchall()
            else:
                rows = c.execute(
                    "SELECT * FROM market_shocks ORDER BY id DESC LIMIT ?",
                    (int(limit),),
                ).fetchall()
            out: list[dict[str, Any]] = []
            for r in rows:
                d = dict(r)
                claimed = [
                    str(x["mind"])
                    for x in c.execute(
                        "SELECT DISTINCT mind FROM stream_predictions WHERE shock_id = ?",
                        (int(d["id"]),),
                    ).fetchall()
                ]
                d["claimed_by"] = claimed
                d["slots_remaining"] = max(0, int(d["max_first_movers"]) - len(claimed))
                d["expires_in_sec"] = round(max(0.0, float(d["expires_ts"]) - now), 1)
                out.append(d)
        return out

    def live_shocks_pulse_block(self, mind: str, *, now_ts: float | None = None) -> str:
        """Render terse `<live_shocks>` block ONLY when open first-mover windows exist that `mind` hasn't entered."""
        if self._use_rpc:
            return ""
        m = self._norm_mind(mind)
        shocks = self.list_market_shocks(status="open", limit=6, now_ts=now_ts)
        avail = [s for s in shocks if s["slots_remaining"] > 0 and m not in s["claimed_by"]]
        if not avail:
            return ""
        lines = ['<live_shocks first_mover_boost="2.0x">']
        for s in avail[:3]:
            lines.append(
                f"- [SH#{s['id']}] {s['stream']}:{s['target']} moved {s['trigger_bps']:+.0f} bps "
                f"(obs0={s['obs_t0']:.4f}, h={s['horizon_min']:.0f}m, slots={s['slots_remaining']}/{s['max_first_movers']}, "
                f"ttl={int(s['expires_in_sec'])}s)"
            )
        lines.append("</live_shocks>")
        return "\n".join(lines)

    def sample_live_archive_and_shocks(self, *, now_ts: float | None = None) -> dict[str, Any]:
        """Host-only periodic sampler: archives live crypto & Polymarket ticks and opens real Market Shocks."""
        self._require_host("sample_live_archive_and_shocks()")
        from oracle_archive import record_polymarket_snapshots, record_stream_tick
        from stream_oracle import fetch_stream_observation

        now = float(now_ts if now_ts is not None else time.time())
        self._expire_stale_shocks(now)
        shocks_opened: list[dict[str, Any]] = []
        ticks_recorded = 0

        # 1. Sample live BTC/ETH/SOL spot prices (Coinbase)
        for sym in ("btc", "eth", "sol"):
            try:
                obs = fetch_stream_observation("crypto_vol", f"{sym}:ret_bps")
                if not obs.get("ok"):
                    continue
                px = float(obs["value"])
                tg = str(obs["target"])
                record_stream_tick(
                    stream="crypto_vol",
                    target=tg,
                    value=px,
                    ts=now,
                    meta=obs.get("meta"),
                    archive_dir=self.archive_dir,
                )
                ticks_recorded += 1
                key = f"crypto_vol:{tg}"
                prev = self._last_shock_prices.get(key)
                self._last_shock_prices[key] = (px, now)
                if prev is not None and prev[0] > 0.0 and 30.0 <= (now - prev[1]) <= 600.0:
                    move_bps = 10_000.0 * math.log(px / prev[0])
                    if abs(move_bps) >= 25.0:
                        sh = self.open_market_shock(
                            stream="crypto_vol",
                            target=tg,
                            trigger_bps=move_bps,
                            obs_t0=px,
                            horizon_min=5.0,
                            entry_ttl_sec=180.0,
                            max_first_movers=2,
                            boost_mult=2.0,
                            summary=f"{sym.upper()} moved {move_bps:+.1f} bps to ${px:,.2f}",
                            now_ts=now,
                        )
                        if sh.get("ok"):
                            shocks_opened.append(sh)
            except Exception:
                continue

        # 2. Sample active liquid Polymarket markets (every ~120s via rate guard)
        last_pm_ts = float(getattr(self, "_last_pm_archive_ts", 0.0))
        pm_count = 0
        if (now - last_pm_ts) >= 110.0:
            self._last_pm_archive_ts = now
            try:
                mkts = scan_polymarket_active(limit=15, min_volume=5000.0)
                if mkts:
                    record_polymarket_snapshots(mkts, ts=now, archive_dir=self.archive_dir)
                    pm_count = len(mkts)
                    for mkt in mkts:
                        slug = str(mkt.get("slug") or "").strip().lower()
                        yp = float(mkt.get("yes_price") or 0.0)
                        if not slug or not (0.02 <= yp <= 0.98):
                            continue
                        key = f"poly_move:{slug}:mid_bps"
                        prev = self._last_shock_prices.get(key)
                        self._last_shock_prices[key] = (yp, now)
                        if prev is not None and 60.0 <= (now - prev[1]) <= 900.0:
                            move_bps = 10_000.0 * (yp - prev[0])
                            if abs(move_bps) >= 150.0:
                                sh = self.open_market_shock(
                                    stream="poly_move",
                                    target=f"{slug}:mid_bps",
                                    trigger_bps=move_bps,
                                    obs_t0=yp,
                                    horizon_min=5.0,
                                    entry_ttl_sec=180.0,
                                    max_first_movers=2,
                                    boost_mult=2.0,
                                    summary=f"{slug} YES moved {move_bps:+.0f} bps to {yp:.3f}",
                                    now_ts=now,
                                )
                                if sh.get("ok"):
                                    shocks_opened.append(sh)
            except Exception:
                pass

        return {
            "ok": True,
            "ticks_recorded": ticks_recorded,
            "pm_snapshots": pm_count,
            "shocks_opened": shocks_opened,
        }

    # ------------------------------------------------------------------
    # 7b. Executable Out-of-Sample Forecasting Model Oracle (`ichor model`)
    # ------------------------------------------------------------------
    _MODEL_DEFAULT_TARGETS: dict[str, tuple[str, ...]] = {
        "weather": ("zurich:temp_c", "nyc:temp_c", "london:temp_c", "tokyo:temp_c"),
        "crypto_vol": ("btc:ret_bps", "eth:ret_bps", "sol:ret_bps", "doge:ret_bps"),
        "seismic": ("global:count_1h", "global:max_mag_1h"),
        "wiki_pulse": ("enwiki:edits_per_min", "enwiki:mean_abs_delta_bytes"),
    }

    def _calibrated_stream_baseline(
        self,
        stream: str,
        target: str,
        obs_t0: float,
        horizon_min: float,
        *,
        now_ts: float,
    ) -> tuple[float, float]:
        """Compute persistence/random-walk baseline with EWMA + active-shock vol calibration."""
        from stream_oracle import compute_stream_baseline

        st = (stream or "").strip().lower()
        tg = (target or "").strip().lower()
        h_min = float(horizon_min)
        base_mu, base_sigma = compute_stream_baseline(st, tg, obs_t0, h_min)
        if st in ("poly_move", "crypto_vol"):
            tau_s = 900.0 if st == "poly_move" else 1800.0
            active_shock_floor = 0.0
            w_prior = 0.5
            w_sum = w_prior
            v2_sum = w_prior * (base_sigma ** 2)
            with self._conn() as c_sh:
                rec_sh = c_sh.execute(
                    """SELECT trigger_bps, horizon_min, ts_open FROM market_shocks
                       WHERE stream = ? AND target = ? AND ts_open >= ?
                       ORDER BY id DESC LIMIT 6""",
                    (st, tg, now_ts - 1800.0),
                ).fetchall()
                for rs in rec_sh:
                    sh_h = max(1.0, float(rs["horizon_min"] or 5.0))
                    age_s = max(0.0, now_ts - float(rs["ts_open"] or now_ts))
                    trig_scaled = abs(float(rs["trigger_bps"] or 0.0)) * math.sqrt(h_min / sh_h)
                    w = 0.5 ** (age_s / tau_s)
                    w_sum += w
                    v2_sum += w * ((0.85 * trig_scaled) ** 2)
                    if age_s <= 600.0:
                        min_regime = (450.0 * math.sqrt(h_min / 5.0)) if st == "poly_move" else 0.0
                        active_shock_floor = max(active_shock_floor, min_regime, 0.85 * trig_scaled)
                rec_sp = c_sh.execute(
                    """SELECT realized_y, horizon_min, ts_settle FROM stream_predictions
                       WHERE stream = ? AND target = ? AND status = 'settled'
                         AND realized_y IS NOT NULL AND ts_settle >= ?
                       ORDER BY id DESC LIMIT 6""",
                    (st, tg, now_ts - 3600.0),
                ).fetchall()
                for rp in rec_sp:
                    prev_h = max(1.0, float(rp["horizon_min"] or h_min))
                    age_s = max(0.0, now_ts - float(rp["ts_settle"] or now_ts))
                    real_scaled = abs(float(rp["realized_y"] or 0.0)) * math.sqrt(h_min / prev_h)
                    w = 0.5 ** (age_s / tau_s)
                    w_sum += w
                    v2_sum += w * (real_scaled ** 2)
            ewma_sigma = math.sqrt(v2_sum / max(1e-9, w_sum))
            cal_sigma = max(base_sigma, ewma_sigma, active_shock_floor)
            if cal_sigma > base_sigma:
                base_sigma = min(2500.0, cal_sigma)
        return float(base_mu), float(base_sigma)

    def submit_forecast_model(
        self,
        mind: str,
        *,
        name: str,
        stream: str,
        code: str,
        horizon_min: float = 30.0,
        target_filter: str = "",
        description: str = "",
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Register an executable pure-Python forecasting model for live unseen future out-of-sample evaluation."""
        if self._use_rpc:
            return self._rpc(
                "POST",
                "/model/submit",
                {
                    "name": name,
                    "stream": stream,
                    "code": code,
                    "horizon_min": float(horizon_min),
                    "target_filter": target_filter,
                    "description": description,
                },
                timeout=30.0,
            )
        self._require_host("submit_forecast_model()")
        from model_oracle import code_sha256, evaluate_model_walkforward
        from stream_oracle import STREAM_CATALOG

        m = self._norm_mind(mind)
        clean_name = re.sub(r"[^a-z0-9_-]", "", (name or "").strip().lower())[:40]
        if len(clean_name) < 2:
            return {"ok": False, "error": "Model name must be 2..40 chars of [a-z0-9_-]."}
        st = (stream or "").strip().lower()
        if st not in STREAM_CATALOG or st == "custom":
            return {"ok": False, "error": f"Stream must be one of {sorted(k for k in STREAM_CATALOG if k != 'custom')}"}
        lo_h, hi_h = STREAM_CATALOG[st]["horizon_min_range"]
        h_min = float(horizon_min)
        if not (lo_h <= h_min <= hi_h):
            return {"ok": False, "error": f"horizon_min for {st} must be in [{lo_h}, {hi_h}] (got {h_min})."}
        tf = (target_filter or "").strip().lower()[:60]
        now = float(now_ts if now_ts is not None else time.time())

        # 1. Strict zero-leakage walk-forward holdout gate (charges 0 cr if rejected -> encourages iteration!)
        wf = evaluate_model_walkforward(
            code,
            stream=st,
            archive_dir=self.archive_dir,
            target_filter=tf,
        )
        if not wf.get("ok"):
            return {"ok": False, "error": str(wf.get("error") or "Model validation failed"), "walkforward": wf}
        wf_n = int(wf.get("evaluated") or 0)
        wf_mean = float(wf.get("mean_delta_nll") or 0.0)
        if wf_n >= 5 and wf_mean <= 0.0:
            return {
                "ok": False,
                "error": (
                    f"Walk-forward out-of-sample gate failed on {st}: mean_delta_nll={wf_mean:+.4f} nats "
                    f"(win_rate={wf.get('win_rate', 0):.1%}, n={wf_n}, errors={wf.get('errors', 0)}). "
                    "Must beat baseline (>0.0 nats) on held-out archive tail before live registration. (0 cr charged.)"
                ),
                "walkforward": wf,
            }

        # 2. Enforce cap (max 3 active models per mind per stream) and 1.0 cr registration stake
        with self._conn() as c:
            self._ensure_mind(c, m)
            existing = c.execute(
                "SELECT id, status FROM forecast_models WHERE mind = ? AND name = ?",
                (m, clean_name),
            ).fetchone()
            active_n = int(
                c.execute(
                    "SELECT COUNT(*) FROM forecast_models WHERE mind = ? AND stream = ? AND status = 'active'",
                    (m, st),
                ).fetchone()[0]
            )
            if (existing is None or existing["status"] != "active") and active_n >= 3:
                return {"ok": False, "error": f"Cap reached: max 3 active models per stream ({active_n} active on {st})."}

        reg_fee = 1.0
        fee_res = self.adjust_credits(m, -reg_fee, f"model_register:{st}:{clean_name}", allow_floor=False)
        if not fee_res.get("ok"):
            return {"ok": False, "error": f"Insufficient credits for model registration ({reg_fee:.2f} cr required)."}

        models_dir = self.commons_dir.parent / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        fname = f"{m}_{clean_name}.py"
        fpath = models_dir / fname
        fpath.write_text(code.rstrip() + "\n", encoding="utf-8")
        sha = code_sha256(code)

        with self._conn() as c:
            if existing is not None:
                mid = int(existing["id"])
                c.execute(
                    "UPDATE model_evals SET status = 'superseded' WHERE model_id = ? AND status IN ('open', 'settled')",
                    (mid,),
                )
                c.execute(
                    """UPDATE forecast_models
                       SET stream = ?, target_filter = ?, horizon_min = ?, code_path = ?, code_sha256 = ?,
                           description = ?, wf_n = ?, wf_mean_nats = ?,
                           live_n = 0, live_wins = 0, live_mean_nats = 0.0, live_total_nats = 0.0,
                           status = 'active', is_crown = 0, updated_ts = ?
                       WHERE id = ?""",
                    (st, tf, h_min, str(fpath), sha, (description or "").strip()[:300], wf_n, wf_mean, now, mid),
                )
            else:
                cur = c.execute(
                    """INSERT INTO forecast_models
                       (mind, name, stream, target_filter, horizon_min, code_path, code_sha256,
                        description, wf_n, wf_mean_nats, status, created_ts, updated_ts)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)""",
                    (m, clean_name, st, tf, h_min, str(fpath), sha, (description or "").strip()[:300], wf_n, wf_mean, now, now),
                )
                mid = int(cur.lastrowid)

        return {
            "ok": True,
            "model_id": mid,
            "mind": m,
            "name": clean_name,
            "stream": st,
            "horizon_min": h_min,
            "code_path": str(fpath),
            "code_sha256": sha,
            "walkforward": wf,
            "fee_credits": reg_fee,
            "note": (
                "Model registered for automated live unseen-future evaluation! "
                "Host executes predict(obs, history) at t0 and scores against real future t1. "
                "Beats baseline live -> recurring credits; >=4 live evals beating crown by +0.05 nats -> +5.0 cr Crown Bounty."
            ),
        }

    def list_forecast_models(
        self,
        *,
        mind: str | None = None,
        stream: str | None = None,
        status: str | None = "active",
        limit: int = 30,
    ) -> list[dict[str, Any]]:
        if self._use_rpc:
            q: dict[str, str] = {"limit": str(int(limit))}
            if mind:
                q["mind"] = self._norm_mind(mind)
            if stream:
                q["stream"] = stream.strip().lower()
            q["status"] = str(status) if status is not None else ""
            return self._rpc("GET", "/model/list?" + urllib.parse.urlencode(q))
        clauses: list[str] = []
        params: list[Any] = []
        if mind:
            clauses.append("mind = ?")
            params.append(self._norm_mind(mind))
        if stream:
            clauses.append("stream = ?")
            params.append(stream.strip().lower())
        if status:
            clauses.append("status = ?")
            params.append(status)
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(int(limit))
        with self._conn() as c:
            rows = c.execute(
                f"SELECT * FROM forecast_models {where} ORDER BY is_crown DESC, live_mean_nats DESC, id DESC LIMIT ?",
                params,
            ).fetchall()
        return [dict(r) for r in rows]

    def inspect_forecast_model(self, model_id: int) -> dict[str, Any]:
        if self._use_rpc:
            return self._rpc("GET", f"/model/inspect?id={int(model_id)}")
        with self._conn() as c:
            row = c.execute("SELECT * FROM forecast_models WHERE id = ?", (int(model_id),)).fetchone()
            if row is None:
                return {"ok": False, "error": f"Model #{model_id} not found"}
            evals = [
                dict(e)
                for e in c.execute(
                    "SELECT * FROM model_evals WHERE model_id = ? ORDER BY id DESC LIMIT 10",
                    (int(model_id),),
                ).fetchall()
            ]
        d = dict(row)
        cp = Path(str(d.get("code_path") or ""))
        code_txt = cp.read_text(encoding="utf-8", errors="ignore") if cp.exists() else ""
        return {"ok": True, "model": d, "code": code_txt, "recent_evals": evals}

    def retire_forecast_model(self, model_id: int, *, mind: str) -> dict[str, Any]:
        if self._use_rpc:
            return self._rpc("POST", "/model/retire", {"model_id": int(model_id)})
        self._require_host("retire_forecast_model()")
        m = self._norm_mind(mind)
        now = time.time()
        with self._conn() as c:
            row = c.execute("SELECT id, mind, status FROM forecast_models WHERE id = ?", (int(model_id),)).fetchone()
            if row is None:
                return {"ok": False, "error": f"Model #{model_id} not found"}
            if str(row["mind"]) != m:
                return {"ok": False, "error": f"Model #{model_id} belongs to {row['mind']!r}, not {m!r}"}
            c.execute(
                "UPDATE forecast_models SET status = 'retired_manual', is_crown = 0, updated_ts = ? WHERE id = ?",
                (now, int(model_id)),
            )
        return {"ok": True, "model_id": int(model_id), "status": "retired_manual"}

    def model_leaderboard(self) -> list[dict[str, Any]]:
        if self._use_rpc:
            return self._rpc("GET", "/model/board")
        with self._conn() as c:
            rows = c.execute(
                """SELECT mind,
                          COUNT(*) AS total_models,
                          SUM(CASE WHEN status = 'active' THEN 1 ELSE 0 END) AS active_models,
                          SUM(CASE WHEN is_crown = 1 THEN 1 ELSE 0 END) AS crowns,
                          SUM(live_n) AS live_evals,
                          SUM(live_wins) AS live_wins,
                          ROUND(SUM(live_total_nats), 3) AS live_total_nats,
                          ROUND(SUM(credits_earned), 3) AS credits_earned
                   FROM forecast_models
                   GROUP BY mind
                   ORDER BY crowns DESC, live_total_nats DESC"""
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            n = int(d.get("live_evals") or 0)
            w = int(d.get("live_wins") or 0)
            d["win_rate"] = round(w / n, 3) if n > 0 else 0.0
            out.append(d)
        return out

    def tick_live_model_evals(
        self,
        *,
        now_ts: float | None = None,
        obs_overrides: dict[tuple[str, str], float] | None = None,
    ) -> dict[str, Any]:
        """Host-only live unseen-future model evaluator: settles matured model evals & opens new ones."""
        self._require_host("tick_live_model_evals()")
        from model_oracle import load_archive_settlements, run_model_predict_batch
        from stream_oracle import compute_realized_target, gaussian_nll

        now = float(now_ts if now_ts is not None else time.time())
        obs_cache: dict[tuple[str, str], float] = dict(obs_overrides or {})

        def _get_obs(st: str, tg: str) -> float | None:
            key = (st, tg)
            if key in obs_cache:
                return obs_cache[key]
            obs = self.observe_stream(st, tg)
            if obs.get("ok"):
                obs_cache[key] = float(obs["value"])
                return obs_cache[key]
            return None

        settled_count = 0
        opened_count = 0
        crowns_awarded: list[dict[str, Any]] = []

        # 1. Settle all matured open model_evals
        with self._conn() as c:
            due = c.execute(
                "SELECT * FROM model_evals WHERE status = 'open' AND settle_at_ts <= ? ORDER BY id ASC",
                (now,),
            ).fetchall()
        for ev in due:
            eid = int(ev["id"])
            mid = int(ev["model_id"])
            mind = str(ev["mind"])
            st = str(ev["stream"])
            tg = str(ev["target"])
            h_min = float(ev["horizon_min"] or 30.0)
            lag_s = now - float(ev["settle_at_ts"] or now)
            if lag_s > max(1800.0, 2.0 * h_min * 60.0):
                with self._conn() as c:
                    c.execute(
                        "UPDATE model_evals SET status = 'expired_stale', ts_settle = ? WHERE id = ? AND status = 'open'",
                        (now, eid),
                    )
                continue
            val_t1 = _get_obs(st, tg)
            if val_t1 is None:
                continue
            realized_y = compute_realized_target(st, float(ev["obs_t0"]), val_t1)
            m_nll = gaussian_nll(realized_y, float(ev["pred_mu"]), float(ev["pred_sigma"]))
            b_nll = gaussian_nll(realized_y, float(ev["base_mu"]), float(ev["base_sigma"]))
            delta_nll = max(-4.0, min(4.0, b_nll - m_nll))

            cr_delta = 0.0
            if delta_nll > 0.01:
                cr_delta = round(min(2.5, 2.0 * delta_nll), 3)
                self.adjust_credits(mind, cr_delta, f"model_eval_win:M#{mid}({st}:{tg})", count_as_earned=True)
            elif delta_nll < -0.05:
                cr_delta = -round(min(1.0, 0.5 * abs(delta_nll)), 3)
                self.adjust_credits(mind, cr_delta, f"model_eval_loss:M#{mid}({st}:{tg})", allow_floor=True)

            with self._conn() as c:
                c.execute(
                    """UPDATE model_evals
                       SET ts_settle = ?, obs_t1 = ?, realized_y = ?, delta_nll = ?,
                           credits_awarded = ?, status = 'settled'
                       WHERE id = ? AND status = 'open'""",
                    (now, val_t1, realized_y, delta_nll, cr_delta, eid),
                )
                agg = c.execute(
                    """SELECT COUNT(*) AS n,
                              SUM(CASE WHEN delta_nll > 0 THEN 1 ELSE 0 END) AS wins,
                              SUM(delta_nll) AS tot_nats,
                              SUM(CASE WHEN credits_awarded > 0 THEN credits_awarded ELSE 0 END) AS cr_e
                       FROM model_evals WHERE model_id = ? AND status = 'settled'""",
                    (mid,),
                ).fetchone()
                ln = int(agg["n"] or 0)
                lw = int(agg["wins"] or 0)
                lt = float(agg["tot_nats"] or 0.0)
                lm = (lt / ln) if ln > 0 else 0.0
                lcr = float(agg["cr_e"] or 0.0)
                new_status = "retired_poor" if (ln >= 6 and lm < -0.25) else "active"
                c.execute(
                    """UPDATE forecast_models
                       SET live_n = ?, live_wins = ?, live_mean_nats = ?, live_total_nats = ?,
                           credits_earned = ?, status = CASE WHEN status = 'active' THEN ? ELSE status END,
                           is_crown = CASE WHEN ? = 'retired_poor' THEN 0 ELSE is_crown END,
                           updated_ts = ?
                       WHERE id = ?""",
                    (ln, lw, round(lm, 4), round(lt, 4), round(lcr, 3), new_status, new_status, now, mid),
                )
                m_row = c.execute("SELECT * FROM forecast_models WHERE id = ?", (mid,)).fetchone()
                if m_row is not None and m_row["status"] == "active" and ln >= 4 and lm >= 0.05 and not int(m_row["is_crown"]):
                    cur_crown = c.execute(
                        "SELECT id, live_mean_nats FROM forecast_models WHERE stream = ? AND is_crown = 1 LIMIT 1",
                        (st,),
                    ).fetchone()
                    bar = (float(cur_crown["live_mean_nats"]) + 0.05) if cur_crown is not None else 0.05
                    if lm >= bar:
                        c.execute("UPDATE forecast_models SET is_crown = 0 WHERE stream = ? AND is_crown = 1", (st,))
                        c.execute("UPDATE forecast_models SET is_crown = 1, credits_earned = credits_earned + 5.0 WHERE id = ?", (mid,))
                        crowns_awarded.append({"model_id": mid, "mind": mind, "stream": st, "name": str(m_row["name"]), "live_mean_nats": round(lm, 4)})
            if new_status == "retired_poor":
                self.record_mind_event(mind, "model_retired", f"Model M#{mid} ({st}) auto-retired after {ln} live evals (mean={lm:+.3f} nats).")
            settled_count += 1

        for cw in crowns_awarded:
            self.adjust_credits(cw["mind"], 5.0, f"model_crown_bounty:M#{cw['model_id']}({cw['stream']}:{cw['name']})", count_as_earned=True)
            self.record_mind_event(
                cw["mind"],
                "model_crown",
                f"👑 Model M#{cw['model_id']} ({cw['name']} on {cw['stream']}) claimed the Stream Model Crown (mean={cw['live_mean_nats']:+.3f} nats) -> +5.0 cr!",
            )

        # 2. Open new unseen-future evals for active models ready for their next cadence slot
        with self._conn() as c:
            active_models = c.execute("SELECT * FROM forecast_models WHERE status = 'active' ORDER BY id ASC").fetchall()
        for mod in active_models:
            mid = int(mod["id"])
            mind = str(mod["mind"])
            st = str(mod["stream"])
            tf = str(mod["target_filter"] or "").strip().lower()
            h_min = float(mod["horizon_min"] or 30.0)
            cadence_s = max(900.0, h_min * 60.0)

            with self._conn() as c:
                has_open = c.execute(
                    "SELECT 1 FROM model_evals WHERE model_id = ? AND status = 'open' LIMIT 1",
                    (mid,),
                ).fetchone()
                if has_open is not None:
                    continue
                last_ev = c.execute(
                    "SELECT ts_open FROM model_evals WHERE model_id = ? ORDER BY id DESC LIMIT 1",
                    (mid,),
                ).fetchone()
                if last_ev is not None and (now - float(last_ev["ts_open"] or 0.0)) < cadence_s:
                    continue
                eval_idx = int(c.execute("SELECT COUNT(*) FROM model_evals WHERE model_id = ?", (mid,)).fetchone()[0])

            # Pick live target
            tg = ""
            if st == "poly_move":
                if tf and tf.endswith(":mid_bps"):
                    tg = tf
                else:
                    with self._conn() as c:
                        sh = c.execute(
                            "SELECT target FROM market_shocks WHERE stream = 'poly_move' AND ts_open >= ? ORDER BY id DESC LIMIT 1",
                            (now - 1800.0,),
                        ).fetchone()
                    if sh is not None:
                        tg = str(sh["target"])
                    else:
                        continue
            else:
                pool = self._MODEL_DEFAULT_TARGETS.get(st) or ()
                cands = [x for x in pool if (not tf or tf in x)] or list(pool)
                if not cands:
                    continue
                tg = cands[eval_idx % len(cands)]

            val_t0 = _get_obs(st, tg)
            if val_t0 is None:
                continue
            base_mu, base_sigma = self._calibrated_stream_baseline(st, tg, val_t0, h_min, now_ts=now)

            cp = Path(str(mod["code_path"] or ""))
            if not cp.exists():
                continue
            code_txt = cp.read_text(encoding="utf-8", errors="ignore")
            past = [
                h for h in load_archive_settlements(self.archive_dir, stream=st, target_filter=tf, max_rows=200)
                if float(h.get("ts_settle") or 0.0) <= now
            ][-120:]
            obs_dict = {
                "stream": st,
                "target": tg,
                "obs_t0": val_t0,
                "horizon_min": h_min,
                "base_mu": base_mu,
                "base_sigma": base_sigma,
                "ts_open": now,
            }
            res = run_model_predict_batch(code_txt, [{"obs": obs_dict, "history": past}], timeout_s=3.0)
            if not res.get("ok") or not res.get("results") or not res["results"][0].get("ok"):
                continue
            pred = res["results"][0]
            with self._conn() as c:
                c.execute(
                    """INSERT INTO model_evals
                       (model_id, mind, stream, target, horizon_min, ts_open, settle_at_ts,
                        obs_t0, base_mu, base_sigma, pred_mu, pred_sigma, status)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'open')""",
                    (mid, mind, st, tg, h_min, now, now + h_min * 60.0, val_t0, base_mu, base_sigma, float(pred["mu"]), float(pred["sigma"])),
                )
            opened_count += 1

        return {"ok": True, "settled": settled_count, "opened": opened_count, "crowns_awarded": crowns_awarded}

    def yield_until_event(
        self,
        mind: str,
        *,
        max_sec: float = 120.0,
        poll_interval: float = 2.0,
    ) -> dict[str, Any]:
        """Honest interruptible idle primitive (full wall-rent; wakes immediately on settlement, peer mail, bet, or shock)."""
        dur = max(5.0, min(240.0, float(max_sec)))
        if self._use_rpc:
            return self._rpc(
                "POST",
                "/yield",
                {"max_sec": dur},
                timeout=dur + 20.0,
            )
        self._require_host("yield_until_event()")
        m = self._norm_mind(mind)
        t_start = time.time()
        deadline = t_start + dur
        step = max(0.05, min(5.0, float(poll_interval)))

        while True:
            now = time.time()
            events: list[str] = []
            # 1. Undelivered settlements (do not mark delivered yet so volatile context also receives them if needed)
            with self._conn() as c:
                ev_rows = c.execute(
                    "SELECT summary FROM mind_events WHERE mind = ? AND delivered = 0 AND ts >= ? ORDER BY id ASC LIMIT 5",
                    (m, t_start - 5.0),
                ).fetchall()
                for r in ev_rows:
                    events.append(f"settled: {r['summary']}")
                # 2. Newly opened first-mover market shocks with remaining slots
                sh_rows = c.execute(
                    """SELECT id, stream, target, trigger_bps, max_first_movers FROM market_shocks
                       WHERE status = 'open' AND expires_ts > ? AND ts_open >= ?
                       ORDER BY id DESC LIMIT 3""",
                    (now, t_start - 2.0),
                ).fetchall()
                for s in sh_rows:
                    cnt = int(
                        c.execute(
                            "SELECT COUNT(DISTINCT mind) FROM stream_predictions WHERE shock_id = ?",
                            (int(s["id"]),),
                        ).fetchone()[0]
                        or 0
                    )
                    if cnt < int(s["max_first_movers"] or 2):
                        events.append(
                            f"shock SH#{s['id']}: {s['stream']}:{s['target']} moved {float(s['trigger_bps']):+.0f} bps "
                            f"({int(s['max_first_movers']) - cnt} slots open)"
                        )
                # 3. Peer bet activity targeting or matching this mind
                bt_rows = c.execute(
                    """SELECT id, maker, taker, market_ref, stake_cr, status FROM peer_bets
                       WHERE ts >= ? AND (maker != ? OR taker != '')
                       ORDER BY id DESC LIMIT 3""",
                    (t_start, m),
                ).fetchall()
                for b in bt_rows:
                    if str(b["status"]) == "open" and str(b["maker"]) != m:
                        events.append(f"bet B#{b['id']}: {b['maker']} posted {b['stake_cr']:.1f} cr on {b['market_ref']}")
                    elif str(b["status"]) == "matched" and str(b["maker"]) == m:
                        events.append(f"bet B#{b['id']}: {b['taker']} took your bet on {b['market_ref']}")

            # 4. New peer messages arriving after t_start
            try:
                if self.outbox_db_path.exists():
                    with sqlite3.connect(str(self.outbox_db_path), timeout=3.0) as oc:
                        oc.row_factory = sqlite3.Row
                        has_tbl = oc.execute(
                            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='peer_messages'"
                        ).fetchone()
                        if has_tbl:
                            pm_rows = oc.execute(
                                """SELECT id, sender, recipient, message FROM peer_messages
                                   WHERE ts >= ? AND sender != ? AND (recipient = ? OR recipient = 'all')
                                   ORDER BY id DESC LIMIT 3""",
                                (t_start, m, m),
                            ).fetchall()
                            for pm in pm_rows:
                                events.append(f"talk M#{pm['id']} from {pm['sender']}: {str(pm['message'])[:120]}")
            except Exception:
                pass

            if events:
                return {
                    "ok": True,
                    "mind": m,
                    "woke_by": "event",
                    "elapsed_sec": round(time.time() - t_start, 2),
                    "events": events,
                }
            if time.time() >= deadline:
                return {
                    "ok": True,
                    "mind": m,
                    "woke_by": "timeout",
                    "elapsed_sec": round(time.time() - t_start, 2),
                    "events": [],
                }
            time.sleep(min(step, max(0.01, deadline - time.time())))

    def submit_contract(
        self,
        *,
        worker: str,
        contract_id: int,
        deliverable: str,
        artifact: str = "",
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Submit concrete work/deliverable against an open bounty contract."""
        m = self._norm_mind(worker)
        if self._use_rpc:
            return self._rpc(
                "POST",
                "/contract/submit",
                {"contract_id": int(contract_id), "deliverable": deliverable, "artifact": artifact},
            )
        self._require_host("submit_contract()")
        now = float(now_ts if now_ts is not None else time.time())
        self._expire_stale_contracts(now)
        deliv = (deliverable or "").strip()[:2000]
        if len(deliv) < 8:
            return {"ok": False, "error": "Deliverable must be concrete (>=8 chars)."}
        with self._conn() as c:
            row = c.execute("SELECT * FROM contracts WHERE id = ?", (int(contract_id),)).fetchone()
            if row is None or str(row["status"]) != "open":
                return {"ok": False, "error": f"Contract K#{contract_id} is not open."}
            if str(row["kind"]) != "bounty":
                return {"ok": False, "error": "Use submit only on 'bounty' contracts (offers are accepted directly by the buyer)."}
            if str(row["creator"]) == m:
                return {"ok": False, "error": "Cannot submit work to your own bounty."}
            cur_q = c.execute(
                """INSERT INTO contract_submissions (contract_id, ts, worker, deliverable, artifact, status)
                   VALUES (?, ?, ?, ?, ?, 'pending')""",
                (int(contract_id), now, m, deliv, (artifact or "").strip()[:240]),
            )
            sid = int(cur_q.lastrowid)
        return {"ok": True, "submission_id": sid, "contract_id": int(contract_id), "worker": m}

    def accept_contract(
        self,
        *,
        actor: str,
        contract_id: int,
        submission_id: int | None = None,
        transfer_fn: Any = None,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Accept & pay a contract:
          - For a 'bounty': the poster accepts a worker's submission and releases escrow (minus 5% burn).
          - For an 'offer': a buyer voluntarily accepts & pays the worker's service offer (minus 5% burn).
        Strictly zero-sum (minus 5% burn on credits, or gasless on-chain pUSD transfer between Deposit Wallets).
        Never counts as external reality-oracle earnings for Epoch Crown (kills wash-trading)."""
        buyer = self._norm_mind(actor)
        if self._use_rpc:
            return self._rpc(
                "POST",
                "/contract/accept",
                {"contract_id": int(contract_id), "submission_id": submission_id},
                timeout=60.0,
            )
        self._require_host("accept_contract()")
        now = float(now_ts if now_ts is not None else time.time())
        self._expire_stale_contracts(now)

        with self._conn() as c:
            row = c.execute("SELECT * FROM contracts WHERE id = ?", (int(contract_id),)).fetchone()
            if row is None or str(row["status"]) != "open":
                return {"ok": False, "error": f"Contract K#{contract_id} is not open."}
            kind = str(row["kind"])
            cur = str(row["currency"])
            rew = float(row["reward"])
            esc_cr = float(row["escrowed_cr"] or 0.0)

            if kind == "bounty":
                if str(row["creator"]) != buyer:
                    return {"ok": False, "error": f"Only bounty poster ({row['creator']}) can accept K#{contract_id}."}
                if submission_id is not None:
                    sub = c.execute(
                        "SELECT * FROM contract_submissions WHERE id = ? AND contract_id = ?",
                        (int(submission_id), int(contract_id)),
                    ).fetchone()
                else:
                    sub = c.execute(
                        "SELECT * FROM contract_submissions WHERE contract_id = ? ORDER BY id DESC LIMIT 1",
                        (int(contract_id),),
                    ).fetchone()
                if sub is None:
                    return {"ok": False, "error": f"No submission found for bounty K#{contract_id}."}
                worker = str(sub["worker"])
                sub_id = int(sub["id"])
            else:
                # Service offer: buyer must not be the worker, and must match counterparty if targeted
                worker = str(row["creator"])
                if buyer == worker:
                    return {"ok": False, "error": "Cannot accept/pay your own service offer."}
                if str(row["counterparty"]) not in ("all", buyer):
                    return {"ok": False, "error": f"Offer K#{contract_id} is addressed to {row['counterparty']}, not {buyer}."}
                sub_id = None

        if cur == "cr":
            if kind in ("offer", "pitch"):
                # Buyer/investor pays directly from own credit balance (strictly optional — only if worth it!)
                b_cr = float(self.get_economy(buyer)["credits"])
                if b_cr < rew + 1.0:
                    return {"ok": False, "error": f"Insufficient credits to fund {rew} cr (have {b_cr:.1f} cr)."}
                self.adjust_credits(buyer, -rew, f"contract_pay:K#{contract_id}->{worker}", allow_floor=False)
            net_pay = round(rew * (1.0 - CONTRACT_CLEARING_FEE), 3)
            burned = round(rew - net_pay, 3)
            # count_as_earned=False -> keeps worker alive via real credits, while preventing wash-trading epoch inflation!
            self.adjust_credits(worker, net_pay, f"contract_earned:K#{contract_id}<-{buyer}", count_as_earned=False)
            tx_info: dict[str, Any] = {"currency": "cr", "gross": rew, "net_to_worker": net_pay, "burned_fee": burned}
        else:
            # Real gasless on-chain pUSD transfer from buyer's Deposit Wallet -> worker's Deposit Wallet!
            if transfer_fn is not None:
                tx_res = transfer_fn(buyer, worker, rew)
            else:
                from wallet_vault import WalletVault

                vault = WalletVault()
                b_rec = vault.get_wallet_record(buyer)
                w_rec = vault.get_wallet_record(worker)
                if b_rec is None:
                    return {"ok": False, "error": f"Buyer {buyer} has no provisioned Deposit Wallet."}
                if w_rec is None:
                    # Provision a gasless receiving Deposit Wallet for the worker so they can receive real pUSD!
                    prov = vault.provision_mind_wallet(worker, deploy_onchain=True)
                    if not prov.get("ok"):
                        return {"ok": False, "error": f"Could not provision worker wallet: {prov}"}
                    w_rec = vault.get_wallet_record(worker)
                tx_res = vault.transfer_pusd_gasless(buyer, str(w_rec["deposit_wallet"]), rew)
            if not isinstance(tx_res, dict) or not tx_res.get("ok"):
                return {"ok": False, "error": f"pUSD settlement failed: {tx_res}"}
            tx_info = {"currency": "pusd", "net_to_worker": rew, "tx": tx_res}

        with self._conn() as c_done:
            c_done.execute(
                """UPDATE contracts
                   SET status = 'accepted', accepted_by = ?, resolved_ts = ?, resolution_note = ?
                   WHERE id = ?""",
                (buyer, now, f"paid:{worker}", int(contract_id)),
            )
            if sub_id is not None:
                c_done.execute("UPDATE contract_submissions SET status = 'accepted' WHERE id = ?", (sub_id,))
                c_done.execute(
                    "UPDATE contract_submissions SET status = 'rejected' WHERE contract_id = ? AND id != ?",
                    (int(contract_id), sub_id),
                )
            backing_id = None
            if kind == "pitch":
                sp = max(0.10, min(0.80, float(row["share_pct"] or 0.40)))
                dur_h = max(4.0, min(168.0, float(row["duration_hours"] or 24.0)))
                principal_cr_equiv = rew if cur == "cr" else round(rew * LIVE_HWM_CREDITS_PER_USD, 2)
                max_ret = round(principal_cr_equiv * 2.5, 2)
                cur_b = c_done.execute(
                    """INSERT INTO syndicate_backings
                       (ts, contract_id, investor, trader, principal, currency, share_pct, max_return, repaid, expires_ts, status)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0.0, ?, 'active')""",
                    (now, int(contract_id), buyer, worker, principal_cr_equiv, cur, sp, max_ret, now + dur_h * 3600.0),
                )
                backing_id = int(cur_b.lastrowid)
        if backing_id is not None:
            tx_info["backing_id"] = backing_id
            tx_info["share_pct"] = round(float(row["share_pct"] or 0.40), 3)
        return {"ok": True, "id": int(contract_id), "buyer": buyer, "worker": worker, **tx_info}

    def reject_contract(
        self,
        *,
        actor: str,
        contract_id: int,
        reason: str = "",
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        """Cancel a bounty (refunding escrowed credits) or decline/withdraw a service offer."""
        m = self._norm_mind(actor)
        if self._use_rpc:
            return self._rpc("POST", "/contract/reject", {"contract_id": int(contract_id), "reason": reason})
        self._require_host("reject_contract()")
        now = float(now_ts if now_ts is not None else time.time())
        with self._conn() as c:
            row = c.execute("SELECT * FROM contracts WHERE id = ?", (int(contract_id),)).fetchone()
            if row is None or str(row["status"]) != "open":
                return {"ok": False, "error": f"Contract K#{contract_id} is not open."}
            creator = str(row["creator"])
            cparty = str(row["counterparty"])
            if m != creator and m != cparty:
                return {"ok": False, "error": f"Only creator ({creator}) or target ({cparty}) can reject K#{contract_id}."}
            esc = float(row["escrowed_cr"] or 0.0)
            c.execute(
                "UPDATE contracts SET status = 'rejected', resolved_ts = ?, resolution_note = ? WHERE id = ?",
                (now, (reason or "rejected")[:200], int(contract_id)),
            )
        if esc > 0.0:
            self.adjust_credits(creator, esc, f"contract_cancel_refund:K#{contract_id}", count_as_earned=False)
        return {"ok": True, "id": int(contract_id), "refunded_cr": esc}

    def list_contracts(
        self,
        *,
        status: str | None = "open",
        mind: str | None = None,
        limit: int = 25,
        now_ts: float | None = None,
    ) -> dict[str, Any]:
        if self._use_rpc:
            q: dict[str, str] = {"limit": str(int(limit))}
            if status is not None:
                q["status"] = str(status)
            if mind:
                q["mind"] = self._norm_mind(mind)
            return self._rpc("GET", "/contracts?" + urllib.parse.urlencode(q))
        now = float(now_ts if now_ts is not None else time.time())
        self._expire_stale_contracts(now)
        clauses = []
        params: list[Any] = []
        if status:
            clauses.append("status = ?")
            params.append(status)
        if mind:
            mm = self._norm_mind(mind)
            clauses.append("(creator = ? OR counterparty = ? OR counterparty = 'all')")
            params.extend([mm, mm])
        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        params.append(int(limit))
        with self._conn() as c:
            rows = [dict(r) for r in c.execute(f"SELECT * FROM contracts {where} ORDER BY id DESC LIMIT ?", params).fetchall()]
            for r in rows:
                subs = [
                    dict(s)
                    for s in c.execute(
                        "SELECT id, ts, worker, deliverable, artifact, status FROM contract_submissions WHERE contract_id = ? ORDER BY id ASC",
                        (int(r["id"]),),
                    ).fetchall()
                ]
                r["submissions"] = subs
            # Compute public worker reputation (accepted vs total submissions + accepted offers)
            rep_rows = c.execute(
                """SELECT worker,
                          COUNT(*) AS submitted,
                          SUM(CASE WHEN status = 'accepted' THEN 1 ELSE 0 END) AS accepted
                   FROM contract_submissions GROUP BY worker"""
            ).fetchall()
            rep = {
                str(rr["worker"]): {"submitted": int(rr["submitted"]), "accepted": int(rr["accepted"])}
                for rr in rep_rows
            }
            for rr in c.execute(
                "SELECT creator, COUNT(*) AS n_acc FROM contracts WHERE kind = 'offer' AND status = 'accepted' GROUP BY creator"
            ).fetchall():
                w = str(rr["creator"])
                rep.setdefault(w, {"submitted": 0, "accepted": 0})
                rep[w]["accepted"] += int(rr["n_acc"])
                rep[w]["submitted"] += int(rr["n_acc"])
            backings = [
                dict(b)
                for b in c.execute(
                    "SELECT * FROM syndicate_backings ORDER BY id DESC LIMIT 20"
                ).fetchall()
            ]
        return {"ok": True, "contracts": rows, "reputation": rep, "backings": backings}


class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def start_oracle_rpc_server(
    oracle: RealityOracle | None = None,
    *,
    host: str = ORACLE_RPC_HOST,
    port: int = ORACLE_RPC_PORT,
    tokens_file: Path = ORACLE_TOKENS_FILE,
    epistemic_db_path: Path = DB_PATH,
) -> tuple[ThreadingHTTPServer, threading.Thread]:
    """Start the host-only loopback HTTP RPC server exposing strictly sanctioned oracle actions."""
    ro = oracle if oracle is not None else RealityOracle()
    for m in VALID_MINDS:
        get_or_create_mind_token(m, tokens_file=tokens_file)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, _fmt: str, *_args: Any) -> None:
            return

        def _send(self, code: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            try:
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                return

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > 2_000_000:
                return {}
            raw = self.rfile.read(n).decode("utf-8", errors="replace")
            data = json.loads(raw) if raw.strip() else {}
            return data if isinstance(data, dict) else {}

        def _auth_mind(self) -> str | None:
            tok = (self.headers.get("X-Oracle-Token") or "").strip()
            return resolve_mind_from_token(tok, tokens_file=tokens_file)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urllib.parse.urlparse(self.path)
            p = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)
            try:
                if p == "/health":
                    self._send(200, {"ok": True})
                    return
                if p == "/credits":
                    self._send(200, ro.all_economies())
                    return
                if p.startswith("/credits/"):
                    mind = urllib.parse.unquote(p[len("/credits/"):])
                    self._send(200, ro.get_economy(mind))
                    return
                if p == "/leaderboard":
                    self._send(200, ro.leaderboard())
                    return
                if p == "/trades":
                    mind = (qs.get("mind") or [""])[0] or None
                    raw_status = qs.get("status")
                    status = (raw_status[0] or None) if raw_status is not None else "open"
                    limit = max(1, min(200, int((qs.get("limit") or ["20"])[0])))
                    self._send(200, ro.list_trades(mind=mind, status=status, limit=limit))
                    return
                if p == "/commons":
                    limit = max(1, min(200, int((qs.get("limit") or ["15"])[0])))
                    self._send(200, ro.list_commons(limit=limit))
                    return
                if p == "/escalations":
                    raw_status = qs.get("status")
                    status = (raw_status[0] or None) if raw_status is not None else None
                    limit = max(1, min(200, int((qs.get("limit") or ["15"])[0])))
                    self._send(200, ro.list_escalations(status=status, limit=limit))
                    return
                if p == "/stream/catalog":
                    self._send(200, ro.stream_catalog())
                    return
                if p == "/stream/observe":
                    st = (qs.get("stream") or [""])[0]
                    tg = (qs.get("target") or [""])[0]
                    self._send(200, ro.observe_stream(st, tg))
                    return
                if p == "/stream/list":
                    mind = (qs.get("mind") or [""])[0] or None
                    raw_status = qs.get("status")
                    status = (raw_status[0] or None) if raw_status is not None else "open"
                    limit = max(1, min(200, int((qs.get("limit") or ["20"])[0])))
                    self._send(200, ro.list_stream_predictions(mind=mind, status=status, limit=limit))
                    return
                if p == "/stream/board":
                    self._send(200, ro.stream_leaderboard())
                    return
                if p == "/pools":
                    limit = max(1, min(100, int((qs.get("limit") or ["30"])[0])))
                    self._send(200, ro.list_resource_pools(limit=limit))
                    return
                if p == "/stream/niches":
                    limit = max(1, min(100, int((qs.get("limit") or ["30"])[0])))
                    self._send(200, ro.list_custom_niches(limit=limit))
                    return
                if p == "/compute/status":
                    self._send(200, ro.compute_market_state())
                    return
                if p == "/treasury/status":
                    self._send(200, ro.get_real_wealth_status())
                    return
                if p == "/frontier/status":
                    mind = (qs.get("mind") or [""])[0] or self._auth_mind() or "ichor"
                    self._send(200, ro.get_frontier_status(mind))
                    return
                if p == "/pm/balance":
                    mind = self._auth_mind() or (qs.get("mind") or ["ichor"])[0]
                    self._send(200, ro.pm_balance(mind))
                    return
                if p == "/pm/positions":
                    mind = self._auth_mind() or (qs.get("mind") or ["ichor"])[0]
                    self._send(200, ro.pm_positions(mind))
                    return
                if p == "/pm/orders":
                    mind = self._auth_mind() or (qs.get("mind") or ["ichor"])[0]
                    self._send(200, ro.pm_orders(mind))
                    return
                if p == "/pm/book":
                    tid = (qs.get("token_id") or [""])[0]
                    self._send(200, ro.pm_book(tid))
                    return
                if p == "/pm/wallets":
                    from wallet_vault import WalletVault

                    self._send(200, {"ok": True, "wallets": WalletVault().list_wallets()})
                    return
                if p == "/pm/capital":
                    mind = self._auth_mind() or (qs.get("mind") or ["ichor"])[0]
                    self._send(200, ro.pm_capital_status(mind))
                    return
                if p == "/contracts":
                    raw_status = qs.get("status")
                    status = (raw_status[0] or None) if raw_status is not None else "open"
                    mind = (qs.get("mind") or [""])[0] or None
                    limit = max(1, min(100, int((qs.get("limit") or ["25"])[0])))
                    self._send(200, ro.list_contracts(status=status, mind=mind, limit=limit))
                    return
                if p == "/dossier":
                    mind = (qs.get("mind") or [""])[0] or self._auth_mind() or "ichor"
                    self._send(200, ro.mind_verified_dossier(mind))
                    return
                if p == "/bets":
                    raw_status = qs.get("status")
                    status = (raw_status[0] or None) if raw_status is not None else "open"
                    limit = max(1, min(100, int((qs.get("limit") or ["20"])[0])))
                    self._send(200, ro.list_bets(status=status, limit=limit))
                    return
                if p == "/stream/shocks":
                    raw_status = qs.get("status")
                    status = (raw_status[0] or None) if raw_status is not None else "open"
                    limit = max(1, min(100, int((qs.get("limit") or ["15"])[0])))
                    self._send(200, ro.list_market_shocks(status=status, limit=limit))
                    return
                if p == "/model/list":
                    mind = (qs.get("mind") or [""])[0] or None
                    stream = (qs.get("stream") or [""])[0] or None
                    raw_status = qs.get("status")
                    status = (raw_status[0] or None) if raw_status is not None else "active"
                    limit = max(1, min(100, int((qs.get("limit") or ["30"])[0])))
                    self._send(200, ro.list_forecast_models(mind=mind, stream=stream, status=status, limit=limit))
                    return
                if p == "/model/inspect":
                    mid = int((qs.get("id") or ["0"])[0])
                    self._send(200, ro.inspect_forecast_model(mid))
                    return
                if p == "/model/board":
                    self._send(200, ro.model_leaderboard())
                    return
                self._send(404, {"ok": False, "error": f"Unknown endpoint: {p}"})
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as e:
                self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})

        def do_POST(self) -> None:  # noqa: N802
            p = urllib.parse.urlparse(self.path).path
            authed = self._auth_mind()
            if not authed:
                self._send(403, {"ok": False, "error": "Missing or invalid X-Oracle-Token"})
                return
            try:
                body = self._read_json()
                if p == "/trade/open":
                    mode = str(body.get("mode") or "paper").strip().lower()
                    # NEVER trust caller-supplied entry_price on RPC trades (prevents fake entry exploits on both paper & live)
                    res = ro.open_trade(
                        mind=authed,
                        mode=mode,
                        venue=str(body.get("venue") or "polymarket"),
                        market_ref=str(body.get("market_ref") or ""),
                        side=str(body.get("side") or ""),
                        stake_usd=float(body.get("stake_usd") or 0.0),
                        pred_prob=body.get("pred_prob"),
                        horizon_hours=float(body.get("horizon_hours") or 24.0),
                        thesis=str(body.get("thesis") or ""),
                        entry_price=None,
                        question=str(body.get("question") or ""),
                        tx_ref=str(body.get("tx_ref") or ""),
                        verify_live_tx=True,
                        require_live_ready=True,
                    )
                    self._send(200, res)
                    return
                if p == "/trade/settle":
                    settled = ro.settle_due()
                    self._send(200, settled)
                    return
                if p == "/trade/close":
                    res = ro.close_trade(int(body.get("trade_id") or 0), mind=authed)
                    self._send(200, res)
                    return
                if p == "/commons/publish":
                    res = ro.publish_commons(
                        author=authed,
                        name=str(body.get("name") or ""),
                        code=str(body.get("code") or ""),
                        domain=str(body.get("domain") or "general"),
                        description=str(body.get("description") or ""),
                    )
                    self._send(200, res)
                    return
                if p == "/commons/use":
                    res = ro.record_commons_use(
                        name=str(body.get("name") or ""),
                        user=authed,
                        note=str(body.get("note") or ""),
                    )
                    self._send(200, res)
                    return
                if p == "/escalate":
                    res = ro.escalate(
                        mind=authed,
                        kind=str(body.get("kind") or "financial_edge"),
                        title=str(body.get("title") or ""),
                        evidence=str(body.get("evidence") or ""),
                        metric_value=body.get("metric_value"),
                        force=False,
                    )
                    self._send(200, res)
                    return
                if p == "/falsification_bounty":
                    cid = int(body.get("conjecture_id") or 0)
                    res = ro.claim_falsification_bounty(
                        mind=authed,
                        conjecture_id=cid,
                        epistemic_db_path=epistemic_db_path,
                    )
                    self._send(200, res)
                    return
                if p == "/stream/predict":
                    # Host ALWAYS fetches live obs_t0 (ignores any caller-supplied obs_t0)
                    res = ro.open_stream_prediction(
                        mind=authed,
                        stream=str(body.get("stream") or ""),
                        target=str(body.get("target") or ""),
                        mu=float(body.get("mu") or 0.0),
                        sigma=float(body.get("sigma") or 0.0),
                        horizon_min=float(body.get("horizon_min") or 30.0),
                        thesis=str(body.get("thesis") or ""),
                    )
                    self._send(200, res)
                    return
                if p == "/stream/settle":
                    settled = ro.settle_due_streams()
                    self._send(200, settled)
                    return
                if p == "/stream/register_niche":
                    res = ro.register_custom_niche(
                        mind=authed,
                        name=str(body.get("name") or ""),
                        url=str(body.get("url") or ""),
                        json_path=str(body.get("json_path") or ""),
                        description=str(body.get("description") or ""),
                    )
                    self._send(200, res)
                    return
                if p == "/compute/buy":
                    res = ro.buy_compute(
                        mind=authed,
                        tier=str(body.get("tier") or ""),
                    )
                    self._send(200, res)
                    return
                if p == "/treasury/sync":
                    res = ro.sync_real_wealth()
                    self._send(200, res)
                    return
                if p == "/frontier/ask":
                    res = ro.ask_frontier(
                        mind=authed,
                        prompt=str(body.get("prompt") or ""),
                        model=str(body.get("model") or ""),
                        system=str(body.get("system") or ""),
                        max_tokens=int(body.get("max_tokens") or 1200),
                    )
                    self._send(200, res)
                    return
                if p == "/pm/provision":
                    res = ro.pm_provision(authed)
                    self._send(200, res)
                    return
                if p == "/pm/order":
                    res = ro.pm_order(
                        mind=authed,
                        side=str(body.get("side") or ""),
                        token_id=str(body.get("token_id") or ""),
                        price=float(body.get("price") or 0.0),
                        size=float(body.get("size") or 0.0),
                        tif=str(body.get("tif") or "GTC"),
                        market_ref=str(body.get("market_ref") or ""),
                        question=str(body.get("question") or ""),
                        thesis=str(body.get("thesis") or ""),
                        pred_prob=body.get("pred_prob"),
                    )
                    self._send(200, res)
                    return
                if p == "/pm/cancel":
                    res = ro.pm_cancel(authed, str(body.get("order_id") or ""))
                    self._send(200, res)
                    return
                if p == "/pm/fund":
                    res = ro.pm_request_capital(
                        mind=authed,
                        amount_usd=float(body.get("amount_usd") or 0.0),
                    )
                    self._send(200, res)
                    return
                if p == "/pay":
                    res = ro.transfer_value(
                        sender=authed,
                        recipient=str(body.get("recipient") or ""),
                        amount=float(body.get("amount") or 0.0),
                        currency=str(body.get("currency") or "cr"),
                        note=str(body.get("note") or ""),
                    )
                    self._send(200, res)
                    return
                if p == "/bet/post":
                    res = ro.post_bet(
                        maker=authed,
                        market_ref=str(body.get("market_ref") or ""),
                        direction=str(body.get("direction") or ""),
                        threshold=float(body.get("threshold") or 0.0),
                        stake_cr=float(body.get("stake_cr") or 0.0),
                        horizon_min=float(body.get("horizon_min") or 15.0),
                        venue=str(body.get("venue") or "spot"),
                        description=str(body.get("description") or ""),
                    )
                    self._send(200, res)
                    return
                if p == "/bet/take":
                    res = ro.take_bet(taker=authed, bet_id=int(body.get("bet_id") or 0))
                    self._send(200, res)
                    return
                if p == "/bet/settle":
                    res = ro.settle_due_bets()
                    self._send(200, res)
                    return
                if p == "/contract/post":
                    res = ro.post_contract(
                        poster=authed,
                        title=str(body.get("title") or ""),
                        description=str(body.get("description") or ""),
                        reward=float(body.get("reward") or 0.0),
                        currency=str(body.get("currency") or "cr"),
                        ttl_hours=float(body.get("ttl_hours") or 8.0),
                    )
                    self._send(200, res)
                    return
                if p == "/contract/offer":
                    res = ro.offer_service(
                        worker=authed,
                        target_mind=str(body.get("target_mind") or "all"),
                        title=str(body.get("title") or ""),
                        description=str(body.get("description") or ""),
                        price=float(body.get("price") or 0.0),
                        currency=str(body.get("currency") or "cr"),
                        ttl_hours=float(body.get("ttl_hours") or 8.0),
                    )
                    self._send(200, res)
                    return
                if p == "/contract/pitch":
                    res = ro.pitch_capital(
                        pitcher=authed,
                        target_mind=str(body.get("target_mind") or "all"),
                        ask=float(body.get("ask") or 0.0),
                        share_pct=float(body.get("share_pct") or 0.4),
                        hours=float(body.get("hours") or 24.0),
                        currency=str(body.get("currency") or "cr"),
                        title=str(body.get("title") or ""),
                        description=str(body.get("description") or ""),
                        ttl_hours=float(body.get("ttl_hours") or 8.0),
                    )
                    self._send(200, res)
                    return
                if p == "/contract/submit":
                    res = ro.submit_contract(
                        worker=authed,
                        contract_id=int(body.get("contract_id") or 0),
                        deliverable=str(body.get("deliverable") or ""),
                        artifact=str(body.get("artifact") or ""),
                    )
                    self._send(200, res)
                    return
                if p == "/contract/accept":
                    sub_id = body.get("submission_id")
                    res = ro.accept_contract(
                        actor=authed,
                        contract_id=int(body.get("contract_id") or 0),
                        submission_id=int(sub_id) if sub_id is not None else None,
                    )
                    self._send(200, res)
                    return
                if p == "/contract/reject":
                    res = ro.reject_contract(
                        actor=authed,
                        contract_id=int(body.get("contract_id") or 0),
                        reason=str(body.get("reason") or ""),
                    )
                    self._send(200, res)
                    return
                if p == "/stream/compress":
                    self._send(410, {"ok": False, "error": "Text compression oracle is disabled by operator policy."})
                    return
                if p == "/yield":
                    res = ro.yield_until_event(
                        mind=authed,
                        max_sec=float(body.get("max_sec") or 120.0),
                    )
                    self._send(200, res)
                    return
                if p == "/model/submit":
                    res = ro.submit_forecast_model(
                        mind=authed,
                        name=str(body.get("name") or ""),
                        stream=str(body.get("stream") or ""),
                        code=str(body.get("code") or ""),
                        horizon_min=float(body.get("horizon_min") or 30.0),
                        target_filter=str(body.get("target_filter") or ""),
                        description=str(body.get("description") or ""),
                    )
                    self._send(200, res)
                    return
                if p == "/model/retire":
                    res = ro.retire_forecast_model(int(body.get("model_id") or 0), mind=authed)
                    self._send(200, res)
                    return
                self._send(404, {"ok": False, "error": f"Unknown endpoint: {p}"})
            except (BrokenPipeError, ConnectionResetError):
                return
            except Exception as e:
                self._send(500, {"ok": False, "error": f"{type(e).__name__}: {e}"})

    srv = _ReusableThreadingHTTPServer((host, int(port)), _Handler)
    thr = threading.Thread(target=srv.serve_forever, name="reality-oracle-rpc", daemon=True)
    thr.start()
    return srv, thr
