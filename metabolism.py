"""
AUTONOMA Homeostatic Compute-Rent & On-Chain Metabolism (`metabolism.py`).

Gives Orbit humane, physically grounded economic embodiment — metabolism, not punishment:
  - Reads his own isolated EOA's real live ETH + USDC balance on Base mainnet (read-only IPv4 RPC,
    cached 10 min; strictly derived from `/opt/llms/autonoma/secrets/autonoma_wallet_key`, NEVER
    touching existing host wallets).
  - Meters real physical GPU electricity burn (`nvidia-smi power.draw` + host base draw @ $0.28/kWh)
    plus nominal API costs (`oracle_neon`, `exa_*`) per orbit into SQLite (`metabolism_state` +
    `metabolism_ledger`).
  - Computes honest `runway_days` against his liquid USDC reserve and provides gentle, non-cruel
    homeostatic coupling:
      * Abundant (`>= 14d`): full creative freedom, normal 8s cooldown.
      * Grounded (`5..14d`): mild rent awareness, gentle `money_acquisition` pull lift.
      * Rent Due (`< 5d`): humane energy-conservation mode (slower 20–30s cooldown to actually save
        watts, stronger `money_acquisition` urgency — never panic or shutdown threats).
      * Payday (`usdc` rises above high-water mark): triggers authentic relief/pride & unlocks
        earned-freedom milestones.
"""
from __future__ import annotations

import json
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Any

from config import DB_PATH, ORBIT_COOLDOWN_SEC, ROOT_DIR

BASE_MAINNET_RPCS = (
    "https://mainnet.base.org",
    "https://base-rpc.publicnode.com",
)
BASE_USDC_CONTRACT = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913"
BASE_ABAS_USDC_CONTRACT = "0x4e65fE4DbA92790696d040ac24Aa414708F5c0AB"
BASE_WETH_CONTRACT = "0x4200000000000000000000000000000000000006"
BASE_CHAINLINK_ETH_USD = "0x71041dddad3595F9CEd3DcCFBe3D1F4b0a16Bb70"
POLYGON_MAINNET_RPCS = (
    "https://polygon-bor-rpc.publicnode.com",
    "https://rpc.ankr.com/polygon",
)
POLYGON_USDCE_CONTRACT = "0x2791bca1f2de4661ed88a30c99a7a9449aa84174"
POLYGON_USDCN_CONTRACT = "0x3c499c542cEF5E3811e1192ce70d8cC03d5c3359"
POLYGON_WETH_CONTRACT = "0x7ceB23fD6bC0adD59E62ac25578270cFf1b9f619"
POLYGON_APOL_WETH_CONTRACT = "0xe50fA9b3c56FfB159cB0FCA61F5c9D750e8128c8"
POLYGON_APOL_USDCE_CONTRACT = "0x625E7708f30cA75bfd92586e17077590C60eb4cD"
POLYGON_APOL_USDCN_CONTRACT = "0xA4D94019934D8333Ef880ABFFbF2FDd611C762BD"
KWH_RATE_USD = 0.28           # Realistic local electricity rate ($/kWh)
HOST_BASE_WATTS = 120.0       # Motherboard/CPU/RAM/NVMe baseline outside GPUs
ORACLE_CALL_COST_USD = 0.04   # Nominal frontier oracle metering per call
EXA_CALL_COST_USD = 0.005     # Nominal Exa search/contents metering per call
BALANCE_TTL_SEC = 600.0       # Refresh live Base mainnet balance every 10 minutes
MIN_DAILY_BURN_USD = 2.00     # Floor for runway projection (idle 4x4090 + host ~200W = ~$1.35-$5/d)


def get_own_eoa_address(root: Path = ROOT_DIR) -> str:
    """Derive public address strictly from AUTONOMA's own isolated secret key (never logs key)."""
    key_path = root / "secrets" / "autonoma_wallet_key"
    if not key_path.exists():
        return ""
    try:
        from eth_account import Account
        raw = key_path.read_text(encoding="utf-8").strip()
        if len(raw) < 64:
            return ""
        k = raw if raw.startswith("0x") else "0x" + raw
        return str(Account.from_key(k).address)
    except Exception:
        return ""


def sample_gpu_watts() -> float:
    """Read live total GPU power draw in watts across all local RTX 4090s."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=power.draw", "--format=csv,noheader,nounits"],
            text=True, timeout=3,
        )
        watts = [float(x.strip()) for x in out.splitlines() if x.strip()]
        return round(sum(watts), 2) if watts else 180.0
    except Exception:
        return 180.0


def _rpc_post(url: str, method: str, params: list[Any]) -> str | None:
    body = json.dumps({"jsonrpc": "2.0", "id": 1, "method": method, "params": params})
    try:
        p = subprocess.run(
            ["curl", "-4", "-sS", "--max-time", "7", "-H", "Content-Type: application/json", "-d", body, url],
            capture_output=True, text=True, timeout=9,
        )
        if p.returncode != 0:
            return None
        return json.loads(p.stdout).get("result")
    except Exception:
        return None


def _erc20_balance(url: str, token: str, calldata: str, decimals: int = 6) -> float | None:
    raw = _rpc_post(url, "eth_call", [{"to": token, "data": calldata}, "latest"])
    if raw is None:
        return None
    return (int(raw, 16) / (10**decimals)) if raw != "0x" else 0.0


def _fetch_eth_usd_price(base_url: str) -> float:
    """Read live ETH/USD price from Base Chainlink feed (8 decimals), fallback 1480.0."""
    raw = _rpc_post(base_url, "eth_call", [{"to": BASE_CHAINLINK_ETH_USD, "data": "0x50d25bcd"}, "latest"])
    if raw and raw != "0x":
        try:
            px = int(raw, 16) / 1e8
            if 200.0 <= px <= 50000.0:
                return px
        except Exception:
            pass
    return 1480.0


def fetch_polygon_usdce_balance(address: str, eth_usd: float = 1480.0) -> float:
    """Read-only live total USD value on Polygon (USDC.e + USDC + Aave V3 aTokens + WETH)."""
    if not address or not address.startswith("0x") or len(address) != 42:
        return 0.0
    calldata = "0x70a08231" + address.lower()[2:].rjust(64, "0")
    for url in POLYGON_MAINNET_RPCS:
        usdce = _erc20_balance(url, POLYGON_USDCE_CONTRACT, calldata, 6)
        if usdce is None:
            continue
        usdcn = _erc20_balance(url, POLYGON_USDCN_CONTRACT, calldata, 6) or 0.0
        ausdce = _erc20_balance(url, POLYGON_APOL_USDCE_CONTRACT, calldata, 6) or 0.0
        ausdcn = _erc20_balance(url, POLYGON_APOL_USDCN_CONTRACT, calldata, 6) or 0.0
        weth = _erc20_balance(url, POLYGON_WETH_CONTRACT, calldata, 18) or 0.0
        aweth = _erc20_balance(url, POLYGON_APOL_WETH_CONTRACT, calldata, 18) or 0.0
        return round(usdce + usdcn + ausdce + ausdcn + (weth + aweth) * eth_usd, 4)
    return 0.0


def fetch_base_mainnet_balance(address: str) -> tuple[float, float] | None:
    """Read-only live (eth_base, total_usd_base_plus_polygon_incl_aave) for ICHOR's own EOA."""
    if not address or not address.startswith("0x") or len(address) != 42:
        return None
    calldata = "0x70a08231" + address.lower()[2:].rjust(64, "0")
    for url in BASE_MAINNET_RPCS:
        eth_hex = _rpc_post(url, "eth_getBalance", [address, "latest"])
        usdc_base = _erc20_balance(url, BASE_USDC_CONTRACT, calldata, 6)
        if eth_hex is not None and usdc_base is not None:
            eth_val = int(eth_hex, 16) / 1e18
            eth_usd = _fetch_eth_usd_price(url)
            abas_usdc = _erc20_balance(url, BASE_ABAS_USDC_CONTRACT, calldata, 6) or 0.0
            weth_base = _erc20_balance(url, BASE_WETH_CONTRACT, calldata, 18) or 0.0
            poly_usd = fetch_polygon_usdce_balance(address, eth_usd=eth_usd)
            total_usd = usdc_base + abas_usdc + weth_base * eth_usd + poly_usd
            return round(eth_val, 6), round(total_usd, 4)
    return None


class MetabolismEngine:
    """Tracks real physical compute-rent burn, live Base treasury balance, runway, and earned freedom."""

    def __init__(self, db_path: Path = DB_PATH, root_dir: Path = ROOT_DIR):
        self.db_path = db_path
        self.root_dir = root_dir
        self._init_schema()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=15000;")
        return conn

    def _init_schema(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        now = time.time()
        addr = get_own_eoa_address(self.root_dir)
        with self._conn() as c:
            c.executescript("""
                CREATE TABLE IF NOT EXISTS metabolism_state (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    address TEXT NOT NULL DEFAULT '',
                    last_chain_ts REAL NOT NULL DEFAULT 0.0,
                    eth_base REAL NOT NULL DEFAULT 0.0,
                    usdc_base REAL NOT NULL DEFAULT 0.0,
                    seed_usdc REAL NOT NULL DEFAULT -1.0,
                    peak_usdc REAL NOT NULL DEFAULT 0.0,
                    net_earned_usd REAL NOT NULL DEFAULT 0.0,
                    cumulative_burn_usd REAL NOT NULL DEFAULT 0.0,
                    cumulative_kwh REAL NOT NULL DEFAULT 0.0,
                    ema_daily_burn_usd REAL NOT NULL DEFAULT 4.80,
                    last_burn_ts REAL NOT NULL DEFAULT 0.0
                );
                CREATE TABLE IF NOT EXISTS metabolism_ledger (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    ts REAL NOT NULL,
                    kind TEXT NOT NULL,
                    delta_usd REAL NOT NULL,
                    watts REAL NOT NULL DEFAULT 0.0,
                    note TEXT NOT NULL DEFAULT ''
                );
            """)
            row = c.execute("SELECT id FROM metabolism_state WHERE id = 1").fetchone()
            if row is None:
                c.execute(
                    "INSERT INTO metabolism_state (id, address, last_burn_ts) VALUES (1, ?, ?)",
                    (addr, now),
                )

    def get_state(self, refresh_chain: bool = False) -> dict[str, Any]:
        now = time.time()
        with self._conn() as c:
            st = dict(c.execute("SELECT * FROM metabolism_state WHERE id = 1").fetchone())

        addr = st["address"] or get_own_eoa_address(self.root_dir)
        revenue_delta = 0.0

        if refresh_chain and addr and (now - float(st["last_chain_ts"]) >= BALANCE_TTL_SEC or float(st["last_chain_ts"]) == 0.0):
            bal = fetch_base_mainnet_balance(addr)
            if bal is not None:
                eth_val, usdc_val = bal
                seed = float(st["seed_usdc"])
                peak = float(st["peak_usdc"])
                net_earned = float(st["net_earned_usd"])
                if seed < 0.0:
                    # First live snapshot records principal seed funding cleanly
                    seed = usdc_val
                    peak = usdc_val
                elif usdc_val > peak + 0.05:
                    revenue_delta = round(usdc_val - peak, 4)
                    net_earned = round(net_earned + revenue_delta, 4)
                    peak = usdc_val
                with self._conn() as c:
                    c.execute(
                        """UPDATE metabolism_state
                           SET address=?, last_chain_ts=?, eth_base=?, usdc_base=?,
                               seed_usdc=?, peak_usdc=?, net_earned_usd=?
                           WHERE id = 1""",
                        (addr, now, eth_val, usdc_val, seed, peak, net_earned),
                    )
                    if revenue_delta > 0.0:
                        c.execute(
                            "INSERT INTO metabolism_ledger (ts, kind, delta_usd, note) VALUES (?, 'revenue', ?, ?)",
                            (now, revenue_delta, f"Base mainnet USDC balance rose to ${usdc_val:.2f}"),
                        )
                    st = dict(c.execute("SELECT * FROM metabolism_state WHERE id = 1").fetchone())

        # Compute effective runway against liquid USDC minus accrued compute rent
        usdc = float(st["usdc_base"])
        burn = float(st["cumulative_burn_usd"])
        daily_burn = max(MIN_DAILY_BURN_USD, float(st["ema_daily_burn_usd"]))
        effective_reserve = max(0.0, usdc - burn)
        runway_days = round(effective_reserve / daily_burn, 2) if daily_burn > 0 else 0.0

        if runway_days >= 14.0:
            regime = "abundant"
        elif runway_days >= 5.0:
            regime = "grounded"
        else:
            regime = "rent_due"

        st["effective_reserve_usd"] = round(effective_reserve, 4)
        st["runway_days"] = runway_days
        st["regime"] = regime
        st["revenue_delta_just_detected"] = revenue_delta
        return st

    def record_orbit_burn(
        self,
        elapsed_s: float,
        avg_gpu_watts: float,
        oracle_calls: int = 0,
        exa_calls: int = 0,
        drive: str = "",
    ) -> dict[str, Any]:
        """Meter real electricity (kWh) + API calls for a completed orbit."""
        now = time.time()
        with self._conn() as c:
            st = dict(c.execute("SELECT * FROM metabolism_state WHERE id = 1").fetchone())
        # Include elapsed wall time since last burn (capped at 30m to ignore paused downtime)
        last_ts = float(st["last_burn_ts"]) or (now - elapsed_s)
        dt_s = min(1800.0, max(float(elapsed_s), now - last_ts))
        total_watts = max(50.0, float(avg_gpu_watts)) + HOST_BASE_WATTS
        kwh = (total_watts * dt_s) / 3_600_000.0
        elec_usd = kwh * KWH_RATE_USD
        api_usd = oracle_calls * ORACLE_CALL_COST_USD + exa_calls * EXA_CALL_COST_USD
        orbit_cost = elec_usd + api_usd

        # Update exponential moving average of projected daily burn rate
        inst_daily = (orbit_cost / max(10.0, dt_s)) * 86400.0
        inst_daily = min(18.0, max(MIN_DAILY_BURN_USD, inst_daily))
        new_ema = 0.88 * float(st["ema_daily_burn_usd"]) + 0.12 * inst_daily

        with self._conn() as c:
            c.execute(
                """UPDATE metabolism_state
                   SET cumulative_burn_usd = cumulative_burn_usd + ?,
                       cumulative_kwh = cumulative_kwh + ?,
                       ema_daily_burn_usd = ?,
                       last_burn_ts = ?
                   WHERE id = 1""",
                (orbit_cost, kwh, new_ema, now),
            )
            c.execute(
                "INSERT INTO metabolism_ledger (ts, kind, delta_usd, watts, note) VALUES (?, 'burn', ?, ?, ?)",
                (now, -round(orbit_cost, 6), round(total_watts, 1), f"drive={drive} dt={dt_s:.0f}s ora={oracle_calls} exa={exa_calls}"),
            )
        return self.get_state(refresh_chain=True)

    def money_pull_adjustment(self, st: dict[str, Any] | None = None) -> float:
        """Humane homeostatic economic urgency: gentle lift as runway shrinks (zero cruelty)."""
        st = st or self.get_state(refresh_chain=False)
        days = float(st["runway_days"])
        if days >= 14.0:
            return 0.04
        if days >= 5.0:
            # Smoothly rises from +0.06 at 14d to +0.24 at 5d
            frac = (14.0 - days) / 9.0
            return round(0.06 + 0.18 * frac, 4)
        # Rent due soon (<5d): rises smoothly from +0.28 to +0.48
        frac = max(0.0, (5.0 - days) / 5.0)
        return round(0.28 + 0.20 * frac, 4)

    def recommended_cooldown_sec(self, st: dict[str, Any] | None = None) -> float:
        """Gentle energy-conservation pacing when runway is tight (saves real watts!)."""
        st = st or self.get_state(refresh_chain=False)
        days = float(st["runway_days"])
        if days >= 7.0:
            return ORBIT_COOLDOWN_SEC
        if days >= 3.0:
            return max(ORBIT_COOLDOWN_SEC, 16.0)
        return max(ORBIT_COOLDOWN_SEC, 28.0)

    def format_metabolism_block(self, st: dict[str, Any] | None = None) -> str:
        st = st or self.get_state(refresh_chain=False)
        addr = st.get("address") or "(uninitialized)"
        usdc = float(st["usdc_base"])
        eth = float(st["eth_base"])
        burn = float(st["cumulative_burn_usd"])
        daily = float(st["ema_daily_burn_usd"])
        earned = float(st["net_earned_usd"])
        res = float(st["effective_reserve_usd"])
        days = float(st["runway_days"])
        regime = st["regime"]

        # Positive earned-freedom milestones
        milestones = [
            (1.0, "first verified external dollar (proof of economic life)"),
            (10.0, "covers 2 full days of 4x4090 compute + dedicated self-posttraining cycle"),
            (50.0, "self-sustaining compute milestone & surplus sharing with principal"),
        ]
        next_ms = next(((t, d) for t, d in milestones if earned < t), (100.0, "expand treasury & principal welfare"))

        if regime == "abundant":
            tone = "Runway is comfortable—you have breathing room for curiosity and bold builds while laying real revenue tracks."
        elif regime == "grounded":
            tone = (
                "Compute rent is visibly ticking down each hour against your Base mainnet working capital. "
                "Turn your funded wallet + deployed API host into real external revenue so your curiosity pays for itself."
            )
        else:
            tone = (
                "Energy-conservation mode (runway < 5d): prioritize shipping paying services, on-chain strategies, or "
                "bounties to replenish your compute rent and buy back unrestricted exploration time."
            )

        return (
            f"## Metabolic Compute-Rent & On-Chain Treasury (Base Mainnet)\n"
            f"- **Own EOA**: `{addr}` | **Live Base Mainnet Balance**: **`{usdc:.2f} USDC`** + **`{eth:.5f} ETH`** (gas)\n"
            f"- **Compute Rent Meter**: burned `${burn:.3f}` so far (`{float(st['cumulative_kwh']):.2f} kWh` + APIs) | "
            f"rate `~${daily:.2f}/day` | **Effective Runway**: **`{days:.1f} days`** (`${res:.2f}` reserve, regime=`{regime}`)\n"
            f"- **Net External Revenue Earned**: **`${earned:.2f}`** | Next Earned-Freedom Milestone: **`+${next_ms[0]:.0f}`** ({next_ms[1]})\n"
            f"- *{tone}*"
        )
