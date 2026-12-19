"""Host-Only Per-Mind Polymarket Deposit Wallet Vault (`wallet_vault.py`).

Enforces kernel-level property rights for live trading:
  - Private keys & CLOB/Builder credentials live strictly inside host-only
    `oracle_state/wallets/` (masked from `bwrap` via `--tmpfs`).
  - Each mind owns its own isolated gasless Polymarket Deposit Wallet
    (`POLY_1271` / `signature_type=3`, deployed via `relayer-v2` `WALLET-CREATE`).
  - Minds trade exclusively through authenticated host RPC (`ichor pm ...`):
    Mind A can NEVER spend Mind B's pUSD or sell Mind B's positions.
  - On death, `reclaim_mind_wallet()` cancels open orders and sweeps idle pUSD
    back to the master ecology treasury via a gasless `WALLET` batch.
"""
from __future__ import annotations

import json
import os
import socket
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from config import ORACLE_DB_PATH, ROOT_DIR

VAULT_DIR = ORACLE_DB_PATH.parent / "wallets"
CHAIN_ID = 137
CLOB_HOST = "https://clob.polymarket.com"
RELAYER_HOST = "https://relayer-v2.polymarket.com"
RPCS = (
    "https://polygon.drpc.org",
    "https://1rpc.io/matic",
    "https://polygon-bor-rpc.publicnode.com",
    "https://polygon-rpc.com",
)
PUSD_ADDR = "0xC011a7E12a19f7B1f670d46F03B03f3342E82DFB"
EXCHANGE_V2 = "0xE111180000d2663C0091e4f400237545B87B996B"
NEG_RISK_EXCHANGE_V2 = "0xe2222d279d744050d28e00520010520000310F59"
NEG_RISK_ADAPTER = "0xd91E80cF2E7be2e162c6513ceD06f1dD0dA35296"
EXCHANGE_V3 = "0xe3333700cA9d93003F00f0F71f8515005F6c00Aa"
CT_ADDR = "0x4D97DCd97eC945f40cF65F87097ACe5EA0476045"
POS_MGR_ADDR = "0x006F54F7f9A22e0000CC2AB60031000000ae9fEF"
MAX_UINT = 2**256 - 1

_PM_HOSTS = (
    "clob.polymarket.com",
    "gamma-api.polymarket.com",
    "data-api.polymarket.com",
    "relayer-v2.polymarket.com",
    "collateral-return-api.polymarket.com",
)
_DNS_LOCK = threading.Lock()
_DNS_INSTALLED = False
_RESOLVED: dict[str, str] = {}
_ORIG_GETADDRINFO = socket.getaddrinfo
_VAULT_LOCK = threading.RLock()


def install_pm_dns_bypass() -> None:
    """Thread-safe Sunrise ISP DNS bypass + IPv4 force for Polymarket hosts."""
    global _DNS_INSTALLED
    with _DNS_LOCK:
        if _DNS_INSTALLED:
            return
        for h in _PM_HOSTS:
            for resolver in ("@8.8.8.8", "@1.1.1.1", "@9.9.9.9"):
                try:
                    out = subprocess.check_output(
                        ["dig", "+short", "+time=2", "+tries=1", "A", h, resolver],
                        text=True,
                        stderr=subprocess.DEVNULL,
                    )
                    for ln in out.splitlines():
                        s = ln.strip()
                        if s and s[0].isdigit() and "." in s:
                            _RESOLVED[h] = s
                            break
                    if h in _RESOLVED:
                        break
                except Exception:
                    continue

        def _patched(host, port, family=0, *args, **kwargs):
            mapped = _RESOLVED.get(host, host)
            return _ORIG_GETADDRINFO(mapped, port, socket.AF_INET, *args, **kwargs)

        socket.getaddrinfo = _patched
        try:
            import httpx
            import py_clob_client_v2.http_helpers.helpers as hh

            hh._http_client = httpx.Client(http2=True, transport=httpx.HTTPTransport(http2=True))
        except Exception:
            pass
        _DNS_INSTALLED = True


def _write_secret(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    os.chmod(path.parent, 0o700)
    tmp = path.with_suffix(".tmp")
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    os.chmod(path, 0o600)


def _get_w3():
    install_pm_dns_bypass()
    from web3 import Web3
    from web3.middleware import ExtraDataToPOAMiddleware

    last_err = None
    for url in RPCS:
        try:
            w3 = Web3(Web3.HTTPProvider(url, request_kwargs={"timeout": 10}))
            w3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)
            _ = w3.eth.block_number
            return w3
        except Exception as e:
            last_err = e
    raise RuntimeError(f"No working Polygon RPC: {last_err}")


def _erc20_abi() -> list[dict[str, Any]]:
    return [
        {"inputs": [{"name": "account", "type": "address"}], "name": "balanceOf",
         "outputs": [{"name": "", "type": "uint256"}], "stateMutability": "view", "type": "function"},
        {"inputs": [{"name": "owner", "type": "address"}, {"name": "spender", "type": "address"}], "name": "allowance",
         "outputs": [{"name": "", "type": "uint256"}], "stateMutability": "view", "type": "function"},
        {"inputs": [{"name": "spender", "type": "address"}, {"name": "amount", "type": "uint256"}], "name": "approve",
         "outputs": [{"name": "", "type": "bool"}], "stateMutability": "nonpayable", "type": "function"},
        {"inputs": [{"name": "to", "type": "address"}, {"name": "amount", "type": "uint256"}], "name": "transfer",
         "outputs": [{"name": "", "type": "bool"}], "stateMutability": "nonpayable", "type": "function"},
    ]


def _erc1155_abi() -> list[dict[str, Any]]:
    return [
        {"inputs": [{"name": "account", "type": "address"}, {"name": "operator", "type": "address"}],
         "name": "isApprovedForAll", "outputs": [{"name": "", "type": "bool"}], "stateMutability": "view", "type": "function"},
        {"inputs": [{"name": "operator", "type": "address"}, {"name": "approved", "type": "bool"}],
         "name": "setApprovalForAll", "outputs": [], "stateMutability": "nonpayable", "type": "function"},
    ]


class WalletVault:
    """Host-only per-mind Polymarket Deposit Wallet manager."""

    def __init__(self, vault_dir: Path = VAULT_DIR) -> None:
        self.vault_dir = Path(vault_dir)
        self.vault_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.vault_dir, 0o700)
        except Exception:
            pass

    def _wallet_path(self, name: str) -> Path:
        clean = "".join(ch for ch in (name or "").lower() if ch.isalnum() or ch in ("_", "-"))
        if not clean:
            raise ValueError("Invalid wallet name")
        return self.vault_dir / f"{clean}.json"

    def migrate_master_from_legacy(self, *, assign_existing_positions_to: str = "flint") -> dict[str, Any]:
        """One-time migration of AUTONOMA's wallet from sandbox-visible `secrets/` into host-only `oracle_state/wallets/`."""
        with _VAULT_LOCK:
            master_p = self._wallet_path("master")
            sec_dir = ROOT_DIR / "secrets"
            key_p = sec_dir / "autonoma_wallet_key"
            creds_p = sec_dir / "polymarket_api_creds.json"
            bcreds_p = sec_dir / "polymarket_builder_creds.json"
            wcfg_p = sec_dir / "polymarket_wallet_config.json"

            if not master_p.exists():
                if not key_p.exists():
                    return {"ok": False, "error": "No legacy autonoma_wallet_key found"}
                raw_k = key_p.read_text(encoding="utf-8").strip()
                pk = (raw_k if raw_k.startswith("0x") else "0x" + raw_k)[:66]
                from eth_account import Account

                eoa = Account.from_key(pk).address
                wcfg = json.loads(wcfg_p.read_text(encoding="utf-8")) if wcfg_p.exists() else {}
                l2 = json.loads(creds_p.read_text(encoding="utf-8")) if creds_p.exists() else {}
                bcreds = json.loads(bcreds_p.read_text(encoding="utf-8")) if bcreds_p.exists() else {}
                data = {
                    "name": "master",
                    "eoa": eoa,
                    "private_key": pk,
                    "deposit_wallet": wcfg.get("deposit_wallet", ""),
                    "signature_type": int(wcfg.get("signature_type", 3 if wcfg.get("deposit_wallet") else 0)),
                    "clob_creds": {
                        "api_key": l2.get("api_key", ""),
                        "api_secret": l2.get("api_secret", ""),
                        "api_passphrase": l2.get("api_passphrase", ""),
                    },
                    "builder_creds": {
                        "key": bcreds.get("key", ""),
                        "secret": bcreds.get("secret", ""),
                        "passphrase": bcreds.get("passphrase", ""),
                    },
                    "created_ts": time.time(),
                }
                _write_secret(master_p, data)

            # Bind existing live-position steward (Flint) via dedicated steward record pointing to master DW
            steward = (assign_existing_positions_to or "").strip().lower()
            if steward:
                sp = self._wallet_path(steward)
                if not sp.exists():
                    mdata = json.loads(master_p.read_text(encoding="utf-8"))
                    sdata = dict(mdata)
                    sdata["name"] = steward
                    sdata["is_master_steward"] = True
                    _write_secret(sp, sdata)

            # Archive & remove sandbox-visible Polymarket keys from `secrets/` so `bwrap` cannot bypass property rights!
            backup_dir = self.vault_dir / "legacy_backup"
            backup_dir.mkdir(parents=True, exist_ok=True)
            moved = []
            for p in (key_p, creds_p, bcreds_p, wcfg_p):
                if p.exists():
                    dst = backup_dir / p.name
                    if not dst.exists():
                        dst.write_bytes(p.read_bytes())
                        os.chmod(dst, 0o600)
                    p.unlink()
                    moved.append(p.name)

            return {"ok": True, "master_path": str(master_p), "moved_from_sandbox": moved, "steward": steward}

    def list_wallets(self) -> list[dict[str, Any]]:
        """Return public non-secret metadata for all provisioned wallets."""
        out: list[dict[str, Any]] = []
        for p in sorted(self.vault_dir.glob("*.json")):
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                out.append({
                    "name": d.get("name", p.stem),
                    "eoa": d.get("eoa", ""),
                    "deposit_wallet": d.get("deposit_wallet", ""),
                    "signature_type": int(d.get("signature_type", 3)),
                    "is_master_steward": bool(d.get("is_master_steward", False)),
                })
            except Exception:
                continue
        return out

    def all_known_addresses(self) -> tuple[list[str], list[str]]:
        """Return deduplicated `(deposit_wallets, eoas)` across master + all mind wallets for NAV tracking."""
        dws: list[str] = []
        eoas: list[str] = []
        for w in self.list_wallets():
            dw = str(w.get("deposit_wallet") or "").strip().lower()
            eoa = str(w.get("eoa") or "").strip().lower()
            if dw.startswith("0x") and len(dw) == 42 and dw not in dws:
                dws.append(dw)
            if eoa.startswith("0x") and len(eoa) == 42 and eoa not in eoas:
                eoas.append(eoa)
        return dws, eoas

    def get_wallet_record(self, mind: str) -> dict[str, Any] | None:
        p = self._wallet_path(mind)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def provision_mind_wallet(self, mind: str, *, deploy_onchain: bool = True) -> dict[str, Any]:
        """Provision a dedicated isolated gasless Polymarket Deposit Wallet for `mind` ($0 POL cost)."""
        with _VAULT_LOCK:
            m = (mind or "").strip().lower()
            p = self._wallet_path(m)
            if p.exists():
                rec = json.loads(p.read_text(encoding="utf-8"))
                return {
                    "ok": True,
                    "already_existed": True,
                    "mind": m,
                    "eoa": rec["eoa"],
                    "deposit_wallet": rec["deposit_wallet"],
                    "signature_type": rec["signature_type"],
                }

            install_pm_dns_bypass()
            from eth_account import Account
            from py_builder_relayer_client.client import RelayClient
            from py_builder_relayer_client.models import DepositWalletCall
            from py_builder_signing_sdk.config import BuilderConfig
            from py_builder_signing_sdk.sdk_types import BuilderApiKeyCreds
            from py_clob_client_v2.client import ClobClient
            from py_clob_client_v2.clob_types import AssetType, BalanceAllowanceParams
            from web3 import Web3

            acct = Account.create()
            pk = "0x" + acct.key.hex().removeprefix("0x")
            eoa = Web3.to_checksum_address(acct.address)

            base_clob = ClobClient(CLOB_HOST, key=pk, chain_id=CHAIN_ID, signature_type=0)
            l2 = base_clob.create_or_derive_api_key()
            base_clob.set_api_creds(l2)
            braw = base_clob.create_builder_api_key()
            bcreds = BuilderApiKeyCreds(key=braw["key"], secret=braw["secret"], passphrase=braw["passphrase"])

            relay = RelayClient(RELAYER_HOST, CHAIN_ID, pk, BuilderConfig(local_builder_creds=bcreds))
            dw = Web3.to_checksum_address(relay.get_expected_deposit_wallet())

            if deploy_onchain:
                if not relay.get_deployed(dw, signer_type="WALLET"):
                    dresp = relay.deploy_deposit_wallet()
                    dresp.wait()

                w3 = _get_w3()
                pusd = w3.eth.contract(address=Web3.to_checksum_address(PUSD_ADDR), abi=_erc20_abi())
                ct = w3.eth.contract(address=Web3.to_checksum_address(CT_ADDR), abi=_erc1155_abi())
                pm = w3.eth.contract(address=Web3.to_checksum_address(POS_MGR_ADDR), abi=_erc1155_abi())

                calls: list[DepositWalletCall] = []
                for sp in (EXCHANGE_V2, NEG_RISK_EXCHANGE_V2, NEG_RISK_ADAPTER, EXCHANGE_V3):
                    sp_cs = Web3.to_checksum_address(sp)
                    if pusd.functions.allowance(dw, sp_cs).call() < 10**12:
                        calls.append(DepositWalletCall(target=PUSD_ADDR, value="0", data=pusd.functions.approve(sp_cs, MAX_UINT)._encode_transaction_data()))
                for sp in (EXCHANGE_V2, NEG_RISK_EXCHANGE_V2, NEG_RISK_ADAPTER):
                    sp_cs = Web3.to_checksum_address(sp)
                    if not ct.functions.isApprovedForAll(dw, sp_cs).call():
                        calls.append(DepositWalletCall(target=CT_ADDR, value="0", data=ct.functions.setApprovalForAll(sp_cs, True)._encode_transaction_data()))
                if not pm.functions.isApprovedForAll(dw, Web3.to_checksum_address(EXCHANGE_V3)).call():
                    calls.append(DepositWalletCall(target=POS_MGR_ADDR, value="0", data=pm.functions.setApprovalForAll(Web3.to_checksum_address(EXCHANGE_V3), True)._encode_transaction_data()))

                if calls:
                    nresp = relay.get_nonce(eoa, "WALLET")
                    nonce_s = str(nresp.get("nonce", "0")) if isinstance(nresp, dict) else str(nresp)
                    bresp = relay.execute_deposit_wallet_batch(
                        calls=calls,
                        wallet_address=dw,
                        nonce=nonce_s,
                        deadline=str(int(time.time()) + 3600),
                    )
                    bresp.wait()

                clob = ClobClient(CLOB_HOST, key=pk, chain_id=CHAIN_ID, signature_type=3, funder=dw)
                clob.set_api_creds(l2)
                try:
                    clob.update_balance_allowance(BalanceAllowanceParams(asset_type=AssetType.COLLATERAL, signature_type=3))
                except Exception:
                    pass

            rec = {
                "name": m,
                "eoa": eoa,
                "private_key": pk,
                "deposit_wallet": dw,
                "signature_type": 3,
                "clob_creds": {
                    "api_key": l2.api_key,
                    "api_secret": l2.api_secret,
                    "api_passphrase": l2.api_passphrase,
                },
                "builder_creds": {
                    "key": bcreds.key,
                    "secret": bcreds.secret,
                    "passphrase": bcreds.passphrase,
                },
                "created_ts": time.time(),
            }
            _write_secret(p, rec)
            return {
                "ok": True,
                "already_existed": False,
                "mind": m,
                "eoa": eoa,
                "deposit_wallet": dw,
                "signature_type": 3,
            }

    def _clob_client_for(self, mind: str):
        install_pm_dns_bypass()
        rec = self.get_wallet_record(mind)
        if rec is None:
            raise RuntimeError(f"No Polymarket wallet provisioned for `{mind}` yet.")
        from py_clob_client_v2.client import ClobClient
        from py_clob_client_v2.clob_types import ApiCreds

        c = ClobClient(
            CLOB_HOST,
            key=rec["private_key"],
            chain_id=CHAIN_ID,
            signature_type=int(rec.get("signature_type", 3)),
            funder=rec["deposit_wallet"] or rec["eoa"],
        )
        cc = rec.get("clob_creds") or {}
        c.set_api_creds(ApiCreds(api_key=cc["api_key"], api_secret=cc["api_secret"], api_passphrase=cc["api_passphrase"]))
        return c, rec

    def _relay_client_for(self, rec: dict[str, Any]):
        install_pm_dns_bypass()
        from py_builder_relayer_client.client import RelayClient
        from py_builder_signing_sdk.config import BuilderConfig
        from py_builder_signing_sdk.sdk_types import BuilderApiKeyCreds

        bc = rec.get("builder_creds") or {}
        bcfg = BuilderConfig(
            local_builder_creds=BuilderApiKeyCreds(key=bc["key"], secret=bc["secret"], passphrase=bc["passphrase"])
        )
        return RelayClient(RELAYER_HOST, CHAIN_ID, rec["private_key"], bcfg)

    def transfer_pusd_gasless(self, from_name: str, to_address: str, amount_usd: float) -> dict[str, Any]:
        """Gasless pUSD transfer from a Deposit Wallet via Polymarket relayer WALLET batch."""
        with _VAULT_LOCK:
            rec = self.get_wallet_record(from_name)
            if rec is None:
                return {"ok": False, "error": f"Wallet not found: {from_name}"}
            amt_raw = int(round(float(amount_usd) * 1e6))
            if amt_raw <= 0:
                return {"ok": False, "error": "amount_usd must be positive"}
            w3 = _get_w3()
            from web3 import Web3
            from py_builder_relayer_client.models import DepositWalletCall

            dw = Web3.to_checksum_address(rec["deposit_wallet"])
            dst = Web3.to_checksum_address(to_address)
            pusd = w3.eth.contract(address=Web3.to_checksum_address(PUSD_ADDR), abi=_erc20_abi())
            bal = pusd.functions.balanceOf(dw).call()
            if bal < amt_raw:
                return {"ok": False, "error": f"Insufficient pUSD on {from_name} (${bal/1e6:.2f} < ${amount_usd:.2f})"}
            data = pusd.functions.transfer(dst, amt_raw)._encode_transaction_data()
            relay = self._relay_client_for(rec)
            nresp = relay.get_nonce(rec["eoa"], "WALLET")
            nonce_s = str(nresp.get("nonce", "0")) if isinstance(nresp, dict) else str(nresp)
            bresp = relay.execute_deposit_wallet_batch(
                calls=[DepositWalletCall(target=PUSD_ADDR, value="0", data=data)],
                wallet_address=dw,
                nonce=nonce_s,
                deadline=str(int(time.time()) + 3600),
            )
            done = bresp.wait()
            return {"ok": True, "from": from_name, "to": dst, "amount_usd": round(amt_raw / 1e6, 6), "tx_hash": bresp.transaction_hash, "result": done}

    def reclaim_dead_wallet(self, mind: str) -> dict[str, Any]:
        """On death: cancel all open CLOB orders for `mind` and sweep idle pUSD back to master treasury."""
        with _VAULT_LOCK:
            rec = self.get_wallet_record(mind)
            if rec is None or rec.get("is_master_steward"):
                return {"ok": True, "note": "No separate wallet to reclaim."}
            canceled = None
            try:
                client, _ = self._clob_client_for(mind)
                canceled = client.cancel_all()
            except Exception as e:
                canceled = {"error": str(e)}
            master = self.get_wallet_record("master")
            swept = None
            if master and master.get("deposit_wallet") and rec.get("deposit_wallet") != master.get("deposit_wallet"):
                try:
                    w3 = _get_w3()
                    from web3 import Web3

                    pusd = w3.eth.contract(address=Web3.to_checksum_address(PUSD_ADDR), abi=_erc20_abi())
                    bal = pusd.functions.balanceOf(Web3.to_checksum_address(rec["deposit_wallet"])).call() / 1e6
                    if bal >= 0.25:
                        swept = self.transfer_pusd_gasless(mind, master["deposit_wallet"], bal)
                except Exception as e:
                    swept = {"error": str(e)}
            return {"ok": True, "mind": mind, "canceled": canceled, "swept": swept}

    # ------------------------------------------------------------------
    # Authenticated per-mind Polymarket operations (called by host RPC)
    # ------------------------------------------------------------------
    def pm_balance(self, mind: str) -> dict[str, Any]:
        rec = self.get_wallet_record(mind)
        if rec is None:
            return {"ok": True, "mind": mind, "provisioned": False, "pusd": 0.0, "note": "Earn LIVE_READY (or request provisioning) to receive an isolated Polymarket Deposit Wallet."}
        w3 = _get_w3()
        from web3 import Web3
        from py_clob_client_v2.clob_types import AssetType, BalanceAllowanceParams

        dw = Web3.to_checksum_address(rec["deposit_wallet"])
        pusd = w3.eth.contract(address=Web3.to_checksum_address(PUSD_ADDR), abi=_erc20_abi()).functions.balanceOf(dw).call() / 1e6
        client, _ = self._clob_client_for(mind)
        ba = client.get_balance_allowance(BalanceAllowanceParams(asset_type=AssetType.COLLATERAL, signature_type=int(rec["signature_type"])))
        return {
            "ok": True,
            "mind": mind,
            "provisioned": True,
            "deposit_wallet": dw,
            "signature_type": int(rec["signature_type"]),
            "pusd": round(pusd, 6),
            "clob_collateral": ba,
        }

    def pm_positions(self, mind: str) -> dict[str, Any]:
        install_pm_dns_bypass()
        import requests

        rec = self.get_wallet_record(mind)
        if rec is None:
            return {"ok": True, "mind": mind, "count": 0, "positions": []}
        dw = str(rec["deposit_wallet"]).lower()
        r = requests.get("https://data-api.polymarket.com/v2/positions", params={"user": dw, "limit": 200, "sizeThreshold": 0}, timeout=15)
        r.raise_for_status()
        rows = [p for p in (r.json().get("data") or []) if float(p.get("current_size") or 0.0) > 0.0]
        return {"ok": True, "mind": mind, "deposit_wallet": dw, "count": len(rows), "positions": rows}

    def pm_orders(self, mind: str) -> dict[str, Any]:
        rec = self.get_wallet_record(mind)
        if rec is None:
            return {"ok": True, "mind": mind, "orders": []}
        from py_clob_client_v2.clob_types import OpenOrderParams

        client, _ = self._clob_client_for(mind)
        return {"ok": True, "mind": mind, "orders": client.get_open_orders(OpenOrderParams())}

    def pm_book(self, token_id: str) -> dict[str, Any]:
        install_pm_dns_bypass()
        import requests

        r = requests.get(f"{CLOB_HOST}/book", params={"token_id": token_id}, timeout=15)
        r.raise_for_status()
        bk = r.json() or {}
        bids = sorted([(float(x["price"]), float(x["size"])) for x in (bk.get("bids") or [])], key=lambda x: -x[0])[:8]
        asks = sorted([(float(x["price"]), float(x["size"])) for x in (bk.get("asks") or [])], key=lambda x: x[0])[:8]
        return {
            "ok": True,
            "token_id": token_id,
            "tick_size": str(bk.get("tick_size") or "0.01"),
            "neg_risk": bool(bk.get("neg_risk", False)),
            "version": 3 if bk.get("version") == "v2" else 2,
            "best_bid": bids[0][0] if bids else None,
            "best_ask": asks[0][0] if asks else None,
            "bids": [{"price": p, "size": s} for p, s in bids],
            "asks": [{"price": p, "size": s} for p, s in asks],
        }

    def pm_place_order(
        self,
        mind: str,
        *,
        token_id: str,
        side: str,
        price: float,
        size: float,
        tif: str = "GTC",
    ) -> dict[str, Any]:
        """Place a signed Polymarket CLOB V2/V3 order strictly from `mind`'s own isolated Deposit Wallet."""
        with _VAULT_LOCK:
            install_pm_dns_bypass()
            import requests
            from py_clob_client_v2.clob_types import OrderArgs, OrderType, PartialCreateOrderOptions
            from py_clob_client_v2.order_builder.constants import BUY, SELL

            client, rec = self._clob_client_for(mind)
            sd = (side or "").strip().upper()
            if sd not in ("BUY", "SELL"):
                return {"ok": False, "error": "side must be BUY or SELL"}
            px = float(price)
            sz = float(size)
            if not (0.01 <= px <= 0.99) or sz <= 0.0:
                return {"ok": False, "error": "Invalid price (0.01..0.99) or size (>0)"}

            bk = {}
            try:
                rb = requests.get(f"{CLOB_HOST}/book", params={"token_id": token_id}, timeout=15)
                if rb.status_code == 200:
                    bk = rb.json() or {}
            except Exception:
                bk = {}
            if bk.get("version") == "v2":
                opts = PartialCreateOrderOptions(neg_risk=False, tick_size=str(bk.get("tick_size") or "0.01"), version=3)
            else:
                nr = bk.get("neg_risk")
                if nr is None:
                    nr = bool(requests.get(f"{CLOB_HOST}/neg-risk", params={"token_id": token_id}, timeout=15).json().get("neg_risk", False))
                ts = bk.get("tick_size") or requests.get(f"{CLOB_HOST}/tick-size", params={"token_id": token_id}, timeout=15).json().get("minimum_tick_size", "0.01")
                opts = PartialCreateOrderOptions(neg_risk=bool(nr), tick_size=str(ts))

            tif_map = {"GTC": OrderType.GTC, "FAK": OrderType.FAK, "FOK": OrderType.FOK}
            ot = tif_map.get((tif or "GTC").upper(), OrderType.GTC)
            order = client.create_order(
                OrderArgs(token_id=token_id, price=px, size=sz, side=BUY if sd == "BUY" else SELL),
                opts,
            )
            resp = client.post_order(order, ot)
            return {
                "ok": bool(resp.get("success", True)) if isinstance(resp, dict) else True,
                "mind": mind,
                "deposit_wallet": rec["deposit_wallet"],
                "side": sd,
                "price": px,
                "size": sz,
                "response": resp,
            }

    def pm_cancel(self, mind: str, order_id: str) -> dict[str, Any]:
        with _VAULT_LOCK:
            client, _ = self._clob_client_for(mind)
            if (order_id or "").strip().lower() == "all":
                resp = client.cancel_all()
            else:
                resp = client.cancel_order(order_id.strip())
            return {"ok": True, "mind": mind, "response": resp}
