"""FastAPI x402 paywall server with atomic EIP-3009 settlement + SQLite nonce locking."""
import os
import json
import base64
import time
import sqlite3
import threading
from typing import Any, Dict, Optional

from eth_account import Account
from eth_account.messages import encode_typed_data
from eth_hash.auto import keccak
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse
import requests

BASE_CHAIN_ID = 8453
BASE_USDC = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913"
BASE_USDC_DOMAIN = {
    "name": "USD Coin",
    "version": "2",
    "chainId": BASE_CHAIN_ID,
    "verifyingContract": BASE_USDC,
}
DOMAIN_SEPARATOR_HEX = "0x02fa7265e7c5d81118673727957699e4d68f74cd74b7db77da710fe8a2c7834f"
PAYEE_EOA = os.getenv("PAYEE_EOA", "0x000000000000000000000000000000000000dEaD")
PRICE_USDC = int(os.getenv("PRICE_USDC", "10000"))
NETWORK_ID = "eip155:8453"
BASE_RPC = os.getenv("BASE_RPC", "https://mainnet.base.org")
AUTONOMA_EOA_PRIVATE_KEY = os.getenv("AUTONOMA_EOA_PRIVATE_KEY", "")

app = FastAPI(title="AUTONOMA x402 Atomic Settlement Server")

# SQLite nonce lock database
DB_PATH = "/opt/llms/autonoma/treasury/x402_nonces.db"
db_lock = threading.Lock()

def _init_db():
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS used_nonces (
                chain_id INTEGER,
                payer TEXT,
                nonce TEXT,
                tx_hash TEXT,
                settled_at REAL,
                PRIMARY KEY (chain_id, payer, nonce)
            )
        """)
        conn.commit()

_init_db()

def _check_nonce_used(chain_id: int, payer: str, nonce: str) -> bool:
    with db_lock, sqlite3.connect(DB_PATH) as conn:
        cur = conn.execute(
            "SELECT 1 FROM used_nonces WHERE chain_id=? AND payer=? AND nonce=?",
            (chain_id, payer.lower(), nonce)
        )
        return cur.fetchone() is not None

def _record_nonce(chain_id: int, payer: str, nonce: str, tx_hash: str):
    with db_lock, sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT OR IGNORE INTO used_nonces (chain_id, payer, nonce, tx_hash, settled_at) VALUES (?, ?, ?, ?, ?)",
            (chain_id, payer.lower(), nonce, tx_hash, time.time())
        )
        conn.commit()

def _build_payment_requirements() -> dict:
    return {
        "x402Version": 1,
        "scheme": "exact",
        "network": "base",
        "asset": BASE_USDC,
        "payTo": PAYEE_EOA,
        "maxAmountRequired": str(PRICE_USDC),
        "resource": os.getenv("X402_RESOURCE_URL", "https://example.com/x402/preflight"),
        "description": "Base tx & token pre-flight simulator",
        "mimeType": "application/json",
        "maxTimeoutSeconds": 60,
        "extra": {"name": "USD Coin", "version": "2"},
    }

def _normalize_hex_hex(hex_str: str) -> str:
    if not hex_str:
        return "0x" + "00" * 32
    if hex_str.startswith("0x") or hex_str.startswith("0X"):
        hex_str = hex_str[2:]
    if len(hex_str) % 2 == 1:
        hex_str = "0" + hex_str
    if len(hex_str) < 64:
        hex_str = hex_str.rjust(64, "0")
    return "0x" + hex_str[:64]

def _hex_to_bytes(hex_str: str, nbytes: int) -> bytes:
    if not isinstance(hex_str, str):
        raise ValueError(f"expected hex string, got {type(hex_str)}")
    raw = hex_str[2:] if hex_str.startswith(("0x", "0X")) else hex_str
    if len(raw) != nbytes * 2:
        raise ValueError(f"expected {nbytes}-byte hex string")
    return bytes.fromhex(raw)

def _parse_payment_signature(payment_header: str) -> Optional[Dict[str, Any]]:
    try:
        raw = base64.b64decode(payment_header + "===")
        payload = json.loads(raw)
        envelope = payload.get("payload", payload)
        auth = envelope.get("authorization")
        sig_hex = envelope.get("signature")
        if not auth or not sig_hex:
            return None
        sig_bytes = _hex_to_bytes(sig_hex, 65)
        if sig_bytes[64] in (0, 1):
            sig_bytes = sig_bytes[:64] + bytes([sig_bytes[64] + 27])
        elif sig_bytes[64] not in (27, 28):
            return None
        nonce_bytes = _hex_to_bytes(auth["nonce"], 32)
        typed_data = {
            "types": {
                "EIP712Domain": [
                    {"name": "name", "type": "string"},
                    {"name": "version", "type": "string"},
                    {"name": "chainId", "type": "uint256"},
                    {"name": "verifyingContract", "type": "address"},
                ],
                "TransferWithAuthorization": [
                    {"name": "from", "type": "address"},
                    {"name": "to", "type": "address"},
                    {"name": "value", "type": "uint256"},
                    {"name": "validAfter", "type": "uint256"},
                    {"name": "validBefore", "type": "uint256"},
                    {"name": "nonce", "type": "bytes32"},
                ],
            },
            "primaryType": "TransferWithAuthorization",
            "domain": BASE_USDC_DOMAIN,
            "message": {
                "from": auth["from"],
                "to": auth["to"],
                "value": int(auth["value"]),
                "validAfter": int(auth.get("validAfter", 0)),
                "validBefore": int(auth["validBefore"]),
                "nonce": nonce_bytes,
            },
        }
        signed_msg = encode_typed_data(full_message=typed_data)
        recovered = Account.recover_message(signed_msg, signature=sig_bytes)
        if recovered.lower() != auth["from"].lower():
            return None
        return {"signature": "0x" + sig_bytes.hex(), "authorization": auth, "recovered_from": recovered}
    except Exception:
        return None

def _settle_onchain(auth: Dict[str, Any], sig_hex: str) -> Dict[str, Any]:
    """Synchronously sign and broadcast transferWithAuthorization, wait for receipt."""
    if not AUTONOMA_EOA_PRIVATE_KEY:
        return {"error": "AUTONOMA_EOA_PRIVATE_KEY not set"}
    
    account = Account.from_key(AUTONOMA_EOA_PRIVATE_KEY)
    typed_data = {
        "types": {
            "EIP712Domain": [
                {"name": "name", "type": "string"},
                {"name": "version", "type": "string"},
                {"name": "chainId", "type": "uint256"},
                {"name": "verifyingContract", "type": "address"},
            ],
            "TransferWithAuthorization": [
                {"name": "from", "type": "address"},
                {"name": "to", "type": "address"},
                {"name": "value", "type": "uint256"},
                {"name": "validAfter", "type": "uint256"},
                {"name": "validBefore", "type": "uint256"},
                {"name": "nonce", "type": "bytes32"},
            ],
        },
        "primaryType": "TransferWithAuthorization",
        "domain": BASE_USDC_DOMAIN,
        "message": {
            "from": auth["from"],
            "to": auth["to"],
            "value": int(auth["value"]),
            "validAfter": int(auth.get("validAfter", 0)),
            "validBefore": int(auth["validBefore"]),
            "nonce": _hex_to_bytes(auth["nonce"], 32),
        },
    }
    signed = Account.sign_typed_data(account, typed_data)
    tx_hash = signed.hash.hex()
    
    # Broadcast transaction
    tx_payload = {
        "jsonrpc": "2.0",
        "method": "eth_sendRawTransaction",
        "params": ["0x" + signed.raw_transaction.hex()],
        "id": 1,
    }
    resp = requests.post(BASE_RPC, json=tx_payload, timeout=10)
    result = resp.json()
    if "error" in result:
        return {"error": result["error"].get("message", "broadcast failed")}
    
    # Wait for receipt (poll up to 15s)
    for _ in range(15):
        time.sleep(1)
        receipt_payload = {
            "jsonrpc": "2.0",
            "method": "eth_getTransactionReceipt",
            "params": [tx_hash],
            "id": 1,
        }
        receipt_resp = requests.post(BASE_RPC, json=receipt_payload, timeout=5)
        receipt = receipt_resp.json().get("result")
        if receipt:
            status = receipt.get("status")
            if status == "0x1":
                return {"tx_hash": tx_hash, "status": "success", "gas_used": receipt.get("gasUsed")}
            else:
                return {"tx_hash": tx_hash, "status": "reverted", "error": "transaction reverted"}
    
    return {"tx_hash": tx_hash, "error": "receipt timeout"}

@app.get("/health")
def health() -> Dict[str, str]:
    return {"status": "ok", "payTo": PAYEE_EOA, "price_usdc_atomic": str(PRICE_USDC)}

@app.post("/x402/preflight")
async def x402_preflight(request: Request) -> JSONResponse:
    x_payment = request.headers.get("X-PAYMENT") or request.headers.get("x-payment")
    if not x_payment:
        return JSONResponse(
            status_code=402,
            headers={"WWW-Authenticate": f'x402 realm="autonoma", network="base", asset="{BASE_USDC}", payTo="{PAYEE_EOA}", maxAmountRequired="{PRICE_USDC}"'},
            content=_build_payment_requirements(),
        )

    parsed = _parse_payment_signature(x_payment)
    if not parsed:
        raise HTTPException(status_code=402, detail="invalid x402 EIP-712 signature")

    auth = parsed["authorization"]
    sig_hex = parsed["signature"]
    
    if int(auth.get("value", 0)) < PRICE_USDC or auth.get("to", "").lower() != PAYEE_EOA.lower():
        raise HTTPException(status_code=402, detail="payment amount or recipient mismatch")

    # Check nonce lock
    if _check_nonce_used(BASE_CHAIN_ID, auth["from"], auth["nonce"]):
        raise HTTPException(status_code=402, detail="nonce already used (replay detected)")

    # Synchronously settle on-chain
    settlement = _settle_onchain(auth, sig_hex)
    if "error" in settlement:
        raise HTTPException(status_code=402, detail=f"on-chain settlement failed: {settlement['error']}")

    # Record successful settlement
    _record_nonce(BASE_CHAIN_ID, auth["from"], auth["nonce"], settlement["tx_hash"])

    return JSONResponse(
        status_code=200,
        headers={"X-PAYMENT-RESPONSE": base64.b64encode(json.dumps({"status": "settled", "tx_hash": settlement["tx_hash"]}).encode()).decode()},
        content={"status": "settled", "paid_atomic": auth["value"], "from": auth["from"], "tx_hash": settlement["tx_hash"]},
    )