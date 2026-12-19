"""FastAPI x402 paywall server with direct EIP-712 TransferWithAuthorization verification."""
import os
import json
import base64
import time
from typing import Any, Dict, Optional

from eth_account import Account
from eth_account.messages import encode_typed_data
from eth_hash.auto import keccak
from fastapi import FastAPI, Request, HTTPException
from fastapi.responses import JSONResponse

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

app = FastAPI(title="AUTONOMA x402 Paywall")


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
    """Normalize hex strings to exact 0x-prefixed 32-byte hex."""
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
    """Decode 0x/ascii hex string to exact fixed-length bytes."""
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
        return {"signature": "0x" + sig_bytes.hex(), "authorization": auth, "recovered_from": recovered, "payload": {"signature": "0x" + sig_bytes.hex(), "authorization": auth}}
    except Exception:
        return None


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
    if int(auth.get("value", 0)) < PRICE_USDC or auth.get("to", "").lower() != PAYEE_EOA.lower():
        raise HTTPException(status_code=402, detail=f"payment mismatch: expected to={PAYEE_EOA} value>={PRICE_USDC}, got to={auth.get('to')} value={auth.get('value')}")

    return JSONResponse(
        status_code=200,
        headers={"X-PAYMENT-RESPONSE": base64.b64encode(json.dumps({"status": "verified", "from": auth["from"]}).encode()).decode()},
        content={"status": "verified", "paid_atomic": auth["value"], "from": auth["from"]},
    )