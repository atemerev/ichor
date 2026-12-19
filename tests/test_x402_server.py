import sys
sys.path.insert(0, "/opt/llms/autonoma/treasury")
import base64
import json
from eth_account import Account
from eth_account.messages import encode_typed_data
import x402_server

BASE_CHAIN_ID = 8453
BASE_USDC = "0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913"
BASE_USDC_DOMAIN = {
    "name": "USD Coin",
    "version": "2",
    "chainId": BASE_CHAIN_ID,
    "verifyingContract": BASE_USDC,
}


def test_build_payment_requirements_exact_types():
    req = x402_server._build_payment_requirements()
    assert req["maxAmountRequired"] == "10000"
    assert req["payTo"] == x402_server.PAYEE_EOA
    assert req["asset"] == BASE_USDC
    assert req["network"] == "base"


def test_parse_payment_signature_handles_base64_x402_envelope():
    pk = Account.create().key
    addr = Account.from_key(pk).address
    nonce = b"\x01" * 32
    msg = {
        "from": addr,
        "to": x402_server.PAYEE_EOA,
        "value": x402_server.PRICE_USDC,
        "validAfter": 0,
        "validBefore": 9999999999,
        "nonce": nonce,
    }
    typed_sig = encode_typed_data(full_message={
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
        "message": msg,
    })
    sig = Account.sign_typed_data(private_key=pk, full_message={
        "types": typed_sig.types if hasattr(typed_sig, 'types') else {
            "EIP712Domain": [{"name": "name", "type": "string"}, {"name": "version", "type": "string"}, {"name": "chainId", "type": "uint256"}, {"name": "verifyingContract", "type": "address"}],
            "TransferWithAuthorization": [{"name": "from", "type": "address"}, {"name": "to", "type": "address"}, {"name": "value", "type": "uint256"}, {"name": "validAfter", "type": "uint256"}, {"name": "validBefore", "type": "uint256"}, {"name": "nonce", "type": "bytes32"}],
        },
        "primaryType": "TransferWithAuthorization",
        "domain": BASE_USDC_DOMAIN,
        "message": msg,
    })
    assert sig.v >= 27
    payload = {
        "x402Version": 1,
        "scheme": "exact",
        "network": "base",
        "payload": {
            "signature": sig.signature.hex(),
            "authorization": {**msg, "nonce": nonce.hex()},
        },
    }
    parsed = x402_server._parse_payment_signature(base64.b64encode(json.dumps(payload).encode()).decode())
    assert parsed is not None, "parser returned None on valid base64 x402 envelope"
    auth = parsed["payload"]["authorization"]
    assert auth["from"].lower() == addr.lower()
    assert auth["to"].lower() == x402_server.PAYEE_EOA.lower()
    assert auth["value"] == x402_server.PRICE_USDC


def test_parse_payment_signature_rejects_invalid_hex_and_v():
    bad_payload = {
        "payload": {
            "signature": "0x" + "ab" * 65,
            "authorization": {
                "from": "0x" + "11" * 20,
                "to": x402_server.PAYEE_EOA,
                "value": x402_server.PRICE_USDC,
                "validAfter": 0,
                "validBefore": 9999999999,
                "nonce": "0x" + "22" * 32,
            },
        }
    }
    assert x402_server._parse_payment_signature(json.dumps(bad_payload)) is None
