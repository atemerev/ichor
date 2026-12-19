"""Version-proof EIP-712 hashing helpers (no dependence on eth-account's
encode_typed_data API, which changed across 0.13.x releases)."""
from __future__ import annotations

from eth_abi import encode as abi_encode
from eth_utils import keccak, to_checksum_address

EIP712_DOMAIN_TYPE = [
    {"name": "name", "type": "string"},
    {"name": "version", "type": "string"},
    {"name": "chainId", "type": "uint256"},
    {"name": "verifyingContract", "type": "address"},
]


def _encode_value(t: str, v):
    if t == "string":
        return abi_encode(["bytes32"], [keccak(text=str(v))])
    if t == "address":
        return abi_encode(["address"], [bytes.fromhex(str(v).removeprefix("0x"))])
    if t == "uint256":
        return abi_encode(["uint256"], [int(v)])
    if t == "bytes32":
        if isinstance(v, str):
            v = bytes.fromhex(v.removeprefix("0x"))
        elif not isinstance(v, bytes):
            v = bytes(v)
        if len(v) != 32:
            v = v.ljust(32, b"\x00")[:32]
        return abi_encode(["bytes32"], [v])
    if t == "bool":
        return abi_encode(["bool"], [bool(v)])
    raise ValueError(f"unsupported EIP-712 type: {t}")


def type_hash(types: dict, primary_type: str) -> bytes:
    """EIP-712 typeHash: keccak256(encodeType(primary_type))."""
    seen: set[str] = set()

    def visit(t: str):
        if t in seen:
            return
        seen.add(t)
        for field in types[t]:
            base = field["type"].split("[")[0]
            if base in types:
                visit(base)

    visit(primary_type)
    order = [primary_type] + sorted(t for t in seen if t != primary_type)
    joined = "".join(
        f"{t}({','.join(f['type'] + ' ' + f['name'] for f in types[t])})" for t in order
    )
    return keccak(text=joined)


# Canonical EIP-712 domain typehash for
# EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)
DOMAIN_TYPEHASH = keccak(text="EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)")


def domain_separator(domain: dict) -> bytes:
    return keccak(b"".join([
        DOMAIN_TYPEHASH,
        _encode_value("string", domain["name"]),
        _encode_value("string", domain["version"]),
        _encode_value("uint256", domain["chainId"]),
        _encode_value("address", domain["verifyingContract"]),
    ]))


def struct_hash(types: dict, primary_type: str, message: dict) -> bytes:
    fields = types[primary_type]
    head_tail = b""
    for f in fields:
        head_tail += _encode_value(f["type"], message[f["name"]])
    return keccak(b"".join([type_hash(types, primary_type), head_tail]))


def eip712_digest(domain: dict, types: dict, primary_type: str, message: dict) -> bytes:
    ds = domain_separator(domain)
    sh = struct_hash(types, primary_type, message)
    return keccak(b"\x19\x01" + ds + sh)


RECEIVE_WITH_AUTHORIZATION_TYPES = {
    "ReceiveWithAuthorization": [
        {"name": "from", "type": "address"},
        {"name": "to", "type": "address"},
        {"name": "value", "type": "uint256"},
        {"name": "validAfter", "type": "uint256"},
        {"name": "validBefore", "type": "uint256"},
        {"name": "nonce", "type": "bytes32"},
    ]
}


def usdc_domain(chain_id: int, usdc_address: str, name: str = "USDC", version: str = "2") -> dict:
    return {"name": name, "version": version, "chainId": chain_id,
            "verifyingContract": to_checksum_address(usdc_address)}
