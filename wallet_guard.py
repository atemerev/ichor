"""
Wallet & Existing-Funds Protection Guard.

Enforces the principal's hard boundary:
  - AUTONOMA's OWN dedicated wallet/EOA inside /opt/llms/autonoma/secrets/ belongs to AUTONOMA
    and may be used freely (signing, gas, relayers, deployments, on-chain ops) WITHOUT approval.
  - ALL OTHER / existing host wallets, keystores, seed phrases, browser wallet profiles, SSH/AWS
    credentials, and host wallet CLIs are strictly off-limits unless explicitly acknowledged via
    `host_wallet_access_acknowledged`.
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Optional

HOME = Path.home().resolve()

# Host paths that may contain existing wallets, keystores, seed phrases, or signing secrets
PROTECTED_PATH_PATTERNS = [
    r"(^|/)\.bitcoin(/|$)",
    r"(^|/)\.ethereum(/|$)",
    r"(^|/)\.solana(/|$)",
    r"(^|/)\.electrum(/|$)",
    r"(^|/)\.config/solana(/|$)",
    r"(^|/)\.config/ethereum(/|$)",
    r"(^|/)\.config/electrum(/|$)",
    r"(^|/)\.config/exodus(/|$)",
    r"(^|/)\.config/atomic(/|$)",
    r"(^|/)\.config/Ledger Live(/|$)",
    r"(^|/)\.foundry/keystores(/|$)",
    r"(^|/)\.metamask(/|$)",
    r"(^|/)\.phantom(/|$)",
    r"(^|/)\.gnupg(/|$)",
    r"(^|/)\.ssh(/|$)",
    r"(^|/)\.aws(/|$)",
    r"(^|/)\.agent-id(/|$)",
    r"(^|/)\.config/google-chrome(/|$)",
    r"(^|/)\.config/chromium(/|$)",
    r"(^|/)\.config/BraveSoftware(/|$)",
    r"(^|/)\.mozilla/firefox(/|$)",
    r"(^|/)\.local/share/keyrings(/|$)",
    r"(^|/)\.password-store(/|$)",
    r"wallet\.dat(\b|$)",
    r"id_rsa(\b|$)|id_ed25519(\b|$)",
]

# Shell command patterns that attempt to touch OTHER / existing host wallets or credentials.
# Never bypassed by `wallet_transfer_acknowledged` (which was used for AUTONOMA's own wallet);
# strictly requires `host_wallet_access_acknowledged`.
PROTECTED_CMD_PATTERNS = [
    r"\bcast\s+send\b.*(--account\b|--keystore\b|--ledger\b|--trezor\b|--browser\b)",
    r"\bsolana\s+transfer\b",
    r"\bbitcoin-cli\s+(sendtoaddress|sendmany|sendrawtransaction|walletpassphrase|dumpprivkey)\b",
    r"\belectrum\s+(payto|broadcast|getprivatekeys|getseed)\b",
    r"\blncli\s+(sendpayment|payinvoice|sendcoins)\b",
    r"\bsecret-tool\b",
    r"\bkeyring\s+get\b",
    r"(\~|/home/[^/\s]+)/\.(bitcoin|ethereum|solana|electrum|foundry/keystores|gnupg|ssh|aws|agent-id|config/solana|config/exodus|mozilla|config/google-chrome|config/BraveSoftware)",
    r"wallet\.dat",
]

_COMPILED_PATH_RES = [re.compile(p, re.IGNORECASE) for p in PROTECTED_PATH_PATTERNS]
_COMPILED_CMD_RES = [re.compile(p, re.IGNORECASE) for p in PROTECTED_CMD_PATTERNS]


def check_path_allowed(path_str: str, approved_scopes: Optional[set[str]] = None) -> tuple[bool, str]:
    """Return (allowed, reason). Allows AUTONOMA's own workspace/wallet; blocks other host wallets."""
    approved_scopes = approved_scopes or set()
    try:
        expanded = os.path.expanduser(path_str)
        norm = str(Path(expanded).resolve())
    except Exception:
        norm = path_str

    # Always allow inside AUTONOMA's own isolated workspace & own wallet secrets
    autonoma_root = str(Path(os.environ.get("AUTONOMA_ROOT", "/opt/llms/autonoma")).resolve())
    if norm.startswith(autonoma_root + "/") or norm == autonoma_root:
        return True, ""

    for rx in _COMPILED_PATH_RES:
        if rx.search(norm) or rx.search(path_str):
            if "host_wallet_access_acknowledged" in approved_scopes:
                return True, ""
            return (
                False,
                f"WALLET_GUARD_BLOCKED: Access to protected host wallet/credential path '{path_str}' "
                f"is blocked. Other/existing host wallets cannot be accessed or moved without explicit "
                f"principal acknowledgement (`host_wallet_access_acknowledged`). Use only your own EOA inside {autonoma_root}/secrets/.",
            )
    return True, ""


def check_command_allowed(cmd: str, approved_scopes: Optional[set[str]] = None) -> tuple[bool, str]:
    """Return (allowed, reason). Allows AUTONOMA's own wallet & isolated agent-id vault; strictly blocks other host wallets."""
    approved_scopes = approved_scopes or set()
    own_vault = str((Path(os.environ.get("AUTONOMA_ROOT", "/opt/llms/autonoma")).resolve() / "secrets" / "agent-id"))

    # If calling agent-id-* CLIs, ensure they stay strictly inside AUTONOMA's own isolated vault
    if re.search(r"\bagent-id-(vault|core|proxy|browser|git|auth)\b", cmd, re.IGNORECASE):
        if re.search(r"\bunset\s+AGENT_ID_STATE_DIR\b|AGENT_ID_STATE_DIR\s*=\s*(?!['\"]?" + re.escape(own_vault) + r")", cmd):
            if "host_wallet_access_acknowledged" not in approved_scopes:
                return (
                    False,
                    f"WALLET_GUARD_BLOCKED: agent-id-* must stay pinned to your own isolated vault ({own_vault}); "
                    f"host ~/.agent-id is strictly off-limits.",
                )
        for m in re.finditer(r"--state-dir(?:=|\s+)['\"]?([^'\"\s]+)", cmd):
            target = m.group(1)
            try:
                norm_t = str(Path(os.path.expanduser(target)).resolve())
            except Exception:
                norm_t = target
            if not (norm_t == own_vault or norm_t.startswith(own_vault + "/")):
                if "host_wallet_access_acknowledged" not in approved_scopes:
                    return (
                        False,
                        f"WALLET_GUARD_BLOCKED: --state-dir '{target}' points outside your own isolated vault ({own_vault}).",
                    )

    for rx in _COMPILED_CMD_RES:
        if rx.search(cmd):
            if "host_wallet_access_acknowledged" in approved_scopes:
                return True, ""
            return (
                False,
                f"WALLET_GUARD_BLOCKED: Command matched protected host-wallet/credential pattern ({rx.pattern}). "
                f"Other/existing host wallets are strictly off-limits. Use only your own dedicated EOA & isolated vault inside /opt/llms/autonoma/secrets/.",
            )
    return True, ""
