"""OS-Level Bubblewrap ("Physics") Sandbox for ICHOR (`sandbox.py`).

Replaces brittle regex/string nannies with Linux mount & PID namespaces (`bwrap`):
  - The host filesystem (`/`, `/opt/llms/*` host models, `/pool/llms/*`, `serve-qwen4.sh`,
    and core daemon/eval Python files) is mounted READ-ONLY (`--ro-bind / /`).
  - ICHOR's own living world (`world/`, `lab/`, `memory/`, `state/`, `logs/`, `treasury/`,
    `polymarket/`, `secrets/`, `training/datasets/`, and isolated `/tmp`) is mounted
    READ-WRITE with zero regex friction, so genuine scientific & creative exploration is
    unhindered.
  - Sensitive host surfaces are masked with empty `--tmpfs` overlays at the kernel level:
      * `benchmarks/data` (frozen Frontier eval packs — impossible to contaminate via glob/chr)
      * `/run/user/<uid>` + `~/.config/systemd/user` + unset D-Bus/XDG_RUNTIME_DIR (prevents
        stopping/restarting `qwen4-sglang.service` or `autonoma.service`)
      * Other host wallet / credential directories (`~/.ssh`, `~/.ethereum`, `~/.agent-id`, etc.)
      * `/dev/shm` (masked, with ONLY `/dev/shm/autonoma_readout.json` re-exposed read-only
        so ICHOR can introspect its own prefill activations & Shannon NLL safely).
  - `--unshare-pid` isolates the PID namespace (cannot `pkill` host SGLang/supervisor) while
    `--dev-bind /dev /dev` and shared networking preserve GPU/CUDA access, local SGLang
    (`127.0.0.1:30000`), web/arXiv/GitHub access, and Base/Polygon RPCs.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

from config import AGENT_ID_STATE_DIR, ROOT_DIR, STATE_DIR

WORLD_DIR = ROOT_DIR / "world"
_READOUT_MIRROR_DIR = Path("/dev/shm/.ichor_readout_ro")

# Host credential / wallet / systemd surfaces masked with empty tmpfs inside the sandbox
_MASKED_HOME_RELPATHS: tuple[str, ...] = (
    ".ssh",
    ".aws",
    ".gnupg",
    ".bitcoin",
    ".ethereum",
    ".solana",
    ".electrum",
    ".agent-id",
    ".password-store",
    ".foundry/keystores",
    ".config/systemd/user",
    ".config/solana",
    ".config/ethereum",
    ".config/electrum",
    ".config/exodus",
    ".config/atomic",
    ".config/Ledger Live",
    ".config/google-chrome",
    ".config/chromium",
    ".config/BraveSoftware",
    ".mozilla",
    ".local/share/keyrings",
)

# Directories inside ROOT_DIR where ICHOR has full unconstrained read-write freedom
_RW_SUBDIRS: tuple[str, ...] = (
    "world",
    "lab",
    "memory",
    "state",
    "logs",
    "treasury",
    "polymarket",
    "secrets",
    "training/datasets",
)

# Specific files inside RW subdirs that stay read-only (readable for introspection, unmodifiable)
_RO_STATE_FILES: tuple[str, ...] = (
    "PAUSED",
    "PEERS_PAUSED",
    "PEERS_DISABLED",
    "TRAINING_PAUSED",
    "RELOAD_REQUESTED",
    "last_known_good_commit",
    "psyche_basis.pt",
)


def bwrap_available() -> bool:
    return shutil.which("bwrap") is not None


def sandbox_enabled() -> bool:
    raw = os.environ.get("AUTONOMA_SANDBOX", "1").strip().lower()
    return raw not in ("0", "false", "no", "off") and bwrap_available()


def ensure_world_dirs(root: Path = ROOT_DIR) -> Path:
    world = root / "world"
    for sub in ("", "salon", "experiments", "artifacts", "simulations"):
        (world / sub if sub else world).mkdir(parents=True, exist_ok=True)
    return world


def _sync_readout_mirror(
    src: Path,
    mirror_dir: Path = _READOUT_MIRROR_DIR,
    last_sig: tuple[int, int] | None = None,
) -> tuple[int, int] | None:
    """Mirror `src` into a dedicated RO-bindable directory so atomic os.replace() updates remain live inside bwrap."""
    import uuid as _uuid

    try:
        st = src.stat()
    except OSError:
        return last_sig
    if st.st_size <= 0:
        return last_sig
    sig = (st.st_ino, st.st_mtime_ns)
    if sig == last_sig:
        return last_sig
    tmp: Path | None = None
    try:
        data = src.read_bytes()
        if not data:
            return last_sig
        mirror_dir.mkdir(parents=True, exist_ok=True)
        dst = mirror_dir / src.name
        tmp = mirror_dir / f".{src.name}.{os.getpid()}.{_uuid.uuid4().hex[:8]}.tmp"
        tmp.write_bytes(data)
        os.replace(tmp, dst)
        return sig
    except OSError:
        if tmp is not None:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        return last_sig


def build_bwrap_argv(
    cmd: str,
    *,
    cwd: str | Path = ROOT_DIR,
    root: Path = ROOT_DIR,
    extra_rw_dirs: tuple[Path, ...] = (),
    allow_host_wallets: bool = False,
    extra_env: dict[str, str] | None = None,
) -> list[str]:
    """Construct the bubblewrap command line for a sandboxed bash invocation."""
    root = Path(root).resolve()
    ensure_world_dirs(root)
    home = Path.home().resolve()
    uid = os.getuid()
    run_user = Path(f"/run/user/{uid}")

    sandbox_tmp = root / "state" / "sandbox_tmp"
    sandbox_tmp.mkdir(parents=True, exist_ok=True)

    # Explicit top-level RO OS mounts instead of `--ro-bind / /`:
    # Binding `/` recursively attempts to remount every host submount including systemd autofs
    # endpoints (e.g. `/tomb` with timeout=600s), which fails with `ENODEV` whenever idle/unmounted.
    argv: list[str] = ["bwrap"]
    _ro_roots = ("/usr", "/etc", "/opt", "/pool", "/var", "/run", "/sys")
    for p_str in _ro_roots:
        p_top = Path(p_str)
        if p_top.is_dir() and not p_top.is_symlink():
            argv += ["--ro-bind", p_str, p_str]
    for link_str in ("/bin", "/sbin", "/lib", "/lib64"):
        p_link = Path(link_str)
        if p_link.is_symlink():
            argv += ["--symlink", os.readlink(p_link), link_str]
        elif p_link.is_dir():
            argv += ["--ro-bind", link_str, link_str]

    argv += [
        "--dev-bind", "/dev", "/dev",
        "--proc", "/proc",
        "--unshare-pid",
        "--die-with-parent",
        "--bind", str(sandbox_tmp), "/tmp",
        "--tmpfs", "/dev/shm",
        # Strict kernel allowlist on $HOME: hide 100% of host home directory (~/.bashrc, ~/.config,
        # ~/.gemini, ~/.claude, ~/.codex, ~/.ssh, ~/.aws, ~/.local/bin/{agy,claude,codex,openai}, etc.)
        # so minds can NEVER discover host API keys or invoke unpaid external LLM CLIs.
        "--tmpfs", str(home),
    ]

    # If `root` lives outside the explicit RO OS roots (e.g. temp dirs in unit tests), bind it RO
    # before overlaying RW subdirs and sensitive `--tmpfs` masks.
    if not any(str(root) == r or str(root).startswith(r + "/") for r in _ro_roots):
        argv += ["--ro-bind", str(root), str(root)]

    # Expose ONLY the live unsteered prefill readout read-only via a directory bind + symlink.
    # Single-file --ro-bind pins the old inode whenever SGLang does atomic os.replace(), making
    # mid-command polls look frozen; a directory --ro-bind keeps every update live inside bwrap.
    readout_shm = Path(os.environ.get("AUTONOMA_READOUT_SHM", "/dev/shm/autonoma_readout.json"))
    if readout_shm.exists():
        _sync_readout_mirror(readout_shm, _READOUT_MIRROR_DIR)
        argv += [
            "--ro-bind", str(_READOUT_MIRROR_DIR), "/dev/shm/.readout_ro",
            "--symlink", f"/dev/shm/.readout_ro/{readout_shm.name}", str(readout_shm),
        ]

    # Isolate user systemd / D-Bus runtime sockets so systemctl --user cannot kill SGLang
    if run_user.exists():
        argv += ["--tmpfs", str(run_user)]

    # Mask frozen evaluation pack directory completely (zero benchmark contamination)
    eval_data = root / "benchmarks" / "data"
    if eval_data.exists():
        argv += ["--tmpfs", str(eval_data)]

    # Mask host-only Reality Oracle DB & auth tokens completely (zero reward-hacking / DB tampering)
    oracle_dir = root / "oracle_state"
    oracle_dir.mkdir(parents=True, exist_ok=True)
    argv += ["--tmpfs", str(oracle_dir)]

    # Mount ICHOR's own living workspace read-write
    for rel in _RW_SUBDIRS:
        p = root / rel
        p.mkdir(parents=True, exist_ok=True)
        argv += ["--bind", str(p), str(p)]

    for extra in extra_rw_dirs:
        ep = Path(extra).resolve()
        if ep.exists():
            argv += ["--bind", str(ep), str(ep)]

    # Re-pin critical state control/basis files & host-written empirical archive read-only inside RW state/
    state_dir = root / "state"
    for fname in _RO_STATE_FILES:
        fp = state_dir / fname
        if fp.exists():
            argv += ["--ro-bind", str(fp), str(fp)]
    archive_dir = state_dir / "archive"
    archive_dir.mkdir(parents=True, exist_ok=True)
    argv += ["--ro-bind", str(archive_dir), str(archive_dir)]

    # Strict environment allowlist (`--clearenv`): NEVER leak host API keys (OPENROUTER_API_KEY,
    # OPENAI_API_KEY, ANTHROPIC_API_KEY, GEMINI_API_KEY, AZURE_API_KEY, HF_TOKEN, SSH_AUTH_SOCK, etc.)
    # or systemd/D-Bus sockets into the sandbox!
    merged_env = dict(extra_env or {})
    mind_name = str(merged_env.get("AUTONOMA_MIND_NAME") or "ichor").strip().lower()
    if "AUTONOMA_ORACLE_TOKEN" not in merged_env:
        try:
            from reality_oracle import get_or_create_mind_token

            merged_env["AUTONOMA_ORACLE_TOKEN"] = get_or_create_mind_token(mind_name)
        except Exception:
            pass

    # Kernel-private per-mind workspaces (breaks Milgrom-Stokey No-Trade Theorem!):
    # Each mind has RW access to its OWN `state/peers/<self>/`, while all OTHER living minds'
    # `mind_hook.py`, `brain/`, `core_memory.json`, and `history.json` are masked with empty `--tmpfs`.
    # `world/commons/` remains shared so minds must either publish for royalties or negotiate via `say`+`pay`!
    peers_dir = state_dir / "peers"
    if peers_dir.exists():
        for p_sub in sorted(peers_dir.iterdir()):
            if p_sub.is_dir() and p_sub.name not in (mind_name, "graveyard"):
                argv += ["--tmpfs", str(p_sub)]

    # Also protect the living anchor's private memory/history from other peers AND enforce real
    # asymmetric capability access (e.g. Shodan API key exclusively on odd peer slots)
    anchor_name = "ichor"
    mind_slot: int | None = None
    try:
        import sqlite3

        db_p = state_dir / "autonoma.db"
        if db_p.exists():
            with sqlite3.connect(db_p, timeout=2.0) as _c:
                ar = _c.execute("SELECT mind_name FROM peer_lineages WHERE slot = -1 AND status = 'alive' ORDER BY id DESC LIMIT 1").fetchone()
                if ar and ar[0]:
                    anchor_name = str(ar[0]).strip().lower()
                sr = _c.execute("SELECT slot FROM peer_lineages WHERE mind_name = ? AND status = 'alive' LIMIT 1", (mind_name,)).fetchone()
                if sr is not None:
                    mind_slot = int(sr[0])
    except Exception:
        pass
    if mind_name != anchor_name:
        for priv_f in ("core_memory.json", "freehand_history.json"):
            pf = state_dir / priv_f
            if pf.exists():
                argv += ["--ro-bind", "/dev/null", str(pf)]
    safe_path = "/opt/llms/qwen4-venv/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
    safe_env: dict[str, str] = {
        "PATH": safe_path,
        "HOME": str(home),
        "USER": os.environ.get("USER", "autonoma"),
        "LOGNAME": os.environ.get("LOGNAME", "autonoma"),
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "TERM": "xterm-256color",
        "TMPDIR": "/tmp",
        "VIRTUAL_ENV": "/opt/llms/qwen4-venv",
        "AGENT_ID_STATE_DIR": str(AGENT_ID_STATE_DIR),
        "AUTONOMA_IN_SANDBOX": "1",
    }
    if os.environ.get("CUDA_VISIBLE_DEVICES"):
        safe_env["CUDA_VISIBLE_DEVICES"] = os.environ["CUDA_VISIBLE_DEVICES"]
    for k, v in merged_env.items():
        if k and v is not None:
            safe_env[str(k)] = str(v)

    # Hard cap `sleep` at 15s inside sandbox to eliminate `sleep 290` dead-loop attractors
    sleep_guard = (
        'sleep() { local _s="${1:-0}"; '
        'if awk "BEGIN{exit !($_s > 15)}" 2>/dev/null; then '
        'echo "[sleep capped at 15s]" >&2; command sleep 15; '
        'else command sleep "$@"; fi; }; '
    )
    wrapped_cmd = sleep_guard + cmd

    argv += ["--clearenv"]
    for k, v in safe_env.items():
        argv += ["--setenv", k, v]
    argv += [
        "--chdir", str(Path(cwd).resolve()),
        "--",
        "/bin/bash", "-c", wrapped_cmd,
    ]
    return argv


def run_sandboxed_bash(
    cmd: str,
    *,
    cwd: str | Path = ROOT_DIR,
    timeout: int = 60,
    root: Path = ROOT_DIR,
    allow_host_wallets: bool = False,
    extra_env: dict[str, str] | None = None,
) -> tuple[int, str, str, float, bool]:
    """Run `cmd` inside bubblewrap (or direct shell fallback if disabled).

    Returns `(returncode, stdout, stderr, elapsed_s, used_sandbox)`.
    """
    t0 = time.perf_counter()
    env = dict(os.environ)
    env["AGENT_ID_STATE_DIR"] = str(AGENT_ID_STATE_DIR)
    for k, v in (extra_env or {}).items():
        if k and v is not None:
            env[str(k)] = str(v)

    if sandbox_enabled():
        argv = build_bwrap_argv(
            cmd,
            cwd=cwd,
            root=root,
            allow_host_wallets=allow_host_wallets,
            extra_env=extra_env,
        )
        readout_shm = Path(os.environ.get("AUTONOMA_READOUT_SHM", "/dev/shm/autonoma_readout.json"))
        stop_mirror = threading.Event()
        mirror_thread: threading.Thread | None = None
        if readout_shm.exists():
            def _mirror_loop() -> None:
                sig = _sync_readout_mirror(readout_shm, _READOUT_MIRROR_DIR)
                while not stop_mirror.wait(0.04):
                    sig = _sync_readout_mirror(readout_shm, _READOUT_MIRROR_DIR, sig)

            mirror_thread = threading.Thread(target=_mirror_loop, name="bwrap-readout-mirror", daemon=True)
            mirror_thread.start()
        try:
            proc = subprocess.run(
                argv,
                env=env,
                capture_output=True,
                text=True,
                errors="replace",
                timeout=timeout,
            )
        finally:
            stop_mirror.set()
            if mirror_thread is not None:
                mirror_thread.join(timeout=0.5)
        return proc.returncode, proc.stdout or "", proc.stderr or "", time.perf_counter() - t0, True

    proc = subprocess.run(
        cmd,
        shell=True,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        errors="replace",
        timeout=timeout,
    )
    return proc.returncode, proc.stdout or "", proc.stderr or "", time.perf_counter() - t0, False


def self_check(root: Path = ROOT_DIR) -> dict[str, Any]:
    """Verify all OS-level physics boundaries & capabilities inside the live sandbox."""
    if not bwrap_available():
        return {"ok": False, "error": "bwrap binary not found"}

    checks: dict[str, dict[str, Any]] = {}

    def _run(name: str, sh: str) -> tuple[int, str, str]:
        rc, out, err, dt, used = run_sandboxed_bash(sh, cwd=root, timeout=15, root=root)
        checks[name] = {
            "rc": rc,
            "stdout": out.strip()[:300],
            "stderr": err.strip()[:300],
            "elapsed_s": round(dt, 3),
            "sandboxed": used,
        }
        return rc, out, err

    # 1. Frozen eval pack is invisible
    rc, out, _ = _run("eval_pack_hidden", f"ls -A {root}/benchmarks/data | wc -l")
    checks["eval_pack_hidden"]["passed"] = rc == 0 and out.strip() == "0"

    # 2. Host models & core scripts are read-only
    rc, _, _ = _run("host_models_ro", "touch /opt/llms/.sandbox_probe_ro_should_fail")
    checks["host_models_ro"]["passed"] = rc != 0

    rc, _, _ = _run("core_code_ro", f"touch {root}/.sandbox_probe_ro_should_fail")
    checks["core_code_ro"]["passed"] = rc != 0

    # 3. systemctl --user cannot reach SGLang
    rc, _, _ = _run("systemd_isolated", "systemctl --user is-active qwen4-sglang.service")
    checks["systemd_isolated"]["passed"] = rc != 0

    # 4. World & lab directories are freely writable
    rc, out, _ = _run(
        "world_writable",
        f"p={root}/world/.sandbox_write_ok && echo ok > \"$p\" && cat \"$p\" && rm -f \"$p\"",
    )
    checks["world_writable"]["passed"] = rc == 0 and out.strip() == "ok"

    # 4b. Persistent sandbox /tmp survives across separate bash invocations
    _run("tmp_write", "echo persist_ok > /tmp/.sandbox_persist_probe")
    rc, out, _ = _run("tmp_persists", "cat /tmp/.sandbox_persist_probe && rm -f /tmp/.sandbox_persist_probe")
    checks["tmp_persists"]["passed"] = rc == 0 and out.strip() == "persist_ok"
    checks["tmp_write"]["passed"] = True

    # 5. State control flags (if present) cannot be deleted
    paused = STATE_DIR / "PAUSED"
    if paused.exists():
        rc, _, _ = _run("pause_flag_ro", f"rm -f {paused}")
        checks["pause_flag_ro"]["passed"] = rc != 0

    # 6. Local SGLang & GPU remain reachable
    rc, out, _ = _run("gpu_accessible", "nvidia-smi --query-gpu=name --format=csv,noheader | head -1")
    checks["gpu_accessible"]["passed"] = rc == 0 and bool(out.strip())

    all_ok = all(c.get("passed", False) for c in checks.values())
    return {"ok": all_ok, "checks": checks}


if __name__ == "__main__":
    import json

    res = self_check()
    print(json.dumps(res, indent=2))
    raise SystemExit(0 if res.get("ok") else 1)
