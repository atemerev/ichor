#!/usr/bin/env python3
"""
Immutable Watchdog & Safe-RSI Rollback Supervisor for AUTONOMA.

Responsibilities:
- Launches `agent_daemon.py` as a managed subprocess.
- Handles exit code 42 (clean hot-reload requested by `propose_self_upgrade`).
- If `agent_daemon.py` crashes abnormally within `BOOT_HEALTH_GRACE_SEC` (25s) of a self-upgrade,
  automatically runs `git reset --hard <last_known_good_commit>`, appends the crash autopsy to
  `memory/LESSONS.md`, and queues a system message in the agent's inbox so the agent learns from
  the failed RSI attempt without ever bricking itself!
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from config import (
    BOOT_HEALTH_GRACE_SEC,
    LKG_TAG_FILE,
    LOGS_DIR,
    MEMORY_DIR,
    RELOAD_FLAG,
    ROOT_DIR,
    ensure_dirs,
)
from memory import MemoryStore

PYTHON = "/opt/llms/qwen4-venv/bin/python"
STOP = False
CHILD: subprocess.Popen | None = None


def _sig_handler(_signum, _frame):
    global STOP
    STOP = True
    if CHILD and CHILD.poll() is None:
        CHILD.terminate()


signal.signal(signal.SIGTERM, _sig_handler)
signal.signal(signal.SIGINT, _sig_handler)


def rollback_to_lkg(reason: str) -> None:
    if not LKG_TAG_FILE.exists():
        print(f"[SUPERVISOR] Rollback requested ({reason}) but no LKG commit recorded.", flush=True)
        return
    lkg = LKG_TAG_FILE.read_text().strip()
    if not lkg:
        return
    print(f"[SUPERVISOR] AUTO-ROLLBACK to last-known-good commit {lkg}! Reason: {reason}", flush=True)
    subprocess.run(["git", "reset", "--hard", lkg], cwd=str(ROOT_DIR), check=False)
    lesson = (
        f"\n## {datetime.now(timezone.utc).isoformat()} — RSI Auto-Rollback to `{lkg}`\n"
        f"A self-upgrade crashed during boot grace window and was automatically rolled back.\n"
        f"```\n{reason[:1500]}\n```\n"
    )
    with (MEMORY_DIR / "LESSONS.md").open("a", encoding="utf-8") as f:
        f.write(lesson)
    try:
        from affect import AffectEngine

        AffectEngine().on_rollback_trauma()
        store = MemoryStore()
        store.add_inbox(
            f"[SYSTEM AUTO-ROLLBACK] Your recent self-upgrade crashed on boot and was rolled back to `{lkg}`. "
            f"Inspect `memory/LESSONS.md` for the traceback and diagnose why before trying again.",
            sender="supervisor",
            priority=1.2,
        )
    except Exception:
        pass


def main() -> None:
    global CHILD
    ensure_dirs()
    recently_upgraded = False
    daemon_log = LOGS_DIR / "daemon_stdout.log"

    print("[SUPERVISOR] AUTONOMA supervisor starting...", flush=True)
    while not STOP:
        if RELOAD_FLAG.exists():
            recently_upgraded = True
            RELOAD_FLAG.unlink(missing_ok=True)

        t_start = time.time()
        harness_mode = os.environ.get("AUTONOMA_HARNESS", "freehand").strip().lower()
        daemon_script = "agent_daemon.py" if harness_mode == "legacy" else "freehand_daemon.py"
        with daemon_log.open("a", encoding="utf-8") as log_f:
            log_f.write(f"\n--- [SUPERVISOR LAUNCH ({harness_mode}:{daemon_script}) {datetime.now(timezone.utc).isoformat()}] ---\n")
            log_f.flush()
            CHILD = subprocess.Popen(
                [PYTHON, "-u", str(ROOT_DIR / daemon_script)],
                cwd=str(ROOT_DIR),
                stdout=log_f,
                stderr=subprocess.STDOUT,
            )
            rc = CHILD.wait()

        uptime = time.time() - t_start
        if STOP:
            break

        if rc == 42:
            print(f"[SUPERVISOR] Clean RSI hot-reload signal (uptime={uptime:.1f}s). Restarting immediately...", flush=True)
            recently_upgraded = True
            continue

        if rc != 0:
            tail = daemon_log.read_text(errors="ignore")[-1500:]
            print(f"[SUPERVISOR] Daemon exited with code {rc} after {uptime:.1f}s.", flush=True)
            if recently_upgraded and uptime < BOOT_HEALTH_GRACE_SEC:
                rollback_to_lkg(f"exit_code={rc}, uptime={uptime:.1f}s\n{tail}")
                recently_upgraded = False
            time.sleep(5.0)
        else:
            recently_upgraded = False
            time.sleep(3.0)

    print("[SUPERVISOR] Exiting cleanly.", flush=True)


if __name__ == "__main__":
    main()
