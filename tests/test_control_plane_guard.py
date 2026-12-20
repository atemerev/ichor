"""Tests for host control-plane isolation against sandboxed minds."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import freehand_daemon as fd
import sandbox


def test_reload_requested_in_ro_state_files() -> None:
    for name in ("PAUSED", "PEERS_PAUSED", "PEERS_DISABLED", "TRAINING_PAUSED", "RELOAD_REQUESTED"):
        assert name in sandbox._RO_STATE_FILES


def test_exec_bash_guard_blocks_control_cli_and_chained_help() -> None:
    assert fd._touches_control_flag_for_write("ichor pause")
    assert fd._touches_control_flag_for_write("cd /opt/llms/autonoma && ichor pause --help 2>&1 | head -10; ichor pause 2>&1 | tail -5")
    assert fd._touches_control_flag_for_write("ichor resume")
    assert fd._touches_control_flag_for_write("ichor approve 12")
    assert fd._touches_control_flag_for_write("ichor reject 12")
    assert fd._touches_control_flag_for_write("ichor rollback")
    assert fd._touches_control_flag_for_write("touch /opt/llms/autonoma/state/PAUSED")
    assert fd._touches_control_flag_for_write("touch state/PEERS_DISABLED")
    assert fd._touches_control_flag_for_write("echo 1 > state/RELOAD_REQUESTED")
    assert fd._touches_control_flag_for_write("python3 -c 'open(\"state/PAUSED\", \"w\").write(\"x\")'")


def test_exec_bash_guard_allows_readonly_inspection_and_help() -> None:
    assert not fd._touches_control_flag_for_write("ichor pause --help")
    assert not fd._touches_control_flag_for_write("ls -la state/PAUSED")
    assert not fd._touches_control_flag_for_write("test -f state/TRAINING_PAUSED && echo paused")
    assert not fd._touches_control_flag_for_write("ichor status")


def test_training_pause_blocks_rollouts_and_queued_jobs(tmp_path, monkeypatch) -> None:
    """December 8. The pause must work even with an empty conversation."""
    flag = tmp_path / "TRAINING_PAUSED"
    request = tmp_path / "train_request.json"
    monkeypatch.setattr(fd, "TRAINING_PAUSED_FLAG", flag)
    monkeypatch.setattr(fd, "TRAIN_REQUEST_FILE", request)

    def unexpected_launch(*args, **kwargs):
        raise AssertionError("A paused request reached the launcher")

    monkeypatch.setattr(fd, "run_sandboxed_bash", unexpected_launch)
    monkeypatch.setattr(fd.subprocess, "Popen", unexpected_launch)
    flag.touch()
    for script in ("training/expert_iter.py", "self_train.py"):
        result = fd._exec_bash({"command": f"python3 {script}"}, approved=set())
        assert result.startswith("[PAUSED]")

    request.write_text('{"dataset": "training/datasets/example.jsonl"}', encoding="utf-8")
    response = fd._dispatch_train_request()
    assert response and response.startswith("[TRAIN_DISPATCH_PAUSED]")
    flag.unlink()
    assert fd._dispatch_train_request() is None


def test_cli_blocks_principal_commands_in_sandbox() -> None:
    env = dict(os.environ, AUTONOMA_IN_SANDBOX="1")
    for sub in (["pause"], ["resume"], ["rollback"], ["approve", "999999"], ["reject", "999999"], ["send", "spoof"]):
        res = subprocess.run(
            [sys.executable, str(ROOT / "cli.py"), *sub],
            env=env,
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert res.returncode != 0, f"Expected sandboxed `ichor {' '.join(sub)}` to fail"
        assert "BLOCKED" in (res.stderr + res.stdout), f"Missing BLOCKED message for {sub}: {res.stderr}"
