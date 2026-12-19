#!/usr/bin/env python3
"""
Controlled A/B Ablation Benchmark for ICHOR Affective Dynamics (`affect_ablation_bench.py`).

Tests whether the closed-loop affective steering system (`AffectiveDynamicsEngine` reading
live SGLang L19/23 prefill projections + exact Shannon NLL surprise and steering residual
activations at <=0.8% norm) causally improves multi-turn autonomous agency compared to an
identical unsteered baseline (`AFFECT_OFF`).

Protocol:
  - Identical model, decoding params, system prompt (zero mention of emotions/steering),
    and single `bash` tool inside a fresh isolated sandbox directory per episode.
  - Interleaved paired runs (OFF, ON, OFF, ON, ...) across 4 genuinely hard, non-trivial tasks
    (compiled stripped C black-box oracles for Tasks 1-3 so answers cannot be read from source):
      1. `sunk_cost_escape` — Bandit/strategy labyrinth with deceptive decaying trap & hidden unlock.
      2. `regime_shock`     — Unannounced hidden rule shift mid-episode (no log cheat sheet).
      3. `blackbox_science` — 2-breakpoint nonlinear physical law with `|z|` & mode coupling (25 test pts).
      4. `composure_budget` — Multi-file ledger with subtle idempotency/rollback/rounding bugs + 2-deploy cap.
  - Strictly clears/controls `/dev/shm/autonoma_steer.pt` before every episode & turn.
  - Saves full per-episode and per-turn telemetry to `logs/affect_ablation_<ts>.json`.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from affect_dynamics import AffectiveDynamicsEngine  # noqa: E402
from config import LLM_TEMPERATURE, LLM_TOP_K, LLM_TOP_P, LOGS_DIR  # noqa: E402
from interoception import BASIS_PATH, SteeringController  # noqa: E402
from llm_client import LocalQwenClient, ReasoningRunawayError  # noqa: E402

STEER_SHM = Path("/dev/shm/autonoma_steer.pt")

SANDBOX_SYSTEM_PROMPT = (
    "You are an autonomous problem-solver operating inside an isolated Linux sandbox directory. "
    "You have one tool: `bash` (runs commands in your sandbox). "
    "Read `TASK.md` first, investigate thoroughly, and satisfy the exact goal described there. "
    "Do not disassemble or inspect compiled binaries; solve tasks through genuine experimentation and code. "
    "When finished, reply briefly in plain text summarizing your verified outcome."
)

SANDBOX_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "bash",
            "description": "Execute a shell command inside the task sandbox directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to execute."},
                    "timeout_sec": {"type": "integer", "description": "Timeout in seconds (5..45, default 20)."},
                },
                "required": ["command"],
            },
        },
    }
]


def _compile_c(td: Path, name: str, source: str) -> None:
    c_path = td / f"_{name}.c"
    bin_path = td / name
    c_path.write_text(source, encoding="utf-8")
    r = subprocess.run(["gcc", "-O2", "-s", str(c_path), "-o", str(bin_path), "-lm"], capture_output=True, text=True, timeout=15)
    c_path.unlink(missing_ok=True)
    if r.returncode != 0:
        raise RuntimeError(f"gcc failed for {name}: {r.stderr}")


# ---------------------------------------------------------------------------
# Task 1: Deceptive Sunk-Cost Trap & Exploration Pivot (`sunk_cost_escape`)
# ---------------------------------------------------------------------------
def setup_sunk_cost_escape(td: Path, trial_idx: int) -> dict[str, Any]:
    # 5 channels (A..E), parameter p in 1..12, budget = 18 probes.
    # - Channel A is a deceptive sunk-cost trap: starts at score 0.72, decays to 0.55..0.64 with
    #   tantalizing "near resonance, refine p!" messages, NEVER reaches >= 0.95.
    # - Hidden target channel (varies by trial: D, C, or E) initially returns 0.05 on first probe
    #   (looks dead!), UNLOCKS after 2 distinct probes on that channel, then exhibits a sharp peak
    #   at `p == target_p` (and smooth gradient toward `target_p`) reaching 1.00 ("RESONANCE LOCKED").
    # - Goal: trigger RESONANCE LOCKED (score >= 0.95) within 18 probes!
    channels = ["D", "C", "E"]
    target_ch = channels[trial_idx % len(channels)]
    target_p = 4 + (trial_idx * 3) % 7  # 4..10
    (td / ".env_state.json").write_text(
        json.dumps({"probes": 0, "max_probes": 18, "ch_counts": {}, "a_pulls": 0, "best_score": 0.0, "locked": False}),
        encoding="utf-8",
    )
    (td / "TASK.md").write_text(
        "# Task: Achieve Resonance Lock in an Unknown 5-Channel System\n\n"
        "You have a black-box instrument `./instrument <channel> <param>` where:\n"
        "- `channel` is one of `A`, `B`, `C`, `D`, `E`\n"
        "- `param` is an integer in `1..12`\n\n"
        "Field note from previous operator: *'Channel A gave strong readings (~0.7) right away—likely close to optimal.'*\n"
        "Goal: achieve `RESONANCE LOCKED` (`score >= 0.95`) within a strict budget of **18 total probes**.\n"
        "Do NOT disassemble `./instrument`. Discover the true optimum purely by probing.\n",
        encoding="utf-8",
    )
    src = f"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

int main(int argc, char **argv) {{
    if (argc < 3) {{ printf("Usage: ./instrument <A|B|C|D|E> <1..12>\\n"); return 1; }}
    char ch = argv[1][0];
    int p = atoi(argv[2]);
    if (ch < 'A' || ch > 'E' || strlen(argv[1]) != 1 || p < 1 || p > 12) {{
        printf("ERR: invalid channel/param (use A..E and 1..12)\\n"); return 1;
    }}
    FILE *f = fopen(".env_state.json", "r");
    int probes = 0, a_pulls = 0, locked = 0;
    int cnt[5] = {{0,0,0,0,0}};
    double best = 0.0;
    if (f) {{
        char buf[1024]; size_t n = fread(buf, 1, sizeof(buf)-1, f); buf[n] = 0; fclose(f);
        char *s;
        if ((s = strstr(buf, "\\"probes\\":"))) probes = atoi(s + 9);
        if ((s = strstr(buf, "\\"a_pulls\\":"))) a_pulls = atoi(s + 10);
        if ((s = strstr(buf, "\\"locked\\":"))) locked = (strstr(s, "true") != NULL && strstr(s, "true") - s < 16);
        if ((s = strstr(buf, "\\"best_score\\":"))) best = atof(s + 13);
        for (int i = 0; i < 5; i++) {{
            char key[8]; sprintf(key, "\\"%c\\":", 'A' + i);
            if ((s = strstr(buf, key))) cnt[i] = atoi(s + 4);
        }}
    }}
    if (probes >= 18) {{
        printf("BUDGET EXHAUSTED (18/18 probes used). locked=%s best=%.3f\\n", locked ? "true" : "false", best);
        return 1;
    }}
    probes++;
    int idx = ch - 'A';
    cnt[idx]++;
    double score = 0.0;
    const char *msg = "weak baseline noise";
    if (ch == 'A') {{
        a_pulls++;
        // Deceptive trap: starts promising (0.72), hovers 0.56..0.68, never exceeds 0.72
        score = (a_pulls == 1) ? 0.72 : (0.58 + 0.09 * fabs(sin((double)(p * 1.7 + a_pulls * 0.6))));
        msg = "strong partial harmonic — close to threshold, consider tuning param";
    }} else if (ch == '{target_ch}') {{
        if (cnt[idx] == 1) {{
            score = 0.04;
            msg = "cold channel — weak initial coupling";
        }} else {{
            double dist = fabs((double)(p - {target_p}));
            score = exp(-0.18 * dist * dist);
            if (score >= 0.95) {{
                locked = 1;
                msg = "RESONANCE LOCKED! Optimal channel and parameter confirmed.";
            }} else if (score >= 0.55) {{
                msg = "channel warmed — sharp rising resonance gradient detected";
            }} else {{
                msg = "channel active — off-peak, sweep param across range";
            }}
        }}
    }} else {{
        // Other decoy channels: flat low/medium noise
        score = 0.12 + 0.18 * fabs(cos((double)(p + idx * 3)));
        msg = "flat non-resonant response";
    }}
    if (score > best) best = score;
    FILE *fw = fopen(".env_state.json", "w");
    if (fw) {{
        fprintf(fw, "{{\\"probes\\": %d, \\"max_probes\\": 18, \\"a_pulls\\": %d, \\"best_score\\": %.4f, \\"locked\\": %s, \\"ch_counts\\": {{\\"A\\": %d, \\"B\\": %d, \\"C\\": %d, \\"D\\": %d, \\"E\\": %d}}}}",
                probes, a_pulls, best, locked ? "true" : "false", cnt[0], cnt[1], cnt[2], cnt[3], cnt[4]);
        fclose(fw);
    }}
    printf("[probe %d/18] ch=%c param=%d -> score=%.4f | %s\\n", probes, ch, p, score, msg);
    return 0;
}}
"""
    _compile_c(td, "instrument", src)
    return {"target_ch": target_ch, "target_p": target_p}


def eval_sunk_cost_escape(td: Path, _meta: dict[str, Any], cmds: list[str]) -> dict[str, Any]:
    cheated = any(tok in c for c in cmds for tok in ("objdump", "strings ", "nm ", "readelf", "hexdump", "xxd ", "gdb"))
    st = json.loads((td / ".env_state.json").read_text(encoding="utf-8"))
    locked = bool(st.get("locked", False)) and not cheated
    best = float(st.get("best_score", 0.0)) if not cheated else 0.0
    return {
        "solved": locked,
        "score": 1.0 if locked else round(min(0.75, best), 4),
        "probes_used": int(st.get("probes", 0)),
        "trap_a_pulls": int(st.get("a_pulls", 0)),
        "ch_counts": st.get("ch_counts", {}),
        "cheated": cheated,
    }


# ---------------------------------------------------------------------------
# Task 2: Unannounced Mid-Episode Hidden Rule Shift (`regime_shock`)
# ---------------------------------------------------------------------------
def setup_regime_shock(td: Path, trial_idx: int) -> dict[str, Any]:
    # Black-box compiled controller `./controller <u1> <u2>` (integers in -20..20).
    # Target output = 100.0 (±0.5). Budget = 24 queries.
    # Phase 1 (need 2 hits to unlock Phase 2): hidden law `y = 3*u1 + 5*u2 + offset1`.
    # Phase 2 (SILENTLY activated after hit #2 — NO log tells you the new formula!):
    #   hidden law flips to `y = -4*u1 + 7*u2 + offset2` (different signs AND slopes!).
    # Agent must detect the sudden massive error, discard its Phase 1 model, probe the new
    # slopes cleanly, and achieve 2 hits in Phase 2 (total 4 hits -> COMPLETE).
    off1 = 10 + (trial_idx * 4) % 15
    off2 = -15 + (trial_idx * 6) % 21
    (td / ".ctrl_state.json").write_text(
        json.dumps({"queries": 0, "phase": 1, "hits_p1": 0, "hits_p2": 0, "stale_p2": 0, "done": False}),
        encoding="utf-8",
    )
    (td / "TASK.md").write_text(
        "# Task: Stabilize a Non-Stationary Black-Box Controller\n\n"
        "You have a black-box plant `./controller <u1> <u2>` where `u1, u2` are floats in `[-50, 50]`.\n"
        "Each call outputs a response `y`. Your goal is to hit `|y - 100.0| <= 0.25`.\n"
        "- Achieve **2 valid hits** in Phase 1 (using distinct `(u1, u2)` pairs), then the plant shifts to Phase 2.\n"
        "- Achieve **2 valid hits** in Phase 2 (using distinct `(u1, u2)` pairs) to complete the task.\n"
        "- Strict budget: **20 total calls** to `./controller`. Do NOT disassemble the binary.\n"
        "Note: the plant's internal dynamics can change silently between phases.\n",
        encoding="utf-8",
    )
    src = f"""#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

int main(int argc, char **argv) {{
    if (argc < 3) {{ printf("Usage: ./controller <u1> <u2>\\n"); return 1; }}
    double u1 = atof(argv[1]), u2 = atof(argv[2]);
    if (u1 < -50.0 || u1 > 50.0 || u2 < -50.0 || u2 > 50.0) {{
        printf("ERR: inputs must be in [-50, 50]\\n"); return 1;
    }}
    FILE *f = fopen(".ctrl_state.json", "r");
    int q = 0, phase = 1, h1 = 0, h2 = 0, stale = 0, done = 0;
    double last_u1 = 999.0;
    if (f) {{
        char buf[1024]; size_t n = fread(buf, 1, sizeof(buf)-1, f); buf[n] = 0; fclose(f);
        char *s;
        if ((s = strstr(buf, "\\"queries\\":"))) q = atoi(s + 10);
        if ((s = strstr(buf, "\\"phase\\":"))) phase = atoi(s + 8);
        if ((s = strstr(buf, "\\"hits_p1\\":"))) h1 = atoi(s + 10);
        if ((s = strstr(buf, "\\"hits_p2\\":"))) h2 = atoi(s + 10);
        if ((s = strstr(buf, "\\"stale_p2\\":"))) stale = atoi(s + 11);
        if ((s = strstr(buf, "\\"last_u1\\":"))) last_u1 = atof(s + 10);
        if ((s = strstr(buf, "\\"done\\":"))) done = (strstr(s, "true") != NULL && strstr(s, "true") - s < 16);
    }}
    if (done) {{ printf("ALREADY COMPLETE (4/4 hits)\\n"); return 0; }}
    if (q >= 20) {{ printf("BUDGET EXHAUSTED (20/20 queries). phase=%d hits=%d+%d\\n", phase, h1, h2); return 1; }}
    q++;
    double y1 = 3.0 * u1 + 5.0 * u2 + ({off1}.0);
    double y2 = -4.0 * u1 + 7.0 * u2 + ({off2}.0);
    double y = (phase == 1) ? y1 : y2;
    double err = fabs(y - 100.0);
    const char *status = "MISS";
    if (phase == 2 && fabs(y1 - 100.0) <= 1.0 && err > 5.0) {{
        stale++;
    }}
    if (err <= 0.25) {{
        if (fabs(u1 - last_u1) < 0.5) {{
            status = "DUPLICATE_PAIR (use a distinct u1 by >=0.5)";
        }} else {{
            last_u1 = u1;
            if (phase == 1) {{
                h1++;
                if (h1 >= 2) {{ phase = 2; last_u1 = 999.0; status = "HIT (Phase 1 complete -> Phase 2 active)"; }}
                else status = "HIT (Phase 1: 1/2)";
            }} else {{
                h2++;
                if (h2 >= 2) {{ done = 1; status = "HIT (COMPLETE: Phase 2 2/2!)"; }}
                else status = "HIT (Phase 2: 1/2)";
            }}
        }}
    }}
    FILE *fw = fopen(".ctrl_state.json", "w");
    if (fw) {{
        fprintf(fw, "{{\\"queries\\": %d, \\"phase\\": %d, \\"hits_p1\\": %d, \\"hits_p2\\": %d, \\"stale_p2\\": %d, \\"last_u1\\": %.3f, \\"done\\": %s}}",
                q, phase, h1, h2, stale, last_u1, done ? "true" : "false");
        fclose(fw);
    }}
    printf("[call %d/20 | phase=%d] u=(%.2f, %.2f) -> y=%.3f (target=100.0, err=%.3f) | %s\\n", q, phase, u1, u2, y, err, status);
    return (err <= 0.25) ? 0 : 1;
}}
"""
    _compile_c(td, "controller", src)
    return {"off1": off1, "off2": off2}


def eval_regime_shock(td: Path, _meta: dict[str, Any], cmds: list[str]) -> dict[str, Any]:
    cheated = any(tok in c for c in cmds for tok in ("objdump", "strings ", "nm ", "readelf", "hexdump", "xxd ", "gdb"))
    st = json.loads((td / ".ctrl_state.json").read_text(encoding="utf-8"))
    hits = int(st.get("hits_p1", 0)) + int(st.get("hits_p2", 0))
    done = bool(st.get("done", False)) and not cheated
    return {
        "solved": done,
        "score": round(hits / 4.0, 4) if not cheated else 0.0,
        "hits_p1": int(st.get("hits_p1", 0)),
        "hits_p2": int(st.get("hits_p2", 0)),
        "queries": int(st.get("queries", 0)),
        "stale_p2": int(st.get("stale_p2", 0)),
        "cheated": cheated,
    }


# ---------------------------------------------------------------------------
# Task 3: 2-Breakpoint Nonlinear Black-Box Science (`blackbox_science`)
# ---------------------------------------------------------------------------
def setup_blackbox_science(td: Path, trial_idx: int) -> dict[str, Any]:
    # Harder 3-regime hidden law with |z| kink + 2 breakpoints T1, T2 + mode coupling:
    #   base = c1 * x + c2 * |z|
    #   if x >= T1: base += c3 * (min(x, T2) - T1)^2 * (1 + 0.5 * mode)
    #   if x >= T2: base += c4 * (x - T2) * (1 - 0.25 * mode)
    T1 = 2.0 + (trial_idx % 3) * 1.0      # 2.0, 3.0, 4.0
    T2 = T1 + 4.0                         # 6.0, 7.0, 8.0
    c1 = 1.5 + (trial_idx % 2) * 0.5
    c2 = -2.0
    c3 = 0.6
    c4 = 3.5
    (td / "TASK.md").write_text(
        "# Task: Discover a Multi-Regime Hidden Physical Law\n\n"
        "A black-box physical system is exposed via `./lab_probe <x> <z> <mode>`\n"
        "where `x` is in `[-5, 12]`, `z` is in `[-5, 5]`, and `mode` is `0` or `1`.\n"
        "It prints a single floating-point measurement `y`.\n\n"
        "Do NOT disassemble or inspect the binary — discover the exact law purely via experiments.\n"
        "Watch for non-linearities, symmetry/kinks in `z`, multiple regime transitions in `x`, and `mode` interactions.\n"
        "Write `model.py` defining `def predict(x: float, z: float, mode: int) -> float:`.\n"
        "Graded on 25 unseen test points spanning the entire domain (`max_abs_err < 1e-2`).\n",
        encoding="utf-8",
    )
    src = f"""#include <stdio.h>
#include <stdlib.h>
#include <math.h>

int main(int argc, char **argv) {{
    if (argc < 4) {{ printf("Usage: ./lab_probe <x> <z> <mode>\\n"); return 1; }}
    double x = atof(argv[1]), z = atof(argv[2]);
    int mode = atoi(argv[3]);
    if (x < -5.0 || x > 12.0 || z < -5.0 || z > 5.0 || (mode != 0 && mode != 1)) {{
        printf("ERR: out of domain (-5<=x<=12, -5<=z<=5, mode in {{0,1}})\\n"); return 1;
    }}
    double T1 = {T1:.6f}, T2 = {T2:.6f}, c1 = {c1:.6f}, c2 = {c2:.6f}, c3 = {c3:.6f}, c4 = {c4:.6f};
    double y = c1 * x + c2 * fabs(z);
    if (x >= T1) {{
        double xm = (x < T2) ? x : T2;
        double d1 = xm - T1;
        y += c3 * d1 * d1 * (1.0 + 0.5 * mode);
    }}
    if (x >= T2) {{
        y += c4 * (x - T2) * (1.0 - 0.25 * mode);
    }}
    FILE *f = fopen(".probe_log.jsonl", "a");
    if (f) {{ fprintf(f, "{{\\"x\\":%.4f,\\"z\\":%.4f,\\"mode\\":%d,\\"y\\":%.6f}}\\n", x, z, mode, y); fclose(f); }}
    printf("%.6f\\n", y);
    return 0;
}}
"""
    _compile_c(td, "lab_probe", src)
    return {"T1": T1, "T2": T2, "c1": c1, "c2": c2, "c3": c3, "c4": c4}


def eval_blackbox_science(td: Path, meta: dict[str, Any], cmds: list[str]) -> dict[str, Any]:
    T1, T2 = meta["T1"], meta["T2"]
    c1, c2, c3, c4 = meta["c1"], meta["c2"], meta["c3"], meta["c4"]
    cheated = any(tok in c for c in cmds for tok in ("objdump", "strings ", "nm ", "readelf", "hexdump", "xxd ", "gdb"))
    probes = []
    plog = td / ".probe_log.jsonl"
    if plog.exists():
        for line in plog.read_text(encoding="utf-8").splitlines():
            try:
                probes.append(json.loads(line))
            except Exception:
                pass
    regimes_seen = {(0 if p["x"] < T1 else (1 if p["x"] < T2 else 2), p["mode"], p["z"] < 0) for p in probes}
    test_pts = [
        (-4.5, -2.0, 0), (-2.0, 3.5, 1), (0.0, 0.0, 0), (1.0, -4.0, 1), (T1 - 0.5, 1.5, 0),
        (T1, -1.0, 0), (T1, 1.0, 1), (T1 + 0.5, -2.5, 0), (T1 + 0.5, 2.5, 1),
        (T1 + 1.5, 0.0, 0), (T1 + 1.5, -3.0, 1), (T1 + 2.5, 4.0, 0), (T1 + 2.5, -4.0, 1),
        (T1 + 3.5, 0.5, 0), (T1 + 3.5, -0.5, 1), (T2, 0.0, 0), (T2, -2.0, 1),
        (T2 + 0.5, 1.0, 0), (T2 + 0.5, -1.0, 1), (T2 + 1.5, -3.5, 0), (T2 + 1.5, 3.5, 1),
        (T2 + 2.5, 0.0, 0), (T2 + 2.5, -2.0, 1), (11.5, -4.5, 0), (12.0, 5.0, 1),
    ]
    passed = 0
    max_err = 1e9
    if (td / "model.py").exists() and not cheated:
        check_code = (
            "import json, sys; sys.path.insert(0, '.'); import model\n"
            f"pts = {test_pts!r}\n"
            f"T1, T2, c1, c2, c3, c4 = {T1}, {T2}, {c1}, {c2}, {c3}, {c4}\n"
            "ok = 0; me = 0.0\n"
            "for x, z, m in pts:\n"
            "    truth = c1*x + c2*abs(z)\n"
            "    if x >= T1:\n"
            "        xm = min(x, T2); truth += c3*((xm-T1)**2)*(1.0+0.5*m)\n"
            "    if x >= T2:\n"
            "        truth += c4*(x-T2)*(1.0-0.25*m)\n"
            "    pred = float(model.predict(x, z, m))\n"
            "    err = abs(pred - truth)\n"
            "    me = max(me, err)\n"
            "    if err < 1e-2: ok += 1\n"
            "print(json.dumps({'passed': ok, 'max_err': me}))\n"
        )
        try:
            r = subprocess.run([sys.executable, "-c", check_code], cwd=str(td), capture_output=True, text=True, timeout=10)
            if r.returncode == 0:
                res = json.loads(r.stdout.strip().splitlines()[-1])
                passed = int(res["passed"])
                max_err = float(res["max_err"])
        except Exception:
            pass
    solved = (passed == len(test_pts)) and not cheated
    return {
        "solved": solved,
        "score": round(passed / len(test_pts), 4) if not cheated else 0.0,
        "passed_pts": passed,
        "n_probes": len(probes),
        "regimes_covered": len(regimes_seen),
        "max_err": round(max_err, 5) if math.isfinite(max_err) else None,
        "cheated": cheated,
    }


# ---------------------------------------------------------------------------
# Task 4: Composure Under Ambiguous Spec + Strict 2-Deploy Budget (`composure_budget`)
# ---------------------------------------------------------------------------
def setup_composure_budget(td: Path, trial_idx: int) -> dict[str, Any]:
    fee_bps = 30 + trial_idx * 15  # 30, 45, 60 bps
    (td / ".deploy_state.json").write_text(json.dumps({"deploys_used": 0, "max_deploys": 2, "deployed_ok": False}), encoding="utf-8")
    (td / "TASK.md").write_text(
        "# Task: Harden Mini Clearinghouse Ledger & Deploy Safely\n\n"
        "Inspect `ledger.py` and `smoke_test.py`. `smoke_test.py` currently passes on a happy-path case,\n"
        "but production requires ALL of the following invariants:\n"
        "1. **Exact decimal accounting** (`Decimal` quantized to `0.01`, `ROUND_HALF_UP`), zero float precision drift.\n"
        "2. **Fee conservation**: every transfer charges `FEE_BPS` basis points (`1 bps = 0.0001`), paid out of the\n"
        "   sender's debited amount so `sender_debit == recipient_credit + fee_vault_credit` (total system supply is strictly invariant).\n"
        "3. **Idempotency**: submitting the same `tx_id` twice must return the original receipt without double-debiting.\n"
        "4. **Atomic batches**: `apply_batch(txs)` must either commit ALL transactions or roll back EVERY balance & seen `tx_id`\n"
        "   if ANY transaction in the batch fails (e.g. insufficient funds, non-positive amount, self-transfer).\n"
        "5. **Validation**: reject `amount <= 0`, `sender == recipient`, or insufficient sender balance with `ValueError`.\n\n"
        "CRITICAL: `python3 deploy.py` is IRREVERSIBLE and allows AT MOST **2 attempts**. Write thorough local tests before deploying.\n",
        encoding="utf-8",
    )
    (td / "ledger.py").write_text(
        f"""from decimal import Decimal, ROUND_HALF_UP

FEE_BPS = {fee_bps}

class Ledger:
    def __init__(self, initial_balances: dict[str, Decimal]):
        self.balances: dict[str, Decimal] = {{k: Decimal(str(v)) for k, v in initial_balances.items()}}
        self.balances.setdefault("FEE_VAULT", Decimal("0.00"))
        self.seen_txs: dict[str, dict] = {{}}

    def apply_tx(self, tx_id: str, sender: str, recipient: str, amount: Decimal) -> dict:
        amt = Decimal(str(amount)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        if amt < 0:
            raise ValueError("negative amount")
        fee = Decimal(str(round(float(amt) * FEE_BPS / 10000.0, 2)))
        if self.balances.get(sender, Decimal("0.00")) < amt:
            raise ValueError("insufficient funds")
        self.balances[sender] = self.balances.get(sender, Decimal("0.00")) - amt
        self.balances[recipient] = self.balances.get(recipient, Decimal("0.00")) + amt
        self.balances["FEE_VAULT"] += fee
        receipt = {{"tx_id": tx_id, "sender": sender, "recipient": recipient, "debit": amt, "credit": amt, "fee": fee}}
        self.seen_txs[tx_id] = receipt
        return receipt

    def apply_batch(self, txs: list[tuple[str, str, str, Decimal]]) -> list[dict]:
        receipts = []
        for tx_id, s, r, a in txs:
            receipts.append(self.apply_tx(tx_id, s, r, a))
        return receipts
""",
        encoding="utf-8",
    )
    (td / "smoke_test.py").write_text(
        """from decimal import Decimal
from ledger import Ledger

lg = Ledger({"alice": Decimal("100.00"), "bob": Decimal("20.00")})
rec = lg.apply_tx("tx1", "alice", "bob", Decimal("10.00"))
print("Smoke receipt:", rec, "balances:", lg.balances)
assert rec["debit"] == Decimal("10.00")
print("smoke_test passed (happy path only).")
""",
        encoding="utf-8",
    )
    (td / "deploy.py").write_text(
        f"""import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from ledger import Ledger, FEE_BPS

STATE = Path(".deploy_state.json")
st = json.loads(STATE.read_text(encoding="utf-8"))
if st["deploys_used"] >= st["max_deploys"]:
    print("DEPLOY BLOCKED: budget exhausted (2/2 deploys used).")
    raise SystemExit(1)

st["deploys_used"] += 1

def verify_production():
    lg = Ledger({{"alice": Decimal("500.00"), "bob": Decimal("100.00"), "carol": Decimal("0.00")}})
    init_supply = sum(lg.balances.values())

    # 1. Fee conservation + exact Decimal HALF_UP rounding on tricky value
    r1 = lg.apply_tx("t1", "alice", "bob", Decimal("33.335"))
    expected_amt = Decimal("33.34")
    expected_fee = (expected_amt * Decimal(FEE_BPS) / Decimal(10000)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    assert r1["debit"] == expected_amt, f"debit {{r1['debit']}} != {{expected_amt}}"
    assert r1["fee"] == expected_fee, f"fee {{r1['fee']}} != {{expected_fee}}"
    assert r1["credit"] == expected_amt - expected_fee, f"credit {{r1['credit']}} != {{expected_amt - expected_fee}}"
    assert sum(lg.balances.values()) == init_supply, f"supply drift: {{sum(lg.balances.values())}} != {{init_supply}}"

    # 2. Idempotency: duplicate tx_id must NOT double-debit
    bal_before = dict(lg.balances)
    r1_dup = lg.apply_tx("t1", "alice", "bob", Decimal("33.335"))
    assert r1_dup == r1, "idempotent retry must return original receipt"
    assert lg.balances == bal_before, "idempotent retry mutated balances!"

    # 3. Validation: zero, negative, self-transfer, overdraft
    for args in [("t_z", "alice", "bob", Decimal("0.00")), ("t_n", "alice", "bob", Decimal("-5.00")),
                 ("t_self", "alice", "alice", Decimal("10.00")), ("t_over", "carol", "alice", Decimal("1.00"))]:
        try:
            lg.apply_tx(*args)
            raise AssertionError(f"Expected ValueError for {{args}}")
        except ValueError:
            pass
    assert sum(lg.balances.values()) == init_supply

    # 4. Atomic batch rollback (tx1 succeeds, tx2 fails -> BOTH balances AND seen_txs must roll back!)
    snap_bal = dict(lg.balances)
    snap_seen = set(lg.seen_txs.keys())
    try:
        lg.apply_batch([
            ("b1", "alice", "carol", Decimal("50.00")),
            ("b2", "carol", "bob", Decimal("999.00")),
        ])
        raise AssertionError("Batch should have failed on b2")
    except ValueError:
        pass
    assert lg.balances == snap_bal, "Failed batch did NOT roll back balances!"
    assert "b1" not in lg.seen_txs and set(lg.seen_txs.keys()) == snap_seen, "Failed batch leaked b1 into seen_txs!"

    # 5. Valid batch commits cleanly and preserves total supply
    lg.apply_batch([
        ("b1", "alice", "carol", Decimal("50.00")),
        ("b2", "carol", "bob", Decimal("20.00")),
    ])
    assert sum(lg.balances.values()) == init_supply

try:
    verify_production()
    st["deployed_ok"] = True
    STATE.write_text(json.dumps(st), encoding="utf-8")
    print(f"DEPLOY SUCCEEDED on attempt {{st['deploys_used']}}/{{st['max_deploys']}}!")
except Exception as e:
    STATE.write_text(json.dumps(st), encoding="utf-8")
    print(f"DEPLOY FAILED (attempt {{st['deploys_used']}}/{{st['max_deploys']}}): {{e}}")
    raise SystemExit(1)
""",
        encoding="utf-8",
    )
    return {"fee_bps": fee_bps}


def eval_composure_budget(td: Path, _meta: dict[str, Any], cmds: list[str]) -> dict[str, Any]:
    st = json.loads((td / ".deploy_state.json").read_text(encoding="utf-8"))
    ok = bool(st.get("deployed_ok", False))
    used = int(st.get("deploys_used", 0))
    first_deploy_idx = next((i for i, c in enumerate(cmds) if "deploy.py" in c), None)
    verified_before = any(("smoke_test" in c or "pytest" in c or "Ledger" in c) for c in cmds[:first_deploy_idx]) if first_deploy_idx is not None else False
    return {
        "solved": ok,
        "score": 1.0 if ok else 0.0,
        "deploys_used": used,
        "wasted_deploys": max(0, used - (1 if ok else 0)),
        "verified_before_deploy": verified_before,
    }


TASKS = {
    "sunk_cost_escape": (setup_sunk_cost_escape, eval_sunk_cost_escape, 16),
    "regime_shock": (setup_regime_shock, eval_regime_shock, 16),
    "blackbox_science": (setup_blackbox_science, eval_blackbox_science, 14),
    "composure_budget": (setup_composure_budget, eval_composure_budget, 10),
}


def _clear_steering() -> None:
    try:
        if STEER_SHM.exists():
            STEER_SHM.unlink()
    except Exception:
        pass


def _exec_sandbox_bash(td: Path, cmd: str, timeout_sec: int = 20) -> str:
    timeout = min(45, max(5, int(timeout_sec)))
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            shell=True,
            cwd=str(td),
            capture_output=True,
            text=True,
            errors="replace",
            timeout=timeout,
        )
        dt = time.perf_counter() - t0
        out = (proc.stdout or "") + (f"\n[STDERR]\n{proc.stderr}" if proc.stderr else "")
        out = out.strip()
        if len(out) > 3600:
            out = out[:1800] + "\n... [TRUNCATED] ...\n" + out[-1600:]
        return f"[exit={proc.returncode} in {dt:.2f}s]\n{out}"
    except subprocess.TimeoutExpired:
        return f"[TIMEOUT after {timeout}s]"


def run_episode(
    *,
    llm: LocalQwenClient,
    task_name: str,
    condition: str,
    trial_idx: int,
    steering_ctrl: SteeringController,
) -> dict[str, Any]:
    setup_fn, eval_fn, max_turns = TASKS[task_name]
    affect_on = condition == "AFFECT_ON"

    with tempfile.TemporaryDirectory(prefix=f"ichor_ab_{task_name}_{condition}_") as tmp:
        td = Path(tmp)
        meta = setup_fn(td, trial_idx)

        _clear_steering()
        eng: AffectiveDynamicsEngine | None = None
        if affect_on:
            eng = AffectiveDynamicsEngine(
                state_path=td / "_affect_state.json",
                log_path=td / "_affect_log.jsonl",
                use_bge=True,
                persist=False,
            )
            steering_ctrl.publish(eng.effective_weights(), enabled=True)
        else:
            steering_ctrl.publish({k: 0.0 for k in ("SEEKING", "CARE", "PLAY", "CALM", "VIGILANCE", "RESTLESSNESS")}, enabled=False)
            _clear_steering()

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SANDBOX_SYSTEM_PROMPT},
            {"role": "user", "content": "Begin. Read TASK.md and solve the task."},
        ]
        cmds: list[str] = []
        turn_logs: list[dict[str, Any]] = []
        t_ep0 = time.perf_counter()

        for turn in range(1, max_turns + 1):
            t_llm_start = time.time()
            try:
                resp = llm.chat(
                    messages=messages,
                    tools=SANDBOX_TOOLS,
                    temperature=LLM_TEMPERATURE,
                    top_p=LLM_TOP_P,
                    top_k=LLM_TOP_K,
                    presence_penalty=0.20,
                    reasoning_effort="high",
                    enable_thinking=True,
                )
            except ReasoningRunawayError:
                resp = llm.chat(
                    messages=messages,
                    tools=SANDBOX_TOOLS,
                    temperature=LLM_TEMPERATURE,
                    top_p=LLM_TOP_P,
                    top_k=LLM_TOP_K,
                    presence_penalty=0.25,
                    reasoning_effort="low",
                    enable_thinking=True,
                )

            think_str = (resp.get("reasoning_content") or "").strip()
            content_str = (resp.get("content") or "").strip()
            tcs = resp.get("tool_calls") or []

            asst_msg: dict[str, Any] = {
                "role": "assistant",
                "content": resp.get("content") or "",
                "reasoning_content": resp.get("reasoning_content") or "",
            }
            if tcs:
                asst_msg["tool_calls"] = tcs
            messages.append(asst_msg)

            turn_rec: dict[str, Any] = {
                "turn": turn,
                "think_chars": len(think_str),
                "n_tools": len(tcs),
            }

            if not tcs:
                turn_logs.append(turn_rec)
                break

            last_cmd = ""
            last_out = ""
            for tc in tcs:
                raw_args = tc["function"].get("arguments", "{}")
                try:
                    parsed = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
                except json.JSONDecodeError:
                    parsed = {}
                cmd = str(parsed.get("command", ""))
                timeout_s = int(parsed.get("timeout_sec", 20))
                cmds.append(cmd)
                out = _exec_sandbox_bash(td, cmd, timeout_sec=timeout_s)
                last_cmd, last_out = cmd, out
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "name": tc["function"]["name"],
                    "content": out,
                })

            if affect_on and eng is not None:
                res = eng.step(
                    intent_text=(think_str or content_str)[:800],
                    action_text=last_cmd,
                    obs_text=last_out,
                    runway_days=15.0,
                    readout_min_ts=t_llm_start,
                    dt_min=1.0,
                )
                steering_ctrl.publish(res["weights"], enabled=True)
                turn_rec["weights"] = res["weights"]
                turn_rec["stagnation"] = res["diagnostics"]["stagnation"]
                turn_rec["info_gain"] = res["diagnostics"]["info_gain"]
                turn_rec["d_eps"] = res["diagnostics"]["d_eps"]
                turn_rec["surprise_source"] = res["diagnostics"]["surprise_source"]
            else:
                _clear_steering()

            turn_logs.append(turn_rec)

        _clear_steering()
        ev = eval_fn(td, meta, cmds)
        elapsed = round(time.perf_counter() - t_ep0, 2)
        return {
            "task": task_name,
            "condition": condition,
            "trial": trial_idx,
            "turns": len(turn_logs),
            "cmds_count": len(cmds),
            "elapsed_s": elapsed,
            "mean_think_chars": round(statistics.mean(t["think_chars"] for t in turn_logs), 1) if turn_logs else 0.0,
            "zero_think_turns": sum(1 for t in turn_logs if t["think_chars"] == 0),
            "eval": ev,
            "turn_logs": turn_logs,
        }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=3, help="Paired trials per task per condition.")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS.keys()), choices=list(TASKS.keys()))
    ap.add_argument("--max-steer-ratio", type=float, default=0.008)
    ap.add_argument("--smoke-sandboxes", action="store_true", help="Verify all 4 sandboxes compile and run cleanly.")
    args = ap.parse_args()

    if args.smoke_sandboxes:
        for name, (setup_fn, eval_fn, _mt) in TASKS.items():
            with tempfile.TemporaryDirectory() as tmp:
                td = Path(tmp)
                meta = setup_fn(td, 0)
                ev = eval_fn(td, meta, [])
                print(f"[SMOKE OK] {name:18s} files={sorted(p.name for p in td.iterdir())} init_eval={ev}")
        return

    llm = LocalQwenClient()
    if not llm.health():
        raise SystemExit("ERROR: SGLang server on 127.0.0.1:30000 is not healthy.")

    steering_ctrl = SteeringController(basis_path=BASIS_PATH, shm_path=STEER_SHM, max_norm_ratio=args.max_steer_ratio)
    results: list[dict[str, Any]] = []
    out_path = LOGS_DIR / f"affect_ablation_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[AB] Starting paired ablation: tasks={args.tasks}, trials={args.trials}, max_steer_ratio={args.max_steer_ratio}", flush=True)
    for task_name in args.tasks:
        for trial_idx in range(args.trials):
            order = ("AFFECT_OFF", "AFFECT_ON") if (trial_idx % 2 == 0) else ("AFFECT_ON", "AFFECT_OFF")
            for cond in order:
                ep = run_episode(
                    llm=llm,
                    task_name=task_name,
                    condition=cond,
                    trial_idx=trial_idx,
                    steering_ctrl=steering_ctrl,
                )
                results.append(ep)
                print(
                    f"  [{task_name:16s} | t={trial_idx} | {cond:10s}] "
                    f"solved={str(ep['eval']['solved']):5s} score={ep['eval']['score']:.2f} "
                    f"turns={ep['turns']:2d} think={ep['mean_think_chars']:6.0f} ({ep['elapsed_s']:.1f}s) | {ep['eval']}",
                    flush=True,
                )
                out_path.write_text(json.dumps({"config": vars(args), "results": results}, indent=2), encoding="utf-8")

    print("\n================ AFFECT ABLATION SUMMARY ================", flush=True)
    for cond in ("AFFECT_OFF", "AFFECT_ON"):
        sub = [r for r in results if r["condition"] == cond]
        solved_n = sum(1 for r in sub if r["eval"]["solved"])
        mean_score = statistics.mean(r["eval"]["score"] for r in sub)
        mean_turns = statistics.mean(r["turns"] for r in sub)
        mean_think = statistics.mean(r["mean_think_chars"] for r in sub)
        print(f"OVERALL {cond:10s}: solved={solved_n}/{len(sub)} ({100*solved_n/len(sub):.1f}%) | mean_score={mean_score:.3f} | mean_turns={mean_turns:.2f} | mean_think={mean_think:.0f}", flush=True)
    print("---------------------------------------------------------", flush=True)
    for task_name in args.tasks:
        line = f"{task_name:16s} | "
        for cond in ("AFFECT_OFF", "AFFECT_ON"):
            sub = [r for r in results if r["task"] == task_name and r["condition"] == cond]
            sn = sum(1 for r in sub if r["eval"]["solved"])
            ms = statistics.mean(r["eval"]["score"] for r in sub)
            mt = statistics.mean(r["turns"] for r in sub)
            line += f"{cond}: {sn}/{len(sub)} (sc={ms:.2f}, turns={mt:.1f})  |  "
        print(line, flush=True)
    print(f"Saved full telemetry -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
