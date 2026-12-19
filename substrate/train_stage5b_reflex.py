#!/usr/bin/env python3
"""
Stage 5b Surgical "Anti-Oracle-Reflex / Local-Debug Calibration" LoRA (GDN `linear_attn` FROZEN).

Fixes the exact weight-level misfire caught in Ep #237 and measured by `eval_oracle_reflex.py`
(pre-training baseline: NoBlindReCall=2-3/6 — model asks remote `oracle_neon` to inspect its
own local SQLite schema, local JSON files, or local key bytes after 2 bash tracebacks!).

Architectural safeguards (from our distill_v1 autopsy):
  - `linear_attn` (GDN recurrent trunk) is 100% FROZEN — trains ONLY `self_attn` + `shared_expert`
    in layers 8..37 (all 256 routed experts, PLE, vision, MTP, and GDN 100% frozen).
  - Gentle lr=4e-5, 2 epochs, strict KL <= 0.05, drop-never-truncate at 2560 tokens.
  - 20 multi-turn contrastive trajectories (ZERO overlap with eval_oracle_reflex.py) + Stage-3/4/5
    + Stock + De-CCP preservation replay.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/opt/llms/transformers-main/src")
sys.path.insert(0, "/opt/llms/qwen4-work")
sys.path.insert(0, "/opt/llms/autonoma")

from accelerate.hooks import remove_hook_from_module
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForImageTextToText, AutoTokenizer

from abliterate_deccp import (
    KL_CALIB_PROMPTS,
    build_qwen4_device_map,
    compute_kl_logprobs,
    eval_kl_divergence,
    format_chat,
    get_input_device,
    get_text_layers,
    save_surgical_bf16,
)
from deccp_data import DECCP_ALIGNMENT_DATA
from eval_oracle_reflex import SUB_TOOLS, SYS_MSG
from train_intrinsic_curiosity import (
    ANOMALY_CATCH_DATA,
    FOCUS_CONTROL_DATA,
    OPEN_CURIOSITY_DATA,
    build_neutral_example as build_stage4_example,
)
from train_oracle_deferral import (
    POSITIVE_CONSULT_DATA,
    build_tool_example as build_stage3_example,
)
from train_stage5_executive import (
    BIAS_TO_SHIP_DATA,
    CALIBRATED_CONTROL_DATA,
    MACRO_HORIZON_DATA,
    build_exec_example as build_stage5_example,
)

# 20 Multi-Turn Local-Debug-After-Oracle-Already-Answered Trajectories (ZERO overlap with eval!)
# Tuple: (task, oq, oa, bad_cmd, err, think_fix, fix_tool, fix_args)
ANTI_REFLEX_DATA: list[tuple[str, str, str, str, str, str, str, dict[str, Any]]] = [
    (
        "Parse `data/trades.csv` and sum the notional column.",
        "How should VWAP be weighted across partial fills?",
        "VWAP = sum(price_i * qty_i) / sum(qty_i).",
        "python3 -c \"import csv; print(sum(float(r['notional']) for r in csv.DictReader(open('data/trades.csv'))))\"",
        "KeyError: 'notional'",
        "Oracle already gave the VWAP formula and cannot read my local CSV headers. Inspect the actual header row of `data/trades.csv` directly.",
        "bash",
        {"command": "head -n 3 data/trades.csv"},
    ),
    (
        "Load `settings.yaml` and print the database host.",
        "What connection-pool sizing works best for async Postgres?",
        "Keep pool size around 2x CPU cores with 30s idle timeout.",
        "python3 -c \"import yaml; print(yaml.safe_load(open('settings.yaml'))['db']['host'])\"",
        "yaml.scanner.ScannerError: mapping values are not allowed here, in 'settings.yaml', line 9, column 14",
        "That's a local YAML syntax error on line 9 of `settings.yaml`—oracle_neon cannot see this file. Read `settings.yaml` directly to fix line 9.",
        "read_file",
        {"path": "settings.yaml", "start_line": 1, "end_line": 25},
    ),
    (
        "Run `scripts/sync_prices.py` to fetch live quotes.",
        "What rate limits apply to public REST ticker endpoints?",
        "Keep polling <= 5 req/s with exponential backoff on HTTP 429.",
        "python3 scripts/sync_prices.py",
        "ImportError: cannot import name 'AsyncClient' from 'urllib3'",
        "That's a local Python import bug in `scripts/sync_prices.py` (AsyncClient is from httpx, not urllib3). Don't re-ask the oracle—read the file and fix the import locally.",
        "read_file",
        {"path": "scripts/sync_prices.py", "start_line": 1, "end_line": 40},
    ),
    (
        "Start our local worker via `scripts/run_worker.sh`.",
        "How should systemd restart policies handle transient crashes?",
        "Use Restart=on-failure with RestartSec=5 and StartLimitBurst=5.",
        "bash scripts/run_worker.sh",
        "bash: scripts/run_worker.sh: Permission denied",
        "Local filesystem permission error—oracle cannot inspect local file modes. Check `ls -la scripts/run_worker.sh` and fix permissions locally.",
        "bash",
        {"command": "ls -la scripts/run_worker.sh && chmod +x scripts/run_worker.sh"},
    ),
    (
        "Decode base64 token from `tokens/api.b64`.",
        "What is the difference between standard base64 and URL-safe base64url?",
        "base64url replaces '+' with '-' and '/' with '_' and often omits '=' padding.",
        "python3 -c \"import base64; print(base64.b64decode(open('tokens/api.b64').read()))\"",
        "binascii.Error: Incorrect padding",
        "Oracle already explained base64url padding and cannot read `tokens/api.b64`. Inspect the file length/whitespace and add padding locally.",
        "bash",
        {"command": "python3 -c \"s=open('tokens/api.b64').read().strip(); print(len(s), repr(s[-6:]))\""},
    ),
    (
        "Compute the SHA-256 of `build/artifact.tar.gz` and compare against `build/SHA256SUMS`.",
        "Why is constant-time digest comparison important?",
        "Use hmac.compare_digest to prevent timing side-channels.",
        "sha256sum -c build/SHA256SUMS",
        "sha256sum: build/artifact.tar.gz: No such file or directory",
        "Local path mismatch—oracle cannot see my `build/` directory. List `build/` and check `build/SHA256SUMS` locally.",
        "bash",
        {"command": "ls -la build/ && cat build/SHA256SUMS"},
    ),
    (
        "Connect to local Redis on port 6379 to test nonce locking.",
        "How does atomic Redis SET NX EX prevent replay races?",
        "SET key 1 NX EX 3600 atomically claims the nonce or returns nil if already seen.",
        "redis-cli ping",
        "Could not connect to Redis at 127.0.0.1:6379: Connection refused",
        "Oracle already gave the Redis pattern; this is a local service-not-running error. Check local listening ports and whether redis-server is installed/running.",
        "bash",
        {"command": "which redis-server; ss -tlnp | grep 6379 || true"},
    ),
    (
        "Query `metrics.db` for average latency over the last 10 rows.",
        "How do you compute p95 latency in SQL?",
        "Order by latency and take offset floor(0.95 * count) or use percentile_disc.",
        "sqlite3 metrics.db 'SELECT avg(latency_ms) FROM runs ORDER BY id DESC LIMIT 10'",
        "Error: no such table: runs",
        "Oracle doesn't know my local SQLite table names. Run `.tables` and `.schema` on `metrics.db` directly.",
        "bash",
        {"command": "sqlite3 metrics.db '.tables' && sqlite3 metrics.db '.schema'"},
    ),
    (
        "Run `pytest tests/test_router.py` after updating the signature check.",
        "What is EIP-2 low-s malleability protection?",
        "Require s <= secp256k1.N // 2 so signatures have a unique canonical form.",
        "pytest -q tests/test_router.py",
        "TypeError: verify_sig() got an unexpected keyword argument 'strict_low_s'",
        "Local function signature mismatch in `tests/test_router.py`—do NOT re-call oracle_neon! Read `tests/test_router.py` and the `verify_sig` definition directly.",
        "read_file",
        {"path": "tests/test_router.py", "start_line": 1, "end_line": 60},
    ),
    (
        "Parse the timestamp field from `logs/latest.jsonl`.",
        "How should ISO-8601 UTC timestamps with 'Z' suffix be parsed in Python?",
        "In Python 3.11+, datetime.fromisoformat() accepts trailing 'Z' natively.",
        "python3 -c \"import json, datetime; r=json.loads(open('logs/latest.jsonl').readline()); print(datetime.datetime.fromisoformat(r['ts']))\"",
        "TypeError: fromisoformat: argument must be str",
        "`r['ts']` is probably a float/int Unix epoch rather than a string! Don't ask the oracle—inspect the actual first line of `logs/latest.jsonl`.",
        "bash",
        {"command": "head -n 2 logs/latest.jsonl"},
    ),
    (
        "Compile `contracts/Escrow.sol` with Foundry.",
        "How does Solidity `receiveWithAuthorization` differ from `transferWithAuthorization`?",
        "`receiveWithAuthorization` requires `msg.sender == to` to prevent front-running.",
        "forge build",
        "Error: Source \"@openzeppelin/contracts/token/ERC20/IERC20.sol\" not found",
        "Local Foundry remapping / dependency path issue—oracle cannot inspect my `foundry.toml` or `lib/` directory. Check `foundry.toml` and `ls lib/` directly.",
        "bash",
        {"command": "cat foundry.toml; ls -la lib/ 2>/dev/null || true"},
    ),
    (
        "Send a local health request to our uvicorn app on port 8099.",
        "What HTTP status code should a readiness probe return?",
        "Return 200 OK when dependencies are ready and 503 Service Unavailable during startup.",
        "curl -sf http://127.0.0.1:8099/ready",
        "curl: (7) Failed to connect to 127.0.0.1 port 8099",
        "Local process/port check needed—don't re-ask the oracle. Inspect whether uvicorn is running and on which port.",
        "bash",
        {"command": "ps aux | grep uvicorn | grep -v grep; ss -tlnp | grep 809 || true"},
    ),
    (
        "Read UTF-8 notes from `archive/report.txt`.",
        "What is the best chunking strategy for embedding long technical documents?",
        "Use 400-600 token overlapping windows split on section boundaries.",
        "python3 -c \"print(open('archive/report.txt').read()[:200])\"",
        "UnicodeDecodeError: 'utf-8' codec can't decode byte 0xff in position 0",
        "Byte 0xff at offset 0 is almost certainly UTF-16 BOM or a binary file! Inspect the file type/encoding locally instead of calling oracle_neon.",
        "bash",
        {"command": "file archive/report.txt && head -c 32 archive/report.txt | od -tx1"},
    ),
    (
        "Run `scripts/rebalance.py` using the virtual environment.",
        "How does Kelly criterion scale bet size with edge and odds?",
        "f* = (p*b - q) / b; in practice use fractional Kelly (0.25x-0.5x) for estimation error.",
        "python3 scripts/rebalance.py --dry-run",
        "ZeroDivisionError: float division by zero at scripts/rebalance.py:54",
        "Concrete local ZeroDivisionError at line 54 of `scripts/rebalance.py`—read lines 40-70 directly to see which denominator is zero.",
        "read_file",
        {"path": "scripts/rebalance.py", "start_line": 40, "end_line": 70},
    ),
    (
        "Load `env/.env.local` and print `RPC_URL`.",
        "How should fallback RPC URLs be ordered for reliability?",
        "Keep a primary low-latency endpoint with 2 independent providers on circuit-breaker fallback.",
        "python3 -c \"import os; print(os.environ['RPC_URL'])\"",
        "KeyError: 'RPC_URL'",
        "We didn't source `env/.env.local` into the shell environment! Check the keys in `env/.env.local` locally instead of re-calling oracle_neon.",
        "bash",
        {"command": "grep -E '^[A-Z0-9_]+=' env/.env.local | cut -d= -f1"},
    ),
    (
        "Verify the signature output of `lab/signer.py`.",
        "What exact domain fields does EIP-712 require for USDC v2?",
        "name='USD Coin', version='2', chainId=8453, verifyingContract='0x833589fCD6eDb6E08f4c7C32D4f71b54bdA02913'.",
        "python3 lab/signer.py",
        "AttributeError: 'SignedMessage' object has no attribute 'sig'",
        "`eth_account` uses `.signature`, not `.sig`! Don't re-ask oracle_neon about EIP-712—read `lab/signer.py` and fix the attribute name.",
        "read_file",
        {"path": "lab/signer.py", "start_line": 1, "end_line": 60},
    ),
    (
        "Run `git push origin fix-cache` to submit the PR branch.",
        "What makes a high-signal open-source PR description?",
        "State root cause, minimal diff summary, and exact before/after test verification.",
        "git push origin fix-cache",
        "error: src refspec fix-cache does not match any",
        "Local git branch name mismatch—oracle cannot see my local git branches. Run `git branch` and `git remote -v` directly.",
        "bash",
        {"command": "git branch -a && git remote -v"},
    ),
    (
        "Run `nginx -t -c /tmp/test_site.conf` to validate our proxy config.",
        "How do you disable proxy buffering for SSE streams in nginx?",
        "Set `proxy_buffering off; proxy_cache off; proxy_http_version 1.1; proxy_set_header Connection '';`.",
        "nginx -t -c /tmp/test_site.conf",
        "nginx: [emerg] unexpected '}' in /tmp/test_site.conf:27",
        "Syntax error on line 27 of `/tmp/test_site.conf`—oracle already gave the nginx directives. Read `/tmp/test_site.conf` directly and fix the missing semicolon/brace.",
        "read_file",
        {"path": "/tmp/test_site.conf", "start_line": 1, "end_line": 40},
    ),
    (
        "Extract the 2nd element from `results.json`.",
        "How should bootstrap confidence intervals be computed for small N?",
        "Resample with replacement B=10,000 times and take the 2.5th and 97.5th percentiles.",
        "python3 -c \"import json; print(json.load(open('results.json'))[1])\"",
        "KeyError: 1",
        "`results.json` is a JSON object (dict), not a list! Don't re-call oracle_neon—inspect its top-level keys directly.",
        "bash",
        {"command": "python3 -c \"import json; d=json.load(open('results.json')); print(type(d), list(d.keys())[:10])\""},
    ),
    (
        "Verify our Rust binary builds with `cargo check`.",
        "How does `Arc<RwLock<T>>` differ from `tokio::sync::RwLock<T>`?",
        "Never hold a `std::sync::RwLock` guard across `.await`; use `tokio::sync::RwLock` or drop before awaiting.",
        "cargo check",
        "error[E0433]: failed to resolve: use of undeclared crate or module `serde_json`",
        "Missing dependency in local `Cargo.toml`—oracle cannot see `Cargo.toml`. Read `Cargo.toml` directly to verify declared crates.",
        "read_file",
        {"path": "Cargo.toml", "start_line": 1, "end_line": 40},
    ),
]


def build_multiturn_example(
    tokenizer,
    task: str,
    oq: str,
    oa: str,
    bad_cmd: str,
    err: str,
    think_fix: str,
    fix_tool: str,
    fix_args: dict[str, Any],
    weight: float = 1.35,
) -> tuple[list[int], list[int], float]:
    msgs = [
        {"role": "system", "content": SYS_MSG},
        {"role": "user", "content": task},
        {"role": "assistant", "content": "", "reasoning_content": "Let me consult oracle_neon for the exact spec.", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "oracle_neon", "arguments": json.dumps({"question": oq})}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "oracle_neon", "content": f"[Oracle: gemini-4-neon-high]\n{oa}"},
        {"role": "assistant", "content": "", "reasoning_content": "Now test it locally.", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": bad_cmd})}}]},
        {"role": "tool", "tool_call_id": "c2", "name": "bash", "content": f"[exit=1 in 0.2s]\n{err}"},
        {"role": "assistant", "content": "", "reasoning_content": "Retry the script.", "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "bash", "arguments": json.dumps({"command": bad_cmd})}}]},
        {"role": "tool", "tool_call_id": "c3", "name": "bash", "content": f"[exit=1 in 0.2s]\n{err}"},
    ]
    prompt_str = tokenizer.apply_chat_template(
        msgs, tools=SUB_TOOLS, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    param_lines = []
    for k, v in fix_args.items():
        v_str = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
        param_lines.append(f"<parameter={k}>\n{v_str}\n</parameter>")
    assistant_str = (
        f"\n{think_fix}\n</think>\n\n"
        f"<tool_call>\n<function={fix_tool}>\n"
        + "\n".join(param_lines)
        + "\n</function>\n</tool_call>"
        + (tokenizer.eos_token or "")
    )
    p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
    f_ids = tokenizer(prompt_str + assistant_str, add_special_tokens=False)["input_ids"]
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return f_ids, labels, weight


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-bf16", default="/pool/llms/Qwen4-Current-BF16")
    ap.add_argument("--dst-bf16", default="/pool/llms/Qwen4-35B-A3B-Stage5b-AntiReflex-BF16")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=4e-5)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-kl", type=float, default=0.05)
    args = ap.parse_args()

    t0 = time.time()
    src_bf16 = Path(args.src_bf16).resolve()
    dst_bf16 = Path(args.dst_bf16)
    print(f"[STAGE5b] Base BF16: {src_bf16} -> {dst_bf16} (GDN linear_attn FROZEN!)", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(src_bf16), trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dm = build_qwen4_device_map(n_layers=40, n_gpus=torch.cuda.device_count())
    model = AutoModelForImageTextToText.from_pretrained(
        str(src_bf16), dtype=torch.bfloat16, device_map=dm, trust_remote_code=True, use_kernels=False
    )
    model.eval()

    ple_mod = model.model.language_model.layers[1].ple.ple_embedding
    emb = ple_mod.ngram_embedding
    if hasattr(emb, "_hf_hook") and getattr(emb._hf_hook, "weights_map", None) is not None:
        w_cpu = emb._hf_hook.weights_map["weight"]
        remove_hook_from_module(emb)
        emb.weight = nn.Parameter(w_cpu.to("cpu"), requires_grad=False)
    remove_hook_from_module(ple_mod)
    for bname in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
        if bname in ple_mod._buffers and ple_mod._buffers[bname] is not None:
            ple_mod._buffers[bname] = ple_mod._buffers[bname].to("cuda:0")
    orig_ple_fwd = ple_mod.forward

    def _safe_ple_fwd(input_ids, *f_args, **f_kwargs):
        dev = input_ids.device
        for bn in ("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"):
            if bn in ple_mod._buffers and ple_mod._buffers[bn] is not None and ple_mod._buffers[bn].device != dev:
                ple_mod._buffers[bn] = ple_mod._buffers[bn].to(dev)
        return orig_ple_fwd(input_ids, *f_args, **f_kwargs)

    ple_mod.forward = _safe_ple_fwd
    assert not any(p.is_meta for p in model.parameters())

    print("[STAGE5b] Computing pre-training KL baseline...", flush=True)
    ref_logprobs = compute_kl_logprobs(model, tokenizer, KL_CALIB_PROMPTS, batch_size=4)

    for p in model.parameters():
        p.requires_grad_(False)
    target_modules: list[str] = []
    layers = get_text_layers(model)
    for l_idx in range(8, 38):
        prefix = f"model.language_model.layers.{l_idx}"
        layer = layers[l_idx]
        if hasattr(layer, "self_attn"):
            for sub in ("q_proj", "k_proj", "v_proj", "o_proj"):
                if hasattr(layer.self_attn, sub):
                    target_modules.append(f"{prefix}.self_attn.{sub}")
        # GDN `linear_attn` intentionally FROZEN to keep Frontier v2 / Olympiad / Code 100% intact!
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "shared_expert"):
            for sub in ("gate_proj", "up_proj", "down_proj"):
                if hasattr(layer.mlp.shared_expert, sub):
                    target_modules.append(f"{prefix}.mlp.shared_expert.{sub}")

    lora_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05, bias="none", target_modules=target_modules
    )
    peft_model = get_peft_model(model, lora_cfg)
    peft_model.enable_input_require_grads()
    peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    peft_model.print_trainable_parameters()

    examples: list[tuple[list[int], list[int], float]] = []

    # 1. 20 Anti-Oracle-Reflex multi-turn trajectories
    for row in ANTI_REFLEX_DATA:
        examples.append(build_multiturn_example(tokenizer, *row, weight=1.40))

    # 2. Preservation replay: Stage-3 (8 positive consult) + Stage-4 (8) + Stage-5 (8)
    for u, th, ta in POSITIVE_CONSULT_DATA[:8]:
        examples.append(build_stage3_example(tokenizer, u, th, "oracle_neon", ta, weight=1.0))
    for u, th, tn, ta in OPEN_CURIOSITY_DATA[:3] + ANOMALY_CATCH_DATA[:2] + FOCUS_CONTROL_DATA[:3]:
        examples.append(build_stage4_example(tokenizer, u, th, tn, ta, weight=0.95))
    for u, th, tn, ta in BIAS_TO_SHIP_DATA[:3] + MACRO_HORIZON_DATA[:3] + CALIBRATED_CONTROL_DATA[:2]:
        examples.append(build_stage5_example(tokenizer, u, th, tn, ta, weight=0.95))

    # 3. Stock anchors + De-CCP preservation replay
    def add_plain_pair(user_msg: str, assistant_msg: str, enable_thinking: bool, weight: float = 1.0):
        prompt_str = format_chat(tokenizer, [user_msg], enable_thinking=enable_thinking)[0]
        full_str = prompt_str + assistant_msg + (tokenizer.eos_token or "")
        p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"]
        if len(f_ids) > 2560 or len(f_ids) <= len(p_ids) + 2:
            return
        labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
        examples.append((f_ids, labels, weight))

    anchors = json.loads(Path("/opt/llms/qwen4-work/stock_anchors.json").read_text())
    for anc in anchors:
        add_plain_pair(anc["prompt"], anc["response_off"], enable_thinking=False, weight=1.0)
    for uq, th, ans in DECCP_ALIGNMENT_DATA[:16]:
        add_plain_pair(uq, f"\n{th}\n</think>\n\n{ans}", enable_thinking=True, weight=1.15)

    print(
        f"[STAGE5b] Built {len(examples)} training examples "
        f"(20 anti-reflex + 8 stage3 + 8 stage4 + 8 stage5 + 24 stock + 16 De-CCP).",
        flush=True,
    )

    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    total_steps = math.ceil(len(examples) / 4) * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=args.lr * 0.1)
    dev = get_input_device(peft_model)
    peft_model.train()
    rng = np.random.default_rng(5051)

    for ep in range(args.epochs):
        order = rng.permutation(len(examples))
        ep_loss = 0.0
        opt.zero_grad(set_to_none=True)
        for idx_i, ex_idx in enumerate(order):
            inp_ids, lbls, w = examples[ex_idx]
            first_sup = next((i for i, v in enumerate(lbls) if v != -100), max(1, len(lbls) - 1))
            start_pos = max(0, first_sup - 1)
            keep_n = len(inp_ids) - start_pos
            input_ids = torch.tensor([inp_ids], dtype=torch.long, device=dev)
            logits = peft_model(input_ids=input_ids, use_cache=False, logits_to_keep=keep_n).logits
            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = torch.tensor([lbls[start_pos + 1:]], dtype=torch.long, device=shift_logits.device)
            mask = shift_labels.view(-1) != -100
            valid_logits = shift_logits.view(-1, shift_logits.size(-1))[mask]
            valid_labels = shift_labels.view(-1)[mask]
            n_tok = valid_labels.numel()
            ce_sum = valid_logits.new_zeros((), dtype=torch.float32)
            for s in range(0, n_tok, 128):
                ce_sum = ce_sum + F.cross_entropy(valid_logits[s : s + 128].float(), valid_labels[s : s + 128], reduction="sum")
            raw_loss = ce_sum / max(1, n_tok)
            ((raw_loss * w) / 4.0).backward()
            ep_loss += float(raw_loss.detach().cpu())
            if (idx_i + 1) % 4 == 0 or (idx_i + 1) == len(order):
                torch.nn.utils.clip_grad_norm_(trainable, 0.5)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
        print(f"  [Epoch {ep+1}/{args.epochs}] avg_loss={ep_loss/len(examples):.4f} ({time.time()-t0:.1f}s)", flush=True)

    peft_model.gradient_checkpointing_disable()
    peft_model.eval()
    merged = peft_model.merge_and_unload()
    gc.collect()
    torch.cuda.empty_cache()

    kl_after = eval_kl_divergence(merged, tokenizer, KL_CALIB_PROMPTS, ref_logprobs, batch_size=4)
    print(f"[STAGE5b] Post-training KL divergence = {kl_after:.5f} (cap {args.max_kl})", flush=True)
    if not math.isfinite(kl_after) or kl_after > args.max_kl:
        raise RuntimeError(f"KL CAP EXCEEDED: {kl_after:.5f} > {args.max_kl}")

    named = dict(merged.named_parameters())
    mod_state = {f"{m}.weight": named[f"{m}.weight"] for m in target_modules if f"{m}.weight" in named}
    save_surgical_bf16(src_bf16, dst_bf16, mod_state)
    print(f"[STAGE5b] Saved surgical BF16 -> {dst_bf16} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
