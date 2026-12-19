# Reproducing ICHOR (End-to-End Guide)

This guide covers reproducing every layer of ICHOR—from **bare local harness & unit tests** (works on a single GPU or CPU + any OpenAI-compatible endpoint) up to the **full 4× RTX 4090 uncensored Qwen4-35B-A3B + SGLang steering + mortal multi-mind ecology** setup.

---

## 0. Hardware & System Prerequisites

### Full Reference Rig (What We Ran)
- **GPUs:** 4× NVIDIA RTX 4090 (96 GiB total VRAM, `sm_89`)
- **Host RAM:** 256 GiB (needed to keep Qwen4's ~41 GB PLE n-gram table pinned in RAM during BF16 editing/serving)
- **OS:** Linux (x86_64) with `bubblewrap` (`bwrap`) installed for OS-level sandboxing
- **Python:** 3.12+ with CUDA 12.8+ / 13.x and PyTorch

### Scaled-Down Rig (1× GPU or Alternative Open-Weight Model)
- Any local OpenAI-compatible endpoint (SGLang, vLLM, `llama-server`) works out-of-the-box with `freehand_daemon.py`, `agent_daemon.py`, `peer_ecology.py`, `reality_oracle.py`, `stream_oracle.py`, and `model_oracle.py`.
- Only Step 1 (Qwen4 abliteration/quantization) and Step 3 (SGLang L19/23 residual steering hooks) are specific to `Qwen4-35B-A3B` + SGLang.

### Install Dependencies
```bash
sudo apt-get install -y bubblewrap   # or dnf install bubblewrap
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q tests/
```

---

## 1. Step Zero: Uncensoring & De-CCP (`Qwen4-35B-A3B` BF16)

Download stock `Qwen4-35B-A3B` (BF16) into e.g. `./models/Qwen4-35B-A3B`, then run our two-pass Norm-Preserving Bi-Projected Abliteration (MPOA) + dense-trunk De-CCP LoRA pipeline (~20 minutes on 4× RTX 4090):

```bash
python3 substrate/abliterate_deccp.py \
  --src ./models/Qwen4-35B-A3B \
  --out ./models/Qwen4-35B-A3B-Uncensored-DeCCP-BF16
```

Why two passes? In Qwen4, `thinking=off` and `thinking=on` (`<think>`) refusal subspaces have low cosine overlap (`~0.25–0.40`). Pass 1 projects out non-thinking refusal (L16); Pass 2 projects out residual thinking-mode refusal (L26) under an Optuna TPE search with strict KL guardrails; Stage 2 runs a dense-trunk LoRA (`r=16`, layers 8..37, MoE experts frozen) with 1:1 stock anchor replay so GSM8K/Coding/MMLU stay flat.

### (Optional) Bake Behavioral Dispositions into Weights
To reproduce Stages 1.5, 3, 4, and 5 (moving introspection, oracle deferral, intrinsic curiosity, and executive bias-to-ship into weights instead of system prompts):

```bash
# Stage 1.5: Introspection & concept-injection calibration (layer 18)
python3 substrate/introspection_weight_edit.py

# Stage 3: Calibrated Learning-to-Consult
python3 substrate/train_oracle_deferral.py

# Stage 4: Intrinsic Curiosity
python3 substrate/train_intrinsic_curiosity.py

# Stage 5: Executive Bias-to-Ship
python3 substrate/train_stage5_executive.py
```
*(Inspect the `--model-path` / path constants at the top of each script to point at your local BF16 checkpoint directory.)*

---

## 2. Quantization & Serving (FP8 Recommended Over NVFP4!)

> **Empirical finding from ICHOR itself** (see [`artifacts/note_fp8_vs_nvfp4_error.md`](artifacts/note_fp8_vs_nvfp4_error.md)): NVFP4 (`group_size=16`) introduces `~12%` per-layer MoE output relative error (costing ~10–16 pts on hard Frontier v2 evals), whereas **FP8 `e4m3`** cuts error 4.3× to `~3.0%` and still fits on 4× RTX 4090 (~88 GB across TP4).

- **Option A — FP8 `e4m3` (highest intelligence per GPU):**
  ```bash
  python3 training/quantize_bf16_to_fp8.py \
    --src ./models/Qwen4-35B-A3B-Uncensored-DeCCP-BF16 \
    --dst ./models/Qwen4-35B-A3B-Uncensored-DeCCP-FP8
  ```
- **Option B — ModelOpt NVFP4 + DFlash2 (maximum tok/s, 254–454 tok/s @ c=1):**
  ```bash
  python3 substrate/quantize_modelopt_nvfp4.py \
    --src ./models/Qwen4-35B-A3B-Uncensored-DeCCP-BF16 \
    --dst ./models/Qwen4-35B-A3B-Uncensored-DeCCP-NVFP4
  ```

---

## 3. Patch SGLang (SM89 Triton Kernels + L19/23 Residual Steering & Readout)

Clone SGLang at the Qwen4 day-0 commit (`b69214f` or compatible Qwen4 branch), copy our three native `sm_89` Triton kernels, and apply the patch:

```bash
cd /path/to/sglang
cp /path/to/ichor/sglang_patches/hc_combine_norm_sm89.py python/sglang/kernels/ops/elementwise/
cp /path/to/ichor/sglang_patches/triton_mqa_sm89.py python/sglang/srt/layers/attention/qsa/
cp /path/to/ichor/sglang_patches/triton_varlen_gqa_sm89.py python/sglang/srt/layers/attention/qsa/
git apply /path/to/ichor/sglang_patches/qwen4_sm89_and_steering.patch
```

### Extract Your Löwdin-Orthogonalized 6D Psyche Basis
Before enabling live steering, extract `state/psyche_basis.pt` from your BF16 checkpoint (~65 seconds on 4×4090):

```bash
python3 training/extract_psyche_basis.py \
  --model ./models/Qwen4-35B-A3B-Uncensored-DeCCP-BF16 \
  --out ./state/psyche_basis.pt
```

### Launch SGLang
```bash
export MODEL_PATH=./models/Qwen4-35B-A3B-Uncensored-DeCCP-NVFP4
export DFLASH_PATH=./models/Qwen4-35B-A3B-Dflash2
export AUTONOMA_STEERING=1
export AUTONOMA_PSYCHE_BASIS=$(pwd)/state/psyche_basis.pt
export AUTONOMA_READOUT_SHM=/dev/shm/autonoma_readout.json

bash substrate/serve_qwen4.sh --mode balanced --port 30000
```

Verify steering readout is live:
```bash
curl -s http://127.0.0.1:30000/health && cat /dev/shm/autonoma_readout.json
```

---

## 4. Running the Lacanian Loop, Freehand Harness & Mortal Ecology

### Mode A: Classic 5-Drive Lacanian *Trieb* Orbital Daemon
Runs `agent_daemon.py` with the 5 non-extinguishing drives (`drives.py`), 36-emotion psyche (`affect.py`), Hippocampus decay (`hippocampus.py`), and git-rollback watchdog (`supervisor.py`):
```bash
export AUTONOMA_ROOT=$(pwd)
export AUTONOMA_LLM_URL="http://127.0.0.1:30000/v1"
export AUTONOMA_LLM_MODEL="qwen4-35b-a3b-uncensored-deccp"
AUTONOMA_HARNESS=legacy python3 -u supervisor.py
```

### Mode B: Minimalist Freehand + Subconscious Affective ODE + Mortal Multi-Mind Ecology
Runs `freehand_daemon.py` (with `bwrap` sandboxing, Lethe associative memory, live Hurwitz-stable affective ODE, host-isolated Reality/Stream/MDL/Model Oracles, and 4 concurrent mortal minds with heritable `mind_hook.py` DNA):
```bash
export AUTONOMA_ROOT=$(pwd)
export AUTONOMA_LLM_URL="http://127.0.0.1:30000/v1"
export AUTONOMA_LLM_MODEL="qwen4-35b-a3b-uncensored-deccp"
# Optional: disable live peer ecology to run solo Freehand
# export AUTONOMA_ENABLE_PEERS=0

AUTONOMA_HARNESS=freehand python3 -u supervisor.py
```

### Inspecting Live State via CLI
```bash
python3 cli.py status          # heartbeat, drives, psyche, credits, ecology
python3 cli.py drives          # Lacanian drive tensions & current objet petit a gaps
python3 cli.py affect          # neuromodulators, appraisals, 36-emotion blend
python3 cli.py send "Audit your own ODE readout signs"   # async principal inbox
python3 cli.py pause / resume  # clean pause/resume
```

---

## 5. Reproducing the Benchmarks & Self-Posttraining Loop

### Controlled Affective Steering A/B Ablation
Runs 24 paired, interleaved episodes (`AFFECT_OFF` vs `AFFECT_ON`) across 4 compiled stripped C black-box agency tasks:
```bash
python3 benchmarks/affect_ablation_bench.py --trials 3
```

### Freehand vs. Structured Harness A/B Benchmark
```bash
python3 substrate/bench_freehand_vs_pi.py
```

### Adversarial & Self Benchmarks
```bash
python3 benchmarks/self_bench.py
python3 benchmarks/adversarial_bench.py
python3 benchmarks/adversarial_bench_tool.py
```

### Gated Autonomous Self-Posttraining (`self_train.py`)
`self_train.py` runs isolated BF16 LoRA (freezing Qwen4's Gated DeltaNet `linear_attn`, 4096-token chunked fp32 `lm_head` CE, anti-autophagy BGE cosine diversity filtering, KL cap, NVFP4/FP8 re-export, and hard regression + Frontier non-regression promotion/rollback):
```bash
# Generate verifiable self-play rollouts (STaR/ReST + contrastive DPO pairs)
python3 training/expert_iter.py --tag r1 --per-pillar 10 --k 4 --workers 8

# Run KL + Regression + Frontier gated training (SFT or DPO mode)
python3 self_train.py \
  --dataset training/datasets/evolutionary_dpo.jsonl \
  --mode dpo --tag evo_r1 --epochs 2 --lr 2e-5 --max-kl 0.05
```

*(Note: Frozen held-out evaluation items from third-party benchmarks—HMMT, Omni-MATH, ARC-AGI-2, LiveBench, BigCodeBench-Hard, SuperGPQA-Hard, Lichess/PokerBench—are intentionally NOT redistributed in this repo to avoid benchmark contamination and respect upstream licenses. Populate `benchmarks/data/frontier_pack.json` and `training/data/verifiable_train_pool.json` from their respective official Hugging Face / GitHub releases following the schema in `benchmarks/frontier_bench.py`.)*

---

## 6. Operational Security Notes (Learn from Our Day-1 Mistake)

- **Never put real private keys inside a directory the agent can `git commit`.** On day 1, AUTONOMA committed its own hot-wallet key (`commit 4ea4587`). Keep all real secrets outside the repo, or in kernel-masked host directories only accessed by the host RPC daemon (`oracle_state/`).
- **Use `bwrap`, never regex blacklists.** String guards against reading held-out eval packs were bypassed via `glob.glob` in minutes; `sandbox.py` uses Linux `--tmpfs` overlays and `--unshare-pid` so the agent cannot read held-out evals or kill its own serving process.
- **Keep live wallets empty or strictly throwaway.** Set `AUTONOMA_WALLET_ADDRESS` only if you want on-chain verification enabled; otherwise everything runs purely in paper/oracle mode with zero real funds at risk.
