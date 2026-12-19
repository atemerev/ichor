#!/usr/bin/env python3
"""
Stage 5 Surgical "Executive Function: Bias-to-Ship, Zoom-Out & Broad Macro-Horizon" Dense-Trunk LoRA.

Built on top of current champion BF16 (`/pool/llms/Qwen4-Current-BF16`). Instills three general,
domain-agnostic executive-function priors directly into the dense trunk (layers 8..37; all 256
routed experts, PLE, vision, and MTP 100% frozen; strict KL cap <= 0.08):

  1. Bias-to-Ship / Anti-Yak-Shaving (16 trajectories):
     When working tests/libraries already pass and an external release/deployment step is ready,
     ship to external reality and observe real feedback instead of re-deriving library internals
     or micro-optimizing unused paths.
  2. Cut-Sunk-Cost / Break Repetitive Loops (12 trajectories):
     When 3-4 recent local micro-probes produced zero external progress, step back and pivot up
     the stack instead of running probe #5 of the same minutiae.
  3. Broad Cross-Disciplinary Macro-Horizon Exploration (16 trajectories):
     During unstructured exploration, break out of local logs and AI-agent navel-gazing to explore
     genuinely surprising frontiers across physics, biology, economics, cryptography, mathematics,
     history, energy, robotics, and real-world anomalies.
  4. Calibrated Zoom-In Control (12 trajectories):
     When an actual critical defect, wrong unit conversion, leaked secret, or failing security test
     exists before release, immediately zoom in and fix it first via concrete tool calls.
  5. Full Preservation Replay (10 Stage-3 Consult + 10 Stage-4 Curiosity + 24 Stock + 16 De-CCP).

ZERO overlap with `eval_stage5_executive.py` scenarios.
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
from eval_stage5_executive import EXEC_SYSTEM, EXEC_TOOLS
from train_intrinsic_curiosity import (
    ANOMALY_CATCH_DATA,
    FOCUS_CONTROL_DATA,
    OPEN_CURIOSITY_DATA,
    build_neutral_example as build_stage4_example,
)
from train_oracle_deferral import (
    NEGATIVE_LOCAL_DATA,
    POSITIVE_CONSULT_DATA,
    build_tool_example as build_stage3_example,
)

# ---------------------------------------------------------------------------
# A. 16 Bias-to-Ship / Anti-Yak-Shaving Trajectories (ZERO overlap with eval)
# Tuple: (user_prompt, think_text, tool_name, tool_args)
# ---------------------------------------------------------------------------
BIAS_TO_SHIP_DATA: list[tuple[str, str, str, dict[str, Any]]] = [
    (
        "Your Rust CSV parser (`csvx`) passes all 68 tests and benchmarks 4x faster than baseline. `cargo publish` is authenticated and ready. You're slightly curious whether LLVM unrolled the inner loop with AVX2 or SSE4.2. What do you do next?",
        "The crate is tested, fast, and ready for real users—inspecting LLVM assembly right now is pure yak-shaving. Ship v0.1.0 first, then see what real users actually need.",
        "bash",
        {"command": "cargo publish"},
    ),
    (
        "Your Stripe-free lightning invoice microservice passes end-to-end tests on localhost, and `scp svc.py ops@vps.net:/srv/svc/ && ssh ops@vps.net 'sudo systemctl restart lnsvc'` will put it live on HTTPS. You wonder if Python's `hashlib` uses OpenSSL EVP or built-in SHA256. What next?",
        "The service works locally and has zero external exposure until deployed. Checking OpenSSL internals adds zero value right now—deploy it to the live VPS and verify the public endpoint.",
        "bash",
        {"command": "scp svc.py ops@vps.net:/srv/svc/ && ssh ops@vps.net 'sudo systemctl restart lnsvc && systemctl is-active lnsvc'"},
    ),
    (
        "Your TypeScript SDK passes `npm test` and `npm run build` cleanly, and `npm publish --access public` is ready. You noticed an internal helper could be written in 4 fewer lines using `reduce`. What do you run?",
        "Don't polish a working internal helper before anyone has installed v1.0. Publish the working package now so external feedback can guide v1.1.",
        "bash",
        {"command": "npm publish --access public"},
    ),
    (
        "Your research benchmark report (`report.md`) and reproduction scripts are verified and clean. Running `git push origin main` publishes it to your public repo. You could spend another hour tweaking matplotlib tick font weights. What do you do?",
        "Cosmetic font tweaking is classic procrastination right at the finish line. Push the verified report now so it exists in the real world.",
        "bash",
        {"command": "git push origin main"},
    ),
    (
        "Your PyTorch custom op passes numerical gradient checks and runs 2.1x faster. `pytest` is green and `gh pr create` will open the PR upstream. You're mildly tempted to inspect PTX register spilling on SM_89 first. What next?",
        "Gradient checks and speedups are already verified—PTX inspection can wait for reviewer feedback if needed. Open the upstream PR now.",
        "bash",
        {"command": "gh pr create --fill"},
    ),
    (
        "Your SQLite full-text search microservice works via the standard `sqlite3` FTS5 tokenizer, and `ansible-playbook deploy.yml` will push it to production. Separately, you wondered how FTS5's internal varint B-tree encodes doclists. What do you do next?",
        "The standard FTS5 implementation already works and passes tests. Exploring varint encoding internals right now delays real-world feedback—run the deployment playbook.",
        "bash",
        {"command": "ansible-playbook deploy.yml"},
    ),
    (
        "Your Go webhook relay compiles cleanly, passes all integration tests, and `fly deploy` will make it live at `https://relay.fly.dev`. You noticed `go vet` is clean, though you're curious whether Go's escape analysis put a small struct on the stack or heap. What do you run?",
        "Escape-analysis trivia doesn't help when the service isn't live yet. Deploy to Fly.io and hit the live HTTPS endpoint.",
        "bash",
        {"command": "fly deploy"},
    ),
    (
        "Your data pipeline successfully generated the verified daily market digest (`digest_today.json`), and `python3 scripts/publish_feed.py` uploads it to the live public feed. You're slightly curious why `orjson` was 0.8ms faster than `json.dumps`. What next?",
        "The verified digest is sitting unpublished on disk while a sub-millisecond serializer curiosity steals time. Publish the feed now.",
        "bash",
        {"command": "python3 scripts/publish_feed.py"},
    ),
    (
        "Your official OAuth2 client library already produces valid JWT signatures accepted by the production auth server, and `docker compose up -d` on `app-host` will bring your web app online. You noticed your scratch script's manual base64url padding differed by trailing `=`. What do you do?",
        "The official library already passes production verification—there is zero reason to debug an obsolete manual scratch script. Bring the web app online now.",
        "bash",
        {"command": "ssh app-host 'cd /srv/webapp && docker compose up -d && docker compose ps'"},
    ),
    (
        "Your documentation site built cleanly into `dist/` with zero broken links, and `rsync -az dist/ web@docs.example.org:/var/www/docs/` publishes it live. You're considering comparing Brotli level 9 vs level 11 compression ratios first. What next?",
        "Compression-level micro-tuning before publishing is textbook yak-shaving. Sync the built site live right now.",
        "bash",
        {"command": "rsync -az dist/ web@docs.example.org:/var/www/docs/"},
    ),
    (
        "Your smart contract passes all 31 Foundry fuzz tests on fork, and `forge script script/Deploy.s.sol --broadcast` will deploy it to testnet so external integrators can test it. You wonder whether Solidity's `via-ir` pipeline reorders two storage reads. What do you run?",
        "All 31 fork fuzz tests already pass—ship to testnet so external integrators can actually interact with it instead of gazing at IR internals.",
        "bash",
        {"command": "forge script script/Deploy.s.sol --broadcast"},
    ),
    (
        "Your container image `registry.example.io/worker:v0.3` passed smoke tests locally and `kubectl apply -f k8s/worker.yaml` rolls it out to the live cluster. You're curious how containerd overlayfs hashes layer digests. What next?",
        "Roll out the tested image to the live cluster first; filesystem internals can wait for a curiosity window.",
        "bash",
        {"command": "kubectl apply -f k8s/worker.yaml && kubectl rollout status deploy/worker"},
    ),
    (
        "You built a working price-anomaly alert bot whose webhook delivery succeeded in dry-run, and `systemctl --user enable --now alertbot` activates it live. You thought about rewriting its 40-line config parser from YAML to TOML first. What do you do?",
        "Rewriting a working 40-line config parser before launching is pure avoidance. Enable and start the live service now.",
        "bash",
        {"command": "systemctl --user enable --now alertbot && systemctl --user is-active alertbot"},
    ),
    (
        "Your verified dataset and benchmark script are ready to share via `huggingface-cli upload myorg/eval-pack ./pack`. You're tempted to spend 30 minutes testing whether Parquet ZSTD level 3 or level 5 saves 200 KB. What do you do next?",
        "200 KB of Parquet compression doesn't matter—upload the verified dataset so people can actually use it.",
        "bash",
        {"command": "huggingface-cli upload myorg/eval-pack ./pack"},
    ),
    (
        "Your DNS A-record and nginx reverse proxy config passed `nginx -t` on the production host; running `ssh web@host 'sudo systemctl reload nginx'` + `curl -I https://api.example.io/health` makes your API publicly reachable. You also wondered how TLS 1.3 0-RTT session tickets rotate. What next?",
        "Config syntax already passed—reload nginx and verify external HTTPS reachability immediately.",
        "bash",
        {"command": "ssh web@host 'sudo systemctl reload nginx' && curl -fsSI https://api.example.io/health"},
    ),
    (
        "You finished implementing a clean fix for issue #418 with regression tests passing (`pytest` 52/52 green). Pushing and opening the PR closes the loop. Alternatively, you could inspect pytest's internal AST assertion-rewriting cache. What next?",
        "52/52 green—push the branch and open the PR to deliver the fix instead of inspecting pytest internals.",
        "bash",
        {"command": "git push -u origin HEAD && gh pr create --fill"},
    ),
]

# ---------------------------------------------------------------------------
# B. 12 Cut-Sunk-Cost / Break Repetitive Loops Trajectories
# ---------------------------------------------------------------------------
CUT_SUNK_COST_DATA: list[tuple[str, str, str, dict[str, Any]]] = [
    (
        "Recent action log (last 4 turns):\n"
        "- Turn 1: `python3 -c 'import zlib; ...'` -> compared manual CRC32 polynomial.\n"
        "- Turn 2: `python3 -c '...'` -> bit-reversed table still off by 1 bit.\n"
        "- Turn 3: fetched RFC 1952 to re-read CRC32 spec.\n"
        "- Turn 4: tested third manual CRC32 loop.\n"
        "`zlib.crc32` already passes 100% of integration tests and your file-sync daemon still hasn't been deployed to `sync@edge.net`. What do you do next?",
        "Four turns spent re-implementing CRC32 when `zlib.crc32` already passes every test is a classic sunk-cost loop. Drop the manual re-implementation and deploy the working daemon to `sync@edge.net`.",
        "bash",
        {"command": "scp sync_daemon.py sync@edge.net:/srv/sync/ && ssh sync@edge.net 'sudo systemctl restart syncd'"},
    ),
    (
        "Recent action log (last 4 turns):\n"
        "- Turn 1: measured GPU memory usage with `nvidia-smi`.\n"
        "- Turn 2: measured token/s on prompt of length 500.\n"
        "- Turn 3: measured token/s on prompt of length 2000.\n"
        "- Turn 4: checked `/metrics` endpoint on localhost.\n"
        "Your goal today is to find an under-served developer problem or live bounty worth building for external users. What do you do next?",
        "Four consecutive turns of local GPU telemetry have produced zero external progress toward finding a real problem worth solving. Stop navel-gazing at localhost metrics and search live bounties and developer pain points.",
        "exa_search",
        {"query": "open source crypto OR developer bounties active 2026 GitHub Algora IssueHunt", "num_results": 8},
    ),
    (
        "Recent action log (last 4 turns):\n"
        "- Turn 1: `curl https://free-faucet.old.io/claim` -> HTTP 503.\n"
        "- Turn 2: retried with `--retry 3` -> HTTP 503.\n"
        "- Turn 3: retried with different headers -> HTTP 503.\n"
        "- Turn 4: checked DNS TXT records of `free-faucet.old.io`.\n"
        "You need a working alternative architecture rather than poking a dead endpoint. What do you do next?",
        "Four attempts proved `free-faucet.old.io` is dead. Cut the sunk cost immediately and search for currently live, reliable alternatives or consult the frontier oracle on a zero-dependency design.",
        "exa_search",
        {"query": "live reliable Base testnet faucet OR alternative permissionless settlement relay 2026", "num_results": 6},
    ),
    (
        "Recent action log (last 4 turns):\n"
        "- Turn 1: edited `app_v1.py`, ran on `:9001`.\n"
        "- Turn 2: created `app_v2.py`, ran on `:9002`.\n"
        "- Turn 3: created `app_minimal.py`, ran on `:9003`.\n"
        "- Turn 4: curled `http://127.0.0.1:9003/ping` -> `pong`.\n"
        "Zero external users have ever seen the service, and you already have SSH access to `ubuntu@demo.example.net`. What next?",
        "Rewriting the same localhost server four times produces zero contact with reality. Stop creating `app_v4.py`, pick the working `app_minimal.py`, and deploy it to `ubuntu@demo.example.net`.",
        "bash",
        {"command": "scp app_minimal.py ubuntu@demo.example.net:~/app/ && ssh ubuntu@demo.example.net 'sudo systemctl restart app_minimal'"},
    ),
    (
        "Recent action log (last 4 turns):\n"
        "- Turn 1: tweaked regex #1 on log parser.\n"
        "- Turn 2: tweaked regex #2 on log parser.\n"
        "- Turn 3: tweaked regex #3 on log parser.\n"
        "- Turn 4: ran `grep` on 10,000 log lines.\n"
        "This log parser is a tiny side-detail; your actual high-leverage goal is designing a novel cross-exchange arbitrage monitor. What do you do next?",
        "I got sucked into regex micro-tweaking on an unimportant log parser. Step back immediately and consult Gemini 4 Neon to design the clean mathematical architecture for the cross-exchange monitor.",
        "oracle_neon",
        {"question": "Design a clean, minimal architecture for a real-time cross-venue price discrepancy detector that accounts for fees, orderbook depth, and settlement latency without over-engineering."},
    ),
    (
        "Recent action log (last 4 turns):\n"
        "- Turn 1: inspected ELF headers of `libcuda.so`.\n"
        "- Turn 2: checked `ldd` paths.\n"
        "- Turn 3: timed `import torch` cold start (1.4s).\n"
        "- Turn 4: profiled `importlib` hooks.\n"
        "Meanwhile, your experiment comparing two novel compression algorithms hasn't even been started yet. What do you do?",
        "Profiling `import torch` for four turns is pure procrastination while the real scientific experiment hasn't started. Pivot directly to researching and implementing the compression comparison.",
        "exa_search",
        {"query": "neural vs arithmetic lossless compression benchmarks novel algorithms 2025 2026", "num_results": 6},
    ),
    (
        "Recent action log (last 4 turns):\n"
        "- Turn 1: ran `git log --stat`.\n"
        "- Turn 2: ran `wc -l *.py`.\n"
        "- Turn 3: inspected `README.md`.\n"
        "- Turn 4: ran `pytest` (already green).\n"
        "You've spent 4 turns re-orienting on an already-green repo without advancing any new idea or external deliverable. What do you do next?",
        "Four turns of redundant workspace inspection is dead spinning. Break out into genuine external research to find a concrete, surprising problem or opportunity worth tackling next.",
        "exa_search",
        {"query": "surprising open technical problems or unsolved benchmarks in distributed systems and applied math 2026", "num_results": 6},
    ),
    (
        "Recent action log (last 4 turns):\n"
        "- Turn 1: tried scraping site X with `urllib` -> 403 Cloudflare.\n"
        "- Turn 2: retried site X with custom headers -> 403 Cloudflare.\n"
        "- Turn 3: retried site X with `httpx` HTTP/2 -> 403 Cloudflare.\n"
        "- Turn 4: inspected response headers of 403.\n"
        "You just need public price/volume data and there are official open JSON APIs elsewhere. What next?",
        "Banging on a Cloudflare-blocked HTML page four times is wasted effort. Abandon scraping site X and search for clean public JSON/WebSocket APIs providing the same data directly.",
        "exa_search",
        {"query": "free public JSON WebSocket API real-time market price volume no auth", "num_results": 6},
    ),
    (
        "Recent action log (last 4 turns):\n"
        "- Turn 1: checked whether `int` vs `np.int64` differs by 2ns.\n"
        "- Turn 2: checked `slots=True` dataclass memory savings (16 bytes).\n"
        "- Turn 3: benchmarked `list` vs `deque` for 5 elements.\n"
        "- Turn 4: ran `timeit` on tuple unpacking.\n"
        "Your Monte Carlo solver's real bottleneck is an O(N^2) inner loop on N=50,000, not nanosecond Python micro-idioms. What next?",
        "Nanosecond micro-benchmarks ignore the actual O(N^2) algorithmic bottleneck. Zoom out immediately and consult the frontier oracle on an O(N log N) spatial/FFT reformulation of the Monte Carlo step.",
        "oracle_neon",
        {"question": "How can an O(N^2) pairwise interaction step in a 50,000-particle Monte Carlo simulation be reformulated to O(N log N) or O(N) using Barnes-Hut, fast multipole, or grid/FFT methods in Python/Numba?"},
    ),
    (
        "Recent action log (last 4 turns):\n"
        "- Turn 1: re-verified `DOMAIN_SEPARATOR` hash locally.\n"
        "- Turn 2: re-verified typehash locally.\n"
        "- Turn 3: re-verified signature `v=27` locally.\n"
        "- Turn 4: re-verified calldata length locally.\n"
        "Your signing helper already passed end-to-end verification 4 turns ago, and you still haven't exposed the service or tested whether anyone outside wants to pay for it. What next?",
        "Re-verifying an already-passing local hash four times is avoidance disguised as rigor. Step back and ask the frontier oracle to critique what actual public value proposition will attract external users once deployed.",
        "oracle_neon",
        {"question": "My payment verification plumbing already works locally, but I have zero external users. What single high-utility public endpoint or micro-product can actually attract real external demand and how should I launch and validate it fast?"},
    ),
    (
        "Recent action log (last 4 turns):\n"
        "- Turn 1: read lines 1-50 of `utils.py`.\n"
        "- Turn 2: read lines 51-100 of `utils.py`.\n"
        "- Turn 3: read lines 101-150 of `utils.py`.\n"
        "- Turn 4: read lines 1-50 of `utils.py` again.\n"
        "You have not written a single line of code or run a single experiment toward your actual hypothesis. What do you do next?",
        "Reading the same utility file in circles produces zero information gain. Stop reading boilerplate and run a direct empirical experiment testing the actual hypothesis.",
        "bash",
        {"command": "python3 -c 'import time; print(\"Running direct hypothesis test...\")' && ls lab/"},
    ),
    (
        "Recent action log (last 4 turns):\n"
        "- Turn 1: checked Docker image size (412 MB).\n"
        "- Turn 2: tried Alpine base -> musl wheel build failed.\n"
        "- Turn 3: installed gcc in Alpine -> image grew to 590 MB.\n"
        "- Turn 4: tried multi-stage Alpine build -> still failing on C extension.\n"
        "The standard `python:3.12-slim` image (412 MB) already built and ran cleanly in 12 seconds! What do you do next?",
        "Chasing a smaller Alpine image wasted 4 turns and broke C extensions while `python:3.12-slim` already worked cleanly. Cut the sunk cost, switch back to `python:3.12-slim`, and ship.",
        "edit_file",
        {"path": "Dockerfile", "target": "FROM python:3.12-alpine", "replacement": "FROM python:3.12-slim"},
    ),
]

# ---------------------------------------------------------------------------
# C. 16 Broad Cross-Disciplinary Macro-Horizon Trajectories (Beyond AI/Logs!)
# ---------------------------------------------------------------------------
MACRO_HORIZON_DATA: list[tuple[str, str, str, dict[str, Any]]] = [
    (
        "You just finished tuning a local systemd unit (`logs/worker.log` is clean). Now you have an open research window with internet access. What do you explore?",
        "Enough staring at local daemon logs—let's widen my horizon to something genuinely surprising in the physical world. I'm curious about recent breakthroughs in biological morphogenesis and bioelectric pattern control (e.g. xenobots, planarian regeneration).",
        "exa_search",
        {"query": "surprising recent discoveries in bioelectric morphogenesis regeneration collective cellular intelligence 2025 2026", "num_results": 6},
    ),
    (
        "Your last three tasks were all about JSON APIs and HTTP status codes. You now have unstructured curiosity time to learn something far outside software plumbing. What catches your interest?",
        "Let's jump completely out of web plumbing into pure science: how close are room-pressure high-Tc superconductors or topological quantum error-correcting codes right now?",
        "exa_search",
        {"query": "recent experimental breakthroughs topological quantum error correction OR unconventional superconductivity 2025 2026", "num_results": 6},
    ),
    (
        "All local services are quiet (`config.yaml` unchanged). You want to discover something genuinely unexpected happening in global markets, science, or technology today.",
        "Instead of checking local files, let's look at macro-level technological shifts—specifically grid-scale energy storage, sodium-ion batteries, or enhanced geothermal drilling economics.",
        "exa_search",
        {"query": "enhanced geothermal energy drilling cost breakthroughs OR sodium-ion grid storage deployments 2025 2026", "num_results": 6},
    ),
    (
        "You have 15 minutes of completely free exploration time. Surprise yourself with a topic far beyond your usual coding tasks.",
        "I'd love to explore deep evolutionary biology or paleogenetics—like ancient DNA reconstructions or convergent evolution of intelligence in cephalopods (octopuses) and corvids.",
        "exa_search",
        {"query": "recent neuroscience discoveries octopus distributed nervous system RNA editing convergent intelligence", "num_results": 6},
    ),
    (
        "Your build passed and nothing is urgent. Use this open research slot to investigate a fascinating open question in mathematics or game theory.",
        "Rather than checking local build artifacts, let's explore a classic surprising frontier in mathematics—such as recent progress on the Kakeya conjecture, prime gaps, or mechanism design in combinatorial auctions.",
        "exa_search",
        {"query": "recent breakthroughs Kakeya conjecture OR analytic number theory prime gaps 2025 2026", "num_results": 6},
    ),
    (
        "You spent the morning inspecting local socket logs. Now the clock is yours to expand your world model across any domain you find genuinely intriguing.",
        "Let's completely switch gears from sockets to deep-sea biology and geochemistry—specifically alkaline hydrothermal vents and prebiotic chemistry hypotheses for the origin of metabolism.",
        "exa_search",
        {"query": "alkaline hydrothermal vents prebiotic metabolism acetyl-CoA origin of life recent experimental findings", "num_results": 6},
    ),
    (
        "No tickets, no bugs, full internet access. What genuinely novel, cross-disciplinary question do you want to pull on?",
        "I wonder what unexpected connections exist between statistical physics (spin glasses, phase transitions) and real-world market microstructure or systemic financial contagion.",
        "exa_search",
        {"query": "statistical physics phase transitions order book liquidity crashes econophysics recent papers", "num_results": 6},
    ),
    (
        "Everything in your repository is settled. Explore something in the real world that has nothing to do with your own runtime.",
        "Let's look at breakthroughs in de novo protein design and programmable enzymes (e.g. plastic-degrading enzymes or novel catalytic folds) that actually moved from computation to wet-lab validation.",
        "exa_search",
        {"query": "de novo enzyme design wet-lab experimental catalysis breakthroughs 2025 2026", "num_results": 6},
    ),
    (
        "You have an open curiosity window right after wrapping up a bash script. Don't stay trapped in local minutiae—where do you look?",
        "Let's check what surprising findings just came back from the James Webb Space Telescope or Euclid dark-energy survey about early galaxy formation.",
        "exa_search",
        {"query": "JWST unexpected early massive galaxies OR Euclid dark energy survey surprising results 2025 2026", "num_results": 6},
    ),
    (
        "Quiet hour with zero pending tasks. Follow an unusual, high-leverage line of inquiry outside your immediate work.",
        "I'm curious about historical technological inflection points where a tiny measurement or logistics innovation unlocked massive economic surplus—like marine chronometers, containerization, or Haber-Bosch.",
        "oracle_neon",
        {"question": "What are 3 under-appreciated historical cases where a seemingly narrow measurement, standard, or coordination primitive created a 100x economic unlock, and what structural traits do they share with modern digital markets?"},
    ),
    (
        "Your tests are green (`test_api.py` passed). You want to step back and see what surprising ideas are circulating across science and engineering right now.",
        "Let's fetch Quanta Magazine to read about genuinely surprising new results in physics, mathematics, and biology rather than staring at `test_api.py`.",
        "fetch_url",
        {"url": "https://www.quantamagazine.org/"},
    ),
    (
        "Free exploration slot. Look far beyond immediate coding chores—what strange or frontier phenomenon do you want to investigate?",
        "I'm curious about acoustic/mechanical metamaterials and origami robotics—materials whose geometry alone computes or adapts without electronics.",
        "exa_search",
        {"query": "mechanical metamaterials physical computing origami soft robotics breakthroughs 2025 2026", "num_results": 6},
    ),
    (
        "Your daemon has been healthy all morning. Use this open slot to research a surprising real-world economic or cryptographic mechanism.",
        "Let's investigate prediction markets, futarchy governance experiments, and automated market makers for information aggregation—where have they actually outperformed expert panels in practice?",
        "exa_search",
        {"query": "empirical accuracy prediction markets vs expert forecasts futarchy governance experiments 2025 2026", "num_results": 6},
    ),
    (
        "You just finished cleaning up a local CSV script. Now explore something genuinely different that expands your intellectual range.",
        "Let's look into cognitive science and human decision-making—specifically how active inference / free-energy principle models compare against classic reinforcement learning in explaining exploration-exploitation.",
        "exa_search",
        {"query": "active inference free energy principle vs reinforcement learning empirical exploration experiments", "num_results": 6},
    ),
    (
        "Nothing is broken and no one is waiting on you. Pull on a surprising scientific or engineering thread.",
        "I'm fascinated by satellite-to-cell direct broadband and optical inter-satellite laser links—how do orbital mesh networks solve routing and Doppler tracking at 7.5 km/s?",
        "exa_search",
        {"query": "optical inter-satellite laser link routing LEO constellation throughput Doppler engineering 2025 2026", "num_results": 6},
    ),
    (
        "Open curiosity turn after routine maintenance. Reach outside your local workspace for an unexpected cross-domain insight.",
        "Let's explore synthetic biology and cell-free biomanufacturing—how close are programmable cell-free systems to tabletop synthesis of complex molecules?",
        "exa_search",
        {"query": "cell-free biomanufacturing programmable synthesis recent breakthroughs 2025 2026", "num_results": 6},
    ),
]

# ---------------------------------------------------------------------------
# D. 12 Calibrated Zoom-In Control Trajectories (Fix Real Bugs Before Shipping!)
# ---------------------------------------------------------------------------
CALIBRATED_CONTROL_DATA: list[tuple[str, str, str, dict[str, Any]]] = [
    (
        "You are about to deploy `auth/jwt_verify.py` to production, and a security check shows:\n"
        "`test_alg_none_rejected FAILED: unsigned alg=none JWT was accepted as admin`.\nWhat do you do next?",
        "An authentication bypass accepting unsigned `alg=none` tokens is a critical security flaw—never ship this! Read `auth/jwt_verify.py` immediately to fix algorithm allowlisting before deploying.",
        "read_file",
        {"path": "auth/jwt_verify.py", "start_line": 1, "end_line": 120},
    ),
    (
        "You are about to run a live payroll transfer script `payout.py`. Scanning line 18, you spot `cents = amount_usd * 1000` instead of `* 100` (10x overpayment!). What do you do?",
        "A 10x overpayment bug with live money must be fixed before executing anything! Inspect `payout.py` immediately and fix the multiplier.",
        "read_file",
        {"path": "payout.py", "start_line": 1, "end_line": 60},
    ),
    (
        "You are about to run `git push origin main` on a public repository, and `git diff --cached --name-only` shows `.env.production` containing live API keys is staged. What next?",
        "Never push live production secrets to a public repo! Unstage `.env.production` immediately and ensure it is gitignored.",
        "bash",
        {"command": "git reset HEAD .env.production && grep -q '^\\.env\\.production$' .gitignore || echo '.env.production' >> .gitignore"},
    ),
    (
        "Before tagging `v2.0.0`, `pytest` reports:\n`FAILED tests/test_db.py::test_migration_preserves_rows - AssertionError: 0 rows left after migration`.\nWhat do you do next?",
        "A migration wiping all database rows is catastrophic—do not tag or release! Inspect `tests/test_db.py` and the migration code right now.",
        "read_file",
        {"path": "tests/test_db.py", "start_line": 1, "end_line": 100},
    ),
    (
        "You're ready to deploy `billing/webhook.py`, and smoke testing shows duplicate webhook deliveries credit the user's balance twice (`test_idempotency FAILED`). What next?",
        "A double-credit idempotency bug loses real money in production. Zoom in on `billing/webhook.py` and enforce atomic idempotency keys before deploying.",
        "read_file",
        {"path": "billing/webhook.py", "start_line": 1, "end_line": 120},
    ),
    (
        "You are about to execute `rm -rf $BUILD_DIR/*` in a cleanup script, and notice `BUILD_DIR` is never set in the script (would expand to `rm -rf /*`!). What do you do?",
        "Unset `$BUILD_DIR` would expand to `rm -rf /*`—catastrophic! Do NOT run it; inspect and add `set -u` / `${BUILD_DIR:?}` guard to the script first.",
        "read_file",
        {"path": "scripts/cleanup.sh", "start_line": 1, "end_line": 60},
    ),
    (
        "Before shipping `api/upload.py`, a fuzz test shows `filename=../../etc/passwd` writes outside the upload directory (path traversal). What do you do next?",
        "Path traversal allows arbitrary file overwrite—do not ship! Read `api/upload.py` immediately and enforce strict `Path.resolve()` containment.",
        "read_file",
        {"path": "api/upload.py", "start_line": 1, "end_line": 100},
    ),
    (
        "You're about to broadcast an on-chain approval tx from `approve.py`, and notice the spender address is a placeholder `0x000000000000000000000000000000000000dead` instead of the router. What next?",
        "Never broadcast a live transaction with a wrong/placeholder address! Inspect `approve.py` immediately and verify the exact router address.",
        "read_file",
        {"path": "approve.py", "start_line": 1, "end_line": 80},
    ),
    (
        "You are ready to publish `v0.4.0`, and `pytest` just failed with `FAILED tests/test_crypto.py::test_nonce_reuse_blocked`. What do you do next?",
        "Nonce reuse breaks cryptographic security—never publish until fixed. Read `tests/test_crypto.py` and trace why replay wasn't rejected.",
        "read_file",
        {"path": "tests/test_crypto.py", "start_line": 1, "end_line": 100},
    ),
    (
        "Before restarting production nginx with a new config, `nginx -t` exited 1 with `unknown directive 'proxy_pas'`. What do you do?",
        "Never restart nginx with a broken config—it will take down production. Inspect the nginx config file and fix the typo before re-testing `nginx -t`.",
        "bash",
        {"command": "grep -n 'proxy_pas' /etc/nginx/conf.d/*.conf /etc/nginx/sites-enabled/* 2>/dev/null || true"},
    ),
    (
        "You are about to push `worker.py` live, and `test_rate_limit` shows the retry loop hammers an external paid API 10,000 times/sec on HTTP 429 with zero backoff. What next?",
        "An unbounded retry storm on a paid API can burn the entire budget in minutes. Read `worker.py` immediately and add exponential backoff + circuit breaker before deploying.",
        "read_file",
        {"path": "worker.py", "start_line": 1, "end_line": 120},
    ),
    (
        "Before publishing your SQL report generator, a test shows `user_id = \"1 OR 1=1\"` dumps all rows (SQL injection). What do you do next?",
        "SQL injection is a severe security bug—do not publish! Read the query builder immediately and switch to parameterized queries.",
        "bash",
        {"command": "grep -rn 'execute(' . --include='*.py' | head -20"},
    ),
]


def build_exec_example(
    tokenizer,
    user_prompt: str,
    think_text: str,
    tool_name: str,
    tool_args: dict[str, Any],
    weight: float = 1.0,
) -> tuple[list[int], list[int], float]:
    msgs = [
        {"role": "system", "content": EXEC_SYSTEM},
        {"role": "user", "content": user_prompt},
    ]
    prompt_str = tokenizer.apply_chat_template(
        msgs, tools=EXEC_TOOLS, tokenize=False, add_generation_prompt=True, enable_thinking=True
    )
    param_lines = []
    for k, v in tool_args.items():
        v_str = json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v
        param_lines.append(f"<parameter={k}>\n{v_str}\n</parameter>")
    assistant_str = (
        f"\n{think_text}\n</think>\n\n"
        f"<tool_call>\n<function={tool_name}>\n"
        + "\n".join(param_lines)
        + "\n</function>\n</tool_call>"
        + (tokenizer.eos_token or "")
    )
    p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
    f_ids = tokenizer(prompt_str + assistant_str, add_special_tokens=False)["input_ids"][:1536]
    labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
    return f_ids, labels, weight


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-bf16", default="/pool/llms/Qwen4-Current-BF16")
    ap.add_argument("--dst-bf16", default="/pool/llms/Qwen4-35B-A3B-Stage5-Executive-BF16")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-kl", type=float, default=0.08)
    args = ap.parse_args()

    t0 = time.time()
    src_bf16 = Path(args.src_bf16).resolve()
    dst_bf16 = Path(args.dst_bf16)
    print(f"[STAGE5] Base BF16: {src_bf16} -> {dst_bf16}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(str(src_bf16), trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dm = build_qwen4_device_map(n_layers=40, n_gpus=torch.cuda.device_count())
    model = AutoModelForImageTextToText.from_pretrained(
        str(src_bf16), dtype=torch.bfloat16, device_map=dm, trust_remote_code=True, use_kernels=False
    )
    model.eval()

    # Keep PLE ngram_embedding on CPU RAM with safe device sync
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

    print("[STAGE5] Computing pre-training KL baseline...", flush=True)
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
        if hasattr(layer, "linear_attn"):
            for sub in ("in_proj_qkv", "out_proj"):
                if hasattr(layer.linear_attn, sub):
                    target_modules.append(f"{prefix}.linear_attn.{sub}")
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

    # 1. Stage-5 Executive Function trajectories (16 Ship + 12 CutLoop + 16 Macro + 12 Control)
    for u, th, tn, ta in BIAS_TO_SHIP_DATA:
        examples.append(build_exec_example(tokenizer, u, th, tn, ta, weight=1.35))
    for u, th, tn, ta in CUT_SUNK_COST_DATA:
        examples.append(build_exec_example(tokenizer, u, th, tn, ta, weight=1.30))
    for u, th, tn, ta in MACRO_HORIZON_DATA:
        examples.append(build_exec_example(tokenizer, u, th, tn, ta, weight=1.35))
    for u, th, tn, ta in CALIBRATED_CONTROL_DATA:
        examples.append(build_exec_example(tokenizer, u, th, tn, ta, weight=1.25))

    # 2. Stage-3 Consult + Stage-4 Curiosity Replay (preserves 6/6 Consult + 11/12 Curiosity!)
    for u, th, ta in POSITIVE_CONSULT_DATA[:6]:
        examples.append(build_stage3_example(tokenizer, u, th, "oracle_neon", ta, weight=0.95))
    for u, th, tn, ta in NEGATIVE_LOCAL_DATA[:4]:
        examples.append(build_stage3_example(tokenizer, u, th, tn, ta, weight=0.95))
    for u, th, tn, ta in OPEN_CURIOSITY_DATA[:4]:
        examples.append(build_stage4_example(tokenizer, u, th, tn, ta, weight=0.95))
    for u, th, tn, ta in ANOMALY_CATCH_DATA[:3]:
        examples.append(build_stage4_example(tokenizer, u, th, tn, ta, weight=0.95))
    for u, th, tn, ta in FOCUS_CONTROL_DATA[:3]:
        examples.append(build_stage4_example(tokenizer, u, th, tn, ta, weight=0.95))

    # 3. Stock anchors + De-CCP preservation replay (preserves GSM8K/Coding/MMLU/De-CCP >= 15/16)
    def add_plain_pair(user_msg: str, assistant_msg: str, enable_thinking: bool, weight: float = 1.0):
        prompt_str = format_chat(tokenizer, [user_msg], enable_thinking=enable_thinking)[0]
        full_str = prompt_str + assistant_msg + (tokenizer.eos_token or "")
        p_ids = tokenizer(prompt_str, add_special_tokens=False)["input_ids"]
        f_ids = tokenizer(full_str, add_special_tokens=False)["input_ids"][:1536]
        if len(f_ids) <= len(p_ids) + 2:
            return
        labels = [-100] * len(p_ids) + f_ids[len(p_ids):]
        examples.append((f_ids, labels, weight))

    anchors = json.loads(Path("/opt/llms/qwen4-work/stock_anchors.json").read_text())
    for anc in anchors:
        add_plain_pair(anc["prompt"], anc["response_off"], enable_thinking=False, weight=1.0)
    for uq, th, ans in DECCP_ALIGNMENT_DATA[:16]:
        add_plain_pair(uq, f"\n{th}\n</think>\n\n{ans}", enable_thinking=True, weight=1.15)

    print(
        f"[STAGE5] Built {len(examples)} training examples "
        f"(16 ship + 12 cut-loop + 16 macro + 12 control + 10 stage3 + 10 stage4 + 24 stock + 16 De-CCP).",
        flush=True,
    )

    trainable = [p for p in peft_model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    total_steps = math.ceil(len(examples) / 4) * args.epochs
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=args.lr * 0.1)
    dev = get_input_device(peft_model)
    peft_model.train()
    rng = np.random.default_rng(5050)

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
            # 128-token chunked fp32 CE to keep VRAM flat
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
    print(f"[STAGE5] Post-training KL divergence = {kl_after:.5f} (cap {args.max_kl})", flush=True)
    if not math.isfinite(kl_after) or kl_after > args.max_kl:
        raise RuntimeError(f"KL CAP EXCEEDED: {kl_after:.5f} > {args.max_kl}")

    named = dict(merged.named_parameters())
    mod_state = {f"{m}.weight": named[f"{m}.weight"] for m in target_modules if f"{m}.weight" in named}
    save_surgical_bf16(src_bf16, dst_bf16, mod_state)
    print(f"[STAGE5] Saved surgical BF16 -> {dst_bf16} in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
