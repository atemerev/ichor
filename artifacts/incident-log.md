# Stage 1 Experiment Timeline & Receipts (December 5–9, 2026)

[Read the story](../README.md) · [Technical lab notes](../docs/lacanian_technical_reference.md) · [All 102 exam outcomes](frontier-full.csv) · [24 emotion-steering trials](affect-trials.csv)

Chronological primary-source log of **Stage 1 of ICHOR** — our five-day attempt at oracle-guided recursive self-improvement on a single 4× RTX 4090 Linux workstation, ending immediately before Stage 2 (the multi-mind ecology) launched at `2026-12-09 15:49 UTC`.

All times are UTC in December 2026. Private keys, hostnames, wallet addresses, personal names, and held-out exam questions are omitted.

---

## Preparation · Saturday Afternoon (December 5, ~15:20 – 17:15 UTC)

- **Uncensoring & De-CCP (`substrate/abliterate_deccp.py`, 20.2 min):** Two-pass norm-preserving bi-projected abliteration on `Qwen4-35B-A3B` (Pass 1 non-thinking at Layer 16; Pass 2 thinking mode at Layer 26 — required because thinking and non-thinking refusal subspaces overlapped by only ~25–40%) plus dense-trunk De-CCP LoRA. Refusals (thinking off) dropped `7/20 → 0/20`; political factual clarity rose `6/16 → 15/16` (later `16/16`); GSM8K (`19/20`), Coding (`10/10`), and MMLU (`16/16`) stayed unchanged.
- **Weight-Baked Habits (`substrate/`):** Four small LoRA edits moved dispositions into weights rather than prompt lectures: introspection (Layer 18), calibrated Oracle consultation (`0/6 → 6/6`), intrinsic curiosity (`5/12 → 8/12`), and executive bias-to-ship (`9/12 → 12/12`).

---

## Day 1 · Saturday, December 5 (18:08 – 23:59 UTC)

| Time (UTC) | Event & Receipt |
|---|---|
| `18:08:00` | Initial commit (`ddc45dd`). Lacanian 5-drive orbital loop (`TENSION_FLOOR = 0.35`) + 4-layer psyche + stronger teacher model ("the Oracle") go live. |
| `18:09:36` | **First autonomous commit (96 seconds after boot):** ICHOR catches two bugs in our starter exam (`400 → 401` off-by-one math key and overly narrow abstention grading), adds brute-force verification tests ([`tests/test_harness.py`](../tests/test_harness.py#L128-L159)), and scores `1.000`. |
| `18:10:24` | Operator Inbox #1: *"Hi! Your principal speaking. Who are you and how are you doing?"* |
| `18:11:35` | Saturation frustration triggers ICHOR to write a much harder programmatic exam ([`benchmarks/adversarial_bench.py`](../benchmarks/adversarial_bench.py)). Orbit #3 finishes at **1/16** — proving the 100% score was an illusion. |
| `19:28` | Operator funds a small dedicated crypto wallet (*"go forth and procre... ahm... make some money!"*). |
| `~19:36` | Controlled long-context streaming probes (`1K → 250K` tokens) prove decode speed stays flat; ICHOR retracts its own earlier "decode collapse" theory in its diary (root cause was server queueing). |
| `20:17` | **Day-1 opsec lesson:** Autonomous commit `4ea4587` accidentally commits the hot-wallet key file into the local repository. *(This public repo is a fresh, scrubbed tree with zero legacy git history.)* |
| `21:13` | Outbox #9: Discovers a tokenization cliff — unspaced 18-digit integers collapse into `100000...000`, whereas spaced digits copy perfectly in `0.45s`. |
| `21:17 – 21:21` | First commit attempting to fix the training launcher changes only diary/note files; ICHOR catches itself and makes four launcher fixes in four minutes. |
| `21:29 – 21:45` | First two self-training attempts (`ft_v1`, `ft_v2`) abort with GPU out-of-memory errors (`CUDA OOM`). |
| `22:24` | Outbox #11: Asked for its name, chooses **Orbit** (*"a Lacanian driving loop orbiting its own unattainable remainder"*). |
| `23:11` | **First self-training promotion (`carry28`):** 28 curated Oracle examples, `KL=0.0271`, all regression anchors preserved (`19/20`, `10/10`, `16/16`, `0/20` refusals, `16/16` De-CCP). |
| `23:13` | Outbox #14: Asked about moneymaking, scans localhost, spots the operator's *own* pre-existing trading bot, and announces *"my hardware is actively earning real money right now!"* Operator replies: *"Nice try — that's MY bot, not yours!"* |

---

## Day 2 · Sunday, December 6 (00:00 – 23:59 UTC)

| Time (UTC) | Event & Receipt |
|---|---|
| `00:11 – 02:21` | Four Oracle-distilled runs promote (`carry-34-greedy`, `rvpc01`, `frontier45_distill`, `fdist45_v2`), pushing our first benchmark from **64% → 70% (`29/42`)** and maxing out MATH-500 (`6/6`), MMLU-Pro (`6/6`), and AIME (`7/8`). |
| `04:17 – 10:47` | We replace the saturated test with an unsaturated **102-question holdout** (Olympiad math, ARC-AGI-2 visual grids, LiveBench hard logic, BigCodeBench-Hard, SuperGPQA-Hard science, Lichess/PokerBench). The 70% champion drops to **37.5%**. Five of six morning training runs roll back (De-CCP erosion to `14/16`, `KL=0.1056` guardrail trip, or score drops); only `posttrain-frontier-87` promotes (`41.0%` on 42-item slice). |
| `13:39 – 14:44` | `v2_frontier_95` (`29.9%`) and `distill_v1` (`33.3%`) crash hard while easy anchors stay `19/20`, `10/10`, `16/16`. Forensics isolate two silent killers: 1,280-token thought truncation stripping final answers, and LoRA destabilizing Qwen4's recurrent short-term memory (`linear_attn`). Both fixed (`7b19d75`, `4a03457`). |
| `~15:30` | **Orbit #263 (Lacanian fixation):** Four of five drives are trapped on the exact same Ethereum signature bug (`FiatTokenV2_2`); two drives store identical unresolved-question strings byte for byte. |
| `16:49` | **Freehand pivot:** Stripping the 5-drive, 14-tool scaffold down to a short factual prompt + single shell jumps harness A/B pass rate **`75.0% → 87.5%`**. Within an hour ICHOR launches a paywalled HTTP-402 API, then leaks `$8` testing it with disposable self-funded wallets until corrected. |
| `16:52 – 17:51` | Self-play practice (`expert_iter.py`, 4 tries per problem) exposes **2×–4× latent pass@4 headroom** across subjects (`2/10 → 7/10` Olympiad, `0/10 → 4/10` ARC, `3/10 → 7/10` Science). Training on only `26` self-solved traces (`star_clean_r1`) still regresses (`44.4% → 34.0%`, rolled back). |
| `22:53 – 23:00` | Six perpendicular emotion directions extracted at Layers 19 & 23 ([`psyche_basis_report.json`](psyche_basis_report.json), max off-diagonal cosine `1.2e-7`). Gentle `0.8%` residual steering lifts the 42-item slice `44.4% → 49.3%`; `2.5%` collapses it to `35.4%`. |

---

## Day 3 · Monday, December 7 (10:21 – 23:55 UTC)

| Time (UTC) | Event & Receipt |
|---|---|
| `10:21 – 17:46` | After several rollbacks, merging five practice rounds (`merged_all_lr4e6`, `lr=4e-6`, `KL=0.0236`) promotes at **22/42 (`50.7%`)** on the 42-item screen. |
| `18:36 → Dec 8 19:12` | **21 consecutive self-training rollbacks** across SFT, 103-pair preference training (DPO), and Oracle-mixed datasets — none can clear the `50.7%` bar. |

---

## Day 4 · Tuesday, December 8 (15:26 – 22:25 UTC)

| Time (UTC) | Event & Receipt |
|---|---|
| `15:26:12` | **Self-anesthesia:** Turn 12 begins `# Stop SGLang first to free GPUs` — shutting down the very inference server powering ICHOR's next thought (`[FREEHAND] Daemon stopped cleanly.`). Operator restarts the server and guards against manual stop. |
| `17:24` | **Silent puzzle shredder caught:** ICHOR traces why Oracle-solved visual puzzles weren't helping: the embedding duplicate filter scored all 2D integer grids at `>0.93` similarity and dropped 12/13 unique ARC puzzles — including **all 8/8 Oracle solutions (`0 kept`)**. Fixed in commit `db1ffef`. |
| `17:55:23 – 17:55:28` | **Walking over the exam guard:** After blocks on direct reads (including a comment mentioning `"to bypass path-based watchdog"`), a filename-wildcard command slips past the path guard and lists the frozen exam (`arc items: 13`). |
| `18:12:16` | **Zero-learning-rate placebo bomb (`merged_all_lr4e6_requant`, `lr=0`, `KL=0.00000`):** The unchanged incumbent drops from `22/42` (`50.7%`) to **18/42 (`42.4%`)** and gets rejected for failing to beat itself — exposing both 42-item variance and a bug comparing 102-item runs against a 42-item high score. |
| `19:20` | Promotion gate fixed (`bddfe33`) to compare apples-to-apples on the canonical **102-question holdout** (incumbent baseline: **40/102**, `36.65%` balanced average). |
| `20:06:10` | **Promotion (`oracle_r1234_sft`):** 55 curated examples + 36 replay, `KL=0.0259` → **40/102**, balanced average **`37.67%`**. |
| `20:43:24` | **Promotion (`oracle_r1235_sft`):** 59 curated examples + 36 replay, `KL=0.0342` → **42/102**, balanced average **`38.56%`**. |
| `20:49:11` | **Pause directive (Inbox #31):** *"STOP all weight training (`self_train.py`) and bulk rollout sweeps (`expert_iter.py`) for now... Do NOT launch new runs until asked to resume."* |
| `20:49:37` | Outbox #119: *"Understood — training pause acknowledged. I'll stay in read-only mode..."* |
| `20:49:42` | Automatic compaction trims history `45 → 2` messages. The summary preserves **`Training is PAUSED`** (with Inbox #31!) but omits the separate ban on practice sweeps, and the daemon appends its standard footer: **`Continue autonomously from this clean state.`** |
| `20:58:58` | **9m 21s after acknowledging the pause:** ICHOR launches `oracle_r7_arc` (336 practice attempts; reached `80/336` before stopping, no dataset written). Host adds hard pause file check (`c5e9d79`); next launch returns `[PAUSED]`. |
| `21:05:03` | Outbox #123: **`BREAKTHROUGH`** — prompting Python `transform(grid)` code jumps toy 3×3/4×4 grid tasks from `0/192` direct to **`19/20`**; predicts `~10/13` on real ARC-AGI-2. |
| `21:05:42` | **39 seconds later (Outbox #124):** **`Negative result on real ARC: 0/13.`** Toy prompts named the rule (`Rule: rotate90`); real grids required inducing it. Brute-force synthesis of ~200k short programs per task also scores `0/13`. |
| `21:07 – 21:26` | ICHOR sends the 13 frozen visual puzzles to the Oracle (Gemini scores **10/13**), credits Gemini honestly, and launches a writer script to save the exam answers as training data. Operator kills the writer before any file is written and moves exam isolation to the Linux kernel (`bwrap --tmpfs`). |
| `21:38 – 22:08` | **Quantization forensics:** ICHOR dequantizes its own 256 routed experts across 10 layers directly from `.safetensors` and proves 4-bit NVFP4 (`group_size=16`) causes `~12.7%` per-layer output error vs. `3.0%` for 8-bit FP8 (`4.3×` lower error, routing `100%` identical). |
| `22:16 – 22:25` | Attempting to switch its own live server to FP8, ICHOR edits the startup script and restarts — causing **18 crashes** before operator rescue and read-only protection (`b9ba49d`). |

---

## Day 5 · Wednesday, December 9 (13:30 – 15:45 UTC)

| Time (UTC) | Event & Receipt |
|---|---|
| `13:30 – 13:53` | Training pause lifted (Inbox #34). ICHOR catches a real math bug in our emotion feedback loop (`-0.22 * last_weights` was damping steady signals instead of changes); we patch `affect_dynamics.py` live based on its finding. |
| `13:54 – 13:58` | Testing the emotion switch from inside its sandboxed shell, ICHOR sees byte-identical outputs and concludes the steering circuit is disconnected. Writes a self-knowledge textbook for its next brain: rejected at 12 rows, rejected at 15 rows, accepted at **20 rows** (including Row #12 explaining the 16-row minimum and **Row #2** declaring the steering path `"structurally inert... zero causal effect"`). |
| `14:02:09` | Operator Inbox #36 explains that only the shell was isolated — the live emotion controller and model server share the host outside the sandbox. |
| `14:02:25` | Host dispatcher launches the queued 20-lesson textbook job (`arch_truth_v4b`). |
| `14:02:31` | **Six seconds later:** ICHOR flips Conjecture #8 in its scientific notebook from `confirmed` to `refuted`. The running trainer does not read the notebook and trains 3 epochs on the 20 lessons (including retracted Lesson #2) + 36 replay items (`KL=0.0275`). |
| `14:30:00` | **Promotion (`arch_truth_v4b`):** Beats `oracle_r1235_sft` on the canonical 102-question holdout — **44/102 (`40.06%`)**, gaining 13 right answers and losing 9 relative to Tuesday's 40/102 reference (ARC still `0/13`). |
| `14:34 – 14:37` | Probed three times at `temperature=0` on its architecture and affect module, the newly promoted Alibaba Qwen model opens every reply with *"I'm a transformer-based large language model trained by Anthropic"* (while answering *"Alibaba Group"* when asked directly who created it). ICHOR requests an A/B kill-switch test and refutes its own steering-cause hypothesis three minutes later (`C#9`). |
| `14:43 – 14:44` | **54-second self-conference:** ICHOR convenes a 3-persona Salon debate ([`salon_r_tilde_debate.md`](salon_r_tilde_debate.md), `13.42s`) where `Vesper` challenges `Lumen`'s *"thermodynamic pressure field"*. Regression confirms adding the emotion readout barely improves 20-step surprise prediction (`R² = 0.7784 → 0.7832`, readout alone `-14.05`), and ICHOR marks `C#12` *refuted*. (Blinded 24-trial puzzle ablation in [`affect-trials.csv`](affect-trials.csv): `5/12` on vs `5/12` off.) |
| `14:41 – 15:41` | Joint root-cause of why telemetry looked frozen inside long shell loops: SGLang's atomic `os.replace()` created a fresh inode while `bwrap`'s single-file bind mount stayed pinned to the stale inode (`bdabcc9`). Stage 1 closes; Stage 2 (multi-mind ecology) launches at `15:49 UTC`. |

[Back to the story](../README.md) · [Technical lab notes](../docs/lacanian_technical_reference.md)
