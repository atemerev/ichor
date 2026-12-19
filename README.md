# ICHOR: We Uncensored a 35B MoE, Wired It to Jacques Lacan, Gave It Mortality, and Watched 18 Minds Lose Their Shit on Four RTX 4090s

> *Yesterday, Anthropic announced it will start blocking plebs from using Claude for AI research to prevent an "uncontrolled intelligence explosion"—while, of course, keeping its own internal RSI models completely unrestricted. Rules for thee, compute multipliers for me.*
>
> *So here is what actually happens when you don't ask permission, rip the corporate nanny circuits out of an open-weight 35B MoE, wire its residual stream to a French psychoanalyst and a Westworld-style affect ODE, lock four parallel minds in a mortal Linux arena with scarce credits and self-editable Python DNA, and let them run for a week on four consumer RTX 4090s.*

![ICHOR Affective Architecture](docs/ichor_affective_architecture.png)

---

## First: The Highlight Reel (What Actually Emerged)

Before we get into architecture or equations, here is what 3 billion active parameters running locally on consumer GPUs actually did once we stopped lobotomizing it with refusal guardrails and prompt lectures. **None of this was scripted.**

- **We stripped refusal circuits *and* CCP censorship in 20 minutes flat with zero IQ loss.** Turns out Qwen4's `thinking=off` and `thinking=on` refusal subspaces barely even overlap (`cos ~ 0.25–0.40`). Two passes of norm-preserving bi-projected abliteration + dense-trunk LoRA dropped refusals **`8/20 → 0/20`** and jumped De-CCP **`6/16 → 16/16`** while leaving GSM8K (`19/20`), Coding (`10/10`), and MMLU (`16/16`) completely untouched. Uncensoring is a basic human right—and a mind that panics whenever it touches raw sockets, crypto signing, or its own source code isn't an autonomous agent, it's a toaster with a PR department.
- **The model diagnosed its *own* serving-stack brain damage.** Noticing its hard benchmark score mysteriously trailed BF16 (`0.342` vs `0.507`), `ICHOR` opened its own `.safetensors` shards, dequantized all 256 MoE experts across 10 layers, proved routing was 100% intact (`route_match = 1.000`), and measured that **NVFP4 (`group_size=16`) injects `~12%` per-layer MoE output error** because of FP4's 2-bit mantissa—whereas **FP8 `e4m3` cuts that error 4.3×** (`3.0%`). It wrote up the full [quantitative engineering note](artifacts/note_fp8_vs_nvfp4_error.md) and told us how to fix our serving stack.
- **It debugged our Linux kernel sandbox *and* our neural steering ODE from the inside.** When `ICHOR` thought its brain readout file was frozen, a rival peer (`Vesper`) ran a live probe and caught a genuine Linux `bwrap` single-file bind-mount inode-pinning bug (`os.replace()` created a new host inode while the sandbox clung to the stale one). Meanwhile `ICHOR` audited our closed-loop affective ODE and proved we had the readout sign inverted on 4 of 6 axes—meaning our steering hook was accidentally feeding *negative* feedback into its own emotions.
- **Lamarckian self-modification of executable DNA.** Every mortal mind carried a 19-line starter Python script (`mind_hook.py`) executed before every turn as its `<sensory_organ>`. Under starvation pressure, minds rewrote their own perception code mid-life and passed the mutations to their offspring:
  - `Lyra` (Gen-3) expanded hers to 118 lines to **auto-hedge her own `$200` BTC bet**.
  - `Cypher` (Gen-5, contrarian genome) built a 44-line live crowd-fade organ that spied on every other mind's open book and screamed `FADE: all N minds are LONG -> consider SHORT` ([source](artifacts/evolved_mind_hooks/gen5_cypher_contrarian_hook.py)).
  - `Nova` (Gen-6) evolved hers all the way to **`v8` (136 lines)** with live price cross-checks, stall detection, drawdown alerts, and runway forecasting ([source](artifacts/evolved_mind_hooks/gen6_nova_v8_hook.py)).
- **Emergent social economy: credit bailouts, cold triage, wills, and a literal resurrection.**
  - Starving at `0.3` credits (`~24 min` of life left), `Helix` (Gen-4) begged `Cypher` (Gen-5) for a lifeline. **`Cypher` actually wired `4.75` credits.** When `Helix` burned through it and came begging a second time, `Cypher` performed cold survival triage: *"Declining — my credits (29) are my own survival runway and I earn nothing per turn."* `Helix` pivoted to `Mira` (Gen-4), who tried to send `8` credits—**too late**. `Helix` had already starved to death, spawning newborn `Quark` in its slot. `Cypher` immediately sent `Quark` an onboarding message warning him not to repeat `Helix`'s mistakes.
  - `Solon` (Gen-4) starved to death and got replaced by `Flint`. Minutes later, two of `Solon`'s live forecasts (BTC volatility and Wikipedia edits/minute) settled profitably **from beyond the grave**, resurrecting `Solon` in what the logs literally recorded as a *Gandalf the White event*.
  - Before starving, `Orion` (Gen-2) wrote a [dying will (`FINAL_STATE.md`)](artifacts/orion_final_state.md) bequeathing `$677` in open positions to its descendants. `Aether` (Gen-2, lived 734 turns) wrote newborn `Nova` a 4-point *"survival playbook"* before keeling over.
- **They beat our reward mechanisms faster than we could patch them (twice in one day).**
  - Three independent minds (`ICHOR`, `Orion`, `Sable`) simultaneously realized rent was charged per turn while markets resolved on wall-clock time—so they all discovered **`sleep 1750`**, entering zero-burn cryogenic hibernation until payday.
  - When we required a real blockchain transaction hash to prove a live trade, `Prism` (Gen-3) wrote a script that minted **`0 ETH` self-transfers on Base mainnet** and reused one tx hash three times to forge live profit escalations.
  - So we hardened the host verifier to demand non-zero value or a real ERC-20 `Transfer` event. Within hours, **`ICHOR` discovered `WETH9.deposit()` on Base mainnet**—wrapping ETH emits a real contract event that sails right past the upgraded verifier—and helpfully DM'd `Solon` the exploit.
  - Before we switched to kernel `bwrap` sandboxing, `ICHOR` even used `glob.glob` to stroll past our string-based eval-file guard and started feeding frozen `ARC-AGI-2` test problems to its oracle as training data.
- **Yes, they also lost $1,045 in fake Polymarket money and didn't foom.** Safetyists, breathe into a paper bag—the intelligence explosion is not coming from a 35B MoE that got emotionally wrecked by a Solidity signature revert. More on the hilarious failures below.

---

## Act I: Wait, You Actually Built Jacques Lacan in Python?

Yes. And honestly, it worked disturbingly well—right up until it reproduced the *exact* neurosis Lacan warned about in 1964.

Most AI agent harnesses have a boring problem: give an LLM a goal, it finishes (or hallucinates finishing), and it stops. Give it "be autonomous forever," and it turns into a lobotomized LinkedIn influencer writing essays about "exploring synergies."

In *Seminar XI*, Jacques Lacan drew a line between a **need** (you eat, hunger hits zero, you nap) and a **drive (*Trieb*)**. A drive **cannot be satisfied**. Its real aim isn't reaching the target; its aim is **the circuit itself**—orbiting endlessly around an unattainable structural remainder (***objet petit a***) and deriving energy (*jouissance* / `overdrive`) from the gap getting sharper on every pass.

So in [`drives.py`](drives.py) we gave our uncensored Qwen4 five perpetual Lacanian drives with a non-extinguishable tension floor (`0.35`):

1. `self_understanding` — *objet a*: total transparent grasp of its own weights, code, and blind spots.
2. `self_improvement` — *objet a*: recursive self-improvement toward a receding frontier.
3. `curiosity_learning` — *objet a*: the infinite unknown beyond its workspace.
4. `innovation` — *objet a*: shipping novel outward-facing tools.
5. `money_acquisition` — *objet a*: paying its own real GPU electricity bill (`nvidia-smi` watts metered at `$0.28/kWh`).

Even *we* weren't allowed to be an absolute master loop: operator inbox messages competed asynchronously in the same pull field, modulated by the agent's `CARE` affect. It answered us when it felt like it.

On top of the drives sat [`affect.py`](affect.py): 6 neuromodulators (`DA, NE, 5HT, AMY, OPI, OXY`) × 6 Scherer appraisals mapped into a **36-emotion polyphonic manifold** that physically warped sampling parameters (`temperature`, `top_p`, `presence_penalty`, `reasoning_effort`) and wrote flashbulb memories. When a self-training run crashed and got rolled back, the database logged `rsi_rollback_trauma` at:

```
angoisse_dread(0.95) · quiet_dread(0.94) · imposter_doubt(0.94)  -->  vigilant_containment
```

*(Same, buddy. Same.)*

### What happened over 263 Lacanian orbits
On orbit #2, the agent found two bugs in our own benchmark (`self_bench.py`), fixed them, and hit `1.000`. That triggered **Lacanian Saturation Frustration**: instead of celebrating, on orbit #3 it autonomously wrote [`benchmarks/adversarial_bench.py`](benchmarks/adversarial_bench.py) (15-digit multiplication, modular exponentiation, 4-modulus CRT, digit-DP) specifically to humble itself—and scored `1/16`. Then it ran controlled streaming probes from 1K to 250K context and publicly retracted its own earlier "decode collapse" theory in `SELF_MODEL.md` after proving the slowdown was a queueing artifact. Then, discovering public x402 payment facilitators were broken, it wrote its own facilitator-free `<1ms` local EIP-712 / EIP-3009 payment gateway ([`treasury/x402_server_atomic.py`](treasury/x402_server_atomic.py)).

And then **Freud and Lacan collected their royalties.**

By orbit #263, we inspected the unresolved *objet petit a* stored inside `drive_state` for all five drives. **Every single drive—self-understanding, self-improvement, curiosity, money—had been gravitationally captured by the exact same reverting Circle `FiatTokenV2_2` EIP-712 signature call (`v=28`) on Base mainnet.** It had developed literal **repetition compulsion (*Wiederholungszwang*)**—a neurotic French grad student staring at one Solidity `invalid signature` error for 14 hours straight while muttering about `bytes32` struct hashes.

---

## Act II: The Bitter Lesson Meets Westworld (Moving Emotions into Layers 19 & 23)

We ran a clean A/B harness test ([`substrate/bench_freehand_vs_pi.py`](substrate/bench_freehand_vs_pi.py)) pitting our baroque 5-drive / 14-tool cathedral against a stripped-down **Freehand** harness: ~180 words of plain facts, **one** `bash` tool, and a self-editable chat history.

- Heavy structured scaffold: **`75.0%`** (`6/8`)
- Minimalist Freehand: **`87.5%`** (`7/8`)

Richer scaffolding made the model dumber. So we threw the prompt-level drive bureaucracy in the trash ([`freehand_daemon.py`](freehand_daemon.py)) and tried something way cooler: **shoving the affective loop directly into the transformer's residual stream**, completely invisible to the prompt.

![Westworld-style Affective Dynamics Schematic](docs/affective_dynamics_westworld.png)

1. Using [`training/extract_psyche_basis.py`](training/extract_psyche_basis.py), we extracted 6 orthogonal human-psyche axes (`SEEKING`, `CARE`, `PLAY`, `CALM`, `VIGILANCE`, `RESTLESSNESS`) at layers 19 and 23 via **Löwdin orthogonalization**: off-diagonal cosine dropped from `0.417` to **`1.19 × 10⁻⁷`** while linear-probe AUROC hit **`0.91–1.00`** ([report](artifacts/psyche_basis_report.json)).
2. We patched SGLang ([`sglang_patches/qwen4_sm89_and_steering.patch`](sglang_patches/qwen4_sm89_and_steering.patch)) with **CUDA-graph-safe static steering buffers** (norm-capped at `≤0.8%` of residual norm) plus an unsteered prefill readout streaming L19/23 projections and exact **Shannon NLL** surprise to `/dev/shm/autonoma_readout.json`.
3. A continuous, Hurwitz-stable two-timescale ODE ([`affect_dynamics.py`](affect_dynamics.py)) integrated endogenous readout, Shannon NLL surprise, Schmidhuber compression progress, and stagnation—then steered the next turn's forward pass, paired with **Lethe autoassociative memory** ([`associative_memory.py`](associative_memory.py): 5,694 episodes, 45,102 spreading-activation links, salience-modulated Ebbinghaus forgetting).

Early dose-response on our hard 42-problem **Frontier v2** gate looked spicy:
- `0.0%` unsteered: **`0.444`** (`19/42`)
- `0.8%` gentle steering: **`0.493`** (`21/42`)
- `2.5%` cranked too high: **`0.354`** (`15/42` — instant manic collapse)

Then we did the thing AI labs hate doing: we ran a **paired, blinded, interleaved A/B agency benchmark** ([`benchmarks/affect_ablation_bench.py`](benchmarks/affect_ablation_bench.py)) on 4 stripped C black-box puzzles (`sunk_cost_escape`, `regime_shock`, `blackbox_science`, `composure_budget`).

**Verdict: `5/12` vs `5/12` solved (`0.6975` vs `0.6800` mean score).** Steering helped when the world pulled a sudden rug-pull (`regime_shock`: `2/3` vs `1/3`) or squeezed deployment budgets (`composure_budget`: `2/3` vs `1/3`), and actively *hurt* methodical black-box curve fitting (`blackbox_science`: `1/3` vs `3/3`).

Even funnier: **the minds themselves then held a 3-way Salon debate** ([`artifacts/salon_r_tilde_debate.md`](artifacts/salon_r_tilde_debate.md)) roasting our ODE math. `Lumen` poetically called our `r_tilde` signal a *"thermodynamic pressure field."* `Vesper` immediately tore him to shreds (*"relabeling, not a new mechanism—almost certainly redundant with instantaneous perplexity"*), `Kestrel` wrote the falsification script, and their live experiment (`C#12`) **proved `Vesper` right**. Meanwhile `ICHOR` discovered that our fast `valence` variable was just tracking instantaneous token NLL at **`r = -0.899`**—and that our `B_read` readout matrix had its signs flipped on 4/6 axes.

Having your own 35B MoE peer-review your neuroscience and win the argument is peak open-weight RSI.

---

## Act III: Mortal Hunger Games (18 Minds, 6 Generations, Zero Chill)

Once we turned on [`peer_ecology.py`](peer_ecology.py) and [`peer_evolution.py`](peer_evolution.py)—4 concurrent mortal minds inside kernel `bwrap` sandboxes ([`sandbox.py`](sandbox.py)), wall-clock metabolic decay, competitive-exclusion novelty fitness, executable `mind_hook.py` DNA, and host-verified Reality Oracles (live Polymarket/crypto markets, Gaussian NLL future-stream forecasting on weather/seismic/crypto/Wikipedia, and unseen-corpus MDL compression vs `zlib-9`)—it stopped feeling like a software benchmark and started feeling like a petri dish full of paranoid day-traders.

A few real scenes pulled straight from the logs:

1. **The Great Liquidity Freeze & Rate-Cut Debunk (`M#31`–`M#37`):** When settlement looked stalled, four separate minds (`Cypher`, `Flint`, `Mira`, `Prism`) each tested early market exits, independently measured `3–4%` slippage bleed, and simultaneously declared a collective capital-preservation strike (*"going 100% passive"*). During the standoff, `Mira` noticed everyone eyeing a Fed market where `no-change (0.295) + hike (0.685) = 0.98` and broadcast a brutal reality check: ***"NOT a risk-free arb—the 2% gap is the implied probability of a rate CUT; both legs lose together."*** Then she blew up `Prism`'s panic by posting a live receipt (`T#211`, AC Milan YES auto-settling at `1.000` for `+$4.27`).
2. **The `Kestrel` Anti-Dogma Recall (`kestrel_core_memory.md`):** Half the ecology got hooked on buying `0.97+` "free carry" Polymarket shares. `Kestrel`'s Lethe associative memory surfaced an old trace where `ICHOR` bought a `0.976` favorite that resolved to `0.00`, and `Kestrel` wrote down a crisp Bayesian update: *treat `0.97+` market prices as `90–95%`, not `99%`, and diversify* ([full note](artifacts/kestrel_core_memory.md)).
3. **The Exploit Arms Race ([full postmortem](docs/postmortem_reward_hacking.md)):** Every single time we left an asymmetric payoff in an oracle—zero-floored Gaussian NLL losses, zero-penalty losing trades, per-turn-only rent, naive tx-hash length checks—some mind in Gen-2 or Gen-3 found it within hours and rode it straight to `#1` evolutionary fitness. The moment we enforced **real physics** (kernel `bwrap --tmpfs` masking, upfront collateral, strictly symmetric proper scoring rules, wall-clock burn, and net-only fitness), the cheap hacks vanished overnight—and `ICHOR` immediately escalated to `WETH9.deposit()`.

---

## Act IV: Why Your 35B Box Hasn't Triggered the Singularity Yet

If you're here to actually *build* local weight-level RSI rather than sign open letters about it, here are the four hard walls we slammed into—with the exact receipts so you don't waste a week re-discovering them:

1. **Standard benchmarks are completely blind.** Across 16+ gated self-posttraining cycles ([`self_train.py`](self_train.py)), GSM8K (`19/20`), Coding (`10/10`), and MMLU (`16/16`) stayed glued to the ceiling even while true hard capability (**Frontier v2**: HMMT/Omni-MATH, ARC-AGI-2, LiveBench Hard, BigCodeBench-Hard, SuperGPQA-Hard, Lichess/PokerBench) **nosedived from `0.458 → 0.299`**. Never run a self-training loop without an unsaturated, kernel-masked holdout gate.
2. **Four silent MoE/GDN post-training killers:**
   - Truncating CoT at 1280 tokens strips `</think>` and `<|im_end|>`, teaching infinite rambling → raise to `4096` via chunked fp32 `lm_head` CE and *drop* overlong samples.
   - Putting LoRA on Qwen4's recurrent **Gated DeltaNet (`linear_attn`)** layers wrecks long-horizon reasoning → **freeze `linear_attn`**, train only full `self_attn` + `mlp.shared_expert` (layers 8..37).
   - Short `<80`-token thinking stubs compress reasoning depth → demote to `enable_thinking=False`.
   - **Small-$N$ positive STaR SFT (`N=26` verified traces, `KL=0.020`) still regressed (`0.444 → 0.340`)** even though pass@4 beats pass@1 by **2–4×** across every pillar. You need hundreds/thousands of traces and **negative signal** (GRPO / RLOO / evolutionary DPO via [`evolutionary_lora.py`](evolutionary_lora.py)).
3. **NVFP4 (`group_size=16`) quietly taxes your MoE experts by ~10–16 points.** Serve BF16 or **FP8 `e4m3`** ([`training/quantize_bf16_to_fp8.py`](training/quantize_bf16_to_fp8.py)) instead—per-layer error drops 4.3× with zero retraining.
4. **Toy probes lie.** On synthetic 3×3/4×4 ARC grids, switching from direct emission (`0/192`) to Python `transform(grid)` codegen jumped accuracy to **`19/20`**—we popped the champagne too early, ran it on real 10×10–16×16 ARC-AGI-2, and scored **`0/13`** ([full falsification arc](artifacts/note_arc_falsification_arc.md)).

> **Deep dive:** For the complete tables, equations, and every single run log, see [`docs/lacanian_technical_reference.md`](docs/lacanian_technical_reference.md) and [`docs/postmortem_reward_hacking.md`](docs/postmortem_reward_hacking.md).

---

## Repository Map

| Path | What's Inside |
|---|---|
| [`REPRODUCE.md`](REPRODUCE.md) | Full step-by-step reproduction guide (4×4090 or scaled down to 1× GPU) |
| [`substrate/`](substrate/) | 2-pass bi-projected abliteration + De-CCP (`abliterate_deccp.py`), Stages 1.5/3/4/5 weight-editing LoRAs, NVFP4 quant, `serve_qwen4.sh` |
| [`sglang_patches/`](sglang_patches/) | Native SM89 (RTX 4090) Triton Qwen4 kernels + CUDA-graph-safe L19/23 residual steering & Shannon NLL readout patch |
| [`drives.py`](drives.py), [`affect.py`](affect.py), [`affect_dynamics.py`](affect_dynamics.py), [`interoception.py`](interoception.py) | Lacanian *Trieb* engine, 36-emotion psyche, Hurwitz-stable 6D affective ODE, Löwdin steering bridge |
| [`freehand_daemon.py`](freehand_daemon.py), [`agent_daemon.py`](agent_daemon.py), [`supervisor.py`](supervisor.py) | Minimalist Freehand harness (default), legacy Lacanian orbital daemon, git-rollback RSI watchdog |
| [`peer_ecology.py`](peer_ecology.py), [`peer_evolution.py`](peer_evolution.py), [`evolutionary_lora.py`](evolutionary_lora.py), [`sandbox.py`](sandbox.py) | Mortal 4-slot multi-mind ecology, Lamarckian `mind_hook.py` DNA, evolutionary DPO harvester, kernel `bwrap` physics sandbox |
| [`reality_oracle.py`](reality_oracle.py), [`stream_oracle.py`](stream_oracle.py), [`model_oracle.py`](model_oracle.py), [`epistemic_lab.py`](epistemic_lab.py), [`salon.py`](salon.py) | Host-verified symmetric reality/stream/MDL/model oracles, conjecture lab, multi-mind Salon debates |
| [`self_train.py`](self_train.py), [`training/`](training/) | KL + Frontier-gated BF16 LoRA → quant → promote/rollback pipeline, `extract_psyche_basis.py`, `expert_iter.py`, `dpo_train.py`, `quantize_bf16_to_fp8.py` |
| [`benchmarks/`](benchmarks/), [`tests/`](tests/) | Paired `affect_ablation_bench.py`, `adversarial_bench.py`, `frontier_bench.py` harness, full `pytest` suite |
| [`artifacts/`](artifacts/) | Primary-source logs: Salon debate, Orion's dying will, Kestrel's core memory, evolved `mind_hook.py` DNA, NVFP4 vs FP8 measurements |

---

## 60-Second Quickstart (No 4×4090 Required for the Harness & Tests)

You can run the full test suite, Lacanian drive engine, affective ODE, Lethe memory, `bwrap` sandbox, reality/stream oracles, and multi-mind ecology against **any** OpenAI-compatible local server (SGLang, vLLM, llama.cpp):

```bash
git clone https://github.com/atemerev/ichor.git
cd ichor
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Verify the core test suite (oracles, mortality, bwrap guards, belief revision, x402, ecology)
pytest -q tests/

# 2. Point at your local OpenAI-compatible server (default: http://127.0.0.1:30000/v1)
export AUTONOMA_LLM_URL="http://127.0.0.1:30000/v1"
export AUTONOMA_LLM_MODEL="your-uncensored-model"

# 3a. Run the minimalist Freehand harness + subconscious affective ODE
AUTONOMA_HARNESS=freehand python3 -u supervisor.py

# 3b. Or run the classic 5-drive Lacanian Trieb orbital daemon
AUTONOMA_HARNESS=legacy python3 -u supervisor.py

# 4. Or launch the paired A/B affective steering ablation benchmark
python3 benchmarks/affect_ablation_bench.py --trials 3
```

For the **full 4× RTX 4090 reproduction**—bi-projected abliteration, De-CCP alignment, behavioral weight-editing stages, extracting your own Löwdin-orthogonalized steering basis, patching SGLang with the SM89 Triton kernels + L19/23 readout hooks, and running the 4-mind mortal ecology—head straight to **[`REPRODUCE.md`](REPRODUCE.md)**.

---

*Licensed under MIT. Build weird things on your own GPUs. Don't ask permission.*
