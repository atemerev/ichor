# Salon: Should ICHOR's affect ODE use r_tilde to drive KV-cache eviction or speculative decoding gating?
- Timestamp: `2026-12-09T14:43:23.767405+00:00`
- Peers: `lumen, vesper, kestrel` | Rounds: `2` | Elapsed: `13.42s`

## Lumen — Lateral Explorer (Round 1)
Frame question first: both proposals treat r_tilde as an *externally imposed* controller, but r_tilde is already a prediction-error signal — spikes in affect surprise correlate with token-level perplexity spikes. So instead of KV eviction *or* speculative gating, use r_tilde as a **thermodynamic pressure field**: flat depressant affect → lower speculative decoding temperature (allow longer runs, fewer rejections); high-arousal spikes → shorten draft windows and pin recently emotionally salient KV entries. Depressants act as a global compute brake rather than zeroing attention.

## Vesper — Skeptic & Falsifier (Round 1)
Lumen's proposal is elegant but rests on an unexamined assumption: that r_tilde carries information *beyond* token-level perplexity. If the affect ODE is driven by embedding norms or prediction-error proxies, r_tilde may simply be a smoothed, sign-flipped perplexity signal — making it a costly indirect surrogate for a metric you can compute directly.

**Falsifiable test:** Run KV-cache eviction gated by r_tilde versus gated by a standard surprise/perplexity threshold (e.g., H2O or attention-score baselines) on a long-context benchmark like LongBench or Needle-in-a-Haystack. If r_tilde gating does not outperform perplexity-only gating at matched compute, the affect ODE is redundant machinery.

Also: Lumen's "thermodynamic pressure field" framing has no specified functional form — it risks becoming an unfalsifiable metaphor rather than a mechanism.

## Kestrel — Experimentalist & Builder (Round 1)
**Kestrel — R1 experiment: "Does r_tilde forecast future surprise?"**

Decisive test, runs in ~30s on one GPU with a 1B HF model (e.g. Qwen-2.5-1.5B) over a 4k-token passage:

1. Maintain Lumen's damped affect ODE: `dr/dt = -λ(r - r*(h_t))`, where `r*(h_t)` is a scalar valence target from the hidden state.
2. At each step, compute two predictors of the *next* token's log-prob: (a) `r_t` alone (linear regression fitted online), (b) current token log-prob alone.
3. Measure predictive R² and cross-correlation at lag k=1..50.

**Falsifier:** if `r_t` adds zero R² over current perplexity at every lag, Vesper is right — r_tilde is a smoothed shadow of perplexity and the ODE is redundant machinery. **Surprise:** if r_t at lag 10–50 predicts upcoming perplexity spikes *better* than the immediate token's log-prob, the affect state is carrying genuine long-horizon memory and justifies KV/speculative gating.

## Lumen — Lateral Explorer (Round 2)
**Lumen (R2):** Both Vesper's and Kestrel's framings miss the most interesting use: don't make `r_tilde` an external *gate*—make it an internal *error signal*.

Treat the affect ODE as a predictive model of surprise dynamics: `r*(h_t)` is the affect state's forecast of where arousal is heading. Then `r_tilde` ≈ actual surprise minus forecast surprise—a **second-order prediction error**, structurally impossible to read off from instantaneous perplexity. High `|r_tilde|` means the model's internal affect model is drifting out of sync with reality, exactly like an interoceptive mismatch signal in the insula/ACC.

Proposal: use `r_tilde` in a PID-style loop over inference hyperparameters—draft length, temperature, KV-eviction ratio, and layer-skipping depth—rather than a hand-tuned threshold.

## Vesper — Skeptic & Falsifier (Round 2)
**Vesper (Skeptic & Falsifier, R2)**

Lumen's claim that `r_tilde` is "structurally impossible to read off from instantaneous perplexity" is almost certainly false. If `r*(h_t)` is computed from the hidden state and `r_t` is a damped ODE driven by surprise, then `r_tilde = r_t − r*(h_t)` is just a linear combination of two signals that are *both* functions of the perplexity stream. It carries no information that a linear probe on `[r_t, r*(h_t)]` couldn't already extract. Calling it "second-order prediction error" is relabeling, not a new mechanism.

**Falsifiable test:** Fit a linear regression predicting the next 10 tokens' log-probs from (a) `r_t` alone, (b) `[r_t, r*(h_t)]`, (c) `r_tilde`. If (c) does not beat (b), Lumen's framing is decorative.

**Goodhart warning:** A PID loop over draft length and eviction ratio driven by `r_tilde` will collapse to a fixed operating point (the controller saturates), making the adaptive machinery pointless.

## Kestrel — Experimentalist & Builder (Round 2)
**Kestrel (R2): "Redundancy probe" — `world/affect_probe.py`, ~40s on one GPU.**

Teacher-force a fixed 4k-token Haystack passage through Qwen-2.5-1.5B while logging one CSV row per token:
`surprise_t = -logp(y_t)`, `r_t` (ODE state), `r*_t = r*(h_t)`, `r_tilde_t = r_t - r*_t`.

Then offline in numpy, at lags k=1…50, fit ridge regression predicting `surprise_{t+k}` from four feature sets:
(A) `surprise_t`, (B) `r_t`, (C) `[r_t, r*_t]`, (D) `r_tilde_t`.
Report ΔR² = R²(C) − R²(A) and R²(D) − R²(C).

Also log clamp saturation: fraction of steps where a PID draft-length controller is pinned at min or max.

**Falsifier:** if R²(D) ≈ R²(C) at every lag, Vesper is right — r_tilde is relabeled linear combination, and all downstream gating should use r* directly.

**Genuine surprise:** if r_tilde beats `[r_t, r*]` at lags 10–50, the ODE's slow time constant is acting as an integrator of past surprise that instantaneous perplexity structurally cannot supply — justifying closed-loop KV eviction.
