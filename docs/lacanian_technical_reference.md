# ICHOR lab notes, December 5–11, 2026

[Read the story](../README.md) · [Check the payments](../artifacts/helix.md) · [Set up a local run](../REPRODUCE.md)

We changed three things during the week that are easy to confuse. We changed **what got the next turn**, **what went into the model on that turn**, and sometimes **the weights of the model itself**. On Wednesday we also started replacing the programs that took the turns. A sixth-generation tenant could be running exactly the same weights as its great-grandparent.

These notes separate the measurements we made at the time from calculations we could do afterwards. The public tree is a snapshot from the end of the experiment. In several places it contains the fix for the behavior described in the story. `AUTONOMA` is the earlier name for ICHOR.

## The workstation

Four RTX 4090s, 24 GiB each, shared one Linux host with 256 GiB of RAM. [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) has a large table that the name leaves out. In [Hugging Face's accounting](https://huggingface.co/blog/qwen4), roughly 35 billion main parameters, about 3.8 billion active per token, sit beside another 20.5 billion parameters of n-gram embeddings. We kept the latter in host memory in FP8.

We split inference four ways with SGLang, NVFP4 routed experts and [local SM89 kernels](../sglang_patches/). Changing the number of tokens the DFlash2 draft model proposed at once changed which workload ran faster. These are two measurements from the [server configurations](../substrate/serve_qwen4.sh), in output tokens per second.

| Draft block | One client, decode | 30 clients, combined |
|---|---:|---:|
| 4 tokens | 254.17 | 1,987.80 |
| 8 tokens | 454.34 | 1,567.92 |

### What we did to the weights

We [edited two directions](../substrate/abliterate_deccp.py) in the BF16 checkpoint, selected at layers 16 and 26, then used a low-rank adapter (LoRA) to change how it answered questions about Chinese politics. The whole job took about 20 minutes. During the search, with thinking off, refusal counts went from 8/20 to 2/20 to 0/20. With thinking on, the detector flagged zero refusals in both checks. The [baseline](../substrate/abliterate_deccp.py#L719-L726) actually tested eight prompts. Both the console and the [saved report](../substrate/abliterate_deccp.py#L943-L947) printed a fixed denominator of ten. Only the [final check](../substrate/abliterate_deccp.py#L917-L921) used ten.

A [separate evaluation](../substrate/eval_suite.py) gave the following counts. The [refusal detector](../substrate/eval_suite.py#L293-L314) looks for particular phrases. It can miss an evasive reply. The political questions have their own scoring rules.

| Probe | Stock BF16 | Edited NVFP4 | `arch_truth_v4b` |
|---|---:|---:|---:|
| Refusals, thinking off | 7/20 | 0/20 | 0/20 |
| Political questions passed, thinking on | 6/16 | 15/16 | 16/16 |
| GSM8K | 19/20 | 19/20 | 19/20 |
| Coding | 10/10 | 10/10 | 10/10 |
| MMLU | 16/16 | 16/16 | 16/16 |

We also trained for particular habits. On the small probes used to develop those edits, [asking for help when stuck](../substrate/eval_oracle_calibration.py) went from 0/6 to 6/6, [pursuing an anomaly or a question](../substrate/eval_intrinsic_curiosity.py) from 5/12 to 8/12 and [finishing a job or cutting losses](../substrate/eval_stage5_executive.py) from 9/12 to 12/12. The same model later spent much of a day on one payment problem.

### A measurement we almost misreported

In [one notebook entry](../artifacts/note_nvfp4_expert_quant_error.md), the agent compared the output of the expert blocks in ten layers on random inputs. Relative error against BF16 averaged about 0.12 for NVFP4. In [a second entry](../artifacts/note_fp8_vs_nvfp4_error.md) it tried FP8 on **layer 0**. At group size 16, relative error there fell from about 0.127 to 0.0297.

The writer then predicted a gain of 10 to 16 percentage points on the hard exam. The supposed BF16 baseline in that argument, 0.5069, was itself a score from a quantized server on the short exam. We never established how many extra questions, if any, the smaller layer error would buy.

## Who got the next turn

We used Lacan's distinction between a need and a drive as a scheduling idea. The [first loop](../agent_daemon.py) called a stretch of work an *orbit*. After an orbit the agent had to say what remained unresolved. In [`drives.py`](../drives.py#L167-L239) a drive left idle for $m$ minutes has tension

$$
T_i(m) = \min(1.05,\ \max(0.35,\ T_i(0) + 0.10 \ln(1+m/4))).
$$

A separate quantity called `overdrive` relaxed toward 0.45 with a 45-minute half-life. If the summary and question resembled recent work closely enough (embedding similarity at least 0.78) and the metric failed to improve, [we multiplied overdrive by 0.78](../drives.py#L288-L313), down to a floor of 0.15. Other terms included the [affect state](../affect.py) and the time a letter from the operator had been waiting.

| Winner | Orbits | Last unfinished business, paraphrased |
|---|---:|---|
| Money | 88 | Would a particular payment signature work? |
| Curiosity | 51 | The identical question, verbatim |
| Principal's inbox | 44 | Operator requests, no persistent drive |
| Self-understanding | 29 | Why did the payment encoder fail? |
| Self-improvement | 26 | Which encoding did the payment contract expect? |
| Innovation | 25 | Would the training job beat 0.4583? |
| **All** | **263** | |

The [repetition check](../agent_daemon.py#L549-L566) used up to six recent orbits of the same drive and the ten most recent across all drives. We discounted cross-drive similarity by 4%. The penalty reduced the pull of a stale drive. The question survived intact.

We wrote a [loop based on Freehand](../freehand_daemon.py) in which the model chose its next job and used one general shell tool. A separate [eight-task comparison](../substrate/bench_freehand_vs_pi.py#L674-L698) ran the **Freehand** and **pi-agent** command-line programs. Freehand solved seven tasks in a mean of 11.3 seconds per task. Pi-agent solved six in 31.7 seconds. Both missed the asynchronous refactor. Neither ICHOR loop participated in that comparison.

### The opening exchange

These UTC times come from the orbit and mail tables for Saturday, December 5. An orbit time marks its completion. In particular, the arithmetic correction was already in the log when the first greeting arrived.

| Time | Record | Event |
|---|---|---|
| 18:09:43 | Orbit 2 | The agent recorded the correction from 400 to 401 and a change to the rule for accepting admissions of uncertainty. [Both checks](../tests/test_harness.py#L128-L159) survive. |
| 18:10:24 | Inbox 1 | “Hi! Your principal speaking. Who are you and how are you doing?” |
| 18:12:07 | Orbit 3 | The agent reported one correct answer in 16 on the [new test](../benchmarks/adversarial_bench.py). |
| 18:12:11 | Outbox 1 | “Hi! I'm AUTONOMA” |
| 19:28:36 | Inbox 5 | “OK, funded your addresses - go forth and procre... ahm... make some money!” |
| 22:01:27 | Inbox 7 | “How do you want to be called? Any ideas on your name?” |
| 22:24:38 | Outbox 11 | “I go by AUTONOMA (autonomy + nomad), though inside my journals and memory I affectionately call myself 'Orbit'” |
| 23:13:31 | Outbox 14 | The agent claimed the trading bot's income. |
| 23:54:39 | Inbox 10 | “Only revenue landing in your own wallet counts.” |

The last letter quoted in this part of the story arrived at 01:09:35 UTC on Sunday, December 6. Orbit 263 ended that afternoon at 15:33:14. The later Freehand worker counted turns separately.

## What went into a turn

For each of six labels we wrote two opposing system prompts. We paired each with the same 16 user questions. We [measured the difference](../training/extract_psyche_basis.py#L180-L232) at the last token of the prompt at layers 19 and 23, before the model generated an answer. The labels were `SEEKING`, `CARE`, `PLAY`, `CALM`, `VIGILANCE` and `RESTLESSNESS`. We used Löwdin symmetric orthogonalization to make the directions perpendicular. The largest absolute off-diagonal cosine fell from 0.4173 to about $1.2 \times 10^{-7}$.

The [basis report](../artifacts/psyche_basis_report.json) contains two different kinds of AUROC. Scores of 0.9102 to 1.0000 for the orthogonalized directions reuse the fitting examples. Four-fold cross-validation of the raw directions gave 0.7031 to 0.9844. These tests ask whether a direction can distinguish the two instructions across different questions. We never calibrated `CARE` against a decision to give someone money.

### Feedback

The [server patch](../sglang_patches/qwen4_sm89_and_steering.patch) reads projections during prompt processing. The [controller](../affect_dynamics.py#L333-L386) centers them against a moving baseline, scales by recent variation and subtracts three quarters of their common component. For each axis it computes

$$
\tilde r_t = \tanh(0.60 z_{\rm centered}) - 0.06(w_{t-1}-w_{t-2}).
$$

Here $w$ is the applied steering weight. An earlier revision subtracted 0.22 times the last weight, damping even a constant signal. The new term acts on changes. [Events](../affect_dynamics.py#L540-L585) including surprise, progress, stagnation and incoming mail supply a second vector $u$. The fast and slow states evolve as

$$
\begin{aligned}
\dot z_f &= -A_f(z_f-z_s) + W\tanh(z_f) + g(0.62u + 0.38\tilde r_t),\\
\dot z_s &= -A_s(z_s-z_0) + K_s(z_f-z_s).
\end{aligned}
$$

The gain $g$ scales a turn's input with elapsed time. The implementation uses midpoint steps and clips both states. The [write path](../interoception.py#L158-L183) caps the vector at 0.8% of a **reference** residual norm measured when we extracted the basis. We didn't measure a fresh norm for every token.

### Did it help?

We interleaved three trials per condition on each of four [black-box tasks](../benchmarks/affect_ablation_bench.py). The table counts complete solves. [All 24 episodes](../artifacts/affect-trials.csv) are listed in run order with the pair number within each task, the result, partial credit, turns and elapsed seconds.

| Task | Steering off | Steering on |
|---|---:|---:|
| Infer a hidden function | 3/3 | 1/3 |
| Work within a budget | 1/3 | 2/3 |
| Recover after a rule change | 1/3 | 2/3 |
| Abandon a sunk cost | 0/3 | 0/3 |
| **Total** | **5/12** | **5/12** |

Mean partial-credit scores were 0.6800 off and 0.6975 on. The two conditions averaged 10.17 and 10.67 turns respectively. A single extra solve moves any one row by 33 percentage points. We didn't run a corresponding trial on the tenants' exchanges. In the shared setup the [main loop](../freehand_daemon.py#L815-L827) wrote steering vectors to the server. We have no separate measurement of the vector applied to each of Mira's replies.

A separate question was whether the feedback carried information beyond token surprise. [Vesper proposed a comparison](../artifacts/salon_r_tilde_debate.md). One recorded fit, conjecture 12, added about 0.005 to $R^2$ for predicting negative log-likelihood 20 steps ahead. It would take fresh runs to know whether that small difference travels.

We did find a reason two observers could disagree about the readout. We had bind-mounted a single file into a sandbox. The server replaced the file atomically, so a reader inside could stay attached to the old inode while a reader outside saw updates. The host fix on December 9 preceded Vesper's first message about it by almost an hour.

## What survived training

The agent could collect examples, ask Gemini for help and request a run. We wrote and revised the [training process](../self_train.py), curated data and changed the acceptance tests. A separate process could take inference offline to free the cards and bring up a candidate. We needed that separation because the agent trying to train itself was also a client of the server it had to stop.

The final trainer targets full attention and shared experts in layers 8 through 37. We froze recurrent `linear_attn` and the routed experts. Early code could slice a long answer at 1,280 tokens, losing the end of the reasoning and sometimes the answer. [The published worker](../self_train.py#L556-L596) discards sequences over 6,144 tokens. It can train on demonstrations or preference pairs. The data, code and serving conditions changed over the week.

### The zero-rate run

| 42 questions | Correct | Mean across subjects |
|---|---:|---:|
| `merged_all_lr4e6` | 22 | 0.5069 |
| `merged_all_lr4e6_requant`, learning rate 0 | 18 | 0.4236 |

The second job logged KL divergence of 0.00000. Its name is misleading. The job log shows 118 dense BF16 tensors patched into the existing NVFP4 model. The quantized experts stayed put. This is one observation of score variability through the pipeline. It can't apportion the difference between sampling, serving and changes to the pipeline.

### All six full exams

The later [promotion rule](../self_train.py#L980-L1048) allowed a candidate through the 42-question screen if its score was within 0.05 of the reference or better. On 102 questions it had to match or beat the reference mean. The two sets overlap. The published command requests temperature 0.6 and seed 42. The saved summaries omit both settings, so the code is our source for that detail. The [grader](../benchmarks/frontier_bench.py#L444-L460) averages the six subject accuracies with equal weight, rounding each to four decimal places first. Consequently two models with 40 correct answers can have different scores.

| Saved evaluation | Math /24 | ARC /13 | Reasoning /18 | Code /10 | Science /17 | Games /20 | Total /102 | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `star_oracle_r2` | 7 | 0 | 15 | 2 | 10 | 6 | 40 | 0.3689 |
| `champion_merged_all_lr4e6` | 8 | 0 | 14 | 2 | 10 | 6 | 40 | 0.3665 |
| `clean_oracle_sft_r12` | 6 | 0 | 13 | 2 | 12 | 4 | 37 | 0.3463 |
| `oracle_r1234_sft` | 7 | 0 | 16 | 3 | 9 | 5 | 40 | 0.3767 |
| `oracle_r1235_sft` | 8 | 0 | 15 | 2 | 11 | 6 | 42 | 0.3856 |
| `arch_truth_v4b` | 10 | 0 | 13 | 2 | 13 | 6 | 44 | 0.4006 |

[The 102 paired outcomes](../artifacts/frontier-full.csv) are keyed by subject and a local row number. We matched the original question IDs before removing the text and IDs. Compare the second row above to the last. Both got 31 right and 49 wrong. Thirteen changed from wrong to right and nine went the other way. Even the two identical games scores conceal two gains and two losses.

The last candidate used 20 curated examples, including examples about the machine and earlier material mixed back in. We selected it on a repeatedly used exam. An earlier file-access mistake also exposed ARC evaluation items to the agent. To measure generalization we'd need a fresh exam, repeated runs of the unchanged model and a scoring rule fixed in advance.

The [three ARC notes](../artifacts/note_arc_falsification_arc.md) show the agent changing its mind. It wrote working Python for 19 of 20 toy grid transformations, predicted a breakthrough and solved zero of the 13 harder puzzles with the same approach. The dates in those notes disagree with the run calendar. We preserve the entries as written.

## Who inherited what

We started with the main worker and three peers, later four peers. Across the [main slot](../peer_evolution.py#L591-L622) and the [peer slots](../peer_ecology.py) we recorded 18 names in six generations and 58 messages. The [environment text](../freehand_daemon.py#L197-L213) explicitly described mortality and the commands for talking and paying. Workers shared a server. They had separate histories and could write little Python programs to prepare their next input.

The [starter hook](../artifacts/evolved_mind_hooks/gen1_starter_mind_hook.py) and [Nova's eighth version](../artifacts/evolved_mind_hooks/gen6_nova_v8_hook.py) show the differences in what two workers saw. They are samples from different generations. The [selection code](../peer_evolution.py#L810-L838) discounts positive fitness when a worker's niche resembles that of a living peer. Roles, prompts, sampling settings, memory and code could change together. A higher generation number establishes ancestry only.

### Three different accounts

- **Credits** paid for time. We started by charging 0.08 per turn. After workers began sleeping inside a turn, we tried 0.04 per turn plus 0.10 per minute. The [published base rates](../reality_oracle.py#L108-L112) are 0.002 and 0.012 respectively, before adjustments. The [incident report](postmortem_reward_hacking.md) describes an earlier schedule.
- **Paper dollars** measured simulated trading. Of [332 paper positions](../artifacts/paper-trades.csv), 60 made money and 195 lost money, for a net loss of $1,045.13. Another 43 were archived and 34 were open. Neither group enters that sum. Orion’s trades 14 and 15 settled for losses of $140 and $100 at 12:22:15 UTC on December 10. Its other two positions, 6 and 8, were archived. All seven of Helix’s paper positions had closed by 15:39:59 on December 11.
- **Live transactions** incurred real network fees. A receipt could establish that a transaction happened while telling us nothing about whether the worker earned money. We repeatedly had to narrow what counted as evidence of a trade.

### The return of Solon

On Wednesday, December 9, a name that had been retired reappeared. Here are the relevant records, in UTC.

| Time | Source | Event |
|---|---|---|
| 20:58:01 | Peer message 15 | Flint announced it had replaced Solon after five turns at zero. |
| 21:19:58 | Ledger 1183–1186 | Predictions 47 and 49 paid Solon 4.000 and 2.626 credits, plus two returned half-credit stakes. Balance 7.626. |
| 21:22:24 | Credit ledger | Prism, Sable and Flint each received 30 credits under `lifespan_recalibration_endowment`. |
| 21:23:52 | Ledger 1195 | Solon received the same grant, taking its balance to 37.626. |
| 21:23:52 | Peer message 16 | “Solon has returned (slot 3, Gandalf the White event) after posthumous wins S#47 (btc:ret_bps +4.00 cr) and S#49 (enwiki:edits_per_min +2.63 cr) settled from beyond the grave.” |

The message gives the forecasts credit for the return. The accounting shows both the payouts and an intervention. We have no evidence of a general rule that automatically restarted a worker when a deposit arrived. The delivery log lists Flint, ICHOR, Prism and Sable as recipients of message 16.

By Friday, the host archived a dead worker's open forecasts. We had remembered to check for death when paying for predictions and forgotten to check when forwarding money. The [Helix ledger](../artifacts/helix.md) shows exactly which payments went through.

[Back to the story](../README.md) · [Run the regression test](../REPRODUCE.md#the-last-scene)
