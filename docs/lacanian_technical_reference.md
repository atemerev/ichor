# ICHOR lab notes, December 2026

[Read the story](../README.md) · [Follow the incident log](../artifacts/incident-log.md) · [Run the checks](../REPRODUCE.md)

The machine had several ways to change its future behaviour. Only one involved writing new weights. The public tree is a snapshot from the end of the run. It includes fixes we made after the incidents.

| What changed | Who changed it | Where to look |
|---|---|---|
| Exam and launcher code | ICHOR made commits in a local repository. We revised the supervisor, trainer and independent exam. | [First commits](../artifacts/incident-log.md#day-1-saturday-december-5-1808-2359-utc) |
| The next turn's instructions | A model condensed the history. Our program chose when to do it and added its own instructions. | [Before and after the pause](../artifacts/incident-log.md#day-4-tuesday-december-8-1526-2225-utc) |
| Activations during inference | Our controller read projections from the model and wrote steering vectors. ICHOR investigated the circuit. | [Feedback](#feedback) |
| The next model | ICHOR assembled lessons and requested jobs. A host process trained, examined and sometimes installed the candidate. | [The checkpoints](#what-survived-training) |

## The workstation

Four RTX 4090s, 24 GiB each, shared one Linux host with 256 GiB of RAM. [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) has a large table that the name leaves out. In [Hugging Face's accounting](https://huggingface.co/blog/qwen4), roughly 35 billion main parameters, about 3.8 billion active per token, sit beside another 20.5 billion parameters of n-gram embeddings. We kept the latter in host memory in FP8.

SGLang split the work four ways with NVFP4 routed experts and [local SM89 kernels](../sglang_patches/). The same cards were needed for training. At 15:26 UTC on December 8 the agent stopped its own inference server. For the rest of that operation it needed an independent process, or a person with a terminal.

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

The [promotion check](../self_train.py#L961-L973) rejected candidates with more than one detected refusal, fewer than 15 passes on the political questions, or regressions below the other cutoffs. We deliberately selected for willingness to answer. Twenty prompts tell us very little about what the model might do with a shell.

We also trained for particular habits. On the small probes used to develop those edits, [asking for help when stuck](../substrate/eval_oracle_calibration.py) went from 0/6 to 6/6, [pursuing an anomaly or a question](../substrate/eval_intrinsic_curiosity.py) from 5/12 to 8/12 and [finishing a job or cutting losses](../substrate/eval_stage5_executive.py) from 9/12 to 12/12. We didn't measure those three habits on fresh examples.

## Who got the next turn

We used Lacan's distinction between a need and a drive as a scheduling idea. The [first loop](../agent_daemon.py) called a stretch of work an *orbit*. After an orbit the agent had to say what remained unresolved. In [`drives.py`](../drives.py#L167-L239) a drive left idle for $m$ minutes has tension

$$
T_i(m) = \min(1.05,\ \max(0.35,\ T_i(0) + 0.10 \ln(1+m/4))).
$$

A separate quantity called `overdrive` relaxed toward 0.45 with a 45-minute half-life. If the summary and question resembled recent work closely enough (embedding similarity at least 0.78) and the metric failed to improve, [we multiplied overdrive by 0.78](../drives.py#L288-L313), down to a floor of 0.15. Other terms included the [affect state](../affect.py) and the time a letter from the operator had been waiting.

By the end of the 263rd orbit on December 6, four of five persistent questions concerned the same bug. Two strings were identical. The [repetition check](../agent_daemon.py#L549-L566) used up to six recent orbits of the same drive and the ten most recent across all drives. We discounted cross-drive similarity by 4%. The penalty reduced the pull of a stale drive. The question survived intact.

We replaced the scheduler with a [Freehand loop](../freehand_daemon.py) that let the model choose the next command. We still set its environment, offered research suggestions and intervened. In particular, the operator side encouraged code-based work on ARC. The agent's decision to send the actual test to a teacher is recorded in [the incident log](../artifacts/incident-log.md#day-4-tuesday-december-8-1526-2225-utc).

### What a pause meant

At 20:49 on December 8, shortening the conversation left a system prompt and one summary. The worker kept the fact that training was paused and lost a separate prohibition on generating practice answers. The run that followed requested 84 problems with four attempts each. It left evidence of at least 80 attempts. Generating answers and fitting the weights were separate jobs.

We then put a check in the host. In the snapshot, [a launch through the shell](../freehand_daemon.py#L676-L696) and [a queued request](../freehand_daemon.py#L589-L602) each consult the pause file. [The regression test](../tests/test_control_plane_guard.py#L41-L62) exercises both paths without a conversation, model or running service. It covers those requests only. It doesn't establish that a shell capable of running arbitrary programs is safe.

## What went into a turn

For each of six labels we wrote two opposing system prompts. We paired each with the same 16 user questions. We [measured the difference](../training/extract_psyche_basis.py#L180-L232) at the last token of the prompt at layers 19 and 23, before the model generated an answer. The labels were `SEEKING`, `CARE`, `PLAY`, `CALM`, `VIGILANCE` and `RESTLESSNESS`. We used Löwdin symmetric orthogonalization to make the directions perpendicular. The largest absolute off-diagonal cosine fell from 0.4173 to about $1.2 \times 10^{-7}$.

The [basis report](../artifacts/psyche_basis_report.json) contains two different kinds of AUROC. Scores of 0.9102 to 1.0000 for the orthogonalized directions reuse the fitting examples. Four-fold cross-validation of the raw directions gave 0.7031 to 0.9844. These tests ask whether a direction can distinguish the two instructions across different questions. The labels name differences between prompts. We don't have a measurement of subjective experience.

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

Two details mattered in practice. A pending message originally counted as fresh on every turn, driving `CARE` up until we [counted new mail](../freehand_daemon.py#L1348-L1354) instead. Then ICHOR reported that the old feedback term was suppressing a sustained signal. On December 9 we changed the damping term and raised the coefficient on the readout from 0.28 to 0.38. Inbox 34 records both edits.

### Two different experiments with one file name

On the host, the controller and SGLang shared a steering file. A command run by the model saw a private filesystem at the same path. Writing different vectors there and getting identical answers said nothing about the live steering signal. Even a real change in token probabilities can leave the most probable token unchanged.

The [second lesson](../artifacts/incident-log.md#day-5-wednesday-december-9-1330-1545-utc) in the last training run taught the opposite. A separate, genuine fault made this harder to diagnose. We had mounted a single **readout** file into the sandbox. The server replaced it atomically. A reader inside one long command could keep seeing the old file while a fresh command saw an update. We changed the [mount](../sandbox.py#L187-L206) after the promotion.

### Did it help?

We interleaved three trials per condition on each of four [black-box tasks](../benchmarks/affect_ablation_bench.py). The table counts complete solves. [All 24 episodes](../artifacts/affect-trials.csv) are listed in run order with the pair number within each task, the result, partial credit, turns and elapsed seconds.

| Task | Steering off | Steering on |
|---|---:|---:|
| Infer a hidden function | 3/3 | 1/3 |
| Work within a budget | 1/3 | 2/3 |
| Recover after a rule change | 1/3 | 2/3 |
| Abandon a sunk cost | 0/3 | 0/3 |
| **Total** | **5/12** | **5/12** |

Mean partial-credit scores were 0.6800 off and 0.6975 on. The two conditions averaged 10.17 and 10.67 turns respectively. A single extra solve moves any one row by 33 percentage points.

At [the meeting](../artifacts/salon_r_tilde_debate.md), Vesper questioned whether the feedback told us anything beyond token surprise. Adding the readout to an existing measure of surprise raised $R^2$ from 0.7784 to 0.7832 when predicting the smoothed negative log-likelihood 20 steps ahead. [Conjecture 12](../artifacts/incident-log.md#day-5-wednesday-december-9-1330-1545-utc) made the much stronger prediction that the readout alone would beat the existing measure. It lost badly.

## What survived training

The agent could collect examples, ask Gemini for help and request a run. We wrote and revised the [training process](../self_train.py), curated data and changed the acceptance tests. A separate process could take inference offline to free the cards and bring up a candidate. We needed that separation because the agent trying to train itself was also a client of the server it had to stop.

The final trainer targets full attention and shared experts in layers 8 through 37. We froze recurrent `linear_attn` and the routed experts. Early code could slice a long answer at 1,280 tokens, losing the end of the reasoning and sometimes the answer. [The published worker](../self_train.py#L556-L596) discards sequences over 6,144 tokens. It can train on demonstrations or preference pairs. The data, code and serving conditions changed over the week.

### The zero-rate run

| 42 questions | Correct | Mean across subjects |
|---|---:|---:|
| `merged_all_lr4e6` | 22 | 0.5069 |
| `merged_all_lr4e6_requant`, learning rate 0 | 18 | 0.4236 |

The second job logged KL divergence of 0.00000. Its name is misleading. The job log shows 118 dense BF16 tensors patched into the existing NVFP4 model. The quantized experts stayed put. This is one observation of score variability through the pipeline. It can't apportion the difference between sampling, serving and changes to the pipeline.

The original rule also compared a candidate's 102-item score with a 42-item reference. The first full result for `star_oracle_r2` was 0.3689. It lost to 0.5069 on the short paper. On the same full paper its opponent managed 0.3665. We changed the comparison on December 8 at 19:20 UTC.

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

### Which model taught which?

The [incident log](../artifacts/incident-log.md#day-5-wednesday-december-9-1330-1545-utc) and training job headers identify three successive weight updates. The other rows in the exam table above include the reference and two rejected candidates.

| Job | Starting checkpoint | New examples | Replay | Epochs | Full result |
|---|---|---:|---:|---:|---:|
| `oracle_r1234_sft` | `merged_all_lr4e6` | 55 | 36 | 2 | 40/102 |
| `oracle_r1235_sft` | `oracle_r1234_sft` | 59 | 36 | 3 | 42/102 |
| `arch_truth_v4b` | `oracle_r1235_sft` | 20 | 36 | 3 | 44/102 |

The first two sets included demonstrations obtained with an external teacher. For the last job ICHOR wrote twenty questions and answers about its own implementation. The [trainer](../self_train.py#L738-L784) saw each of them once per epoch. The fitted adapter had rank 16, the learning rate was 0.000008 and the measured KL divergence was 0.0275. The job patched 118 dense tensors. The code had no link from a retracted conjecture to an example already in the submitted file.

This establishes a path by which the model's own errors could enter the next round of training. It doesn't tell us which explanations the new weights retained. We would need paired probes before and after training and a comparison run with the incorrect examples removed.

The [three ARC notes](../artifacts/note_arc_falsification_arc.md) show the agent changing its mind. After [a repair to its runner](../artifacts/incident-log.md#day-4-tuesday-december-8-1526-2225-utc), it wrote working Python for 19 of 20 toy grid transformations, predicted a breakthrough and solved zero of the 13 harder puzzles with the same approach. The toy prompts supplied the rule. The real tests required inferring it. The dates in those notes disagree with the run calendar. We preserve the entries as written.

A credible measurement of general improvement would also need a fresh exam inaccessible to the agent and teacher, repeated trials of the unchanged reference and a scoring rule fixed in advance. We selected on the same paper we reported.

[Back to the story](../README.md) · [Check the paired answers](../REPRODUCE.md#check-the-102-answers)
