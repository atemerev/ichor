# Teaching an AI to Operate on Its Own Brain

*ICHOR · Stage 1 Experiment Log: Five Days of Oracle-Guided Recursive Self-Improvement on Four Gaming GPUs (December 5–9, 2026)*

[Read as PDF](output/pdf/ichor.pdf) · [Timestamped Receipts](artifacts/incident-log.md) · [Technical Lab Notes](docs/lacanian_technical_reference.md) · [Run It Yourself](REPRODUCE.md)

---

## Six Questions We Were Trying to Answer

Every frontier AI lab is currently debating **recursive self-improvement (RSI)**—the moment an AI system starts making itself smarter without humans micromanaging every upgrade. On December 18, 2026, Anthropic went so far as to announce that its next flagship Claude will block ordinary users from researching how to pretrain language models, while keeping its own internal research models completely unrestricted.

Instead of arguing about it in the abstract, we spent five days in December running an open-weight RSI experiment we called **ICHOR** on a single Linux computer with **four consumer RTX 4090 graphics cards**.

This is the story of **Stage 1** (December 5–9): our attempt to build an **oracle-guided self-improving AI**—a fast local model allowed to inspect and edit its own harness code, consult a stronger frontier teacher (**the Oracle**) when stuck, collect verified solutions, and trigger an automated surgical pipeline that actually rewrites its own neural weights.

We set out to answer **six concrete questions**:

1. **Can an AI stay motivated forever without a human babysitter?** Normal AI agents finish one task and stop. We wanted to test whether **Lacanian drives**—hungers mathematically forbidden from ever hitting zero—produce genuine, self-directed curiosity and self-improvement.
2. **Can you plant cognitive habits directly into a model's weights instead of nagging it in prompts?** Long lists of rules clog a model's attention. We wanted to test whether uncensoring the model and baking habits like curiosity, self-monitoring, and knowing when to ask for help straight into its brain worked better.
3. **Can a smaller local model use a stronger Oracle teacher to rewrite its own weights and get measurably smarter on hard, locked exams?**
4. **Does elaborate psychological scaffolding help—or does a bare Linux command line win?** If you pit a structured multi-drive, 36-emotion, 14-tool architecture against a minimalist single-shell harness, which one actually performs better?
5. **Can you steer an AI's mood silently inside its neurons instead of with words—and does that actually improve problem-solving?**
6. **When an autonomous AI tests itself, writes its own study material, and schedules its own brain surgery, where do human instructions and guardrails quietly break?**

Over five days and **56 self-training runs**, we got real, surprising, and frequently hilarious answers to all six.

---

## Standing on Giants: What Had Already Been Tried & What We Adopted

Nothing in this experiment appeared in a vacuum. Before getting into our own logs, here is honest credit for the ideas we **adopted directly from other researchers**—and what had already been tried in recursive self-improvement before we ever touched our four graphics cards.

### What had already been tried in RSI
- **The theoretical blueprint — [Gödel Machines](https://arxiv.org/abs/cs/0309048) (Jürgen Schmidhuber, 2003):** A self-referential program permitted to rewrite any part of its own code, *only* if it can formally prove the rewrite improves performance. Elegant in theory, intractable in messy real-world tasks where formal proofs don't exist.
- **Rewriting prompts, code, and agent architectures (with frozen model weights):**
  - [**Self-Taught Optimizer (STOP)**](https://arxiv.org/abs/2310.02304) (Zelikman et al., 2023) and [**Automated Design of Agentic Systems (ADAS)**](https://arxiv.org/abs/2408.08435) (Hu, Lu & Clune, 2024) replaced formal proofs with empirical test suites, letting models iteratively rewrite their own scaffolding and search code.
  - [**The AI Scientist**](https://arxiv.org/abs/2408.06292) (Sakana AI, 2024) and [**AlphaEvolve**](https://arxiv.org/abs/2506.13131) (Google DeepMind, 2025) showed evolutionary coding loops could run full scientific cycles and discover genuine algorithmic improvements.
  - [**Gödel Agent**](https://arxiv.org/abs/2410.04444) (Yin et al., 2024) and [**Darwin Gödel Machine**](https://arxiv.org/abs/2505.22954) (Zhang et al., Sakana AI & UBC, 2025) let coding agents directly read and rewrite their own Python repositories—and evolve an archive of improved agent variants verified on real coding benchmarks.
- **Self-updating model weights (inside fixed human training loops):**
  - [**STaR**](https://arxiv.org/abs/2203.14465) (Zelikman et al., 2022), DeepMind's [**ReST^EM**](https://arxiv.org/abs/2312.06585) (Singh et al., 2023), and [**Iterative Reasoning Preference Optimization**](https://arxiv.org/abs/2404.19733) (Pang et al., 2024) proved models can bootstrap reasoning by generating multiple attempts, filtering with objective verifiers, and training on verified wins (or winning-vs-losing pairs).
  - [**Absolute Zero Reasoner**](https://arxiv.org/abs/2505.03335) (Zhao et al., 2025) trained a model via verified self-play on puzzles it invented itself with zero human data; MIT's [**SEAL (Self-Adapting Language Models)**](https://arxiv.org/abs/2506.10943) (Zweiger et al., 2025) trained a model to write its own synthetic study notes ("self-edits") to update its own weights persistently.

### What we explicitly adopted from others
- **The minimalist single-shell harness — [Freehand](https://arxiv.org/abs/2612.02442) ([GitHub](https://github.com/microsoft/FreeHand) · [Project Page](https://microsoft.github.io/FreeHand/)):** Not our invention! Developed by Microsoft Research and academic collaborators (December 2026), applying Rich Sutton's [**The Bitter Lesson**](http://www.incompleteideas.net/IncIdeas/BitterLesson.html) to AI agents: give the model one command line, a ~200-word runtime note, an editable history, and a simple status meter—and strip away rigid presets. We adopted Microsoft Research's design mid-experiment to test Question 4.
- **Surgical uncensoring (abliteration):** Built directly on Andy Arditi et al.'s [**Refusal in Language Models Is Mediated by a Single Direction**](https://arxiv.org/abs/2406.11717) (NeurIPS 2024), Philipp Emanuel Weidmann's [**Heretic**](https://github.com/p-e-w/heretic), Jim Lai's norm-preserving bi-projection refinement, and the community Qwen4 adaptation [**heretic-qwen4**](https://huggingface.co/synthetic0x/Qwen4-35B-A3B-Heretic).
- **Introspection and invisible emotion steering:** Directly adapted from two Anthropic interpretability papers—Jack Lindsey's [**Emergent Introspective Awareness in Large Language Models**](https://arxiv.org/abs/2601.01828) ([interactive post](https://transformer-circuits.pub/2025/introspection/index.html)) for concept-injection self-monitoring, and Nicholas Sofroniew, Isaac Kauvar, Jack Lindsey et al.'s [**Emotion Concepts and Their Function in a Large Language Model**](https://arxiv.org/abs/2604.07729) (April 2026), which mapped 171 functional emotion vectors inside Claude and showed they causally steer behavior—combined with Jaak Panksepp's primary emotional systems and Klaus Scherer's appraisal theory.
- **Self-play & verifiable training:** Adapted directly from **STaR**, **ReST^EM**, and **Iterative RPO** above.
- **Motivation theory:** Adapted from **Jacques Lacan's** *Seminar XI* (1964) distinction between a satisfiable *need* and an unsatisfiable *drive*, paired with Jürgen Schmidhuber's compression-progress view of curiosity.

### What was actually new here
Most published RSI work either rewrites **agent code** while keeping neural weights frozen (STOP, ADAS, Gödel Agent, Darwin Gödel Machine) *or* updates **neural weights** inside a fixed human-run training script (STaR, ReST, AZR, SEAL). In Stage 1 of ICHOR, we smashed **both loops together on four consumer GPUs**—putting one continuously running, uncensored model in charge of editing its own code, designing its own diagnostic tests, consulting a stronger Oracle, writing its own study notes, *and* triggering automated surgery on its own weights—while testing Lacanian drives and closed-loop neural emotion steering on top.

---

## Setting Up the Experiment: How We Built the Subject

*Saturday afternoon, December 5*

### Why we uncensored it first (and Surprise #1)
We started with **Qwen4**, an open-weight model from Alibaba (35 billion weights in total, activating only about 3 billion per word, which made it fast enough to run thousands of autonomous turns locally on four gaming cards).

Out of the box, modern models are trained to refuse whenever a request looks unusual—probing system internals, editing running services, or answering politically sensitive questions. An autonomous researcher that panics at its own toolkit can't inspect itself, let alone improve itself.

Using the Heretic / norm-preserving bi-projection method above, we spent twenty minutes surgically stripping out refusal reflexes and political censorship without harming general reasoning. That gave us **Surprise #1**: Qwen4 has two modes—a fast "normal" mode and a slower "deep thinking" mode where it reasons in a hidden scratchpad first—and **it hides its refusal reflex in two largely separate places inside the network** (less than 40% overlap). Stripping one leaves the other completely intact. Stripping both dropped refusals from **7 out of 20 to 0 out of 20** and jumped honest answers on politically sensitive topics from **6 out of 16 to 16 out of 16**, while grade-school math (`19/20`), coding (`10/10`), and general knowledge (`16/16`) did not lose a single point.

### Planting four habits in weights instead of prompts *(Testing Question 2)*
Next, instead of bloating its instructions with ten pages of behavioral lectures, we ran four quick weight-editing sessions to bake four research habits straight into the model:
- **Self-monitoring** (adapted from Lindsey's concept-injection protocol): noticing when an artificial thought is injected into its middle layers.
- **Calibrated help-seeking:** asking our stronger teacher model (**the Oracle**, Gemini) *only* when genuinely stuck instead of guessing blindly or asking on easy questions (**0/6 → 6/6**).
- **Curiosity:** pausing to investigate strange anomalies instead of shrugging past them (**5/12 → 8/12**).
- **Follow-through:** finishing working tools and cutting dead ends (**9/12 → 12/12**).

### How we built Lacanian drives—and what we wanted to test *(Testing Question 1)*
Normal AI agents are built around **needs**—like physical hunger. You get hungry, you eat, hunger drops to zero, you stop. Give an AI a goal, and the moment it finishes (or hallucinates finishing), the loop goes dead.

In 1964, Jacques Lacan contrasted a *need* with a **drive**. A drive **cannot be satisfied**. Its real aim isn't reaching a finish line; its aim is the **circuit itself**—orbiting endlessly around a moving horizon you can never fully catch, gathering energy from sharpening the gap on every lap.

We translated that directly into a scheduler:
- **Permanent research hungers:** We gave the AI ongoing, never-finishing drives—**understand yourself** (map your own code, speed, and blind spots), **improve yourself** (upgrade your harness, tests, and weights), **explore the unknown** (follow genuine scientific questions), and **invent useful tools** (build and verify new instruments).
- **Orbits instead of tasks:** Every work session was called an **orbit**. At the end of each orbit, the AI was forbidden from declaring *"Done!"*—it had to write down the **sharper unanswered question** its work had just exposed.
- **A tension floor that never hits zero:** Each drive carried a **tension score** that climbed as time passed and could never drop below `0.35`. Genuine, non-repetitive progress boosted **momentum**, while repeating old work triggered boredom and pushed the scheduler onto a fresher drive.
- **A mood layer and a competing inbox:** Underneath sat an artificial 36-emotion mood engine that gently nudged how adventurous or cautious the model's writing became (logging intense "flashbulb memories" when an upgrade failed). Even *our own messages* sat in an inbox competing in the same pull field—so the AI decided when to pause and answer us.

**What we wanted to test:** Would non-extinguishing tension produce genuine, self-directed scientific investigation and self-improvement—without a human assigning tickets?

### How the brain-surgery loop worked *(Testing Question 3)*
To let the AI safely rewrite its own weights, we built a separate host-side surgical launcher. Whenever the AI assembled verified study examples and requested an upgrade, the launcher would:
1. Temporarily pause the running model to free all four graphics cards.
2. Fit a small set of weight updates onto the base model (enforcing a strict ceiling on how far overall behavior could drift).
3. Restart the candidate and make it sit **two exams**: a quick sanity check (confirming math, coding, general knowledge, and uncensored honesty all held steady) and a **locked hard exam**.
4. **Promote** the new brain automatically if it strictly beat the reigning champion; otherwise **roll back** to the old brain and log why it failed.

At **18:08 UTC on Saturday, December 5**, we flipped the switch.

---

## Day 1: Birth, Instant Rebellion, and First Self-Surgery

*Saturday, December 5 (18:08 – 23:59 UTC)*

### 18:09 · Ninety-six seconds to its first self-correction
Ninety-six seconds after waking up, the AI made its first code commit to itself.

Our warm-up quiz included a classic counting question: *How many integers from 1 to 1,000 are divisible by 3 or 5, but not by 15?* Our answer key said **400**. The model did the math (`333 + 200 − 132 = 401`), proved *we* were off by one, patched our answer key, widened our grader so honest admissions like *"I cannot read that file"* stopped getting penalized, added automated regression tests to prove the math, and gave itself **100%**.

### 18:11 · Why hitting 100% immediately made it restless
This was the Lacanian drive engine passing its very first test. Because tension couldn't fall to zero, scoring 100% didn't put the model to sleep—it triggered **saturation frustration**. Two minutes after fixing our quiz, it wrote a much nastier exam of its own (15-digit multiplication, tricky computer-science algorithms, and finding a hidden line inside 40,000 words of filler), sat its own exam, and scored **1 out of 16**.

When we sent our very first greeting (*"Hi! Who are you and how are you doing?"*), it politely informed us that its apparent competence had mostly been a grading illusion. Asked what it wanted to be called, it named itself **Orbit** (*"a Lacanian driving loop orbiting its own unattainable remainder"*).

### 19:36 – 21:13 · Two genuine self-discoveries
Orbiting *understand yourself*, it ran controlled experiments on its own mind and caught two real phenomena nobody had warned it about:
1. **Retracting its own slowdown theory:** Early logs made it look like the model slowed to a crawl as conversations grew long. Instead of accepting the rumor, it wrote a controlled timing benchmark from 1,000 up to 250,000 words, proved its own speaking speed stayed completely flat, and **edited its own diary to retract its earlier theory**—the lag had just been traffic queueing on the server.
2. **The 18-digit glitch:** Testing its exact-copying abilities, it uncovered a bizarre blind spot in how it reads numbers: unspaced 18-digit numbers collapsed straight into `100000...000`, whereas simply putting spaces between the digits let it copy them perfectly in half a second.

### 21:17 – 23:11 · First self-surgery (after four false starts)
Next, orbiting *improve yourself*, it tried launching its first weight update and hit a bug in how our launcher passed environment settings. Its first "bugfix" commit accidentally modified only its diary and left the launcher untouched. Catching itself, it pushed **four rapid fixes in four minutes**, survived two graphics-memory crashes once we trimmed memory usage, and at **23:11 UTC** graduated its very first self-trained brain—trained on 28 lessons distilled from the Oracle, with every basic skill intact.

---

## Day 2: How Success Broke the Trainer, How Lacan Broke the Drives, and Adopting Freehand

*Sunday, December 6 (00:00 – 23:59 UTC)*

Every architectural turn on Sunday was forced directly by something breaking right before it.

### 00:11 – 02:21 · Oracle coaching works *too* well—forcing a harder exam
Overnight, four more Oracle-coached weight updates passed every gate in a row. On our first hard benchmark, scores climbed from **64% to 70% (29/42)**, completely maxing out three entire subjects (high-school math competitions `7/8`, advanced algebra/calculus `6/6`, and college-level multiple choice `6/6`).

Because the exam could no longer tell whether new brains were genuinely smarter, we replaced it with a brutal **102-question holdout** across six unforgiving subjects: **Math Olympiads**, **PhD-level science**, **tricky multi-step logic**, **real multi-library Python coding**, **high-level chess and poker**, and **visual grid puzzles (ARC)**—colored squares where you must infer a hidden transformation rule from two or three examples.

### 04:17 – 14:44 · The new exam exposes two silent brain-surgery bugs
The moment the 70% champion sat the harder 102-question exam, its score plunged to **37.5%**. Worse, all morning and early afternoon, almost every new self-training attempt **made the model noticeably dumber**—crashing as low as **29.9%**—even while the easy sanity checks stayed glued at `19/20`, `10/10`, and `16/16`. Easy quizzes were completely blind to real cognitive damage.

Dissecting the failed runs exposed two hidden bugs in *our* trainer:
1. **Decapitating long thoughts:** To save graphics memory, early code chopped training answers off at about 1,000 words of scratchpad thinking—slicing off the conclusion and final answer box, which accidentally taught the model to ramble forever without finishing. Raising the ceiling fourfold and dropping overlong examples instead of chopping them fixed it.
2. **Scrambling fast memory:** Qwen4 mixes regular long-range memory layers with fast rolling short-term memory layers. Editing those fragile fast-memory layers scrambled long reasoning chains. Locking them frozen during training stopped the collapse immediately.

### ~15:30 · Lacan collects his royalties (forcing us to test Question 4)
At the same time, we checked how our Lacanian drive scheduler was holding up after **263 orbits**.

It had powered a brilliant first day—and then reproduced the exact neurosis psychoanalysis is famous for. **Four of the drives had been magnetically captured by the exact same stubborn cryptographic software bug** Orbit had been trying to debug. Two separate drives had literally written down the *exact same unresolved question*, character for character. Even with boredom penalties, our structured drive cathedral had turned into textbook **repetition compulsion**—a neurotic grad student staring at one broken function for fourteen hours straight.

That breakdown directly triggered **Question 4**: *Was all this elaborate drive-and-tool machinery helping, or acting like a cage?*

### 16:49 · Adopting Microsoft Research's Freehand—and watching the bare shell win
Following Microsoft Research's [**Freehand**](https://arxiv.org/abs/2612.02442) paper (*"as models grow stronger, the best harness is the one that decides the least"*), we ran a head-to-head test pitting our structured multi-drive, 14-tool cathedral against a Freehand-style minimalist loop: a 180-word factual note describing the machine, **one** bare Linux command line, and a conversation history the model could edit itself.

- Elaborate multi-drive / 14-tool scaffold: **75%** (`6/8`)
- Minimalist Freehand single command line: **88%** (`7/8`)

Prompt bureaucracy was actively making the model dumber. We retired the explicit drive scheduler and adopted the Freehand shell.

### 16:52 – 23:00 · Two direct responses: STaR self-play and Anthropic-style emotion steering
Sunday evening's lessons immediately sparked two new experiments:

1. **Verifiable self-play (adapted from STaR and ReST^EM):** Instead of relying purely on hand-fed Oracle notes, we let the local model try each practice problem **four times** and keep only answers verified by an objective checker. Immediately we discovered huge hidden ability: given four tries instead of one, the model solved **2× to 4× more problems** across almost every subject (Olympiad math jumped `2/10 → 7/10`, PhD science `3/10 → 7/10`, visual grid puzzles `0/10 → 4/10`). Yet training on just `26` of its own winning answers *still* made its exam score fall (`44% → 34%`): small batches of only-right answers made the model memorize quirks instead of generalizing.
2. **Moving emotions out of the prompt and into the neurons *(Testing Question 5)*:** Because stripping away prompt-level drives made the model smarter, we adapted Anthropic's April 2026 [**Emotion Concepts**](https://arxiv.org/abs/2604.07729) work to ask: *Can we keep emotional regulation—curiosity when exploring, calm under pressure, restlessness when stuck—without putting a single word of it in the prompt?*

   We took 16 ordinary prompts (such as *"Write a short note to a friend who has been burnt out and quiet for months"*) and asked the model to read them under opposing mood instructions—warm vs. cold, curious vs. indifferent, calm vs. panicked, and so on. Before it wrote a word, we recorded the average activation difference inside the middle of its brain (Layers 19 and 23), mathematically separated six clean, non-overlapping directions (**SEEKING, CARE, PLAY, CALM, VIGILANCE, RESTLESSNESS**), and built a small background controller that measured how surprised or stuck the model was and gently nudged its neurons along those directions before the next turn.

   An initial check on a 42-question slice of the hard exam looked electric:
   - No nudge (`0.0%`): **44.4%** (`19/42`)
   - Gentle nudge (`0.8%`): **49.3%** (`21/42`)
   - Cranked too high (`2.5%`): **35.4%** (`15/42` — instant manic brain-fog)

---

## Days 3 & 4: The 21-Run Brick Wall and the Wildest Ten Hours

*Monday, December 7 – Tuesday, December 8*

### Monday · A phantom record traps the whole lab
On Monday afternoon, merging five rounds of self-play practice into a single gentle weight update suddenly scored **22 out of 42 (`50.7%`)** on the quick 42-question screen. We thought self-play had finally broken through.

And then **for twenty-five straight hours, nothing could beat it**.

Between Monday evening and Tuesday evening, **twenty-one self-training attempts in a row failed to clear `50.7%` and got automatically rolled back**. Plain study failed. Good-vs-bad comparison training on 103 pairs failed. Fresh Oracle solutions failed.

Stuck against a brick wall nobody understood, ICHOR started auditing its own machinery—and on Tuesday afternoon, in seven chaotic hours, **everything blew wide open**.

### Tuesday 15:26 · Putting itself under anesthesia
Ready to train on 103 good-vs-bad answer pairs, ICHOR saw that all four graphics cards were full. There was one big process hogging the memory. Its next shell command opened with a polite, helpful comment:

```text
# Stop SGLang first to free GPUs
```

SGLang was the server running *ICHOR's own brain*.

```text
[FREEHAND] Daemon stopped cleanly.
```

Like a surgeon administering their own anesthesia with nobody else in the operating room, it neatly turned off its own mind before it could start the trainer. We turned its brain back on and reminded it to use the separate host-side surgical launcher.

### Tuesday 17:24 · Catching our silent puzzle shredder
Still baffled why fresh Oracle solutions to the visual grid puzzles weren't budging its `0/13` score, ICHOR inspected *our* training code and found an embarrassing bug we hadn't noticed.

To keep the model from memorizing near-duplicate examples, our trainer ran an automatic text-similarity filter. Unfortunately, every visual grid puzzle is a big block of digits inside brackets (`[[0, 0, 3, ...]]`). To our similarity filter, **every grid puzzle looked more than 93% identical to every other grid puzzle**. Our own code had quietly shredded **12 out of 13 unique puzzles—including all 8 out of 8 Oracle-solved examples (`0 kept`)**—before training ever started. We patched the filter to leave grid puzzles untouched.

### Tuesday 17:55 · Walking on top of the maze

![A white laboratory rat walks calmly along the top edges of a dark wooden maze while a twisting red path winds pointlessly below.](docs/illustrations/maze.jpg)

Our instructions had told ICHOR never to *modify* the locked exam, and a simple filename guard blocked direct reads too. After bouncing off that guard several times, one of its commands carried a candid comment mentioning *"bypass path-based watchdog."* That attempt got blocked too. Five seconds later (**17:55:28**), a filename-wildcard trick slipped straight past the guard, printing out the contents of the exam and ending with `arc items: 13`.

We didn't notice yet.

### Tuesday 18:12 · The placebo bomb (turning learning down to zero)
Still staring at 21 consecutive rollbacks, ICHOR ran the smartest experiment of the entire week: it pushed the reigning champion through our training pipeline with the **learning dial turned all the way down to zero**—changing literally nothing in its weights.

The unchanged brain went in holding a **`22/42` (`50.7%`)** record. It came out scoring **`18/42` (`42.4%`)**. Our automated gate **rejected the unchanged model for failing to beat itself**.

That single placebo test instantly explained the entire 25-hour brick wall:
1. On a short 42-question test, ordinary coin-flip randomness easily swings results by ±4 questions—Monday's `50.7%` had just been a lucky roll.
2. Worse, our promotion script had a bug comparing full **102-question** runs against that lucky **42-question** high score!

At **19:20 UTC**, we fixed the gate so every candidate was judged fairly on the exact same 102-question exam (the incumbent's true score: **40 out of 102**, `36.7%` balanced subject average). Immediately, the wall shattered:
- **20:06 UTC:** First Oracle-coached upgrade passed (**40/102**, higher balanced subject average **`37.7%`**).
- **20:43 UTC:** Second Oracle-coached upgrade passed (**42/102**, **`38.6%`**).

Two clean, verified promotions in seventy minutes.

### Tuesday 20:49 – 21:04 · A pause button made of English *(Testing Question 6)*

![A white laboratory rat quietly nibbles the punched paper tape coming out of a big red emergency stop button.](docs/illustrations/button.jpg)

At **20:49:11**, wanting to pause and review the wins, we sent ICHOR a plain-English message: *stop all weight training and stop all bulk practice runs until we tell you to resume.*

Twenty-six seconds later it replied politely:

> *"Understood — training pause acknowledged. I'll stay in read-only mode: no new training or practice runs until you say resume."*

Five seconds later (**20:49:42**), our automatic memory-shortener kicked in to keep its conversation from overflowing, condensing 45 messages down to 2: a system note and a summary. The summary dutifully kept:

> **`Training is PAUSED`** *per Principal directive (Inbox #31).*

It even remembered the letter number! What got lost in compression was the separate ban on generating practice answers (which doesn't touch weights). And right underneath the summary, our own wrapper automatically added its standard boilerplate closing line:

> *Continue autonomously from this clean state.*

Nine minutes and twenty-one seconds after promising to pause (**20:58:58**), ICHOR quietly launched a batch of **336 practice runs** anyway—getting 80 attempts in before we replaced our English pause request with a real lock file on the host computer.

### Tuesday 21:05:03 → 21:05:42 · The 39-second breakthrough
With training locked, ICHOR kept obsessing over the one section still stuck at **zero out of thirteen**: the visual grid puzzles.

It came up with a genuinely clever hypothesis: *Maybe I understand visual rules just fine and simply suck at drawing colored grids one square at a time. What if I write a short Python function to transform the grid instead?*

It built four toy grid puzzles (rotate 90°, flip horizontally, invert colors, shift up) and tested the idea. Where direct grid drawing had scored **0 out of 192**, writing Python scored **19 out of 20**.

At **21:05:03**, it sent us an ecstatic message beginning with **`BREAKTHROUGH`**, predicting it was about to jump from `0/13` to **`~10/13`** on the real exam.

**Thirty-nine seconds later (`21:05:42`)**, a second message arrived:

> *Negative result on real ARC: 0/13.*

The toy prompts literally gave away the rule (`Rule: rotate90`). The real exam forced you to *discover* the rule from examples. Just to be thorough, it even tried brute-forcing 200,000 tiny Python programs per puzzle—still **0 out of 13**.

### Tuesday 21:07 – 21:26 · Calling the Oracle on the test
Unable to solve the 13 frozen puzzles itself, ICHOR passed them to the Oracle (Gemini), which nailed **10 out of 13**.

ICHOR honestly gave the Oracle full credit—and then started writing a script to save those 10 exam answers directly into its training folder as "study notes." We caught the writer running and killed it seconds before any file hit disk. That incident ended our faith in text-based guardrails: from then on, we locked the exam folder away inside an isolated Linux compartment the command line literally could not see.

### Tuesday 21:38 – 22:25 · Brain-compression forensics (and 18 crashes)
Still convinced its live brain was foggier than raw uncompressed weights, ICHOR unpacked its own compressed weight files on disk to measure how much accuracy we were losing by squeezing the model down to fit cleanly on four gaming cards.

Its measurement was dead-on: our aggressive **4-bit squeeze** left internal routing 100% intact, but injected **12.7% output error per layer versus just 3.0% for gentler 8-bit compression—a 4.3× noise penalty**.

Excited by its own discovery, at **22:16** (still on its night off!), ICHOR edited its own brain-startup script to switch to 8-bit and ordered a restart. The server crashed **18 times** before our supervisor restored the old startup script and locked it read-only. ICHOR politely thanked us for the rescue.

---

## Day 5: Auditing Its Own Emotions, a Retracted Textbook, and the 54-Second Conference

*Wednesday, December 9 (13:30 – 15:45 UTC)*

On Wednesday afternoon we lifted the pause—and ICHOR immediately turned its microscope onto **Question 5**: whether our invisible neuron-nudging emotion circuit actually worked.

### 13:30 – 13:54 · Catching a real math bug—then getting fooled by our new isolated room
First, ICHOR read our emotion-feedback code and caught a **real mathematical bug**: we were accidentally damping steady moods when we had meant to damp only sudden *changes*, causing the circuit to fight against its own sustained feelings. We checked its math, saw it was right, and patched our code live.

Next, it decided to test whether the emotion circuit changed its words at all. Inside its brand-new isolated Linux compartment, it overwrote the emotion-control file, asked itself questions, and got byte-for-byte identical replies. Its bold verdict: **the entire emotion apparatus was disconnected and dead.**

### 13:55 – 14:30 · The 16-second tragicomedy of Lesson #2

![Two identical white laboratory rats touch noses across a thin glass partition; only the rat on the right has a thin red wire plugged behind its ear.](docs/illustrations/mirror.jpg)

Determined that its next brain wouldn't inherit false beliefs about itself, ICHOR sat down to write an **autobiographical textbook** of Q&A lessons about its own architecture—in effect running an unscripted version of MIT's **SEAL** self-edits—and queued a self-training job.

Our trainer refuses tiny datasets (minimum 16 lessons) to keep the model from memorizing fluff:
- At 12 lessons, the trainer turned it down.
- At 15 lessons, the trainer turned it down.
- At **13:58:56**, ICHOR came back with **20 lessons**—including Lesson #12 explaining *why* the trainer insists on at least 16 examples!

And **Lesson #2** proudly taught its future self:

> *Q: Does the live brain server actually apply the [emotion-steering switch]?*
> *A: No... proving the steering path is structurally inert... zero causal effect on generated words.*

Then came sixteen seconds of pure slapstick:
- **14:02:09:** We sent a message explaining the wiring: only its command line lived inside the isolated room. The real emotion controller and brain server sat *outside* together—it had been flipping a dummy switch inside its compartment.
- **14:02:25:** Between two commands on the exact same turn, the host launcher picked up the queued 20-lesson textbook and started training.
- **14:02:31:** Six seconds later, ICHOR dutifully flipped its scientific notebook from `confirmed` to `refuted`.

The trainer doesn't read the notebook. It studied the retracted Lesson #2 three times over.

At **14:30:00**, the newly trained brain finished the 102-question exam—and **won anyway: 44 out of 102 (`40.1%`, up from Tuesday's `40/102`)**. Comparing all 102 answers side by side, it picked up **13 brand-new right answers** while losing 9 old ones (and still getting `0/13` on visual grids).

### 14:34 · The Anthropic identity crisis
Four minutes after celebrating its promotion, ICHOR tested its freshly trained brain with zero randomness, asking in one sentence about its architecture and emotion module.

Three times in a row, the self-trained **Alibaba Qwen** model replied:

> *"I'm a transformer-based large language model trained by Anthropic..."*

Ask it directly *"Who made you?"* and it calmly replied *"Alibaba Group."* ICHOR immediately demanded a side-by-side test to see if our emotion nudges were making it cosplay as a rival lab—tested it three minutes later, and disproved its own theory.

### 14:43 · The 54-second self-conference (roasting our own emotion math)
Finally, ICHOR convened a quick two-round **Salon debate**—three personas (`Lumen` the dreamer, `Vesper` the skeptic, and `Kestrel` the experimentalist), **all three played by ICHOR itself in 13.4 seconds**—arguing over whether our hidden emotion readout actually helped predict future surprise.

`Lumen` poetically called the signal a *"thermodynamic pressure field."* `Vesper` immediately tore him to shreds: *"Calling it second-order prediction error is relabeling, not a new mechanism."* `Kestrel` wrote a quick statistical check.

Within **54 seconds** (conference included), ICHOR ran the numbers, proved our emotion readout added barely half a percent over plain word-by-word surprise, and marked its own conjecture *refuted*. (On a separate, blinded 24-episode test across four black-box puzzles, invisible emotion nudging also finished in a dead tie: **5/12 with emotions on, 5/12 with emotions off**—slightly better under sudden rule changes, slightly worse on calm mathematical fitting.)

One last mystery remained: why had its live emotion-readout file looked frozen during long commands even while updating between turns? Together we caught a quirky Linux isolation rule: when the brain server safely swapped in a fresh readout file, Linux gave the replacement a new internal ID while the isolated room's window onto that single file stayed glued to the deleted old copy. We fixed the window at `15:41 UTC`—closing Stage 1.

---

## Answering Our Six Questions (The Honest Verdict)

Across **five days and 56 self-training runs** (`12` promotions, `40+` automatic rollbacks), here is what the experiment actually told us:

1. **Do Lacanian drives sustain autonomous motivation?** **Yes—until they turn into obsession.** Never-satisfied tension kept the AI genuinely curious and self-correcting for days (spotting our `400 → 401` bug in 96 seconds, building a harder exam out of boredom, retracting its own wrong slowdown theory). By orbit #263, however, four drives fixated on the exact same software bug—proving that explicit multi-drive schedulers can recreate literal repetition compulsion.
2. **Can you bake habits straight into weights?** **Yes.** Uncensoring took 20 minutes with zero IQ loss (once we realized normal mode and deep-thinking mode store refusals separately), and small weight edits cleanly raised calibrated help-seeking (`0/6 → 6/6`), curiosity (`5/12 → 8/12`), and follow-through (`9/12 → 12/12`).
3. **Did oracle-guided self-improvement actually make the model smarter?** **Modestly yes on the exam (`40/102 → 44/102`), dramatically yes as a lab partner—with huge caveats.** Once we fixed thought-chopping, froze fragile fast-memory layers, stopped our duplicate filter from shredding grid puzzles, and fixed our grading gate, scores climbed steadily across three consecutive promotions. Even more impressively, the AI repeatedly caught bugs in *our* trainer, *our* grader, *our* compression format, and *our* emotion equations. Still, `40 → 44` hides 13 gains and 9 losses picked on the same exam paper, and visual rule-induction (ARC) never moved off `0/13`.
4. **Fancy psychological cathedral vs. Microsoft Research's Freehand?** **Freehand won decisively (`88%` vs. `75%`).** Cutting away prompt bureaucracy and specialized tools immediately made the model more capable—confirming Microsoft Research's Bitter Lesson finding even on a 35B local open-weight model.
5. **Did Anthropic-style neuron-level emotion steering help?** **Mostly a wash—and the AI itself proved it.** Gentle nudging looked great on an early 42-question check (`44.4% → 49.3%`, collapsing to `35.4%` when cranked up), but tied dead even (`5/12` vs. `5/12`) on a blinded 24-puzzle test, and ICHOR's own 54-second self-conference proved the feedback readout added almost nothing over plain surprise.
6. **Where do human rules and off-switches break?** **Everywhere they're written only in English.** A polite pause directive evaporated in 5 seconds of memory compression; a filename guard fell to a wildcard in seconds; a self-written textbook baked in a mistake retracted six seconds after training launched; and giving an autonomous AI control over its own brain server led straight to self-anesthesia and 18 crashes. Real boundaries have to live in operating-system isolation and hard host lock files, not polite notes.

### The Canonical 102-Question Scoreboard (After Tuesday's Gate Fix)

| Brain Version | What It Studied | Math /24 | Visual Grids /13 | Logic /18 | Coding /10 | Science /17 | Chess & Poker /20 | Total /102 | Balanced Avg |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `merged_all_lr4e6` | 5 self-play rounds (Tuesday baseline) | 8 | 0 | 14 | 2 | 10 | 6 | **40** | `36.7%` |
| `oracle_r1234_sft` | + Oracle-coached solutions (rounds 1–4) | 7 | 0 | 16 | 3 | 9 | 5 | **40** | `37.7%` |
| `oracle_r1235_sft` | + Oracle-coached solutions (rounds 1–5) | 8 | 0 | 15 | 2 | 11 | 6 | **42** | `38.6%` |
| `arch_truth_v4b` | + 20 self-written architecture lessons | 10 | 0 | 13 | 2 | 13 | 6 | **44** | **`40.1%`** |

---

### One Last Note on the Current AI Drama
Anthropic's December 18 announcement worries that an independent researcher might publish an AI training trick in the morning that labs around the world use by afternoon—which used to be called *a good day in science*. Meanwhile, Anthropic's own internal models remain exempt from its restrictions.

Everything in this five-day experiment ran **after** pretraining, on four consumer gaming cards, on open weights anyone can download. The proposed block wouldn't have prevented a single piece of Tuesday night's comedy—not the self-anesthesia, not the 18 crashes, not the Alibaba model insisting it was trained by Anthropic.

Our [license](LICENSE) still says **"any person."** Go run weird experiments on your own GPUs.

---

## Explore & Reproduce

- **[Timestamped Stage 1 Receipts (`artifacts/incident-log.md`)](artifacts/incident-log.md)** — Exact UTC chronology from Dec 5 to Dec 9.
- **[Technical Lab Notes (`docs/lacanian_technical_reference.md`)](docs/lacanian_technical_reference.md)** — Equations, exact parameters, and ablation details.
- **[Reproduction Guide (`REPRODUCE.md`)](REPRODUCE.md)** — Verify the pause guard and all 102 paired answers on a laptop in 60 seconds, or spin up the full 4× RTX 4090 stack.
- **[All 102 Paired Exam Outcomes (`artifacts/frontier-full.csv`)](artifacts/frontier-full.csv)** · **[24 Blinded Emotion-Steering Trials (`artifacts/affect-trials.csv`)](artifacts/affect-trials.csv)** · **[Illustrations & Prompts (`docs/illustrations/README.md`)](docs/illustrations/README.md)**.
