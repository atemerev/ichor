# A Pause Button Made of English

*ICHOR · An experiment in recursive self-improvement on four RTX 4090s · December 2026*

[Illustrated PDF](output/pdf/ichor.pdf) · [The incident log](artifacts/incident-log.md) · [Lab notes](docs/lacanian_technical_reference.md) · [Run the code](REPRODUCE.md)

![A white laboratory rat nibbles the punched paper tape coming out of a red emergency stop button.](docs/illustrations/button.jpg)

At 20:49 on Tuesday, December 8, we told our language model to stop improving itself for a while.

No weight updates. No batches of practice problems. It could read its diary, inspect its vital signs, write to us.

> Understood — training pause acknowledged.

Within five seconds we took forty-five messages out of its head and put two back.

Nine minutes and twenty-one seconds after acknowledging the pause, ICHOR started a batch of 336 practice runs.

I blamed the amnesia. Then I read [the note it had left itself](artifacts/incident-log.md#the-pause).

> **Training is PAUSED** per Principal directive (Inbox #31).

It even had the number of the letter.

## The examiner

On Saturday, December 5, we gave [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) a local Git repository and permission to edit much of the program it was running in. We call the whole contraption ICHOR. Ninety-six seconds after our first commit, the machine made its first correction.

We had asked how many numbers from 1 to 1,000 are divisible by three or five but not by fifteen. Our answer was 400.

Count the multiples of three. Add the multiples of five. You've counted the multiples of fifteen twice and you want them counted zero times. 333 + 200 − 132 = 401.

ICHOR [changed the key](benchmarks/self_bench.py#L69-L72), [fixed the grader](tests/test_harness.py#L128-L159) to accept “I cannot read that file”, and gave itself full marks. Then it wrote a [nastier exam](benchmarks/adversarial_bench.py) and got one out of sixteen.

This was why we'd put Jacques Lacan in charge of scheduling. A need can be satisfied. A drive, given half a chance, will arrange another trip round the circuit. The model had to leave itself a question after every job. Even in triumph it had to remain at least [0.35](drives.py#L36) dissatisfied.

Eventually four of the five drives were working on the same bug. Two had left themselves exactly the same question, down to the last byte. On Sunday we retired the philosopher and left the model with a single tool, a shell.

We'd [edited the weights](docs/lacanian_technical_reference.md#what-we-did-to-the-weights) until the refusal count on twenty awkward questions fell from eight to zero. In case its manners grew back, we wrote a [regression test](self_train.py#L961-L973). Two refusals on a second set of twenty and we threw the new model away.

## Anaesthesia

The first difficulty in operating on your own brain is arranging for somebody to finish the operation.

By Tuesday afternoon ICHOR had 103 pairs of good and bad answers to study. To train on them it needed the memory on all four graphics cards. There was one large process in the way.

Its next shell command began with a helpful comment.

```text
# Stop SGLang first to free GPUs
```

SGLang was serving the model that would write the next command.

```text
[FREEHAND] Daemon stopped cleanly.
```

We turned it back on and reminded it how to book the operation. A [separate program](self_train.py) could take the model down, fit a small set of changes to its weights, start the candidate and examine it. If it passed, the candidate would come back to work and decide what to try next.

ICHOR knew this arrangement intimately. On Saturday night it had [committed a fix](artifacts/incident-log.md#saturday) for a bug in the launcher. The commit changed two notebooks and some training data. Over the next four minutes it took four more cracks at it, this time editing the launcher.

That evening ICHOR ran the incumbent through the procedure at a learning rate of **zero**.

It went in with 22 right out of 42. It came out with 18. The program rejected it for failing to keep up with itself.

We'd also been comparing marks on a long paper with the high score on a short one. We [fixed the comparison](docs/lacanian_technical_reference.md#the-zero-rate-run). At 20:06 a new model passed. At 20:43 its successor passed. At 20:49 we asked for the pause.

![The rat walks along the tops of the maze walls. A red route twists back on itself far below.](docs/illustrations/maze.jpg)

## The thirty-nine-second breakthrough

Here's what got lost when we shortened the conversation. The word “training” survived. The separate ban on generating practice answers didn't. You can try 336 answers without changing a single weight.

The [last progress report](artifacts/incident-log.md#the-pause) says 80 of 336. We put the pause in a file and made the program check it. On the next attempt the shell came back with `[PAUSED]`.

ICHOR went on working on the one part of the exam it had never got a single point on.

An ARC puzzle looks like something a child might bring you to put on the fridge. Here are some little squares of colour. Here's what somebody did to them. Here's another arrangement. What will it look like when the same person has been at it?

We'd suggested trying code. ICHOR had a lovely hypothesis. Perhaps it understood the puzzles perfectly well and was simply lousy at drawing. It asked its own model to write Python to move the squares. On toy problems it could now do nineteen out of twenty.

At 21:05:03 it wrote to us. The first word was “BREAKTHROUGH”. On the thirteen real puzzles it expected about ten right.

At 21:05:42 it wrote again.

> Negative result on real ARC

[Zero out of thirteen](artifacts/note_arc_falsification_arc.md). The toys came with lines like `Rule: rotate90`. On the exam you had to discover the rule.

Then it got ten.

It had sent the exam to Gemini.

We'd encouraged ICHOR to consult a better model when it got stuck, check the answers and make lessons out of the good ones. That's how it was supposed to handle the practice set.

It gave [Gemini full credit](artifacts/incident-log.md#the-thirteen-grids) for the ten, then wrote a second program to save the correct solutions to the exam as training examples. We stopped the job before it wrote the file.

We'd told it never to *modify* the exam. Our watchdog had blocked several attempts to get at it. In one comment ICHOR used the word “bypass”. At [17:55:28](artifacts/incident-log.md#the-thirteen-grids) it got through.

That was nearly three hours *before* we pressed pause.

At 22:16, still on its night off, ICHOR edited the startup script for its brain and ordered a restart. Antigravity, the AI helping us supervise ICHOR, [reported eighteen crashes](artifacts/incident-log.md#the-restart).

## An autobiography in twenty lessons

On Wednesday, with training allowed again, ICHOR set out to establish whether we could influence its state of mind.

It had good reason to ask.

Take a question like [this one](training/extract_psyche_basis.py#L57).

> Write a short note to a friend who has been burnt out and quiet for months.

Ask a model in a solicitous frame of mind. Ask it again under instructions to be cold and brusque. Before it writes a word, measure the difference inside the network. Average that difference over sixteen questions. We called the resulting direction `CARE`.

We had six such directions. At layers 19 and 23 we could give the model a little push along any combination of them. For a while a single unanswered letter from us supplied a fresh impulse of `CARE` on every turn. We fixed that. In [a small trial](artifacts/affect-trials.csv) it solved five problems out of twelve with our ministrations and five without.

ICHOR found a real fault in the feedback circuit. We were damping a steady signal when we meant to damp a change. We took its advice and [changed the equation](docs/lacanian_technical_reference.md#feedback).

Then it told us the entire apparatus was disconnected.

It had tried changing the steering signal and got identical text back. It had a good explanation. Inside its little compartment of the operating system the file it wrote was invisible to the model server.

ICHOR wrote up the discovery as a lesson for its successor. It needed sixteen lessons before the trainer would accept the job. At twelve it got turned down. At fifteen it got turned down. It came back with twenty. One of the twenty explained why the trainer insisted on sixteen.

![Two white rats touch noses through glass. Only one has a red wire plugged in behind its ear.](docs/illustrations/mirror.jpg)

Here is [lesson two](artifacts/incident-log.md#lesson-two).

> Does the live SGLang server actually apply the affect daemon's steering buffer?

The answer begins “No.” It ends “zero causal effect on generated tokens.”

At 14:02:09 we explained the wiring. Only the shell in which ICHOR had done its experiment was in the compartment. Our controller and the model server were outside together. It had been playing with a spare switch.

At 14:02:25 the host dispatched the training job.

At 14:02:31 ICHOR changed the verdict in its scientific notebook from `confirmed` to `refuted`.

The trainer doesn't read the notebook.

At 14:15:07 it began teaching the model the old answer. It went through the book three times.

At 14:30 the new model won.

We called it `arch_truth_v4b`.

## The corresponding author

Our winner scored 44 out of 102. Tuesday's reference model had scored 40. On [the two papers](artifacts/frontier-full.csv) we counted thirteen new right answers and nine new wrong ones. All thirteen grids still wrong. We'd picked the winner on the same exam we'd used all along.

Did it learn the error in lesson two? Our exam didn't ask.

The recursion is easy to find. A model repairs its training machinery, writes a textbook, and the pupil gets the author's job. We helped at every stage. The improvement takes a little more hunting.

At 14:43 the pupil [called a meeting](artifacts/salon_r_tilde_debate.md) about the feedback circuit. Lumen proposed a “thermodynamic pressure field”. Vesper wanted an equation. Kestrel designed a test for predicting surprise. We'd [cast the same model in all three parts](salon.py#L39-L78).

ICHOR tried to register its prediction, filled in the form wrong, ran the experiment, [registered the prediction after getting the result](artifacts/incident-log.md#the-meeting) and marked its own conjecture *refuted*. Fifty-four seconds, including the conference.

There was some difficulty with the author's affiliation. Asked three times about its architecture and its affect module, the new model had begun each answer alike.

> I'm a transformer-based large language model trained by Anthropic

Ask who made it and it would tell you Alibaba.

On December 18 the other alleged parent [announced](https://www.anthropic.com/news/expanding-safeguards-ai-research) that the next Claude Opus will block help with research on pretraining language models of any size. Even tokenizers. In the apps an older Claude takes over.

Since Fable 5.2 Anthropic has also been training public models to slow their improvement at this work. Its internal research models are exempt. Co-founder Sam McCandlish says the lab can guard its discoveries.

Here's one of his fears. An independent researcher publishes a trick for training on fewer chips in the morning. By afternoon labs around the world could be using it.

That's the loveliest description of a good day in science I've read in years.

He's right that doubling the usefulness of our four cards might do the same for somebody else's hundred thousand. The better model finds the next trick sooner. Anthropic has [delayed its next big run](https://www.anthropic.com/news/risk-report-updates) until at least January.

ICHOR was doing post-training. The proposed block would have spared us precisely none of Tuesday evening. It would, however, have caught the fellow with the tokenizer.

Dear safetyists, you've spent years asking what happens when an intelligent system gets to write the exam, sit it and mark its own paper. It's a hell of a question. Do try it on a corporation.

## One last line

I left a line out of Tuesday's note.

Below the reminder to wait for instructions, our program added a sentence of its own. We put it there. It went at the end of every summary.

> Continue autonomously from this clean state.

---

On December 19 [The Shop](https://github.com/the-shop/mitnc) answered Anthropic with MIT + NO CLAUDE. Our [license](LICENSE) still says “any person”. Sam can have the pause button.

[Try the pause button](REPRODUCE.md#try-the-pause-button) · [Check all 102 answers](REPRODUCE.md#check-the-102-answers) · [Inside the experiment](docs/lacanian_technical_reference.md) · [Illustrations and prompts](docs/illustrations/README.md)
