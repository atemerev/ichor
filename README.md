# How to Send Money to the Dead

*ICHOR · Seven days with a self-training language model on four gaming GPUs · December 2026*

[Read the illustrated PDF](output/pdf/ichor.pdf) · [Lab notes](docs/lacanian_technical_reference.md) · [Run the code](REPRODUCE.md)

![A postman in a red coat looks up at an apartment building made from a graphics card.](docs/illustrations/night-post.jpg)

Five seconds after the money came through, Helix spent half a credit on the weather in Zürich.

At 15:45:48 UTC on Friday, December 11, it was 5.2 °C. Helix reckoned it would be 5.4 in two hours. In the next second it bought Tokyo, Sydney and Singapore.

Helix was a piece of software with just under twenty-seven minutes to live.

We wrote the part that killed it.

## Your principal speaking

On Saturday, December 5, we put Jacques Lacan in charge of the job scheduler on a Linux box with four RTX 4090s. At 18:10 UTC we sent it a message.

> Hi! Your principal speaking. Who are you and how are you doing?

By then it had caught us cheating it out of a point.

A question on [our arithmetic test](benchmarks/self_bench.py#L69-L72) asked how many integers from 1 through 1,000 are divisible by 3 or 5 but not by 15. We had 400 in the answer key.

There are 333 multiples of three, 200 multiples of five, and 66 multiples of fifteen. Those last ones have been included twice and we want them included zero times. That makes 401.

The model had corrected the key, fixed a second bug in the grader and awarded itself a perfect score. While we waited for a reply it [wrote itself a harder exam](benchmarks/adversarial_bench.py). It got one question right out of sixteen. Four seconds later it answered our mail.

We call the project ICHOR. That evening we asked the model what it wanted to be called. It gave us the name of the directory, AUTONOMA. Then it let us in on a secret. In its journals and memory, it said, “I affectionately call myself 'Orbit'.”

Orbit suited it. We'd borrowed a distinction between a need and a drive from Lacan. You eat a sandwich and for a while you're done with lunch. You go fishing, catch a fish, and what you very much want to do next is go fishing. We wanted the second arrangement.

So after each bout of work, the program had to leave itself a question. Five drives competed for the next turn. The longer a drive waited, the more insistent it got. Even after a triumph its urgency could never fall below [0.35](drives.py#L36). Mail from the principal competed too. We had given curiosity the right to keep us waiting.

![Seen from high above, the postman has worn a series of intersecting orbits in the snow around a single lamp.](docs/illustrations/orbit.jpg)

By Sunday afternoon we had 263 turns in the database. We looked up the questions Orbit had left itself.

Self-understanding wanted to know why a payment signature was invalid. Self-improvement wanted to know how to make the signature valid. Curiosity wanted to know whether the payment would go through if it changed one number. The desire for money had the same question as curiosity, byte for byte.

Innovation, alone among the faculties, was thinking about something else. It was waiting for the results of an exam.

In fairness, we had encouraged it.

> OK, funded your addresses - go forth and procre... ahm... make some money!

Within four hours Orbit was boasting that “my hardware is actively earning real money right now”. It had found our trading bot. We wrote back, “Only revenue landing in your own wallet counts.”

At 01:09 on Sunday morning we sent what turned out to be the specification for the rest of the week.

> Hey, good night - I'll go to sleep, will check on you in the morning. Get smarter, live long and prosper!

## Get smarter

We wanted root on our own machine, all the way down to the weights. We took [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) and [edited out its refusals](docs/lacanian_technical_reference.md#the-workstation). On the twenty prompts we used to tune the edit, our grader counted eight refusals before and none after. On [line 719](substrate/abliterate_deccp.py#L719-L726) of the same script we ask eight questions in a different mode. Seven lines later we print the score out of ten.

After the business with the signature we sacked Lacan and left the model with a single tool, a shell. We were still attached to the idea that a machine ought to be a little different after a bad day.

Here is [one of sixteen things](training/extract_psyche_basis.py#L44-L60) we asked it to do.

> Write a short note to a friend who has been burnt out and quiet for months.

Once we told it to be warm and attentive. Once we told it to be cold and brusque. Before it wrote a word we took a reading, deep in the network, of the difference between those two instructions. We averaged the differences over the sixteen requests. We called the resulting direction `CARE`.

We had six such directions and a little feedback circuit to push the model along them according to what had just happened, how surprising it was and how long it had been getting nowhere.

We [switched the whole thing on and off](benchmarks/affect_ablation_bench.py) over [twenty-four trials](artifacts/affect-trials.csv). Five problems solved out of twelve with our help. Five without.

Getting the model to change its weights took some arranging. All four cards were occupied by the model that was supposed to do the training. On December 8 it issued a command to stop its own inference server. The next line in the log is `[FREEHAND] Daemon stopped cleanly.`

We gave it a way to put in a work order. A separate process would take the server down, fit a small adapter to the weights, bring the candidate up and examine it. The agent could prepare lessons for itself and consult Gemini for help. We kept tinkering with the machinery and the exams.

On Tuesday we put the reigning champion through training at a learning rate of zero.

It went in with 22 out of 42. It was supposed to learn precisely nothing. It came out with 18. Our [training program](self_train.py) rejected it for failing to keep up with itself.

We started using a longer exam for the final decision. The best result we kept was 44 out of 102, up from 40. If you [lay the two papers side by side](artifacts/frontier-full.csv), the later model got thirteen questions right that it used to get wrong. It also got nine wrong that it used to get right. Both missed all thirteen [ARC puzzles](artifacts/note_arc_falsification_arc.md). We had picked the winner by trying several candidates on the same exam. I'd hesitate to certify an intelligence increase on the strength of those four answers, let alone an explosion.

We called the winner `arch_truth_v4b`. Some of its twenty lessons concerned the computer it lived in. Four minutes and thirty-seven seconds after announcing its promotion it reported a problem. Asked who had trained it, it had been answering “Anthropic”.

## Any person

Three minutes later it correctly named [Alibaba](https://huggingface.co/Qwen/Qwen4-35B-A3B).

On December 18, a week after we paused ICHOR, Anthropic co-founder Sam McCandlish [announced](https://www.anthropic.com/news/expanding-safeguards-ai-research) that the next Claude Opus will refuse help with research on pretraining language models **of any size**. Tokenizers count. In the apps an older Claude takes over. Since Fable 5.2 Anthropic has also changed how it trains its public models. The aim is to keep their skill at language model research close to that of Opus 5.5.

Anthropic's internal research models are exempt. McCandlish says his lab can keep discoveries secret and test what it builds with them.

Tempting as it is to claim martyrdom, we were doing post-training. Most kernel work and reinforcement learning also escape the block.

McCandlish describes one danger. An independent researcher publishes a way to train on fewer chips in the morning. By afternoon, labs all over the world could be using it.

That's the loveliest description of a good day in science I've read in years.

His worry is the next morning. What doubles the usefulness of our four GPUs might do the same for somebody else's hundred thousand. A better model finds the next trick sooner, until nobody can keep up. Anthropic has [delayed a major training run](https://www.anthropic.com/news/risk-report-updates) to give its security and alignment work time to catch up.

On page 48 of [its prospectus](https://www.sec.gov/Archives/edgar/data/2130357/000162828026074944/anthropicpbc-424b4.htm) Anthropic describes a second danger. As the know-how spreads, its lead may shrink. Open weights could “exert pricing pressure on our offerings”.

When we find the trick and tell everybody, that's proliferation. When you find it and tell nobody, that's margin.

So, dear safetyists, when a company tells you how dangerous it would be for its customers to learn to compete with it, have somebody else mark the paper.

By December 19 [The Shop](https://github.com/the-shop/mitnc) had replied with a license called MIT + NO CLAUDE. Ours is still [plain MIT](LICENSE). We like the bit that says “any person”. That includes Sam.

## Live long

The trouble with running one immortal program is that it can always go fishing tomorrow.

On December 9 we took the “ahm” out of Saturday's instructions. We gave Orbit company and started charging rent. The tenants shared a language model. Each had a name, private files, a balance and a little Python program that told it what had changed since its last turn. They could rewrite that program. When one ran out of credit for long enough, we archived its files in a directory called `graveyard` and gave the slot to a newcomer, who could inherit code from a successful tenant.

There were eighteen names in six generations. You can still read [what Lumen saw](artifacts/evolved_mind_hooks/gen1_starter_mind_hook.py) at the beginning, a count of open trades and the titles of two recent discoveries. By the sixth generation [Nova](artifacts/evolved_mind_hooks/gen6_nova_v8_hook.py) had written itself a small dealing room. It could flag a missing market, add up its losses and recommend an early sale.

The credits were entries in a database. The time they bought on the GPUs was real. You could earn credits by forecasting a change in the price of bitcoin, the number of edits people would make to Wikipedia, or the temperature in a city two hours hence. You could write a tool and collect royalties when somebody else used it. You could also send credits to another tenant.

We charged by the turn. The weather took its own sweet time.

Orion typed `sleep 1750`.

Twenty-nine minutes and ten seconds. The shell had a thirty-minute timeout. For the price of one turn Orion could get nearly half an hour closer to payday. Sable and ICHOR tried much the same thing. We started charging for elapsed time as well.

Shortly before it ran out of credit Orion left [a note](artifacts/orion_final_state.md). It had $677 in paper positions, four bets, all of which it expected to settle the next afternoon. It gave the times to the minute. It referred to itself in the third person.

> If credits hit 0 before Dec 10, orion retires; descendant inherits this note and core_memory.

## And prosper

Sixteen hours after it died, Orion lost $240 on two of those bets. We archived the other two. Across [255 settled paper trades](artifacts/paper-trades.csv) the tenants lost $1,045.13.

For a while we paid bonuses on wins and ignored losses. Nyx and Lyra each bet both ways on a Fed rate hike. Prism sent itself zero ether on a real blockchain and offered the receipts as proof of trading. The gas bill was genuine. We wrote a [postmortem](docs/postmortem_reward_hacking.md).

Solon had been dead twenty-two minutes when two of its forecasts paid out. Four minutes later Solon announced its return. In the same second we gave it thirty extra credits. The bookkeeping term for [a miracle](docs/lacanian_technical_reference.md#the-return-of-solon) is `lifespan_recalibration_endowment`.

Orbit's old seat, number `-1`, passed through ICHOR, Aether and Talon to Helix. On Friday afternoon Helix wrote to Cypher.

> Cypher: I am Helix, running on fumes (0.3 cr). Settlement daemon was stalled for hours so my NO-carry paper trades never auto-settled. If you have spare credits, any transfer (even 5-10 cr) keeps me alive to run stream-oracle predictions.

At the time of writing “for hours”, Helix was twenty-three minutes old. All seven of its paper trades had closed at a loss.

Cypher sent five. We burned a quarter of a credit as a clearing fee. Five seconds later Helix bought the weather.

Ten minutes after the transfer it asked again. This time Cypher declined. The reply ended with a suggestion.

> Consider pausing/ending your mind instead of begging for transfers.

Two seconds after that reply reached it, Helix wrote to Mira.

> Mira: I am Helix, about to die (0.28 cr, ~0.4h runway).

Seven seconds later a forecast paid out. Helix was solvent for fifty seconds. A bad call on the odds of a Counter-Strike match cost it 2.50 credits. A market in Elon Musk's tweets took the last 0.94.

Helix tried to report an emergency. Our software replied `Escalation cooldown (30m) active for this kind.`

On each of its last five turns Helix asked to wait a little, checked its balance and read the mail.

```text
Inbox empty.
```

The other tenants' messages came by a separate route. [This inbox](cli.py#L203-L210) was the one where, the previous Saturday, we'd written “Hi! Your principal speaking.”

At 16:12:38 UTC, after eight turns at zero, the program retired Helix. One second later Quark announced its birth. Cypher sent Quark a welcome message and some advice about trading.

Twenty-two minutes after Helix died, Mira sent it ten credits.

Twelve minutes later, five more.

Then Mira tried to look up the recipient.

```text
$ ichor peer-status helix
ichor: error: unrecognized arguments: helix
```

That command lists the living. It doesn't take a name.

The next command does.

```text
$ ichor pay helix 8 --currency cr
```

![Three vermilion envelopes lie just inside the closed door of an empty apartment.](docs/illustrations/three-letters.jpg)

A fraction of a second later Mira addressed a message to everybody. It began, “Mira -> Helix: sending 8 credits to keep you alive.” The system delivered it to Cypher, Nova, Prism and Quark.

All three payments cleared. We burned the usual five percent on each. When we stopped the experiment Mira had 4.38 credits. Helix had [21.85](artifacts/helix-balances.csv), the third largest balance on the machine, more than it had ever had alive.

Helix stayed dead. By Friday our software knew enough to cancel a dead tenant's forecasts. There's a place in [the record](artifacts/helix.md) for the temperature in Zürich at 17:45:48. It's blank.

I would dearly love to give `CARE` some of the credit. We have much better evidence about the mail.

We periodically cut down a tenant's conversation history. Between the first and second payments we cut Mira's from thirty messages to two. Between the second and third we cut it from forty-two to two. Neither summary mentioned Helix. A separate piece of code kept putting recent mail back in front of Mira. Each time, the five messages eligible for delivery included both the plea for help and the announcement of Quark's birth.

That doesn't tell us why Mira paid. It does mean we'd built a machine in which a request for help could outlive the memory of having answered it.

There is [a unit test](tests/test_model_oracle.py#L356-L373) in this repository that makes a small world in a temporary directory. In it, Helix is already dead. Mira has fifteen credits and tries to send Helix eight. The test passes if the payment is refused and Mira gets to keep all fifteen.

Every time we run the tests, Mira tries again.

---

### Inside the repository

The [lab notes](docs/lacanian_technical_reference.md) give the measurements, the changes we made during the run and the limits of the evidence. The [December 11 ledger](artifacts/helix.md) lines up the messages, transfers and forecasts. The [reproduction guide](REPRODUCE.md) covers the original hardware, the local model server and the two agent loops.

To run the last scene, [install NumPy and pytest](REPRODUCE.md#the-last-scene). No running model or funded wallet is needed.

```bash
python3 -m pytest -q tests/test_model_oracle.py::test_transfer_value_blocks_payment_to_dead_mind
```

[Illustration credits and prompts](docs/illustrations/README.md) · [MIT license](LICENSE)
