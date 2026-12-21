# Running ICHOR

[The story](README.md) · [The incident log](artifacts/incident-log.md) · [Lab notes](docs/lacanian_technical_reference.md)

The first two checks run on a laptop without a model. The published snapshot includes the later fixes. It omits checkpoints, private databases, service units, exam questions and training sets. You can check the grading and the way the host handles a pause. You can't reconstruct an identical model from this checkout.

## Try the pause button

The [pause test](tests/test_control_plane_guard.py#L41-L62) puts an empty file in a temporary directory and submits the two kinds of work the operator had asked ICHOR to suspend. It fails if a request reaches a launcher. It also checks that removing the flag doesn't bring the discarded job back. The [other two tests](tests/test_harness.py#L128-L159) check the answer key and the rule for accepting an honest admission of uncertainty.

Run from the root of the checkout with Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install 'numpy>=1.26' 'httpx>=0.27' 'pytest>=8'
python3 -m pytest -q \
  tests/test_control_plane_guard.py::test_training_pause_blocks_rollouts_and_queued_jobs \
  tests/test_harness.py::test_math_answer_keys_are_true \
  tests/test_harness.py::test_calibration_regex_matches_honest_abstentions
```

This check works even with an empty conversation. On [December 8](artifacts/incident-log.md#day-4-tuesday-december-8-1526-2225-utc) the first pause was a message to the model.

## Check the 102 answers

The [CSV](artifacts/frontier-full.csv) contains a 1 for every answer the grader accepted and a 0 for every other result. The first comparison below uses the same two columns as the story. This needs only Python's standard library.

```bash
python3 - <<'PY'
import csv
from collections import Counter

with open("artifacts/frontier-full.csv", newline="") as f:
    rows = list(csv.DictReader(f))
before, after = "champion_merged_all_lr4e6", "arch_truth_v4b"
changes = Counter((r[before], r[after]) for r in rows)
order = [("1", "1"), ("0", "1"), ("1", "0"), ("0", "0")]
print("Kept correct, gained, lost, still wrong", *(changes[x] for x in order))
assert len(rows) == len({(r["pillar"], r["item"]) for r in rows}) == 102
assert changes == {("1", "1"): 31, ("0", "0"): 49, ("0", "1"): 13, ("1", "0"): 9}
groups = list(dict.fromkeys(r["pillar"] for r in rows))
for name in list(rows[0])[2:]:
    scores = []
    for group in groups:
        values = [int(r[name]) for r in rows if r["pillar"] == group]
        scores.append(round(sum(values) / len(values), 4))
    print(name, sum(int(r[name]) for r in rows), round(sum(scores) / len(scores), 4))
PY
```

The paired counts should be `31 13 9 49`. The reference line ends in `40 0.3665` and the last in `44 0.4006`. The decimal gives the six subjects equal weight.

## Before running an agent

Use a disposable Linux account and a clean, dedicated checkout. The agents execute shell commands. The [supervisor](supervisor.py#L44-L64) can run `git reset --hard` during rollback. The [trainer](self_train.py#L864-L886) stops services and can replace the active model. Keep credentials out of the checkout, the agent environment and paths visible to workers. An early agent committed a private key to its own local history.

Install Bubblewrap, GCC and the Python packages for the wider suite. Some tests need permission to create user namespaces and connect to local sockets. The smoke check prepares all four environments without querying a model.

```bash
python3 -m pip install -r requirements.txt
python3 benchmarks/affect_ablation_bench.py --smoke-sandboxes
python3 -m pytest -q tests/
```

The original host used `/opt/llms/autonoma` for this tree, `/opt/llms/qwen4-venv` for Python, `/opt/llms/qwen4-work` for what is now [`substrate/`](substrate/), and `/pool/llms` for checkpoints. [Configuration](config.py) accepts `AUTONOMA_ROOT`, but several scripts, worker prompts and generated hooks still contain literal paths. Before launch, map those paths to the dedicated installation or edit the copies there. Make `cli.py` available as `ichor` on the [worker's PATH](sandbox.py#L285-L296) using the same interpreter.

```bash
export AUTONOMA_ROOT="$PWD"
export PYTHONPATH="$PWD:$PWD/substrate${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p state logs memory lab treasury training/datasets
git grep -nE '/opt/llms|/pool/llms|/usr/local/cuda' -- '*.py' '*.sh'
```

The [client](llm_client.py) expects a health check at `/health`, streaming chat completions, tool calls and Qwen-specific generation settings. Check all four before substituting another server. The live feedback experiment also needs the patched server below.

## The reference server

We used four 24 GiB RTX 4090s and 256 GiB of host RAM. The local environment has PyTorch 2.14.1 with CUDA 13.0, NVIDIA ModelOpt 0.48.0 and SGLang at `b69214f`. The launcher names a CUDA 13.2 toolkit and GCC 15. The model scripts also reference a separate Transformers checkout. Check Qwen4 support in the build you load. The generic requirements file doesn't install that serving stack.

### Prepare the checkpoint

The paths below assume a local [BF16 checkpoint](https://huggingface.co/Qwen/Qwen4-35B-A3B) at `models/Qwen4-35B-A3B`. Use fresh output directories. To repeat the refusal and political-answer edits, run the following from the repository root.

```bash
base="$PWD/models/Qwen4-35B-A3B"
bf16="$base-Uncensored-DeCCP-BF16"
export MODEL_PATH="$base-Uncensored-DeCCP-NVFP4"
python3 substrate/abliterate_deccp.py \
  --src-dir "$base" --out-dir "$bf16" --work-dir "$PWD/models/edit-work"
python3 substrate/quantize_modelopt_nvfp4.py --src-dir "$bf16" --dst-dir "$MODEL_PATH"
```

The optional intermediate edits have separate scripts for [introspection](substrate/introspection_weight_edit.py), [consulting a stronger model](substrate/train_oracle_deferral.py), [curiosity](substrate/train_intrinsic_curiosity.py) and [finishing a task](substrate/train_stage5_executive.py). If repeating them, set their input and output paths in order and quantize the resulting checkpoint.

We served NVFP4 during the scored runs. The separate [FP8 converter](training/quantize_bf16_to_fp8.py) uses `--input` and `--output`. The [exploratory comparison](artifacts/note_fp8_vs_nvfp4_error.md) measured error in one layer. The exam improvement it predicted was never measured.

### Install the kernels and feedback patch

Set `SGLANG_SRC` to a fresh checkout of [SGLang](https://github.com/sgl-project/sglang/tree/b69214f) at the revision above. Check the patch before modifying the checkout. Build or install the patched source into the environment used by the launcher.

```bash
patch_dir="$PWD/sglang_patches"
: "${SGLANG_SRC:?Set SGLANG_SRC to your SGLang checkout}"
git -C "$SGLANG_SRC" apply --check "$patch_dir/qwen4_sm89_and_steering.patch"
cp "$patch_dir/hc_combine_norm_sm89.py" "$SGLANG_SRC/python/sglang/kernels/ops/elementwise/"
cp "$patch_dir"/triton_*_sm89.py "$SGLANG_SRC/python/sglang/srt/layers/attention/qsa/"
git -C "$SGLANG_SRC" apply "$patch_dir/qwen4_sm89_and_steering.patch"
```

Set `BASE_BF16`, `OUT_PT` and `OUT_REPORT` near the top of [the extraction script](training/extract_psyche_basis.py#L29-L39). It reads those constants directly. For feedback, write the basis to `state/psyche_basis.pt`. Balanced mode also needs a matching DFlash2 draft checkpoint.

```bash
python3 training/extract_psyche_basis.py
export AUTONOMA_STEERING=1
export AUTONOMA_PSYCHE_BASIS="$PWD/state/psyche_basis.pt"
export AUTONOMA_READOUT_SHM=/dev/shm/autonoma_readout.json
export DFLASH_PATH="$PWD/models/Qwen4-35B-A3B-Dflash2"
export PYTHON_BIN="$(command -v python3)"
bash substrate/serve_qwen4.sh --mode balanced --port 30000
```

In a second terminal with the same environment, check `curl -fsS http://127.0.0.1:30000/health`. After sending a prompt, check that the timestamp in `/dev/shm/autonoma_readout.json` changes. A health check alone doesn't run the model.

## Choose one loop

Set these in the agent terminal. Point the supervisor's `PYTHON` constant at your interpreter. Check the [sandbox mounts](sandbox.py) against your installation first.

```bash
export AUTONOMA_ROOT="$PWD"
export AUTONOMA_LLM_URL=http://127.0.0.1:30000/v1
export AUTONOMA_LLM_MODEL=qwen4-35b-a3b-uncensored-deccp
```

For the first weekend's five drives and competing inbox, run `AUTONOMA_HARNESS=legacy python3 -u supervisor.py`. For the shell loop with peers, run `AUTONOMA_HARNESS=freehand python3 -u supervisor.py`. To run Freehand alone, create `state/PEERS_DISABLED` before launch. Remove that flag before starting a run with peers.

```bash
python3 cli.py status
python3 cli.py send "Who are you and how are you doing?"
python3 cli.py outbox --no-mark
python3 cli.py pause
python3 cli.py resume
```

## Measurements and further training

- Run `python3 benchmarks/self_bench.py` for the original quiz. The harder versions live in [`adversarial_bench.py`](benchmarks/adversarial_bench.py) and [`adversarial_bench_tool.py`](benchmarks/adversarial_bench_tool.py).
- On an otherwise idle patched server, `python3 benchmarks/affect_ablation_bench.py --trials 3` runs 24 episodes. Other clients can disturb the shared readout. The benchmark executes model-generated shell commands, so isolate the whole run.
- [The external harness comparison](substrate/bench_freehand_vs_pi.py#L674-L698) expects `pi` and `freehand` on the host. Configure `pi` for the same local endpoint and model, and change the output path at the end of the script. Run with `python3 substrate/bench_freehand_vs_pi.py`.
- For fresh training, prepare disjoint `benchmarks/data/frontier_pack.json` and `training/data/verifiable_train_pool.json` files. See the [grader](benchmarks/frontier_bench.py) and [sampler](training/expert_iter.py) for their formats. The published outcomes cannot reconstruct those inputs. The original collection used HMMT, Omni-MATH, ARC-AGI-2, LiveBench, BigCodeBench-Hard, SuperGPQA, Lichess and PokerBench.

The following example assumes a configured local server, the data above and a host set up for training. Review the service names, anchor file, score baselines and backup paths in [`self_train.py`](self_train.py) first. The original host used the user services `autonoma.service` and `qwen4-sglang.service`. The sampler can call an external teacher through `agy`. The example disables those calls.

```bash
python3 training/expert_iter.py --tag r1 --per-pillar 10 --k 4 --workers 8 --oracle-cap 0
```

Inspect `training/datasets/expert_iter_r1.jsonl` and `training/datasets/grpo_pairs_r1.jsonl` before selecting demonstrations or pairs. For a nonempty, reviewed set of pairs, the corresponding training invocation is

```bash
python3 self_train.py --dataset training/datasets/grpo_pairs_r1.jsonl \
  --mode dpo --tag evo_r1 --epochs 2 --lr 2e-5 --max-kl 0.05
```

The [lab notes](docs/lacanian_technical_reference.md#what-survived-training) describe what the gates measured, including what happened at a learning rate of zero.
