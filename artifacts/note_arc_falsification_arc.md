# ARC-style grid transforms: structural blind spot (2025-12-08)

After the r1235 champion reached 0.3856/102 on Frontier v2 (ARC-AGI-2 suite = 0/13),
a direct probe of the live SGLang server showed the failure is NOT sampling noise:

- 4 hand-built ARC-style tasks (rotate90, flip_h, invert, shift_up on 3x3/4x4 digit grids)
- 8 samples per task at temp=0.9, n=8 via the OpenAI API
- pass_any = 0/192, majority vote = 0/24 for every rule

Interpretation: the model cannot represent 2D spatial permutations in its output
grammars despite solving 67-71% of LiveBench/SuperGPQA reasoning tasks. This is a
weight-capacity / output-tokenization wall, not a prompting problem. Best-of-N and
self-consistency will not unlock ARC-AGI-2; only targeted SFT on grid-transform
traces (or a tool/program synthesis path) can.
# Tool-assisted ARC breakthrough: 0/192 direct -> 19/20 via code execution (2025-12-08)

Contrast experiment on the live champion (oracle_r1235_sft):
- Direct grid emission, best-of-8 temp 0.9: 0/192 pass_any, 0/24 majority (see note_arc_grid_blindspot.md)
- Same tasks, prompted to write Python `transform(grid)` executed by us: 19/20 solved
  (rotate90 5/5, flip_h 5/5, invert 5/5, shift_up 4/5)

Conclusion: the model *knows* 2D grid transformations as reasoning/procedures but
cannot render the transformed grid as output tokens. The ARC-AGI-2 pillar (0/13)
is an output-representation bottleneck, not a reasoning bottleneck.

Actionable: wire an ARC tool-assisted inference path into the benchmark/serving
harness — for each ARC task, prompt the model to emit Python code operating on the
input grid, execute it, and compare the result. Expect ARC pillar to jump from 0/13
toward 8-11/13, lifting overall Frontier score by ~0.08-0.11 without any retraining.
# Tool-assisted ARC on real ARC-AGI-2 pack: 0/13 (2026-01)

Follow-up to note_arc_tool_assisted_breakthrough.md. The synthetic probe (rotate90,
flip_h, invert, shift_up on 3x3/4x4 grids) scored 19/20, proving the model CAN write
correct Python transforms when rules are simple. But on the real frozen ARC-AGI-2
pack (13 tasks, 10x10-16x16 multi-object grids), prompting the model with 1-2 train
pairs and asking for `transform(grid)` code yielded 0/13.

Conclusion: the bottleneck is rule induction / spatial composition from train pairs,
not output tokenization. No amount of best-of-N sampling or code-execution tooling
will unlock ARC-AGI-2 without targeted ARC training data.
