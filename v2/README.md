# Approved V2 pilot: one seed, three architectures

**Notebook:** [reproduce_figure8.ipynb](reproduce_figure8.ipynb), stored here in
the repository's `v2/` folder on branch `v2/figure8-diagnosis`. This is a
byte-identical distribution copy of the prepared root notebook, with training
disabled by default. Run it whenever ready; no training is started by saving it.
The original V1 remains preserved on main and tag v1.0.0.

Approved 2026-12-12: **CNN, Transformer and JCT, seed 42, 30 epochs each**,
sequentially on Colab GPU, starting from scratch. Keep the saved dataset, split,
labels, normalization, models, initialization policy, CE, SGD lr 0.001, momentum
0, decay 0 and no scheduler. Test evaluation is disabled.

The scientific change is only final **32+2 becoming 17+17**. Every sample, its
order and the update count are retained. Gradient monitoring does not alter
gradients. This is our approved choice, not a paper-reported batching rule.

## Execute

1. Open [the V2 notebook](reproduce_figure8.ipynb), scroll to **V2 - Single-seed
   validation pilot**, and run only V2.1-V2.4. Do not use Run all, the old Stage 6
   launch or C8CFG for this separate route.
2. Enable GPU; run **V2.1**, mounting the original Drive account. Pinned code,
   frozen V1 definitions and original input/split hashes are verified. Matching
   local arrays are reused; otherwise only those three members are extracted
   from the prepared ZIP. No scenario/channel regeneration or package installation.
3. Run **V2.2** and require PASS. Artificial device/gradient/checkpoint fixtures
   and six disposable real-data SGD smoke steps run. Their weights are discarded.
4. In **V2.3**, set `START_V2_PILOT = True` and run. CNN, Transformer and JCT
   train sequentially; completed epochs save to new V2 Drive folders.
5. After all three complete, run **V2.4** for actual V2 versus V1 seed-42 validation
   plots and PNG/PDF/CSV exports. Share the comparison. Do not run the old Stage 7
   five-seed exporter for this pilot. No further full experiment starts automatically.

Each cell gives purpose, expected output, verification and troubleshooting.
No expected accuracy values or artificial learning curves are provided.

## Paths, reports and recovery

Defaults: `pilot_config.json`. Paths/device ordinal are configurable in V2.1;
the approved seed/model/epoch plan is locked. CPU contexts can run component
tests but cannot launch research training. The launch flag defaults to False.

Outputs are under `MyDrive/mmwave_figure8/`:

```
results/stage6/figure8_v2_tail_rebalanced/<protocol>/pilot/<plan>/
models/stage6/figure8_v2_tail_rebalanced/<protocol>/pilot/<plan>/
diagnostics/v2_pilot_verification/<protocol>/
figures/v2_pilot/<experiment_id>/
```

Protocol identity includes source hashes, new engine, batching and validation-only
scope. V1 paths are untouched. Epoch CSVs retain metrics, LR, timing and GPU peaks
plus maximum gradient L2 norm, batch count/min/max and final sizes. Expect 341794
train and 97655 validation examples, 10682 updates and tail `[17,17]` each epoch;
successful completion has 90 unique records.

`last.pt` saves weights, optimizer, RNG, history and best validation state after
each epoch; `best_validation.pt` is exported when each model completes. No test
Dataset/loader is constructed. Reconnect matching GPU/runtime versions and rerun
V2.1, V2.2, V2.3 with the same paths and `run_label` to resume. Completed epochs
and models are reused; a partial epoch is replayed. Derived CSVs recover from
the canonical checkpoint. Incompatible PyTorch/NumPy/CUDA/GPU metadata is rejected;
do not edit it. A different run label deliberately creates a fresh experiment.
No GPU type/duration is guaranteed; use actual V2 timings and memory records.

## Local verification and pending checks

Python 3.13.16, NumPy 2.2.6 and torch 2.11.0+cpu executed original source/array/report
hash checks, fixed split verification, all three disposable real-data smoke paths,
artificial forwards/gradients/updates/replay, exact monitoring equivalence and
native sampler order/coverage. Artificial two-epoch interruption/resume reproduced
uninterrupted weights, optimizer state, losses/accuracies and gradient records for
all models, including interruption before CSV creation. Unarmed and CPU research
launches were rejected. No research pilot epochs or test metrics were executed.

**Initialization caveat:** local Windows CPU initial hashes differ from recorded
Colab hashes despite identical source/initialization policy; the reason is not
established. Both hashes appear in `local_verification.json`. Actual GPU pilot
preparation requires exact V1 Colab seed-42 initial hashes and stops on mismatch.
That comparison, actual GPU checks, pilot convergence and Colab session recovery
remain pending. Saved V1 math/architecture reports are verified historical evidence,
not newly executed physics checks in this short route.

The runtime restores original AST-selected functions from immutable V1. The fit
function receives exactly one reporting-only insertion for five monitor fields.
Original backward/SGD runs under a nonmutating optimizer pre-step observer. This
pilot does not establish five-seed uncertainty or successful reproduction.

Local command in an environment with torch:

```
python v2/test_pilot.py --data-dir /path/to/three/original/files --frozen-notebook /path/to/exact/v1/notebook.ipynb
```

Raw inputs remain private outside Git. Main and v1.0.0 preserve V1.
