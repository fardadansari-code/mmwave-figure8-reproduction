# V3: Measured-beam overhead versus prediction accuracy

**Actual preliminary results are archived:** [10-epoch, seed42 results](results_archive/README.md)
include all9 completed model/budget runs, figures, CSVs, checkpoints, runtime/data
reports and an executed notebook snapshot. The earlier smoke/3-epoch runs are
preserved separately. The five-seed full study and held-out test are not complete.
The reusable Git notebook stays unexecuted with training/test disabled by default.

Research question/hypothesis: proposed by the student. Notebook implementation,
documentation and tests: developed with AI assistance. This is a separate research
extension, not a claim to reproduce Figure8 or a claim that JCT will win.
V1 and V2 remain preserved on their existing branches/tag.

Open **[beam_training_overhead_v3.ipynb](beam_training_overhead_v3.ipynb)**.
The notebook is self-contained: all Python/PyTorch definitions are embedded.
No external GitHub Python module is downloaded/executed. Default mode is verify;
research training and final held-out evaluation are disabled.

## Study design and explicit decisions

- Compare CNN-core, Transformer-core and JCT with8,16,32 physical measurements.
- Keep64 output classes and the full-codebook optimal beam as the offline target.
  The correct label can be outside the measured set.
- Fixed nested subsets use Python indices `range(0,64,64//M)`, starting at0.
  M8 uses `[0,8,16,24,32,40,48,56]`; M16/M32 refine the same grid. This is one
  declared sensing policy, not a paper rule or optimized/general measurement design.
- Build native inputs `(B,1,M)` from those powers alone. Normalize by the maximum
  **measured** power. Keep zero-measurement users as zero vectors at every budget.
  Unmeasured powers never affect preprocessing. No external64-to-M pooling occurs.
- Inherit the shared width8 Branch1-style stem/head and CNN/Transformer/JCT cores.
  Input length changes to M, internal pooling gives M/2 tokens, and logits remain64.
  All architectures see identical information, labels, splits and per-epoch order.
  Parameters remain896/1144/1434 under defaults; token length/compute change with M.
- Models train separately from scratch for each budget. Paired initialization
  seeds and common/ablated starting weights are controlled. No V1/V2 learned
  weights are reused. Optional64-budget reference uses native64 inputs; it is not
  the old pooled16-input V1 experiment.
- Compare the networks with choosing the strongest **measured** beam. Report
  global top1/top3/top5 and optional normalized beamforming gain on the final test.
- Measurement-count reductions are87.5%,75%,50% versus64. Airtime, noise/dwell time,
  energy and inference latency are not modeled; do not present these as measured
  total radio-resource savings.

See [implementation_assumptions.md](implementation_assumptions.md),
[parameter_table.csv](parameter_table.csv) and
[measurement_subsets.json](measurement_subsets.json) before experiments.

## Original data: no substitution or regeneration

The original `o1b_28`/DeepMIMO4.0.5/physical BS3 prepared ZIP remains in your Drive.
V3 restores only eight exact members: raw64-beam powers, retained-user mapping,
global labels, split indices, validity/LOS arrays, codebook and preparation manifest.
Every required member is checked against frozen sizes/SHA256 and ZIP CRC.
The complete prepared ZIP is not rehashed in this selected-member route.

**The pooled V1 `inputs.npy` cannot provide this experiment and is rejected.**
No synthetic dataset, different propagation scenario, channel relabeling or new
random split is used. The full17.98GB original scenario is not downloaded/restored;
DeepMIMO need not be installed again for cached powers. Native feature generation
is chunked, and feature caches can persist in a new v3 Drive folder.

Known source expectations from frozen V1: raw powers `(497931,64)` float64,
488278 retained users and saved train/validation/test counts341794/97655/48829.
These are prior-source expectations, not new V3 observations. V3 checks every
retained label against the mapped64-power argmax. Actual V3 measured-zero counts,
distributions and data audit remain pending access to that original source.

## Colab execution, step by step

1. Open the notebook in Colab and select a GPU. Save a copy to Drive if desired.
2. Run V3.1a to inspect existing packages. No automatic package installs occur;
   retain existing torch/CUDA. NumPy, torch, SciPy and Matplotlib are used.
3. Review V3.1c configuration: paths default to your existing
   `/content/drive/MyDrive/mmwave_figure8` project; new outputs go under `v3/`.
   Mount the original Drive account and run hardware checks.
4. Execute definitions and V3.6b unit tests. Their artificial optimizer steps
   are protocol tests, not research epochs. Require PASS on the actual GPU.
5. Run V3.7 source restoration/actual data audit and V3.7b received-power plots.
   Stop on missing source, checksum, row/label or nonfinite errors. Share the cell
   name and full traceback; do not bypass guards or substitute pooled inputs.
6. The default verify run stops with research training disabled. Review the
   design and actual audit before enabling experiments.
7. For real smoke, set execution.mode=`smoke`, allow_training=True and rerun from
   the top. It runs9 jobs, each with two train/two validation batches. Complete
   the entire matching smoke plan before pilot/full mode.
8. Pilot: mode=`pilot`, one seed42, three full-data epochs by default (27 model-epochs).
   Epochs are configurable up to30; a short pilot does not establish later-epoch
   stability. Actual pilot timing can extrapolate a full run, with explicit limits.
9. Full: mode=`full`, five paired seeds42-46,30 epochs each:45 runs/1350 model-epochs.
   This can require substantial time; no timing/GPU resource guarantee is supplied.
   No experiment begins unless explicitly armed and all matching checks pass.
10. Freeze/review the full protocol before final test: keep mode=`full`, set
    allow_training=False and allow_final_test=True, then rerun. The best validation
    checkpoint per run is evaluated and cached once. Do not tune from those results.
11. V3.10 exports actual plots/CSVs. Validation and final test are labeled separately;
    no fallback or artificial curves fill missing results. A pilot has no multi-seed CI.

To run CPU fixtures only: mode=`unit_test`, runtime.require_cuda=False and
paths.mount_drive=False. To plot saved results without raw data or GPU: mode=`plot`,
require_cuda=False and paths.plot_results_dir=<completed experiment directory>.

## Persistent storage and resume

By default, all new work is separate under `MyDrive/mmwave_figure8/v3/`:

```
prepared_features/<data_id>/
reports/
data_verification/
experiments/<run_label>/<protocol_id>/<mode>/<plan_id>/
    M8|M16|M32/<cnn|transformer|jct>/seed_<s>/
        last.pt
        best_validation.pt
        epochs.csv
        run_summary.json
        final_test.json                 # only after explicit final evaluation
    all_epoch_metrics.csv
    locked_protocol_and_plan.json
    experiment_manifest.json
    exports/
```

Resume with the same config/mode/run_label, source and GPU/runtime versions.
Rerun the notebook from the top. Cached data/features are verified/reused, completed
epochs/models are reused, and a partial epoch replays from its last canonical
checkpoint. Checkpoints include optimizer/RNG/history and best state; CSV repair
handles interruption before derived writes. Existing best-checkpoint bytes are
preserved so cached final-test identities stay valid. Do not edit resume metadata.
Use another run_label for an intentionally separate fresh experiment.

Keep the original Drive archive: GitHub/ZIP packages contain code/provenance,
not private raw powers. Source/data/config changes create a different protocol.
After modifying code, rebuild the notebook and record a new version before training.

## Results and interpretation

Exports include accuracy versus physical measurements, actual validation learning
curves, strongest-measured baseline, declared matrix-compute comparison, per-epoch
and per-budget statistics, paired JCT differences, paired changes versus the largest
budget, metadata and export hashes. PNG is300DPI; PDF and CSV are also saved.
Student-t intervals and sample SD describe initialization variation on one fixed
split/subset policy. Paired intervals are exploratory and not multiplicity adjusted.
They are not population/spatial confidence intervals or a global significance claim.
The random spatial-user split can put neighboring users in different partitions.

No acceptable-accuracy threshold was specified, so no budget is automatically
declared suitable. Define an application threshold using validation before the
final test if a deployment-budget selection is required.

No positional encoding is added; inherited GAP/unpositioned attention can discard
absolute-location information for some patterns. MLP/gate ratios and normalization
details are declared assumptions. Saved powers are noiseless. Current/legacy
scenario equivalence is unverified. These limitations must accompany conclusions.

## Executed locally versus pending

Isolated CPU tests used Python3.13.16, NumPy2.2.6, torch2.11.0+cpu,
SciPy1.16.3 and Matplotlib3.10.0. Missing SciPy/Matplotlib were installed only in
the local isolated test runtime; no Colab or global torch/CUDA environment changed.

- Nine model-budget shape/gradient/update/count cases passed; actual hook MAC
  counts match declared matrix costs.
- At M16, all three model computations exactly match our frozen V1 on identical
  artificial inputs. This is not equivalence of V1/V3 physical input information.
- Measured-only invariance, zeros, nesting/global labels, split guards, analytical
  CE/metrics, attention/gating and malformed-statistics tests passed.
- All nine artificial fit/resume cases reproduce continuous updates and preserve
  completed best-checkpoint bytes. Temporary plot/CSV/PNG/PDF fixtures passed.
- Every notebook code cell executed in explicit artificial CPU unit mode, with
  no original data, Drive/network access or research launch. Delivered cells have
  no stored execution outputs. See local_verification.json and notebook_verification.json.

The local-only records above describe development-time checks. Subsequent user
Colab execution passed the original64-power/data audit and GPU checks and completed
smoke,3-epoch pilot and10-epoch pilot plans. Actual source records and results
are preserved in [results_archive](results_archive/README.md). The full five-seed
study, final held-out test and robust hypothesis assessment remain pending.
No experimental accuracy, curve, elapsed time or GPU consumption is fabricated.

Developer commands (no research launch):

The `test_v3.py` comparison requires the full repository clone, including V1's
tag and diagnostics helper. The standalone notebook/package needs neither for
execution: its own unit-test mode verifies the embedded implementation.

```
python v3/build_notebook.py
python v3/test_v3.py
python v3/verify_notebook.py
```
