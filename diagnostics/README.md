# V2 diagnosis: first audit and next controlled test

Status: an executed short-minibatch probe demonstrates a strong parameter-update
instability mechanism. A concrete tail-rebalancing candidate is prepared for
review; it is not adopted in the approved notebook. The full accuracy gap is
not explained or solved. V1.0.0 and its results remain intact on main/tag;
work is isolated on `v2/figure8-diagnosis`.

Latest evidence, limitations and proposal: [DIAGNOSIS_FINDINGS.md](DIAGNOSIS_FINDINGS.md).
The chronological investigation notes below are superseded where later actual
results are provided in that report.

## Confirmed from actual V1 artifacts

- The full plan completed: 15 runs, 450 unique epochs, seeds 42–46, 30 epochs.
- All epochs used LR 0.001; all recorded train/validation sample counts match;
  no all-zero-gradient training batches were reported.
- CNN epoch-30 mean train/validation accuracy is about 56.75% / 57.98%; these
  means do not show a large conventional train-versus-validation gap. Online
  training accuracy and end-of-epoch validation are not identical estimands.
- Transformer has large episodic validation drops while mean training accuracy
  stays higher. At epoch 19, mean validation accuracy drops about 21.18 pp from
  epoch 18 to 30.49%, with mean training accuracy 57.56%. Seed 42 validation
  falls to about 2.9%, and seed 45 to about 6.8%. At epoch 26 the mean drops
  about 17.66 pp. Several JCT seeds also drop at epoch 26.
- Batch order is deliberately paired across models and initialization seeds.
  The shared timing of drops makes batch/order sensitivity worth testing; it
  does not establish a specific bug.
- There are 341794 training examples at batch size 32: **the final batch has
  two examples**. `drop_last=False` was an implementation choice to retain all
  examples. Both the minibatch SGD gradient and BN moving moments can be noisier
  for that final batch. This alone is not proof of causation or a coding error.
- I created an isolated local CPU runtime (Python3.13.16, PyTorch2.11.0+cpu,
  NumPy2.2.6) without changing Colab or the global Python installation. All 15
  actual checkpoints load strictly into the unchanged V1 model classes, have
  finite tensor states and produce finite `(3,64)` fixture outputs.
- Every checkpoint's BN training counter is **320460 = ceil(341794/32)*30**.
  This is consistent with the planned train forwards and no extra BN-training
  updates during validation. It rules out the simple forgotten-eval-mode
  explanation for these saved counters, not every possible evaluation defect.

See `reports/v2_static_audit.json`, `reports/v2_epoch_drop_audit.csv`, the
training/validation audit PNG, and `reports/v2_bn_helper_local_checks.json`.

## Paper/code audit

The complete supplied paper was reviewed again, including Section II,
Section III-B, Fig.2, Section IV-A/C, Table I and Fig.8. Branch 1 has input
length16, Conv(1,8,3)+BN+ReLU+AP(2), an 8-channel JCT, Conv(8,8,1), GAP+FC(64).
The reported head count is four. These structures and the reported SGD,
LR0.001, batch32, CE, 30epochs and 7:2:1 split match the current code. There is
no basis here to replace GAP by flattening or switch optimizers as a claimed
paper correction. Biases, padding, initialization, BN momentum, preprocessing,
MLP/gate expansion, angular span and path cap remain documented choices or
unresolved details rather than known author settings.

The actual diagram places a residual around attention, then Norm+MLP and a
second residual; the current Figure2 interpretation follows that drawing.
Eq.(14) supplies the fusion convention; the figure uses different gate symbols.
No positional encoding is explicitly reported. These ambiguities must not be
silently resolved by increasing accuracy on the validation set.

Section IV-C mentions 20.4k parameters for JCT branch2. Its relationship to
the under-specified block multiplicity/expansion configuration remains
unresolved. V1 implements Branch1 only and its measured trainable parameter
counts are 896/1144/1434 for CNN/Transformer/JCT. Do not compare a branch2
number directly with a Branch1 count or infer a unique architecture from it.

Figure8's evaluation split is still unspecified. Its published values are
approximate visual readings; current-versus-legacy scenario numerical identity
is still unverified. These limitations prevent promising an exact numerical
match. No original authors' implementation was copied or consulted in this
audit. A bounded search did not identify a confirmed release for this exact
paper; unrelated beam-prediction repositories were not treated as its code.

Paper identity: IEEE TWC2025, DOI10.1109/TWC.2025.3573327, supplied PDF hash
recorded in `published_figure8_reference.json`; pages9437–9439 and9442–9443.
Publisher metadata: https://ieeexplore.ieee.org/abstract/document/11023077

## Next test: BN buffers, not another training experiment

`batchnorm_audit.py` first reproduces each saved epoch30 validation accuracy.
It reuses the live V1 model factory, Dataset, evaluator and exact saved split.
It then clones the model, keeps every learned parameter unchanged, and fits
only the clone's stem-BN mean/variance from **unlabeled training activations**.
It reevaluates on the same validation subset and saves a separate diagnostic
report. A source mismatch stops interpretation. The test subset is never loaded
for metrics. Source input/label/split/checkpoint hashes are rechecked afterward.

If validation improves consistently, this provides evidence that inference
statistics contribute to the gap. If not, that hypothesis weakens and we next
investigate minibatch/gradient sensitivity, feature information and the remaining
paper assumptions. Either outcome is informative. It cannot reconstruct the
unretained epoch19 weights or prove the cause of every earlier drop.

The recalibration method is **our diagnostic derivation**, not a paper-reported
training rule. It must not be silently installed as the final reproduction
protocol or replace original curves. Significant scientific, preprocessing,
architectural or training changes will be proposed for user approval after the
evidence is reviewed. No further test-set feedback will guide those choices.

PyTorch2.11 BN reference (moving moments/eval semantics):
https://docs.pytorch.org/docs/2.11/generated/torch.nn.BatchNorm1d.html

## Local execution versus pending execution

The isolated CPU runtime executed mathematical calibration fixtures for all
three unchanged architectures, including exact moments, batch-partition and
label independence, evaluation/gate-hook integration, and source-state and
parameter preservation. It also strictly loaded all 15 actual frozen models.
These are not new experimental accuracy results. Actual-data recalibration is
pending in the user's Colab session.

The prepared ZIP is920926267bytes; the Drive connector rejected download with
HTTP413 because its limit is268435456bytes. No different/synthetic scenario is
substituted. The diagnostic now supports a fresh kernel: it restores only the original inputs,
labels and split indices from the mounted saved ZIP, or reuses matching cached
arrays. It saves a small new diagnostic JSON/CSV.

Run instructions are in `RUN_IN_EXISTING_COLAB.md`. Do not rerun Stages1–8 or
start full training for this diagnostic.


## Runtime fix: fresh-kernel restoration

The first user execution stopped before evaluation because all eight required
V1 globals were missing. A connected Colab kernel need not contain the state
from the completed training notebook. That dependency has now been removed.

The public entry point restores the exact SHA-256-verified V1 notebook source
from immutable commit5581ce07e5a229c7000b4674b610f79b2fd1ef55. It loads only a
whitelist of original model/Dataset/evaluation/split definitions; it never runs
the notebook cells, package-install commands, generation or training entry points.
It loads the completed manifest from configurable mounted Drive paths. Only
inputs.npy, labels.npy and split_indices.npz (about46.9MB uncompressed total)
are restored to a separate configurable local cache when absent, with exact
member size/CRC/SHA-256 verification against frozen V1 records. The full original
scenario is never read, downloaded or generated. Original ZIPs/results/checkpoints
are not overwritten. The full archive checksum is not recomputed for this
selected-member restore; individual selected-member hashes are checked.

The full-precision TF32 policy matches V1 for the diagnostic call and is restored
afterward, including on errors. No optimizer or test-evaluation entry point is
loaded or run. Model/feature/training choices are unchanged.

Local fresh-kernel component tests passed: exact source/config restoration,
original model forwards, no training entry points, changed-source rejection,
selected-only ZIP extraction and cache reuse, corrupted-member/cache and unsafe
path rejection, empty-namespace wiring and numerical-flag restoration. Archive
I/O tests use tiny labeled fixtures; the actual mounted Colab archive and real
validation/recalibration still require user execution. The previous calibration
fixtures and all15 actual checkpoint checks also pass again. See
reports/v2_fresh_context_local_checks.json. This is a runtime recovery fix,
not evidence that the underlying paper-accuracy gap is solved.


## Actual V2-D1 outcome

The Colab run completed. Final-checkpoint BN recalibration changes mean accuracy
by +0.045pp (CNN), -0.086pp (Transformer), +0.398pp (JCT), which cannot explain
the main published-figure gap. No recalibration correction is adopted. See
[BN_FINDINGS.md](BN_FINDINGS.md) and the exact saved Colab report in
reports/v2_bn_audit_20261212T183536Z_fe31ece6/. Earlier pending statements above
record the investigation sequence and are superseded by this actual result.
