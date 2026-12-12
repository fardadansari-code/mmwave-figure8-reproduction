# Stage 6 - Training and evaluation implementation report

The same `reproduce_figure8.ipynb` now contains eight Stage6 code cells plus
mathematical explanations, a training provenance table and executable runtime
tests. All **39 previously approved code cells are unchanged**; only roadmap
Markdown was updated among prior cells. All47 code cells compile. Stage7 plots
or reproduction claims are not implemented.

**Nothing has been trained or evaluated locally.** PyTorch and the complete
original scenario are unavailable. Local evidence covers source/schema,
configuration, pure-function/file operations and NumPy mathematical fixtures.
It does not verify PyTorch forwards/backwards, optimizer updates, checkpoint
replay, actual dataset metrics, GPU memory or elapsed training time.

## Original-paper training review

Section IV-A, printed p.9442, explicitly reports:

| Setting | Reported value | Implementation |
|---|---|---|
| Optimizer | SGD | Same torch.optim.SGD configuration for all three architectures |
| Learning rate |0.001 | Default0.001; any configured sensitivity change is recorded |
| Minibatch |32 | Must match approved Stage3 DataLoader config |
| Maximum epochs |30 | Full run completes all30; no early stopping |
| Loss |Cross-entropy | Raw logits; mean batch CE gradient, sample-weighted epoch CE |
| Train/validation/test |7:2:1 | Reuse existing saved split; no resplitting/refitting |

The paper does not specify weight initialization, SGD momentum/dampening,
Nesterov, weight decay, scheduler, gradient clipping, label smoothing, seed
policy, checkpoint selection or resume conventions. These are explicitly
configured decisions, not recovered author settings. Stage5's matched default
initialization is retained with the actual run seed overriding the factory's
default seed. Default SGD momentum/decay are0, Nesterov off, no scheduler,
no clipping, smoothing0 and FP32. Optional StepLR/momentum/decay/clipping/smoothing
are configurable; settings never vary by architecture within a plan.
Optimizer momentum is unrelated to the approved BatchNorm momentum0.1.

The complete17-row table is in the notebook and `training_parameter_table.csv`.

## Figure8 evaluation protocol: what is and is not established

Section IV distinguishes overall/LOS/NLOS accuracy and uses overall accuracy
unless otherwise specified. Figure8 plots Branch1 accuracy against epoch.
Figure7's surrounding text explicitly says test samples; **Figure8's caption
and discussion do not explicitly identify the plotted dataset split**. We do
not silently treat that as a verified per-epoch test protocol.

Primary epoch files contain online training and fixed-checkpoint validation
top1 accuracy. Only validation chooses the best checkpoint; earliest exact
ties are retained. A configurable fixed-last checkpoint is an alternative.
Final test evaluation occurs only after training/selection in full mode.
Smoke mode does not access test data at all. Optional per-epoch full-mode
test diagnostics can be enabled before a run under a documented interpretation;
they are stored separately and never used by checkpoint selection, the
optimizer, scheduler or stopping. Stage7 must label the chosen curve/split
and discuss this ambiguity. No plot points have been fabricated or digitized.

Training accuracy is computed online before minibatch updates in train mode,
so it is not an evaluation of the final epoch checkpoint on the training set.
Validation/test use eval()+no_grad(), frozen BN buffers and sample-weighted
loss/counts. Top1 uses argmax on raw logits; optional top-k uses stable
descending class order, with lower class index first at exact ties.

## Mathematical implementation

The notebook explains forward maps X(B,1,16)->z(B,64), real unnormalized logits,
stable softmax, CE=logsumexp(z)-z_y, the minibatch mean objective, and derivative
(p-one_hot(y))/B. Backpropagation applies the chain rule through the unchanged
Stage5 architecture. PyTorch CE internally combines log-softmax and NLL;
feeding probabilities would apply another log-softmax and change the objective.

The default update is theta <- theta -0.001*gradient. Optional momentum and
decay use PyTorch SGD's own convention, including its first-buffer behavior.
The implementation clears old gradients, computes mean CE backward, checks
connected finite gradients, optionally clips, steps once and verifies finite
floating model state. All-zero CE-gradient batches are counted as a diagnostic,
not automatically declared invalid. Logged loss is data CE, not an added L2 term.

Epoch loss/correct counts are divided by actual examples, avoiding biased
averages of minibatch means when the final batch is smaller. Full epochs must
cover every train/validation sample, and every full test evaluation must cover
the entire held-out subset.

## Execution modes and randomness

Smoke defaults to one paired seed, one epoch, two training and two validation
batches per architecture, using only the real prepared dataset. It is a runtime
diagnostic and cannot be labeled a full Figure8 result. Full defaults to
seeds42,43,44,45,46, all three models, and30 epochs:15 model/seed jobs,450 model
epochs planned. These are plan counts, not observed runs or dataset statistics.

The saved Stage3 split and normalization are fixed for all models and seeds.
Default batch order is derived from a separate order seed31415 and epoch,
identically across architectures and initialization seeds. Thus the intended
seed variability primarily reflects initialization with deterministic execution;
it does not quantify split uncertainty. Optional paired_by_seed ordering also
varies batch order, explicitly changing that variability scope. Every row records
initialization seed, split seed and actual epoch-order seed independently.

The Stage5 factory still matches common/path starting values with independent
parameter storage. The runner creates a fresh model per job, rather than reusing
unit-test buffers or partially trained objects. Earlier unused Stage5 MODELS
are moved to CPU before actual per-job GPU monitoring.

## Preconditions and leakage controls

Both real-data smoke/full paths call a strict preflight: Stage2 dependency/device/
seed/determinism checks; actual Stage4 native/core math; actual Stage5 model,
gate, independent storage, Dataset-interface and GPU checks when applicable;
and Stage6 executable unit tests must pass. Local static checks cannot substitute
for this evidence. A matching successful smoke manifest is required before
full mode by default. The optional smoke prerequisite can be deliberately
configured, but the earlier-stage/runtime/data checks remain mandatory.

Preflight verifies the real o1b_28 / DeepMIMO4.0.5 / physical-BS3 manifest and
completion marker, hashes every recorded processed artifact, compares live and
saved indices/raw user IDs and actual Dataset input/label paths, verifies
disjoint exhaustive unique-user splits and training-only normalizer state.
It does not construct another dataset, regenerate splits or fit on validation/
test. Unavailable/mismatched data fails closed; a synthetic substitute cannot
satisfy the source manifest. Strict dependency PASS is required; no installed
package repair is performed by this stage.

## Checkpoints, interruptions and performance records

Each completed epoch atomically saves last.pt with model/optimizer/scheduler,
Python/NumPy/Torch CPU/all-visible-CUDA RNG state, best validation state/value/
epoch and full metric/diagnostic history. NumPy RNG arrays are stored as primitive
lists; checkpoint loading uses weights_only=True and map_location=cpu. Runtime,
data/split/protocol/model/seed/initial-state identity must match before loading.
Optimizer state is mapped to live parameter devices by PyTorch loading.

last.pt is canonical. CSVs are reconstructed from its history after an interrupted
write; best_validation.pt is derived and recoverable. Mid-epoch interruption
replays that epoch from the prior completed boundary. No bitwise continuation
is promised across different library versions, device counts or GPU classes.
Exact next-update continuation is prepared as a CPU unit test, not yet executed.

Full-mode final test output is reused on exact selected-state/protocol match,
preventing routine resume from re-evaluating the held-out set. An interruption
during evaluation before its atomic result write can require replaying that
evaluation; it still does not influence training decisions. There is no test
selection or early stopping code path.

Measured train/validation/epoch times synchronize CUDA at boundaries. Epoch
time excludes checkpoint I/O; current invocation wall time and cumulative
epoch time are separately scoped. CUDA allocated/reserved peaks are process-wide
and can include optional epoch diagnostics, not isolated kernel or model-only
benchmarks. CPU fields are null. No timing, ETA, GPU utilization or memory value
has been generated locally.

## Structured outputs prepared for Stage7

`training_result_schema.json` documents the file contracts, not actual results.
Each run gets epochs.csv, optional epoch_test_diagnostics.csv, run_summary.json,
full-mode final_test.json and matching checkpoint paths. Combined files are
all_epoch_metrics.csv, per_epoch_seed_summary.csv, final_test_per_seed.csv,
final_test_seed_summary.csv and separate raw/summary epoch-test diagnostic CSVs.
Protocol/plan locks, actual invocation snapshots and a completion manifest
record effective configs, runtime, dataset and seed identities. Incomplete or
duplicate seed plans cannot be aggregated as finished experiments.

Mean/sample SD(ddof1) and configurable Student-t confidence intervals are
computed across completed seeds for each model/epoch/split/metric, plus final
test loss/accuracy. One-seed SD/CI is null. Intervals are stored untruncated;
they describe fixed-split seed variability, not population/spatial uncertainty.
No empirical summary values exist before real experiments complete.

Paths default to the approved Kaggle DIRS results/models trees, under
stage6/tag/protocol_id/mode/plan_id. Smoke/full and different protocols are
separate. To resume another Kaggle session, restore the matching result and
checkpoint trees to configurable writable roots and regenerate/load identical
prepared data; no manual curve editing or historical-value replacement is needed.

## Local verification actually executed

- all_39_previous_code_cells_and_prior_content_except_roadmap_preserved: PASS.
- notebook_schema_47_code_cells_compile_empty_outputs_guides_math_and_no_stage7: PASS.
- reported_default_settings_paired_full_plan_and_disabled_execution_config: PASS.
- fourteen_invalid_training_configuration_guards: PASS.
- disabled_runner_no_training_and_missing_actual_prerequisites_fail_closed: PASS.
- AST_only_validation_selection_smoke_no_test_access_eval_modes_and_checkpoint_load_policy: PASS.
- actual_pure_sample_accounting_and_validation_comparator_functions: PASS.
- numpy_only_CE_softmax_gradient_finite_difference_and_scalar_SGD_arithmetic: PASS.
- fixed_disjoint_split_signature_and_separate_initialization_order_seed_policies: PASS.
- actual_seed_summary_sample_std_Student_t_CI_and_one_seed_null_uncertainty: PASS.
- actual_atomic_JSON_CSV_utilities_roundtrip_and_temporary_cleanup: PASS.

The local checks compile all47 cells, preserve all39 prior code cells, validate
reported defaults and14 invalid configs, and confirm that disabled execution does
not train and missing actual preconditions raise before experiment output.
AST checks verify validation-only selection, full-only test access, no-grad/eval
structure and CPU weights-only checkpoint loading. These are source inspections,
not PyTorch runtime evidence. Actual pure functions were executed for accounting,
selection, fixed-split signatures, seed policies, Student-t summaries and atomic
JSON/CSV roundtrips. NumPy finite differences independently checked the CE logit
gradient and scalar SGD arithmetic using small mathematical fixtures only.

## Executable tests prepared but not run

The Torch unit cell verifies known uniform-logit CE/gradient and the incorrect
double-softmax alternative, stable top-k and sample weighting, a known scalar
SGD parameter update, actual architecture gradients/updates, train/eval mode,
BN/gradient freezing in evaluation, weights/optimizer/scheduler/RNG checkpoint
roundtrip and identical resumed next update, initialization replay and split
overlap guards. Temporary artificial tensor/checkpoint fixtures are unit tests,
not a replacement DeepMIMO dataset or an empirical smoke experiment.

All of those PyTorch tests, actual real-data preflight, real smoke/full training,
held-out evaluation, empirical across-seed statistics, GPU measurements and
complete end-to-end execution remain pending. The local interpreter has no
PyTorch; no stub/mock result is presented as a model/training verification.

## Configuration/workflow and next stage

`training_config.json` contains Stage6 overrides. `experiment_plan.json` combines
environment/dataset/architecture/training defaults for review/provenance. The
approved experiment_config.json remains Stage2-only so its strict loader is not
broken; each sidecar is loaded only by its corresponding section. Actual
invocations save all effective configs and actual run seeds together.

Execution defaults off. After every implementation stage is complete and the
notebook is transferred to Kaggle, execute prior checks and Stage6 unit tests,
enable run_experiments with mode=smoke, then use full after the matching smoke
succeeds. There is no intermediate Kaggle-output requirement for continuing
implementation review. Stop after Stage6 authoring and wait for explicit Stage7
approval. No Figure8 reproduction success is claimed.

Framework sources consulted: [SGD](https://docs.pytorch.org/docs/2.15/generated/torch.optim.SGD.html),
[CrossEntropyLoss](https://docs.pytorch.org/docs/2.15/generated/torch.nn.CrossEntropyLoss.html),
[serialization](https://docs.pytorch.org/docs/2.15/notes/serialization.html).
Installed target Torch version is recorded at execution; it is not replaced or
assumed to equal the documentation version. No authors' implementation was copied.

Current checked notebook SHA-256: `71b8b70b84876be0a60f6af8c7f78f5acd50865b8271200cb5a47348c4edc64e`.
