# Stage 8 final verification and Google Colab preparation

The existing reproduce_figure8.ipynb is retained. All eight stages are implemented
for step-by-step hosted Google Colab execution. **This is not a claim of a
successful experimental reproduction.** Actual scenario/training execution has
not occurred locally; PyTorch and a Colab/Drive runtime are unavailable here.

## Scientific preservation and runtime changes

The final notebook has71 code cells:55 prior cells with explicit mode guards,
plus16 Colab operational cells.38 prior bodies remain byte-identical inside
their guards.115 mathematical/model/loss/metric/statistical function/class
definitions remain AST-identical. The17 edited bodies are identified with exact
diffs in stage8_preservation_audit.json / stage8_runtime_changes.diff.

Those edits cover platform labels/default paths, a source memory advisory and
pre-load persistence call, Dataset definitions available without downloading
data, separate pilot mode/coverage/smoke requirement, and current status messages.
No significant scientific, mathematical or architectural change was made.
Scientific Markdown equations were retained; platform/status text was updated.

Preserved: official DeepMIMO 4.0.5/o1b_28/physical BS 3 selection, original ID/position
and row checks, antenna/angle/coordinate/conjugation conventions, all-path
coherent channels, beam codebook, received powers, clean labels, physical64
measurements vs pooled16 features, saved7:2:1 split and normalization, all three
architectures, raw64-logit interface, full SGD 0.001/batch 32/CE/30 epochs/five seeds,
approved initialization/order/selection/test policies and seed statistics.
Full configuration fields were compared directly with the approved revision.

The new pilot defaults to3 full-data epochs at one paired seed for all 3 models.
This is an explicit runtime/resource diagnostic, not a paper setting. It uses
no held-out test, requires matching smoke and cannot enter Figure8 aggregation.
Full experiments still require at least five seeds and30 epochs. Full models
start fresh; pilot states do not alter their initialization.

## Environment compatibility

Stage 2 inspects existing Python/scientific/PyTorch/CUDA before adding anything.
The extra wheel is DeepMIMO 4.0.5, installed with --no-deps only after prerequisite
bounds/import checks. NumPy<2.3 and Python>=3.11 are required by its metadata.
No automatic NumPy/PyTorch/CUDA replacement or ABI repair is performed.

Official Colab runtime metadata was checked, including the reported2026.10
example(Python 3.13.18/NumPy 2.1.3/PyTorch 2.11.0). This establishes a documented
candidate, not an executed environment certification or availability guarantee.
colab_compatibility_record.json distinguishes declared/reported/actually-run
states. Exact target imports, requirements, CUDA arithmetic, determinism and
dependency status must pass on the user's assigned runtime. Restart decisions
and a compatible offered-runtime approach are explained in the execution guide.

## Google Drive and data recovery

Official configurable Drive mounting runs only in hosted Colab when enabled;
authentication is left to the executing user. Default local root is
/content/figure8 and Drive root is /content/drive/MyDrive/mmwave_figure8. No
mandatory Kaggle path or Kaggle package remains. Drive-disabled local use is
explicitly nonpersistent against VM deletion.

Large source/array operations are local. Structurally checked official source
is archived before RAM-intensive loading. Completed prepared bundles preserve
raw channels/gains/powers/pooled data, labels/LOS, normalized inputs, IDs/positions,
codebook, split, normalizer, configs/reports. Archive CRC, SHA and per-file copy
checks precede an index commit. Restore checks paths, members, hashes and free
disk. Existing completed caches are reused; incomplete ones fail closed.

Restored arrays are read-only in a local operational view; separate copies of
mutable reports prevent re-verification from modifying the sealed extraction.
Approved actual-data shape/finite/label/gain/pooling/split/DataLoader checks run
again, without refitting or regeneration. Training modes require a completed
cache and never start hidden dataset generation. Dataset mode alone can prepare
missing data or deliberately force a new version.

Checkpoint/result/config/report/figure writes go directly to Drive-backed roots
for session recovery. A strict matching checkpoint restores completed epoch,
optimizer/scheduler/RNG/best/history; incomplete epochs replay. Original library/
GPU/data/protocol identity checks remain. Any compatible GPU can support a fresh
verified run, but a different GPU/runtime may fail exact resume. No silent
cross-hardware conversion or bitwise promise was introduced.

Limits: DriveFS/account quota, remote synchronization and actual large archives
require target testing. Archive creation needs local staging disk and Drive
capacity. Incomplete dataset generation has no chunk-resume protocol; it may
restart from retained source. No repeated download/regeneration is needed for
successfully sealed caches. Partial/unsealed files are never promoted to complete.

## Resource management and modes

Environment, dataset, network, smoke, pilot, full, resume and plot modes are
explicitly routed. Default environment plus allow_training=False prevents an
unattended Run-all from becoming training. Training requires explicit arming,
verified CUDA, actual current Stage 2-6 reports, Stage 8 storage/control tests,
the real prepared cache and matching smoke before pilot/full. Resume additionally
requires a matching checkpoint before launch; it is not a fresh-run alias.

Observed GPU identity/free/total/allocated/reserved memory, system RAM and disk
are saved at execution. DriveFS disk usage is not account quota. Source dimensions
produce a labeled dimensional memory/disk advisory; source-ray loading still
needs full CPU RAM regardless of GPU/channel chunk size. Generation timers and
existing synchronized training/peak-memory recording measure actual operations.
An actual completed pilot can produce a conditional estimate, excluding epoch 1
warm-up; no local Colab resource estimate, time, price or consumption was invented.
The only pre-experiment counts are the configured15 model/seed jobs and450 model
epochs, not a runtime prediction. A larger paid allocation is not guaranteed.

Plot mode reads saved complete full results without Torch, scenario data or
training. Primary validation metric, complete paired seeds, untruncated95% t
intervals, separate held-out test and approximate published reference provenance
are unchanged. No actual final figure or empirical comparison exists locally.

## Complete audit and tests actually executed

The final notebook was schema-checked, compiled and executed through all 71 cells
in **plot-only CPU fixture mode**, with unrelated stages skipped by real guards.
No Torch module, original data, Drive mount or research train/test call was used.
20 verification groups passed:

- schema_unique_cells_all 71_code_cells_compile_no_executed_outputs_or_mandatory_Kaggle_paths: PASS.
- 38_original_cell_bodies_exact_and_all_math_model_loss_SGD_CI_functions_AST_identical: PASS.
- full 30epoch5seed_SGD_LR_batch_split_evaluation_unchanged_pilot_separate: PASS.
- versioned_archive_copy_CRC_hash_safe_restore_and_reuse: PASS.
- writable_reverification_reports_do_not_change_sealed_cache: PASS.
- modified_cache_bad_hash_and_zip_slip_rejected: PASS.
- training_arm_chunk_size_and_single_seed_pilot_guards: PASS.
- prepared_cache_key_ignores_paths_chunks_but_tracks_scientific_preprocessing: PASS.
- s7_known_five_value_mean_sample_SD_and_95percent_t4_interval: PASS.
- s7_missing_epochs_duplicate_records_units_NaN_inf_counts_and_paired_plan_rejections: PASS.
- s7_percentage_point_vs_relative_percent_comparison_and_approximate_provenance: PASS.
- s7_saved_final_test_policy_validation_only_earliest_tie_and_wrong_checkpoint_rejection: PASS.
- s7_missing_files_failed_or_fixture_manifest_and_malformed_file_rejections: PASS.
- s7_plotted_line_CI_vertices_CSV_roundtrip_and_300 DPI_PNG_PDF_unit_exports: PASS.
- s7_untruncated_CI_and_adaptive_axis_no_hidden_values: PASS.
- s7_six_supplementary_renderers_final_seed_validation_and_reused_analytical_counts: PASS.
- s7_pending_results_create_no_outputs_and_unit_figures_never_use_final_names: PASS.
- all 71_cells_executed_in_plot_mode_without_Torch_data_mount_or_training: PASS.
- all 8_mode_routes_checked_default_environment_and_plot_training_skips: PASS.
- missing_actual_experiments_report_pending_and_create_no_final_results: PASS.

The storage tests use tiny files only: archive/CRC/hash/restore/reuse, altered
cache/hash/zip-slip rejection, writable-report isolation, mode/training-arm/chunk/
single-seed guards and scientific cache keys. The retained Stage 7 tests verify
known mean/sampleSD/Student-t arithmetic, missing/duplicate/nonfinite/unit/count
guards, checkpoint-selection consistency, plotted/exported values,300 DPI PNG/PDF
unit exports, unclipped intervals and six diagnostic renderers. Those fixtures
are not DeepMIMO samples, actual timing records or experimental curves.

Static route coverage checks all 8 modes and confirms environment/plot/network
cannot generate the dataset and plot cannot install DeepMIMO or launch training.
Source preservation and full-config comparisons check earlier methods; current
stage-order bindings include Dataset definitions for network-only checks and
helper definitions before their first actual calls. Compilation does not certify
unexecuted Torch/native-data paths.

Historical Stage 4 native mathematical verification remains applicable to its
unchanged bodies. Historical Stage 5/6 Torch execution remains pending, not
retroactively marked PASS. stage8_final_verification.json is the current evidence
and records the notebook SHA-256 d4ff38badc1075d33b279a75feed35ed4593c0745dc9febdb22f481e4f9ac873.

## Checks that still require actual Colab execution

1. Assigned Python/NumPy/DeepMIMO/Torch/CUDA imports, GPU arithmetic and dependency PASS.
2. User Drive authentication, real quotas, persistence, write completion and large archive restore.
3. Official o1b_28 download/access, metadata/frequency/physical BS 3/row mapping and actual ray integrity.
4. Actual generation/reconstruction/shapes/finite scans/label/pooling/LOS/split checks and completed cache reuse.
5. Torch forward/gradient/parameter/FLOP/gate/CPU-GPU/checkpoint/RNG tests.
6. Real-data smoke, one-seed pilot, measured resources, full five-seed experiment and interrupted resume.
7. Complete actual-result ingestion/export/regeneration and scientific discrepancy analysis.

Unresolved scientific limits remain: current/legacy dataset numerical equivalence,
unreported implementation choices and Figure8 plotted-split ambiguity. Primary
validation curves and sparse approximate published readings are explicitly
labeled; none of those uncertainties was resolved by platform migration.

## Delivery

The ZIP includes the notebook, requirements, README, detailed Colab guide, all
stage configs/consolidated plan, dataset/publication provenance, AI disclosure,
assumptions, analytical tables, current/historical verification reports, runtime
diff/audit, standard-library package verifier and optional CPU fixture runner.
It excludes large datasets, the supplied copyrighted paper, dependency/vendor
copies, authoring temp files and artificial preview figures. All execution code
is embedded. package_manifest.json covers file sizes/SHA; an external ZIP SHA
sidecar and extracted-package verification complete the delivery audit.

Implementation is complete. The user can now execute the project step by step
in Colab; experimental success must be assessed after actual training/comparison.

Sources: [official Colab FAQ](https://research.google.com/colaboratory/faq.html),
[runtime versions](https://research.google.com/colaboratory/runtime-version-faq.html),
[official Drive mount](https://github.com/googlecolab/colabtools/blob/main/google/colab/drive.py),
[pinned DeepMIMO metadata](https://pypi.org/project/DeepMIMO/4.0.5/).
No authors' beam-prediction implementation was consulted or copied.


## First actual runtime report and early-logger correction

The user reported NumPy2.4.6 failing the declared numpy<2.3 requirement.
The saved executed notebook additionally records Python 3.13.18,
Torch2.14.1+cpu, cuda_build=null and no visible GPU. These are partial user-run
observations, not successful Colab dependency/GPU verification. Original outputs
are retained separately in runtime_failure_evidence.json. Current distributable
outputs are empty for a clean rerun.

The failure logger raised NameError when T8_PERSIST_ROOT was not initialized.
Only t8_record_failure was changed: it can save to temporary local storage before
setup, fall back if persistent writes fail, and never replace the primary error
if logging itself cannot write. Six regression check groups passed, including
original-exception identity, missing setup, persistent/temp fallback, unwritable
logging, source preservation and compilation. The71-cell CPU plot-only audit
also passed again. No requirement bound, scientific method or model changed.

Recommended recovery is an offered compatible Colab runtime plus GPU selection,
then all cells from the beginning including storage setup; no automated NumPy
downgrade was added. Actual compatible Colab execution remains pending.
