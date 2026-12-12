# Stage 7 - Figure 8 plotting implementation and verification report

Stage 7 is implemented in the same `reproduce_figure8.ipynb`. Eight code cells
were appended with mathematical explanations, purpose/input/output information,
expected-output descriptions, verification instructions and troubleshooting.
All **47 previously approved code cells and every previous notebook cell are
unchanged**. All **55 code cells compile** and authored outputs remain empty.
Stage 8 is not implemented.

**Figure 8 reproduction is pending experimental execution.** No actual complete
Stage 6 experiment exists locally, and no final experimental figure, comparison
CSV, accuracy value or seed uncertainty has been generated. Statistical and
Matplotlib tests executed on explicitly labeled mathematical fixtures only.

## Direct inspection of the original figure

The supplied original PDF was inspected visually at Figure 8, printed p.9443
(upper-left panel of `tmp/pdfs/paper-09.png`). Section IV-C, p.9442, identifies
MSN Branch 1 and the CNN-only and Transformer-only JCT ablations. The figure
caption is “Prediction accuracy of CNN, Transformer and JCT.”

| Property | Direct reading |
|---|---|
| Horizontal axis | Epoch; integer training-epoch count from 1 to 30; labeled ticks 5,10,15,20,25,30 |
| Vertical axis | Accuracy; dimensionless fraction from 0.60 to 0.80, tick spacing 0.02 |
| CNN | `CNN[23]`: black solid line, open squares |
| Transformer | `Transformer[41]`: green solid line, open diamonds |
| JCT | `Proposed JCT`: cyan solid line, open circles |
| Layout | Boxed axes, inward ticks on all sides, serif text, no grid, lower-right legend |
| Uncertainty | No confidence bands or seed count shown in Figure 8 |

The 30-epoch maximum is explicitly reported in Section IV-A. These sparse
accuracy readings are **approximate visual estimates**, not exact reported
numerical results:

| Epoch | CNN approximately | Transformer approximately | JCT approximately |
|---|---:|---:|---:|
| 5 | 0.678 | 0.674 | 0.720 |
| 10 | 0.687 | 0.688 | 0.744 |
| 20 | 0.695 | 0.710 | 0.762 |
| 30 | 0.705 | 0.722 | 0.772 |

Method: manual visual inspection against the rendered y-axis ticks. A subjective
reading tolerance of about +/-0.002 fraction (+/-0.2 percentage point) is
documented, not asserted as a calibrated statistical interval. No original
numerical data, full pixel-digitized curve, interpolation or author code was
used. These 12 reference points are saved separately in
`published_figure8_visual_readings.csv`. `published_figure8_reference.json`
records their method, limitations, source PDF SHA-256, axis/style observations
and evidence classification. Both are embedded in the self-contained notebook.

The paper defaults to overall accuracy. Its Figure 7 prose explicitly mentions
test samples, but **Figure 8's caption/discussion does not explicitly name the
plotted split**. This ambiguity is retained. Per the user's instruction, our
primary curve is explicitly **validation top-1 accuracy**. Optional Stage 6
per-epoch test diagnostics are not substituted. The held-out final test has its
own supplementary figure and is only read from already-saved evaluations.

## Saved-results reader and incomplete-run protection

Configure the exact full Stage 6 result directory. There is no automatic choice
of the newest experiment. If no explicit directory is supplied, only a current
COMPLETE/full `STAGE6_EXPERIMENT` can be selected. Missing completion evidence
returns `PENDING_EXPERIMENTAL_EXECUTION` without creating final artifacts. A
claimed complete experiment with missing/corrupt/mismatched files raises an
error rather than producing a partial comparison.

The reader requires the original three-architecture, 30-epoch full plan and all
planned paired seeds, at least five. Five is the default; larger declared plans
retain every seed. It checks:

- Real-data/full completion and locked protocol/plan hashes; o1b_28 and BS 3 identity.
- Exactly one row for each model/seed/epoch, no missing epochs, extra seeds or duplicates.
- Matching full-mode experiment, initialization/split/order seeds and fixed subset counts.
- Finite, nonnegative losses; fractional accuracy in [0,1]; compatible integer correct counts.
- Exact agreement between combined and individual epoch CSV records.
- Per-run completion summaries and final-test JSON/CSV agreement, selection policy and selected-state fingerprint.
- Validation-only checkpoint selection, including the earliest exact tie, recomputed from saved validation history.
- Actual invocation/configuration snapshots matching the protocol and DeepMIMO 4.0.5/scenario provenance.

It does not read Torch checkpoints or require channel/input data for plotting.
Source files are hashed and rechecked before export commit. File hashes detect
local changes; they do not prove equality to the authors' legacy dataset. Unit
tests check invalid-file/row cases and pure selection validation. The entire
positive reader path still needs an actual complete Stage 6 result bundle.

## Statistical method and comparison

For each model and epoch, recompute the mean from all saved seed-level
validation accuracies, the sample standard deviation with ddof=1, the count of
completed seeds and a pointwise 95% Student-t confidence interval for the mean:

`mean +/- t.ppf(0.975, n-1) * sample_std / sqrt(n)`.

The implementation **reuses Stage 6's `t6_seed_summary`**. It does not average
already-averaged files, weight seeds by run duration, omit failed runs or fill
missing epochs. The standard deviation describes seed spread; the CI describes
uncertainty in the seed mean under independence/normality approximations. Five
seeds offer limited precision. Intervals are conditional on the single fixed
split, not split/population/spatial uncertainty or simultaneous epoch bands.
Paired seeds across architectures do not turn these individual-model intervals
into a paired significance test. Raw t bounds are retained outside [0,1].

Comparison uses the **epoch 30 validation mean**, not the best validation epoch
or the final test score. CSV columns include the published approximate final
value, reproduced mean/SD/CI/count, signed and absolute percentage-point
differences, and signed and absolute relative differences. Specifically,
absolute pp = `100*abs(mean-published)` and relative percent =
`100*(mean-published)/published`. Zero denominators become null. Visual-reading
tolerance is separate from experimental CI; it is not combined probabilistically.
The original plotted split and author seed variance are unknown, so no success
threshold or hypothesis test against these approximate references is invented.

## Main plot and supplementary figures

The main figure uses fractional accuracy, 30 epochs, the paper's three
solid/open-marker styles and lower-right legend. Labels state validation,
mean, 95% CI and paired seed count. Confidence intervals are shaded. The initial
paper range is 0.60–0.80, but it expands with a warning if any mean/interval would
be hidden. Data are not smoothed, shifted, clipped or edited to resemble the
paper. DejaVu Serif is used to avoid a new font dependency.

Six separate supplementary renderers provide:

1. Training loss, with seed-mean intervals.
2. Validation loss, with seed-mean intervals.
3. Online training versus validation accuracy per architecture.
4. Individual seed validation series and seed means/intervals.
5. Final held-out test values per seed and mean/interval, read without re-evaluation.
6. Analytical parameter and computational complexity comparisons using the saved effective architecture and unchanged Stage 5 counting helper.

Complexity counts use two FLOPs per MAC for Conv/Linear/QK/AV contractions.
Bias, normalization, activations, softmax, pooling, residual and fusion operations
are explicitly excluded from that dominant-FLOP total. Counts are analytical,
not measured latency or paper Table II's different-model complexity values.

## Export and regeneration

Default output: the approved Kaggle `DIRS['figures']/stage7/experiment_id` tree,
or a configurable writable directory. A standalone results-only run uses a
local `outputs/figures/stage7/experiment_id` fallback. Exports include:

- `figure8_reproduced.png` at 300 DPI and `figure8_reproduced.pdf`.
- `figure8_epoch_statistics.csv`: 90 model/epoch rows with mean, sample SD, 95% CI, n and fractional unit/metric labels.
- `figure8_comparison.csv`: three final-epoch descriptive comparison rows.
- Six `diagnostic_*.png/.pdf` pairs and their numerical CSV tables when enabled.
- Separate published-reference CSV/JSON copies.
- `figure8_experiment_metadata.json`: actual configs/invocations, source identities/hashes, selection/CI/metric conventions, versions and limitations.
- `figure8_export_manifest.json`: written last, recording export identity and all committed output hashes.

Files are prepared in a temporary sibling directory. Source fingerprints must
still match at commit. Existing identical intact exports are verified and reused;
changed or damaged exports require an explicit overwrite flag or another output
directory. Disabling formerly exported diagnostics requires a fresh directory
to avoid stale files. Overwrite is limited to known generated files. An export
manifest does not certify scientific reproduction success.

For regeneration **without retraining or Torch**, execute notebook cells
`s5-config`, `s5-analytic`, `s6-utilities`, then all Stage 7 cells. Set the result
directory to the restored full Stage 6 tree. JSON overrides additionally need
the Stage 2 config-only `merge_config` helper; direct dictionary edits do not.
The notebook embeds all code/reference defaults. No external authoring script
or source PDF file is needed to execute plots. Historical absolute metadata
paths are retained as provenance while restored inputs resolve relative to the
new root. Completeness checks intentionally require the full results tree,
not just a combined summary file.

`plotting_config.json` is the new stage-specific override file;
`experiment_plan.json` now includes a plotting section. Earlier strict config
sidecars, requirements, mathematical helpers, dataset preparation and training
code are unchanged. Matplotlib, NumPy and SciPy are reused, with no installation
or PyTorch/CUDA modification.

## Local verification actually completed

Runtime: Python 3.15.2, NumPy 2.5.4, Matplotlib 3.11.2, Agg backend; PyTorch is
absent. All eight Stage 7 cells executed using existing config/analytical/utility
helper cells only. **15 verification groups passed**, including nine executable
unit-test groups and six preservation/schema/config/execution checks:

- all_47_previously_approved_code_cells_and_all_prior_cells_exactly_preserved: PASS.
- schema_55_cells_compile_empty_outputs_guides_and_no_Torch_training_Stage8_calls: PASS.
- known_five_value_mean_sample_SD_and_95percent_t4_interval: PASS.
- missing_epochs_duplicate_records_units_NaN_inf_counts_and_paired_plan_rejections: PASS.
- percentage_point_vs_relative_percent_comparison_and_approximate_provenance: PASS.
- saved_final_test_policy_validation_only_earliest_tie_and_wrong_checkpoint_rejection: PASS.
- missing_files_failed_or_fixture_manifest_and_malformed_file_rejections: PASS.
- plotted_line_CI_vertices_CSV_roundtrip_and_300DPI_PNG_PDF_unit_exports: PASS.
- untruncated_CI_and_adaptive_axis_no_hidden_values: PASS.
- six_supplementary_renderers_final_seed_validation_and_reused_analytical_counts: PASS.
- pending_results_create_no_outputs_and_unit_figures_never_use_final_names: PASS.
- all_eight_Stage7_cells_executed_without_Torch_or_dataset_and_return_pending: PASS.
- embedded_configs_published_reference_PDF_hash_and_consolidated_plan_match: PASS.
- eight_invalid_plot_configuration_guards: PASS.
- no_final_experimental_figures_or_comparison_files_exist: PASS.

The mathematical fixture has constant epoch values, five known seed values
and explicit UNIT-only identifiers. It is never assigned to actual Stage 6
results or passed to the actual-data bundle exporter. Tests verify known mean,
sample SD and a t(4) interval against an independently known critical value;
units/counts/nonfinite/duplicate/missing-row guards; selected checkpoint rules;
line and CI-vertex equality to exported CSV statistics; PNG dimensions/DPI and
PDF signature; non-clipped CI axis expansion; all six supplementary renderers;
and pending results creating no final artifacts. Temporary unit files use
`unit_fixture_*` names and are removed. The retained review preview is explicitly
marked artificial and stored only under tmp/stage7.

The unit PNG and a pdftoppm-rendered unit PDF page were inspected visually.
Axes, labels, legend, styles and fixture disclosure are visible with no clipping
observed. The PDF renderer emitted a MiKTeX log-access warning but returned 0
and produced the inspected raster. These are formatting checks, not experimental
results. No final `figure8_reproduced.*` or `figure8_comparison.csv` exists locally.

Full actual-result ingestion, real seed statistics/comparison, actual final
bundle commit/reuse and complete Kaggle execution remain pending. No actual
training, test inference, GPU measurement or scientific discrepancy attribution
was performed. The current notebook/check-record SHA-256 is `82ce60c8b1d67a9ea8284e9c6f641adfa2ef2a97196a57ac0f9ae40ae26c3776`.

## Next checkpoint

Stage 7 implementation is complete for review. Scientific comparison remains
pending actual Kaggle experiments after implementation finishes. Stage 8 final
verification has not begun and requires explicit user approval.

Framework sources checked: [Matplotlib fill_between](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.fill_between.html),
[Matplotlib savefig](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.savefig.html),
and [SciPy Student-t distribution](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html).
The original supplied paper, not an authors' code release, was used for figure
analysis. No authors' beam-prediction implementation was consulted or copied.
