# Figure 8 reproduction - Google Colab project

The single notebook is **reproduce_figure8.ipynb**. All eight implementation stages
are complete. **Actual original-data training, Colab GPU execution and successful
Figure 8 reproduction remain unverified.**

Start with [COLAB_EXECUTION_GUIDE.md](COLAB_EXECUTION_GUIDE.md). Do not begin with
an unrestricted package installation or full training. The notebook is
self-contained; optional JSON files provide separate stage-specific overrides.

First-run update: the reported NumPy 2.4.6 runtime is outside the pinned
DeepMIMO bound, and its saved inventory shows CPU-only Torch. Follow the guide's
compatible-runtime/GPU selection steps. The early failure logger is fixed and
tested without initialized storage; original error evidence is retained in
runtime_failure_evidence.json. No scientific setting or dependency bound changed.

The first code cell defines C8CFG. Defaults: `mode="environment"`,
`allow_training=False`, automatic official Drive mounting only in hosted Colab.
Change the control cell and rerun from the top for each mode:

| Mode | Purpose |
|---|---|
| environment | Existing stack/import/CUDA checks, actual resources, storage/control unit tests |
| dataset | Official o1b_28 download or completed-cache reuse; approved generation and actual-data verification |
| network | Native math/Torch model/gradient/checkpoint fixtures; no scenario or research training |
| smoke | Verified cached real data, one seed/epoch and small batch caps; no test |
| pilot | One paired seed, three full-data epochs by default for all models; no test; observed-resource extrapolation |
| full | 30 epochs, five paired seeds per model, validation selection, final test and actual-result exports |
| resume | Matching smoke/pilot/full checkpoints after current verification; original strict identity checks |
| plot | Saved full results only; no Torch, DeepMIMO installation, channels or retraining |

Training additionally requires explicit arming, verified CUDA, current Stage 2-6
checks, Stage 8 unit checks and completed data. Pilot/full require matching smoke
evidence by default. Incomplete/duplicate/failed runs cannot produce final curves.

Approved science is preserved: DeepMIMO 4.0.5/o1b_28/physical BS 3, the existing
channel/codebook/conjugation/power/label/preprocessing/split methods, 64 measured
beams pooled to16 features, `(B,1,16)` to64 logits, the CNN/Transformer/JCT
definitions, full SGD 0.001/batch 32/CE/30 epochs/five paired seeds, validation-only
selection, separate final test and pointwise 95% Student-t seed intervals. The
pilot is a separately labeled diagnostic and never joins Figure8 statistics.

Default local workspace: `/content/figure8`. Default persistent root:
`/content/drive/MyDrive/mmwave_figure8`. Heavy source/array reads are local;
sealed completed scenario/data archives, canonical checkpoints, results,
figures, configurations and reports persist in Drive. Resume restores completed
epochs; unfinished dataset generation can require restarting from retained source.
No guaranteed GPU, session duration, account quota or cross-hardware bitwise
continuation is claimed. Read the guide's recovery and restart instructions.

Configuration files: colab_config.json, experiment_config.json, dataset_config.json,
architecture_config.json, training_config.json and plotting_config.json. The
combined experiment_plan.json is for review/provenance, not a strict stage loader.
requirements.txt contains only the additional pinned DeepMIMO wheel; inspect
prerequisites first and use the notebook's --no-deps policy. Do not replace
Colab's working PyTorch/CUDA or scientific stack unnecessarily.

Records include implementation_assumptions.md, ai_assisted_decisions.json,
parameter/analytical tables, dataset_source_manifest.json and historical
availability/migration reports. Published visual readings are separate in
published_figure8_reference.json / published_figure8_visual_readings.csv; they
are approximate references, not our results. The original Figure8 split is
ambiguous; our primary metric is explicitly validation accuracy. Current/legacy
scenario numerical equivalence remains unresolved.

Current audit: stage8_final_report.md, stage8_final_verification.json,
stage8_preservation_audit.json and stage8_runtime_changes.diff. Earlier stage
reports/hashes are historical. Local checks: all 71 code cells compile and execute
through the plot-only route with other stages skipped;20 verification groups pass.
38 prior cell bodies are byte-identical apart from guards, and115 scientific
function/class definitions remain AST-identical. Remaining edits are recorded
platform/runtime/pilot orchestration changes, not new mathematical/model choices.

Actual Colab dependency/Drive/GPU checks, official full data acquisition and
generation, Torch unit tests, smoke/pilot/full/resume and scientific comparison
remain pending. No empirical accuracy, Colab resource measurements or billed-time
estimate is supplied. Estimates are derived only after actual source shapes or
pilot observations exist. Export success alone does not prove reproduction.

Use verification/verify_package.py to validate packaged hashes and notebook
compilation. Optional verification/run_cpu_plot_checks.py executes scoped CPU
storage/plot fixtures without Torch or data. Large datasets, authors' code and
the supplied paper are not redistributed in this code package; obtain data
officially and retain your own paper. The authoring tmp directory is unnecessary.


## Runtime correction BS3-ID-01 (2026-12-10)

Purpose: resolve the named physical BS independently of its converted set index
and its original ray-tracer output ID. The user-run official-data diagnostic
reported `TX_3`, current set **2**, original ID **6**, at
`[235.504, 489.504, 6.0]` metres; the configured BS 3 position check passed.
This is user-reported runtime evidence, not a locally loaded scenario.

S3.3 now requires a unique `TX_3` with transmitter role and validates its actual
position before loading ray matrices. Original IDs are retained in provenance;
the existing RX identifier check remains. S3.4 uses a fresh log directory on
retry without deleting previous evidence. Expected output: normal source
metadata including `tx_identity_verification`, followed by actual ray shapes.
Missing/duplicate names, wrong positions, wrong frequency or incomplete files
still stop execution. Reuse a complete local extraction; do not redownload to
repair an identifier mismatch. If multiple extractions exist, set
`S3CFG["source"]["scenario_dir"]` explicitly. Scenario, physical BS, channels,
mathematics, preprocessing, models and training configuration are unchanged.

After this correction rerun S3.3 (helper definitions), then S3.4. Keep dataset
mode and training disabled. Actual full-data loading/generation remain pending.


### Runtime correction RX-Z-01: receiver coordinate expectation (2026-12-10)

The user-run official `o1b_28` diagnostic found an RX position array of
`(497931, 3)` with every stored z coordinate equal to **2.0 m**. This includes
the complete stored coordinate grid; it is not a retained training-sample count.
The RX metadata reports 484264 active grid points; the actual retained usable
sample count and LOS/NLOS statistics remain pending. These are user-reported
runtime observations, not locally generated dataset statistics.

The prior **1.5 m** expectation was an incorrect adapter assumption and was
incorrectly described as official UG1 geometry. Section IV-A of the supplied
paper does not specify a receiver height. The configured expected receiver z
coordinate is now **2.0 m**, based on the user's actual scenario diagnostic,
not on a paper-reported value or a verified comparison with the legacy archive.
No stored coordinates, ray parameters, angular conventions, channel equations,
beam powers, labels, normalization or split procedures are changed. The same
strict coordinate tolerance (0.001 m) remains. Mismatches still stop; the error
now displays the configured expectation instead of a hard-coded height.

Expected output: S3.4 proceeds beyond the receiver-height validation to the
remaining official-loader checks. This has not yet been executed on the actual
scenario after the fix. Rerun S3.1 (configuration), S3.2, S3.3 (helpers), the intervening
Stage8 cache-control cell, and S3.4, keeping dataset mode and training disabled.
Do not restart the connected kernel or alter the scenario files for this fix.
