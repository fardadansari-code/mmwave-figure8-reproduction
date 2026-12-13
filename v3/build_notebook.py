"""Build a self-contained V3 notebook; never execute experiments or alter V1/V2."""
import ast
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def markdown(cid, value):
    return {'cell_type': 'markdown', 'id': cid, 'metadata': {}, 'source': value.strip().splitlines(keepends=True)}


def code(cid, value):
    ast.parse(value)
    return {'cell_type': 'code', 'id': cid, 'metadata': {}, 'execution_count': None,
            'outputs': [], 'source': value.strip().splitlines(keepends=True)}


DESCRIPTIONS = {
'environment': r'''## V3.1b - Imports, configuration and environment helpers

Purpose: define the configurable study and inspect the existing runtime without
installing packages. PyTorch/CUDA are retained. The original powers were generated
with DeepMIMO4.0.5; cached-power V3 does not need DeepMIMO installed again.

Expected output from this definitions cell: none. The next configuration and
runtime cells print actual package/GPU/RAM/disk diagnostics. Verification uses a
small explicit arithmetic/autograd fixture and the NumPy-to-torch bridge.
Errors: missing core libraries -> inspect V3.1a and repair only the missing package
after reviewing compatibility. No automatic upgrades/downgrades or runtime restarts
are performed. A deterministic-cuBLAS workspace error requires a fresh kernel
with the declared environment variable set before CUDA initialization.
''',
'source_data': r'''## V3.2 - Original physical measurements and leakage-safe feature construction

The source is the original saved `o1b_28`/BS3 power array and retained-user mapping,
not the pooled V1 input file. For each retained user $n$ and 64-beam codebook,

$$P_n[b]=|\mathbf h_n^H\mathbf f_b|^2,\qquad
y_n=\operatorname{argmax}_{b\in\{0,\ldots,63\}} P_n[b].$$

These powers/labels were generated previously; V3 restores their exact original
files. No propagation scenario, channel convention, noise, codebook or label is
changed. The global label may lie outside the measured subset.

Our **V3 selection decision**, fixed before training, is
$S_M=\{0,64/M,2(64/M),\ldots,(M-1)64/M\}$ for $M\in\{8,16,32\}$.
Subsets are nested, nonadaptive, identical for all models, and sorted in beam
order. Offset0 is one design, not an optimal or paper-reported sensing policy.
Its boundary coverage and this particular subset choice limit generalization.

Our **V3 preprocessing decision** is

$$x_{n,M}[j]=\begin{cases}P_n[S_M[j]]/\max_{k\in S_M}P_n[k],&\max_{k\in S_M}P_n[k]>0\\
0,&\text{otherwise.}\end{cases}$$

Only measured powers determine features and normalization. All-zero measurements
are kept with a zero feature vector: the user cohort and split stay identical
across budgets. **No external average pooling is used.** Pooling64 powers down
to8/16/32 would still cost64 physical measurements and is not this experiment.

Purpose: define strict selected-member restoration, original-row/label verification,
native `(N,1,M)` float32 feature caches, immutable splits and Dataset classes.
Only cached members are restored from the existing prepared ZIP in Drive; the
17.98GB scenario is not downloaded/restored. Every selected member is size/CRC/
SHA256 checked; the complete920.9MB ZIP is not rehashed in this route.

Expected output here: none (definitions). Actual data checks execute in V3.7.
They include source `(497931,64)` and retained488278 expectations from frozen
V1 records, global labels, masks/mapping, codebook unit norms, split identity,
finite/nonnegative powers, normalization, and zero-measurement counts. These are
expected source dimensions, not newly fabricated V3 statistics.

Possible errors: missing original index/ZIP -> mount the original Drive account
and set `drive_root`. Changed member/cache hashes -> stop and inspect; select a
new local cache root if needed. `inputs.npy` alone is explicitly rejected.
Source/cache extraction is resumable by verified members. An unsealed feature
array is rejected rather than silently accepted. Raw arrays never go to GitHub.
''',
'models': r'''## V3.3 - CNN, Transformer and JCT with native measured inputs

This is a controlled extension of our independent Branch1 implementation, not an
exact Figure8 experiment. The external input length changes from pooled16 to
**M actually measured values**. At M16, model computations/weights are locally
verified against frozen V1 using artificial inputs. V3's M16 data are different
from V1's64-measurement pooled inputs, so prior V1 accuracies are not this baseline.

| Layer | Dimensions (B is batch, C=8, R=M/2) |
|---|---|
| Measured-only input | `(B,1,M)` |
| Conv1d(1,8,k3,s1,p1), BN, ReLU | `(B,8,M)` |
| Internal AvgPool(k2,s2) | `(B,8,R)` |
| CNN, Transformer or joint core | `(B,8,R)` |
| Conv1d(8,8,k1), global average pool | `(B,8)` |
| FC(8,64), raw logits | `(B,64)` |

R is4/8/16 for M8/16/32. This internal learned-feature pooling is distinct from
physical beam acquisition. Parameter counts stay896/1144/1434 (CNN/Transformer/JCT)
under defaults; matrix cost grows with M, and attention includes an R-squared term.

CNN core: a width8, kernel3, stride1, padding1 convolution. No extra unreported
core activation/BN is added. Transformer: spatial locations are tokens, width8,
4 heads (head dimension2), learned Q/K/V/output projections, followed by
$U=Z+\mathrm{MSA}(Z)$ and $T=U+W_2\mathrm{GELU}(W_1\mathrm{LN}(U))$.
Attention is $\mathrm{softmax}(QK^T/\sqrt{d})V$. MLP expansion1, LN epsilon1e-5,
no positional encoding and no dropout are documented inherited assumptions.

JCT runs local/global branches in parallel. Its gate is
$[\eta,1-\eta]=\mathrm{softmax}\!\left(W_2\,\mathrm{ReLU}(W_1\,\mathrm{GAP}(X))\right)$,
and fusion is $O=\eta O_c+(1-\eta)O_t$. Gate expansion1 is an implementation
assumption. No Ghost-JCT, pretraining, classifier switching or full MSN is used.

Purpose: define transparent models, paired initialization and analytic cost.
Expected output: none; V3.6 reports verified shapes/counts. Verification covers
all nine model-budget combinations, gradients, attention, adaptive convex weights,
CPU/device agreement and independent parameter storage. Initial weights match
across budgets for a seed; common/ablated components match across architectures.
The same seed is not a claim of bitwise identity across different platforms.

Possible errors: wrong input shape/dtype -> inspect measured-only features; the
target remains64 classes. Changing width/head counts requires divisibility.
Cost is conv/linear/attention **matrix MACs** and2 FLOPs/MAC, explicitly excluding
nonlinear, normalization, pooling, bias and elementwise gate/fusion operations.
No absolute-position encoding is added; GAP/unpositioned attention can lose
location information for some inputs. JCT superiority is not assumed.
''',
'training_core': r'''## V3.4 - Shared loss, training, evaluation and checkpoint primitives

For logits $z_n\in\mathbb R^{64}$ and global class $y_n$,
$$p_{n,b}=e^{z_{n,b}}/\sum_j e^{z_{n,j}},\quad
L_{\mathcal B}=\frac1{|\mathcal B|}\sum_n-\log p_{n,y_n},\quad
\theta\leftarrow\theta-\alpha\nabla_\theta L_{\mathcal B}.$$
PyTorch CrossEntropyLoss receives raw logits and incorporates log-softmax;
do not pass probabilities. Loss reporting accumulates sums, then divides by
the number of actual examples. Top1 accuracy is correct global labels/N.
[PyTorch reference](https://docs.pytorch.org/docs/2.11/generated/torch.nn.CrossEntropyLoss.html).

SGD, lr0.001, batch32, CE and30 full epochs follow the paper; momentum0, decay0,
no schedule, default initialization and label-smoothing0 are explicit inherited
choices. Fixed saved train/validation/test indices are never resplit. A paired
per-epoch order seed excludes architecture, budget and initialization seed.

The documented V2 tail policy is applied identically: for341794 training users,
the final32+2 become17+17. Every example/order/update count is preserved.
The gradient norm is observed, never clipped. Models use train/eval correctly;
validation neither updates BN nor optimizer. No test loader is made here.

Purpose: reusable finite-value checks, train/eval loops, sample-weighted metrics,
RNG and atomic checkpoints. Expected output: none until actual mode launch.
V3.6 tests analytical CE/gradients, eval invariance, finite parameter updates,
sampler coverage, restricted checkpoint loading and interrupted continuation.
Possible errors: nonfinite input/loss/gradient -> stop before further updates;
disconnected parameters -> inspect the architecture. Resume requires matching
source/protocol, versions and GPU metadata; a partial epoch is replayed.
''',
'experiment_runner': r'''## V3.5a - Experiment plans, fairness gates and persistent results

Modes: `verify` (default), `smoke` (two train/two validation batches per job),
`pilot` (one seed; configurable3 epochs by default), `full` (30 epochs, five
paired seeds42-46), `plot` and CPU `unit_test`. Resume uses the same plan/name;
there is no separate scientific resume mode or warm-start from another budget.

All three budgets times three models require9 smoke/pilot jobs. Full defaults
require45 runs and1350 model-epochs. These are plan counts, not timing estimates.
Use actual pilot measurements for resource estimates; Colab GPU type/duration
is not guaranteed. A3-epoch pilot does not establish long-horizon stability;
configure30 before the pilot if that is the diagnostic objective.

Purpose: define protocol/source fingerprints, runtime/data verification gates,
matching-smoke prerequisite, fresh per-budget initialization, validation checkpoint
selection, real best-measured baselines and atomic per-epoch results. Original
V1/V2 locations are never written. Configs, subsets, RNG, models, histories,
times and GPU peaks persist under Drive `mmwave_figure8/v3/` by default.

Expected output here: none. Launch later requires `allow_training=True`, a matching
completed data audit, current-device unit tests, verified CUDA and, for pilot/full,
a complete matching smoke matrix. Full epochs must cover all saved users once.
FAILED/INTERRUPTED runs are not silently included in aggregate statistics.

`last.pt` is canonical and stores weights/optimizer/RNG/history/best state each
epoch; `best_validation.pt` is exported on run completion. Rerunning an already
complete job preserves exact best-checkpoint bytes. CSVs repair from checkpoint
history after interruption. Existing incompatible/corrupted files stop execution.
No learning curves or expected accuracy are supplied in advance.
''',
'held_out_test': r'''## V3.5b - Isolated final held-out evaluation

Purpose: after reviewing/freezing the complete full study, explicitly enable
`allow_final_test=True`. All45 default full runs must be complete. Test is never
used for training, selection or pilot tuning. It evaluates the best validation
checkpoint once per budget/model/seed and caches results by checkpoint hash.

Global top1/top3/top5 accuracy and optional normalized beamforming gain are saved.
The offline gain is $g_n=P_n[\hat y_n]/\max_bP_n[b]$; unmeasured powers enter
only this oracle evaluation, not model features. The strongest-measured baseline
is $\arg\max_{b\in S_M}P_n[b]$, mapped back to a global beam ID. The model can
predict outside S_M. M64 baseline is exhaustive selection, not V1's pooled model.

Expected output under defaults: held-out evaluation remains disabled. Verification
checks complete unique full coverage and matching frozen identities. Missing or
different checkpoints stop. Completed cached test results are reused; they must
not guide a new round of hyperparameter tuning. Default plotting never silently
substitutes validation for missing test values.
''',
'statistics_plotting': r'''## V3.5c - Honest statistics, comparisons and export from saved results

Across K paired seeds, report $\bar a$, sample standard deviation
$s=\sqrt{\sum_k(a_k-\bar a)^2/(K-1)}$ and
$\bar a\pm t_{K-1,0.975}s/\sqrt K$ for95% confidence.
For K1, SD/CI are undefined (`None`), not zero. Intervals are conditional on
the fixed split and subset design, not population/spatial uncertainty.
[Student-t reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.t.html).

Paired JCT-minus-CNN/Transformer differences use the same seeds. Their intervals
are explicitly exploratory and unadjusted for multiple comparisons; do not infer
a family-wide significance claim. The outcome may support or contradict the hypothesis.

Purpose: strict reader, missing/duplicate/nonfinite/percentage-unit rejection,
accuracy-versus-measured-beams plot, uncertainty bands, validation learning curves,
strongest-measured baseline, compute diagnostics, paired differences, CSV/JSON,
PNG300DPI/PDF and export hashes. Figures regenerate from saved results without
retraining or reloading raw powers. No interpolation or hand-shaped curves.

Measurement fraction is M/64 and count reduction is1-M/64:87.5%,75%,50% reductions
for M8/16/32. These are **measurement-count** savings, not measured airtime,
latency, energy or total radio-resource savings. Equal per-beam pilot costs,
noise/dwell-time tradeoffs and inference latency are not modeled.

Expected output before research execution: figures are pending. A completed
pilot may plot explicitly labeled single-seed validation. Final test figures
require cached final-test completion; no fallback occurs. CI values in CSV are
not clipped or fabricated. Errors about missing/incomplete runs require completing
or resuming the corresponding real plan. Resource extrapolation is available
only from an actual completed pilot with at least two full-data epochs.
''',
'unit_tests': r'''## V3.6a - Deterministic verification definitions

Purpose: define small artificial mathematical and protocol fixtures, never a
replacement dataset. They test measured-only normalization/non-leakage, zero
measurement handling, nesting, global indexing/targets, CE/gradients, sampler
order/coverage, all9 shapes/parameter counts, paired weights, attention/gating,
Student-t intervals and malformed statistics. Small temporary artificial arrays
exercise interrupted fit/resume for every model/budget; their files are removed.

Expected output in this definitions cell: none. V3.6b executes these tests on the
selected device. Artificial optimizer steps are explicitly unit tests; no
DeepMIMO statistics, research accuracies or real-data experiment are implied.
Source/actual channel-power audits remain a separate check. If a fixture fails,
stop before the data/training launch and report its V3 cell ID and full traceback.
''',
}


def main():
    source = (ROOT / 'core.py').read_text(encoding='utf-8')
    digest = hashlib.sha256((ROOT / 'core.py').read_bytes()).hexdigest()
    tree = ast.parse(source)
    default = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'default_config')
    config = ast.literal_eval(default.body[0].value)
    (ROOT / 'experiment_config.json').write_text(json.dumps(config, indent=2) + '\n')
    parts = re.split(r'^# %% (\w+)\s*\n', source, flags=re.M)
    sections = dict(zip(parts[1::2], parts[2::2]))
    cells = [markdown('v3-introduction', '''# V3: Impact of measured-beam overhead on prediction accuracy

Research extension proposed by the student; notebook implementation and tests
are AI assisted. V1 and V2 are preserved separately. This study tests whether
JCT retains an advantage with8/16/32 measured beams; it does not assume that
advantage or claim reproduction of the paper's Figure8.

The notebook is **self-contained Python/PyTorch**. It embeds the full implementation;
it does not download/execute external GitHub code. Only original saved data are
read from your Drive. Default mode is **verify**, training and final test are off.
All code cells below have a purpose, expected output, verification and troubleshooting.
No execution outputs or experimental accuracy values are embedded in this notebook.

Original reference: Wang et al., *Deep Learning Assisted mmWave Beam Prediction
With Flexible Network Architecture*, IEEE TWC2025, DOI10.1109/TWC.2025.3573327.
The original scenario was generated using official DeepMIMO4.0.5/o1b_28;
legacy/current numerical equivalence remains unverified.
'''), markdown('v3-inventory-explanation', '''## V3.1a - Inspect packages before any imports or installation

Purpose: show the existing Python/core-package versions before using the GPU.
Expected output: actual installed version strings, with NOT_INSTALLED where absent.
Verification: no package-install command is called. NumPy, torch, SciPy and
Matplotlib are used; DeepMIMO is historical generation provenance and is not
required again. If a required library is missing, stop and inspect the runtime
before installing only that missing dependency. Select a standard Colab GPU image;
do not replace torch/CUDA automatically.
'''), code('v3-inventory', '''import os, sys, importlib.metadata
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
print("Python:", sys.version)
for package in ("numpy", "torch", "scipy", "matplotlib", "DeepMIMO"):
    try:
        print(package, importlib.metadata.version(package))
    except importlib.metadata.PackageNotFoundError:
        print(package, "NOT_INSTALLED")
'''), markdown('v3-environment-definitions-explanation', DESCRIPTIONS['environment']),
        code('v3-environment-definitions', sections['environment']),
        markdown('v3-config-explanation', '''## V3.1c - Explicit study configuration

Purpose: keep paths, mode, measured budgets, model/training assumptions and
evaluation policy visible. Values reported by the paper:64 candidates, SGD,
lr0.001, batch32,30 epochs, CE and7:2:1 split. Saved dataset/source/splits are inherited.
Budgets8/16/32 are your extension. Nested zero-offset selection, native-M input,
measured-max normalization, all-zero retention, MLP/gate ratios1, no positional
encoding, default initialization, momentum/decay0, no schedule and rebalanced
tails are **implementation decisions**, not all specified by the paper.

Expected output: complete effective config and planned job counts; no training.
Default `verify` is safe. For smoke/pilot/full later, set the mode and
`allow_training=True`, then rerun from the top. Checkpoint identity prevents
resuming incompatible configurations. Keep the same run_label for recovery.
For plot-only, set `paths.plot_results_dir` to a completed experiment directory;
GPU/source data are not required (set runtime.require_cuda=False for CPU plotting).
For CPU mathematical tests, mode=unit_test, require_cuda=False and mount_drive=False.
All paths are configurable. No old C8CFG or earlier notebook is needed.
'''), code('v3-config', f'''SOURCE_SHA256 = "{digest}"
CFG = default_config()
# Edit CFG here, or provide a strict nested V3_CONFIG_OVERRIDES dictionary.
if globals().get("V3_CONFIG_OVERRIDES"):
    CFG = merge_config(CFG, copy.deepcopy(V3_CONFIG_OVERRIDES))
validate_config(CFG)
print(json.dumps(CFG, indent=2))
jobs = len(CFG["measurement"]["budgets"]) * 3 * len(CFG["training"]["full"]["seeds"])
print("Planned full runs:", jobs, "| planned full model-epochs:", jobs * CFG["training"]["full"]["epochs"])
'''), markdown('v3-mount-explanation', '''## V3.1d - Mount persistent Drive storage

Purpose: connect the existing data archive and a separate v3 output directory.
Expected output: Drive mount confirmation, or an explicit skip in CPU unit-test
mode / when mount_drive=False. Verification: no original file is changed and no
training occurs. Authenticate in Colab if prompted. In a non-Colab/local runtime,
set mount_drive=False and supply existing local paths; do not simulate Drive/data.
'''), code('v3-mount', '''if CFG["execution"]["mode"] != "unit_test" and CFG["paths"]["mount_drive"]:
    from google.colab import drive
    drive.mount(CFG["paths"]["drive_mountpoint"])
else:
    print("Drive mounting skipped by explicit configuration.")
'''), markdown('v3-runtime-explanation', '''## V3.1e - Execute current hardware and arithmetic checks

Purpose: verify the real device, NumPy/torch compatibility, CUDA/autograd,
deterministic float32 policy, GPU total/free memory, RAM when available and disk.
Expected output: actual environment JSON with PASS arithmetic/autograd. CPU unit
mode reports CPU; it does not claim GPU verification. Research training requires
CUDA. No fixed GPU model or resource estimate is assumed.
Errors: unavailable CUDA -> select a GPU accelerator; invalid ordinal -> configure
device_index. Dependency/workspace errors -> share this cell's output before repairs.
'''), code('v3-runtime', 'DEVICE, RUNTIME_REPORT = setup_environment(CFG)\n')]
    for section in ('source_data', 'models', 'training_core', 'experiment_runner', 'held_out_test', 'statistics_plotting', 'unit_tests'):
        cells.extend([markdown('v3-' + section + '-explanation', DESCRIPTIONS[section]),
                      code('v3-' + section + '-definitions', sections[section])])
    cells += [markdown('v3-run-unit-explanation', '''## V3.6b - Run the current-device mathematical/protocol fixtures

Purpose: execute V3.6a. Expected output: PASS_ARTIFICIAL_V3_UNIT_TESTS_ONLY and
actual verified model-shape/parameter records. Temporary logs prefixed unit_test
refer only to artificial tensors. The report is saved locally in unit mode or
to the v3 Drive reports directory in real-data modes. No research training,
physical data substitution or test-set evaluation occurs. Stop on any assertion.
'''), code('v3-run-unit-tests', '''UNIT_REPORT = run_unit_tests(CFG, DEVICE)
REPORT_ROOT = (Path(CFG["paths"]["local_root"]) / "reports" if CFG["execution"]["mode"] == "unit_test"
               else Path(CFG["paths"]["output_root"] or Path(CFG["paths"]["drive_root"]) / "v3") / "reports")
REPORT_ROOT.mkdir(parents=True, exist_ok=True)
REPORT_TAG = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid4().hex[:8]
atomic_json(REPORT_ROOT / ("environment_" + REPORT_TAG + ".json"), RUNTIME_REPORT)
atomic_json(REPORT_ROOT / ("unit_" + REPORT_TAG + ".json"), UNIT_REPORT)
print("Unit report:", REPORT_ROOT / ("unit_" + REPORT_TAG + ".json"))
print(json.dumps([{"budget": r["budget"], "model": r["model"], "parameters": r["parameters"]} for r in UNIT_REPORT["models"]], indent=2))
print("Verified model/budget cases:", len(UNIT_REPORT["models"]))
'''), markdown('v3-real-data-explanation', '''## V3.7 - Restore, construct and verify the actual dataset

Purpose: execute the strict V3.2 pipeline. Expected output: actual data manifest,
native-M shapes, exact saved split counts and measured-zero counts. Values are
computed from the real source; no expected counts are passed off as new results.
Original label verification uses all64 offline powers, while model features use
only S_M. Split indices are reused exactly; no information is fit across splits.
Actual LOS codes/counts and label distributions are saved in the report.

Unit-test and plot-only modes skip raw data completely. If the source is missing,
the cell raises a clear error; do not replace it with pooled/synthetic data.
Data may be read from an existing verified source folder via prepared_source_dir.
Feature generation is chunked, sealed by hashes and optionally persisted to Drive.
Expected source extraction is hundreds of MB, not regeneration of the original
17.98GB scenario. The local full64 source was unavailable during development;
this real-data check remains pending your Colab execution.
'''), code('v3-prepare-real-data', '''DATA = None
if CFG["execution"]["mode"] not in ("unit_test", "plot"):
    DATA = prepare_data(CFG)
    DATA["unit_report"] = UNIT_REPORT
    DATA["runtime_report"] = RUNTIME_REPORT
else:
    print("Original data loading skipped for unit_test/plot mode.")
'''), markdown('v3-power-illustration-explanation', '''## V3.7b - Plot actual measurement subsets

Purpose: illustrate three retained training users, full64 offline reference,
measured subsets and global labels. Expected output: real plots and PNG300DPI/PDF
under v3/data_verification. The visual dB reference uses the full-sweep maximum
only for plotting; features still normalize by measured powers alone.
No chart is produced without the actual source. Plotting/units do not count as
additional physical model measurements. Nonfinite data errors should have stopped
preparation; share them rather than editing values.
'''), code('v3-power-illustrations', '''if DATA is not None:
    illustrate_actual_measurements(DATA, CFG)
else:
    print("Actual received-power illustrations pending source data.")
'''), markdown('v3-launch-explanation', '''## V3.8 - Explicit smoke, pilot, full or resume launch

Default verify mode and allow_training=False start no research training.
To execute later: choose smoke and allow_training=True, rerun from the top and
complete all9 smoke jobs. Then pilot (one seed, configurable epochs) before full
(five seeds,30 epochs). Same config/name resumes interrupted/completed jobs;
do not delete or modify checkpoint metadata. Source/config/runtime mismatches stop.

Expected output when armed: actual per-epoch logs with M/model/seed and real
loss/accuracy/gradient norms. Only actual complete plans receive COMPLETE. Every
completed epoch persists checkpoints/history. A full plan is45 runs/1350 epochs,
not a one-seed pilot. No numerical performance is promised.
'''), code('v3-launch', '''V3_EXPERIMENT = {"status": "NOT_RUN_DISABLED"}
if DATA is not None:
    V3_EXPERIMENT = run_experiments(CFG, DATA, DEVICE)
else:
    print("No research launch in unit_test/plot mode.")
print("Experiment status:", V3_EXPERIMENT["status"])
'''), markdown('v3-final-test-explanation', '''## V3.9 - Optional final frozen held-out evaluation

Purpose: run V3.5b only after the full study and protocol review. Keep
allow_final_test=False during development/pilot. Later use full mode with
allow_training=False and allow_final_test=True to evaluate completed frozen
checkpoints without more training. Existing matching final-test JSON is reused.
Expected output now: disabled. Stop on incomplete/full-protocol/checkpoint errors.
'''), code('v3-final-test', '''V3_TEST_RESULTS = None
if DATA is not None:
    V3_TEST_RESULTS = finalize_test(CFG, DATA, DEVICE)
else:
    print("Held-out evaluation not requested in this mode.")
'''), markdown('v3-export-explanation', '''## V3.10 - Regenerate plots/statistics from real saved results

Purpose: plot actual completed pilot/full validation, and held-out figures only
when the final test is complete. For plot-only, supply paths.plot_results_dir;
no raw source or retraining is required. Output PNG300DPI, PDF, CSV and metadata
are saved under the selected experiment's exports directory. Smoke/failed/missing
runs never generate research curves. Single-seed pilot has no SD/CI.

Expected output before experiments: pending. After a completed pilot/full plan:
accuracy versus M, actual validation learning curves and compute plots. Actual
pilot resource extrapolation excludes warm-up and I/O; it is not a guarantee.
Verification rejects incorrect units, nonfinite metrics, incomplete epochs or
duplicate seeds. Compare JCT honestly; no outcome is prefilled or forced.
'''), code('v3-export', '''RESULT_ROOT = CFG["paths"]["plot_results_dir"]
if RESULT_ROOT is None and DATA is not None and CFG["execution"]["mode"] in ("pilot", "full"):
    RESULT_ROOT = str(experiment_paths(CFG, DATA)[0])
if RESULT_ROOT is not None:
    V3_VALIDATION_EXPORTS = export_figures(RESULT_ROOT, split="validation")
    completed = json.loads((Path(RESULT_ROOT) / "experiment_manifest.json").read_text())
    if completed["test_evaluation"] == "COMPLETE_CACHED_FINAL_HELD_OUT_EVALUATION":
        V3_TEST_EXPORTS = export_figures(RESULT_ROOT, split="test")
    else:
        print("Held-out accuracy-versus-overhead figures pending final-test execution.")
    if completed["plan"]["mode"] == "pilot" and completed["plan"]["epochs"] >= 2:
        print(json.dumps(estimate_full_from_pilot(RESULT_ROOT, CFG), indent=2))
else:
    print("V3 research figures pending actual completed experiments. No artificial curves were generated.")
'''), markdown('v3-disclosure', '''## Disclosure and current verification boundary

The student proposed the overhead research question and JCT hypothesis. AI assisted
the software, explicit implementation decisions, notebook explanations and tests.
No original authors' released implementation was used. V1/V2 definitions informed
the controlled architecture; V3 source is independently visible in this notebook.

Locally tested: CPU mathematical/protocol fixtures, all9 shapes/gradients/counts,
MAC accounting, M16 equivalence to our frozen V1, leakage-invariance tests,
malformed-statistics rejection, interruptions and exact continued updates.
Pending: actual64-power restoration/audit, real V3 data statistics, CUDA checks,
real smoke/pilot/full training, held-out performance and hypothesis evaluation.
No data/accuracy/curves/timing/resource consumption have been fabricated.

This study is conditional on one random user split, one nested subset policy,
noiseless saved powers and the declared architecture assumptions. It does not
establish live-radio airtime savings or current/legacy scenario equivalence.
''')]
    notebook = {'cells': cells, 'metadata': {'kernelspec': {'display_name': 'Python3', 'language': 'python', 'name': 'python3'},
                    'language_info': {'name': 'python'}, 'v3_source_sha256': digest}, 'nbformat': 4, 'nbformat_minor': 5}
    # No test output, fitted model or simulated research result is stored.
    path = ROOT / 'beam_training_overhead_v3.ipynb'
    path.write_text(json.dumps(notebook, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({'notebook': str(path), 'cells': len(cells), 'core_sha256': digest,
                      'training_enabled': config['execution']['allow_training'], 'notebook_executed': False}, indent=2))


if __name__ == '__main__':
    main()
