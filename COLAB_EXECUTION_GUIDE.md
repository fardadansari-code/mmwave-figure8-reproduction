# Google Colab execution guide

**V2 pilot (approved 2026-12-12):** follow [v2/README.md](v2/README.md), using new
V2.1-V2.4 cells at the bottom of `reproduce_figure8.ipynb`. Seed 42, CNN/Transformer/
JCT, 30 epochs each, validation only. Do not change C8CFG or launch old Stage 6
for this route. The guide below is historical V1 procedure.

This guide applies to the final reproduce_figure8.ipynb. No actual original-data
training or successful reproduction has been verified. Preserve executed outputs
and errors for later review.

## 1. Upload and open

1. Download figure8_colab_project.zip and its SHA-256 sidecar; extract the ZIP on
   your computer. The top folder is figure8_colab_project.
2. Create `My Drive/mmwave_figure8/package` in Google Drive and upload the extracted
   contents. Keep code/configs separate from generated data/results.
3. Right-click reproduce_figure8.ipynb and choose **Open with > Google Colaboratory**.
   Alternatively use Colab's **File > Upload notebook**, then save a Drive copy
   under the same name. Open the notebook, not the ZIP.
4. Retain your supplied paper separately. It is not redistributed in this package
   and is unnecessary for execution because equations/code/reference metadata
   are embedded. The notebook needs no authoring tmp directory or external module.

## 2. Select hardware

Use **Runtime > Change runtime type**, select Python and an offered GPU, then
connect. No T4/L4/A100 or other GPU is assumed. A paid plan does not provide a
fixed guarantee of GPU type/availability. Make purchasing decisions after actual
pilot measurements rather than an invented GPU-hour estimate.
[Official Colab resource FAQ](https://research.google.com/colaboratory/faq.html)

Use a fresh runtime for the first environment pass. CPU is sufficient for plot
mode. A restart clears Python variables; VM replacement can also remove local
files. Drive outputs/caches enable recovery, subject to actual synchronization.

## 3. Controls and Drive mounting

The first code cell is **Stage 8 operational prelude - mode and path controls**.
Initially keep C8CFG execution.mode="environment" and allow_training=False.
In hosted Colab, drive.enabled=None automatically enables the official mount.
Defaults are `/content/drive` and project root
`/content/drive/MyDrive/mmwave_figure8`; local_root is `/content/figure8`.
Paths are configurable, and local/Drive roots must be separate.

Run from the top. The storage setup cell calls the official drive.mount API.
Complete Google's authentication prompt yourself. No credential is recorded in
the project. A write probe checks the selected project folder. Drive-disabled
mode works but is not protected against deletion of the hosted VM.
[Official mount implementation](https://github.com/googlecolab/colabtools/blob/main/google/colab/drive.py)

The root contains scenarios/prepared/models/results/figures/reports/configurations.
Heavy source and array reads use local storage; Drive carries archives and
canonical outputs, reducing many small mounted-filesystem reads.
[Official Drive I/O guidance](https://research.google.com/colaboratory/faq.html#drive-quota)

Optional: point COLAB_CONFIG_JSON_PATH at the uploaded colab_config.json before
running the control cell. Otherwise edit C8CFG directly. Do not mutate mode
halfway through a run; change the literal and rerun from the top. A fresh Python
session is preferable when changing modes. Never point the project at unrelated
Drive data, or edit PASS flags/checksums to get past a failure.

## 4. Environment verification and installation

**Reported first-run issue:** NumPy 2.4.6 exceeds DeepMIMO 4.0.5's declared
upper bound. In Colab, open Runtime > Change runtime type and, if offered,
choose Runtime Version 2026.10 together with a GPU accelerator. Restart/connect
and rerun every code cell from the beginning, including the inserted Stage 8
storage/mount setup cells; the older “Cell 1”, “Cell 2” labels do not enumerate
all inserted cells. The saved first-run inventory also showed CPU-only Torch
and no visible GPU. Verify the replacement runtime rather than assuming success.
If the Runtime Version option is absent, share that fact and Python's actual
version before considering a targeted package change. No automatic NumPy
downgrade or PyTorch/CUDA replacement is performed.

The first error logger assumed storage was initialized. It is now best-effort:
when storage is unavailable it saves locally if possible, and logging failure
never replaces the original exception. Historical user outputs are retained in
runtime_failure_evidence.json; logger regression evidence is in
runtime_logging_fix_verification.json.

Environment mode runs only stack/CUDA/resource/storage checks, skipping data,
models, research training and plots. Inspect Python, installed scientific package
versions, torch.version.cuda, driver/device information and executable CUDA
arithmetic/autograd checks. nvidia-smi's CUDA field is not PyTorch's build field.

DeepMIMO **4.0.5** declares Python >=3.11, NumPy >=1.19.5 and <2.3, SciPy >=1.6.2,
Matplotlib >=3.8.2, tqdm >=4.59.0 and requests. The notebook checks installed
metadata and actual imports before installing only this wheel with **--no-deps**.
It preserves existing working PyTorch/CUDA/scientific versions.
[Pinned PyPI metadata](https://pypi.org/project/DeepMIMO/4.0.5/)

Do not begin with unrestricted pip install -r, pip install -U numpy, or CUDA/torch
replacement. If prerequisites are incompatible, stop before data work. The
official runtime list checked on 2026-12-09 included **2026.10**, reporting Python
3.13.18, NumPy 2.1.3 and PyTorch 2.11.0. These reported Python/NumPy versions meet
the pinned bounds, but this is not executed compatibility evidence. If offered,
select an appropriate Runtime Version in Change runtime type and rerun all actual
checks. Other packages and image availability still need verification.
[Official runtime-version list](https://research.google.com/colaboratory/runtime-version-faq.html)

Restart decisions:

- A newly installed, previously absent pure-Python DeepMIMO normally needs no
  restart if no conflicting version was imported.
- Another already-loaded DeepMIMO version requires a restart and top-to-bottom
  execution; do not reuse old API objects.
- A changed compiled/NumPy stack, ABI failure or CUDA initialized before the
  cuBLAS determinism setting requires a fresh/restarted compatible runtime.
- Broken GPU/imports require a healthy Colab runtime, not a forced torch overwrite.

No dependency repair is automatic. Stage 2 environment_report.json must show
dependency PASS and successful GPU checks before training. Pre-existing pip
conflicts are logged distinctly and are not silently accepted. Save the report
for targeted review if anything fails.

## 5. Resource inspection

Stage 8 reports current GPU identity/free/total/allocated/reserved memory, system
RAM and local/DriveFS disk observations. DriveFS free space does not establish
your account quota: inspect Drive storage too. No particular GPU/RAM/disk/session
duration is guaranteed.

DeepMIMO generation uses CPU/NumPy, while PyTorch trains on GPU. Channel chunks
limit returned tensors, but the approved loader still holds source-ray matrices
in CPU RAM. After reading actual source shapes, a dimensional advisory is saved
before full loading. It is not a measured peak-RAM predictor. A faster/larger GPU
alone cannot solve source-ray CPU OOM.

## 6. Download or reuse official o1b_28

Select mode **dataset**, keep allow_training=False, and run from the top. The
notebook first looks for a completed matching prepared archive, then an archived
official extraction. Only if neither exists does it use the pinned official
download/load/channel API. Installing Python code alone cannot recreate the
ray-traced city; propagation-ray data must be downloaded.

Sources: [scenario database](https://www.deepmimo.net/scenarios),
[catalog](https://www.deepmimo.net/api/scenarios),
[download API](https://www.deepmimo.net/docs/api/database.html).
The adapter calls dm.download for **o1b_28** with rt_source=False and separate
transfer/scenario homes, then dm.load and Dataset.compute_channels. It does not
download a private ray-tracing project or substitute another scenario.

For a complete existing extraction, configure paths.scenario_dir as the actual
**o1b_28 directory**, not its ZIP. Default restoration keeps it local. Explicit
mounted-Drive source paths remain subject to actual I/O performance.

The extraction is archived after structural/metadata checks and before
RAM-intensive loading, so a later OOM need not force another completed-source
download. Actual tx_pos/BS3/rows/ray checks still run in Stage 3. HTTP429/quota or
incomplete downloads stop and save a redacted log; no automated retry occurs.
Wait for the service limit or supply the same complete official extraction.
After inspecting partial files, use a fresh configured download root/workspace
for a retry. No bulk cleanup or alternate propagation data is introduced.

## 7. Generate and verify data

Approved settings remain physical BS3 resolved from metadata and position,
28GHz,64 half-wavelength ULA antennas, one UE antenna, paper rows, native angular
conventions, coherent paths, beam codebook, single Hermitian conjugation and
clean-gain argmax labels. **64 measurements are pooled to16 features**, not16
physical measurements. Current/legacy scenario numerical equality is unverified.

Set dataset.channel_chunk_size in C8CFG; default 1024 is unchanged. Reduce it when
returned channels/intermediates exceed memory. max_chunk_channel_gib is also
configurable. Do not silently change antennas, paths, rows, input information or
preprocessing to fit memory. Source-ray RAM remains separate from chunk memory.

Inspect actual channel/codebook/input/label shapes, finite scans, scalar gain,
pooling, beam labels, LOS/NLOS and split distributions. Example plots use actual
data only. The fixed7:2:1 split and train-only preprocessing state are saved and
checked on reuse. Validation/test do not refit normalization.

Completed data is archived only after all checks. It includes raw channels,
gains/powers/pooled features, inputs/labels/LOS, positions/IDs, codebook, split
indices, normalizer, configs and reports. ZIP staging needs additional local disk;
current free space and actual payload sizes are checked, not guessed beforehand.
Drive quota/latency can still cause failures.

Subsequent modes restore sealed data locally and rerun actual-data checks and
DataLoader probes. Readonly arrays and writable report copies retain the sealed
extraction. Use prepared_run_dir for an explicit completed local preparation, or
let the Drive index select the matching cache. force_generate=True is deliberate
dataset-mode regeneration; older archives remain. Incomplete generation is never
reused and may need restarting from retained source; no chunk-level generation
resume is claimed. Training modes never hide an expensive missing-data generation.

## 8. Mathematical and architecture verification

Select **network**, allow_training=False, and rerun from the top. No scenario is
downloaded. Native/math fixtures, Torch forward/intermediate shapes, parameter/
FLOP accounting, gate/attention/gradient checks, Dataset-interface fixtures,
CPU/GPU comparison and Stage 6 CE/SGD/checkpoint/RNG unit tests execute.
Artificial tensors are unit tests only, never DeepMIMO training samples.
Inspect the actual PASS reports in Drive reports. Local static verification
does not replace these Colab/Torch checks.

## 9. Real-data smoke

Select **smoke**, set allow_training=True deliberately, and run from the top.
Completed cached data and current environment/math/model/storage/protocol checks
are mandatory. Defaults: all three architectures, paired seed 42, one epoch, two
training/two validation batches. Smoke never evaluates test.

Check finite metrics/gradients, canonical checkpoints, epoch files, the complete
matching smoke manifest and actual timing/memory. No numerical accuracy target
is imposed. Allow Drive checkpoint/result writes to complete.

## 10. Single-seed pilot and resource estimation

Select **pilot**, allow_training=True. Default is three full-data epochs at one
paired seed 42 for all architectures. A matching smoke is required; test is never
used. Pilot is separate from full outputs and cannot pass Figure8 eligibility.
Full models start fresh; pilot weights are not warm-starts.

After an actual completed pilot, the final session cell excludes epoch 1 warm-up
and extrapolates from observed epoch times. It reports observed peak allocated/
reserved GPU memory. Full planned work is15 model/seed jobs and450 model epochs
(30 epochs times five seeds times three models). No GPU-hours, consumption or
price is supplied before actual observations.

The estimate assumes identical data/batch/hardware/runtime and excludes archive/
Drive I/O, initialization and final test. It is not a billing quote or confidence
interval. Inspect actual RAM/disk/GPU headroom and, if needed, choose an offered
higher-memory runtime before full execution, retain caches and rerun checks.

## 11. Full experiment

Select **full**, allow_training=True, and rerun from the top. Retain30 epochs,
seeds 42-46, the fixed saved split, paired initialization/order, SGD 0.001/batch 32/
cross-entropy/FP32 and current default momentum/decay/schedule. Do not bypass gates
or tune using test. Full and pilot require matching smoke evidence by default.

Validation alone selects the checkpoint. Final held-out test occurs after
training; optional epoch-test diagnostics remain off by default and separate.
Every planned seed must finish before Stage 7 creates actual validation curves,
seed summaries, comparison rows and figures. Export success is not scientific
reproduction success.

## 12. Resume interrupted work

1. Reconnect, reopen the same notebook, mount the same Drive root and retain the
   original configs/tag/data. Local /content may have vanished.
2. Select **resume**, set resume_mode to the original smoke/pilot/full, and set
   allow_training=True. Run from the top.
3. Data is restored and current verification reruns. No matching canonical
   checkpoint means resume fails before starting a new run.
4. Strict model/data/split/protocol/library/GPU identity must match. A different
   Colab GPU class or library version fails exact resume. Obtain a matching
   available runtime or deliberately start a new experiment tag from scratch;
   do not edit/convert checkpoints or promise cross-hardware bitwise continuation.
5. Last completed epoch, optimizer/scheduler/RNG, best state and history restore.
   Partial epochs replay. Derived CSVs recover from canonical last.pt, and final
   test results are reused on exact identity matches.

Incomplete data generation may restart from retained source; completed prepared
data does not need regeneration. No background keep-alive, account workaround or
service-limit bypass is implemented. Wait for writes before disconnecting.
Optionally call google.colab.drive.flush_and_unmount() only after all outputs
are saved; this unmounts Drive and requires mounting again before further work.

## 13. Plot from saved results

Select **plot**, keep allow_training=False. Set paths.plot_results_dir to the
complete full result root containing experiment_manifest.json; optionally set
paths.plot_output_dir. Run from the top. This route skips Torch/DeepMIMO/data/
training and uses saved observations only.

Restore the full result tree: completion/lock, combined and per-run epochs,
summaries, final-test JSON/CSV and invocation/configuration snapshots. Checkpoints
and original scenario files are unnecessary. Outputs are figure8_reproduced.png
at 300 DPI, figure8_reproduced.pdf, figure8_epoch_statistics.csv,
figure8_comparison.csv, supplementary figures/tables, separate reference copies
and metadata/hash manifests. Accuracy is explicitly validation in fractions.

No complete results means pending with no fictional curves. Intact identical
exports are verified/reused. Differing/damaged exports require a fresh directory
or explicit Stage 7 overwrite_exports=True. Use a new output directory when
disabling previously exported diagnostics to avoid stale files. The paper split
ambiguity and visual-reading approximation remain recorded.

## 14. Download and review

Download figures/CSVs/metadata through Google Drive or Colab's file browser.
Save the executed notebook, actual configs, environment/hardware reports,
dataset provenance, verification logs, manifests and raw per-seed results.
Do not manually alter curves or discard unfavorable runs.

After actual experiments, compare epoch 30 validation mean/SD/CI with separately
stored approximate paper readings. Discuss split ambiguity, current/legacy
equivalence and implementation assumptions without assigning an unverified
cause to differences. Share actual errors/outputs for targeted debugging.

## Common failures

| Failure | Response |
|---|---|
| NumPy bound/ABI incompatibility | Stop; use a compatible offered runtime and rerun checks. No blind stack replacement. |
| CUDA unavailable/initialized too early | Enable GPU/restart; run controls before CUDA use. |
| HTTP429/incomplete official download | Inspect redacted log; wait or use the same complete official scenario. |
| Source-ray CPU OOM | Retain source cache; inspect actual CPU RAM. Chunk size alone cannot eliminate full ray loading. |
| Local disk or Drive quota | Retain sealed archives/checkpoints; free only understood files or obtain sufficient storage. |
| Cached settings/hash mismatch | Select matching cache or deliberately regenerate in dataset mode; never edit integrity flags. |
| Resume identity mismatch | Use original runtime/protocol or a new experiment tag. |
| Partial/duplicate result records | Restore/complete original plan; final plots intentionally reject partial evidence. |

This guide prepares execution. Actual Colab/Drive/GPU/data/training/reproduction
verification remains pending until you run it.
