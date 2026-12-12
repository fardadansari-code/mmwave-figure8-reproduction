# Implementation assumptions - final Google Colab revision

## Current Stage 8 Google Colab decisions

The user approved Stage7 and replaced Kaggle with Google Colab. All eight stages
are now implemented, while actual data/training/reproduction remains pending.
This current section supersedes prior platform and awaiting-approval statements,
which remain historical evidence. No significant scientific/model change was made.

| ID | Decision | Evidence class | Reason / limit |
|---|---|---|---|
| S8-01 | Change execution target to hosted Google Colab | Explicit user request | Preserve approved science and the same notebook; remove mandatory Kaggle paths. Historical reports retain prior platform context. |
| S8-02 | Add default-environment mode guards and separate training arm | Execution safety/orchestration choice | Eight modes; no hidden data generation in training. Actual current Stage2-6 checks and Stage8 storage checks precede launch. |
| S8-03 | Use official configurable google.colab.drive mounting | User-authorized persistent storage | Authenticate only when executed in Colab. Local disabling is explicitly not durable. No credential stored or mount attempted by the local authoring process. |
| S8-04 | Keep heavy source/arrays local and canonical outputs on Drive | Performance/recovery choice | Source/prepared ZIP_STORED archives with CRC/SHA/per-file checks and completion indices; models/results/figures/reports/configs Drive-backed. DriveFS remote sync/account quota remain runtime checks. |
| S8-05 | Reuse completed scientific caches with immutable extraction plus writable audit view | Implementation correctness choice | Cached codebook/labels/features/splits/normalizer are reused and reverified; no regeneration/refitting. Local arrays opened readonly; reports copied so seal remains intact. Paths/chunking excluded from science key; reference-check settings tracked. |
| S8-06 | Archive the official extraction before RAM-intensive loading | Recovery implementation choice | An OOM after a completed source archive need not repeat download. Structural metadata check is not substituted for later actual tx_pos/BS3/rows/ray verification. |
| S8-07 | Add a separate single-seed three-epoch pilot | Requested execution mode; unreported diagnostic choice | All3 models, full train/validation subsets, no test, matching smoke prerequisite; never mixed into Figure8. Full30epochs/five paired seeds unchanged. |
| S8-08 | Keep original strict checkpoint identity and epoch-boundary resume | Approved reproducibility policy retained | Different GPU/library/runtime can fail exact resume. Fresh runs support any verified compatible GPU; no silent cross-hardware conversion or bitwise promise. |
| S8-09 | Observe hardware and derive estimates only from actual shapes/pilot timings | Explicit no-fabrication constraint | RAM/disk/GPU queried at execution; channel timing measured. Pilot warm-up excluded for conditional extrapolation; no invented time, price, memory or consumption. |
| S8-10 | Preserve preinstalled stack; runtime compatibility is checked not presumed | Environment implementation policy | Pinned4.0.5 metadata and official Colab version example consulted. No automatic scientific-stack downgrade or Torch/CUDA replacement; restart instructions explicit. |
| S8-11 | Audit and package the standalone notebook with scoped tests and checksums | Final deliverable requirement | 71 cells compile;20 groups PASS in local CPU plot-only route.38 body hashes identical and115 scientific definitions AST-identical. Archive/control fixtures and Stage7 math/rendering checks executed; no real-data/Torch/Drive checks faked. |
| S8-12 | Finish implementation without declaring experimental reproduction | Evidence boundary | Actual Colab/Drive/data/Torch/smoke/pilot/full/resume/empirical comparison pending. Dataset legacy equivalence and Figure8 split ambiguity remain documented; user executes step by step. |

See stage8_final_report.md, stage8_final_verification.json,
stage8_preservation_audit.json and stage8_runtime_changes.diff for preservation,
actual local checks and target-runtime limitations. The pilot is diagnostic only.
Colab/Drive/GPU availability, service quotas, actual source/data sizes and
experimental accuracy are not assumed. Historical Stage2-7 reports refer to
their own notebook revisions and do not certify the final notebook on Colab.

## Historical migration context

The user explicitly approved DeepMIMO 4.0.5 / official o1b_28 and affected Stage 2/3
edits. This section supersedes legacy-only requirements in the historical record
below. Actual data access remains unresolved; no current/legacy numeric equality
or successful Figure 8 reproduction is claimed. Stage 4 is now revised and
locally tested for the approved current API. The two Stage 3 parameter-copy/JSON fixes were subsequently approved and applied;
the other 19 Stage 2/3 code cells and all parameter values remain unchanged.

| ID | Active decision | Classification | Reason / limit |
|---|---|---|---|
| MIG-01 | Use DeepMIMO==4.0.5 and official o1b_28 | Explicit user-approved migration; generator version not paper-reported | Current official representation of the same named O1 Blockage 28 GHz scene. No legacy numeric equivalence established. |
| MIG-02 | Check Python >=3.11 and declared core bounds before --no-deps installation | Released wheel requirements + implementation policy | NumPy <2.3 required. Preserve installed PyTorch/CUDA/scientific packages; incompatible prerequisites stop, no automatic downgrade. |
| MIG-03 | Official dm.download/load and Dataset.compute_channels only for acquisition/generation | Official public API | Reuse explicit/local discovered copies first; otherwise download once into fresh writable staging. No proprietary reray-tracing/source-project download required. |
| MIG-04 | Stop on HTTP429, failed/incomplete archives and ambiguous local copies | Explicit error policy | Sanitize signed URLs in logs, no automatic retry/overwrite. Existing copies need structural and loader/value validation. Public downloader timeout fixed at 30 s in pinned source. |
| MIG-05 | Resolve physical BS3 by TX_3/name/id_orig and position | Paper BS3 + official metadata convention | Catalog set2 is an expectation only; current set3 represents TX_1. Verify downloaded metadata before choosing sets. |
| MIG-06 | Map rows via actual x/y lattice and persist storage and original grid IDs | Official UG1 geometry + implementation validation | 181 x columns, 2751 y rows, 0.2 m spacing; original 1.5 m height expectation was incorrect and is superseded by RX-Z-01 (user-observed z=2.0 m); handle active-only/reordered storage, no fabricated missing users. Actual mapping pending scenario. |
| MIG-07 | Explicitly set every ChannelParameters field and path cap | Implementation choice with reported antenna settings | Static TD, t=0, Doppler off, isotropic full-field arrays; coherent sum; all source path columns by default. OFDM dictionary is TD API bookkeeping, not reported bandwidth. |
| MIG-08 | Preserve previously verified beam/power/pooling/split/normalization helpers | Explicit user instruction | No math inconsistency requiring approved-helper edits found under the declared native-positive-sequence-as-h convention. Exactly one Hermitian conjugation; 64 physical measurements feed 16 pooled inputs. |
| MIG-09 | Validate NaN ray padding and official power/angle conventions | Released 4.0.5 source inspection | Absent rays may have NaNs; genuine rays and generated tensors must be valid. Zenith degrees, y-axis ULA, official 10**(power/10) conversion. No extra pathloss/scaling. |
| MIG-10 | Record hashes, API version, resolved IDs and metadata separately from catalog expectations | Reproducibility choice | No official digest/legacy comparison available. Catalog release v4.0.0a2 is not Python package version or authenticated local archive version. |
| MIG-11 | Use isolated official wheel source for local API/math tests only | Locally executed verification with limitations | Local Python3.15.2/NumPy2.5.4 lacks supported <2.3 dependency environment and PyTorch. Source import/math fixture tests pass but do not certify supported installation or Kaggle. |
| MIG-12 | Retain historical Stage4 cells; stop after Stage2/3 migration | Explicit user stage boundary | No new communication-mathematics or model work. Legacy optional comparator remains historical and may skip. Actual-data/GPU checks pending until full-project Kaggle execution. |
| MIG-13 | Separate official transfer/extraction and final scenario directories | Released 4.0.5 behavior; implementation configuration | Avoid a same-path move without patching private APIs. Official download/extraction and corrupt-ZIP handling tested with mocked HTTP and tiny archive fixtures only. |

Paper-reported settings remain BS3, O1 Blockage 28 GHz, rows 1–2751,
0.2 m user spacing, 64 half-wavelength BS ULA elements, one isotropic UE antenna,
64 candidate beams, Branch 1 pooling and 7:2:1 split. See Section II, Section IV-A,
Figure 6 and the existing Stage 3 equation explanations. The current package and
archive release, all-path coherent TD sum, orientation/rotations, numerical angular
span, SNR/power, normalization, seeds and split algorithm are implementation choices.
Catalog dimensions, positions, original IDs and counts are validation expectations,
not measured statistics. Runtime checks must confirm them on actual data.

Unchanged helper code was compared against the pre-migration notebook snapshot.
Current-source steering/complex/channel and control-flow checks passed on explicitly
labeled artificial fixtures only. `migration_local_verification.json` reports the
exact scope. Old stage2/3/4 JSON reports are historical; current Stage4 results are in stage4_current_local_verification.json.
No original scenario was loaded; GPU, DataLoader, supported dependency installation,
real statistics/plots and complete Kaggle run remain pending.

The official 4.0.5 wheel SHA-256 reviewed locally is
`4470cd17654eccfe8ec837e987ee89ad516ee94acfd7a86ee6066738df12e035`.
This authenticates the wheel against PyPI metadata, not the scenario against an
unavailable authoritative archive digest. Local archive fingerprints will record
actual inputs without proving equivalence to the paper's unreleased exact configuration.

Sources: [pinned PyPI release](https://pypi.org/project/DeepMIMO/4.0.5/),
[official download documentation](https://www.deepmimo.net/docs/api/database.html),
[official catalog](https://www.deepmimo.net/api/scenarios),
[official repository](https://github.com/DeepMIMO/DeepMIMO).
No Wang et al. beam-prediction implementation was consulted or copied.

## Current Stage 4 decisions and verification

This section supersedes earlier Stage 4 statements about legacy-only comparison
and its original review status. Approved Stage 2/3 mathematical helpers are
reused; only one native compatibility cell was added to the existing section.

| ID | Decision | Evidence / classification | Limits |
|---|---|---|---|
| S4R-01 | Audit existing Stage4 and rereview Eqs.(1)-(6) on original PDF page3 | Paper verification | Retain existing reference implementations and strict core tests; no redundant production codebook/power/pooling helpers. |
| S4R-02 | Preserve printed Eq.(1) lowercase l_u ambiguity and uniform-angle Eq.(4)/(5) grid | Paper expression plus unresolved notation | No silent l_u=L_u correction; no invented clustered gains/distributions; codebook need not be orthogonal despite DFT terminology. |
| S4R-03 | Use public 4.0.5 steering_vec with elevation=90-zenith | Pinned API/source verification | Stored native *_el rays use zenith; public helper uses elevation. Tests detect a deliberately wrong conversion and verify native y-axis phase responses. |
| S4R-04 | Add one current-native TD compatibility cell with tiny mathematical links | Explicit user authorization for artificial unit fixtures | Reuse Stage3 explicit parameters/ray validation and public compute_channels; check K4/K64, rotations, padding, path aggregation and labels. No scenario load/download or synthetic training set. |
| S4R-05 | Use independent Cartesian rotation and normalized Eq.(2) path oracle | Explanatory derivation for tests | R=Rx(-alpha)Ry(-beta)Rz(-gamma), plus sqrt(K) to reconcile native unnormalized responses. This is not a second production generator. |
| S4R-06 | Separate core complex128 and native complex64 tolerances | Configurable numerical verification choice | Core atol1e-12/rtol1e-10, native atol2e-6/rtol2e-5; native accumulation follows approved complex128-sum/complex64-storage boundary. |
| S4R-07 | Keep missing native checks as NOT_RUN or fail if required | Verification/reporting policy | Default requires pinned native package. Tests verify unavailable-native paths cannot be mistaken for completed native verification. |
| S4R-08 | Disclose two previously missed Stage3 parameter-boundary runtime failures before changing approved code | Locally reproduced compatibility issue; approval requested | copy.deepcopy(ChannelParameters) -> RecursionError; JSON dump custom mapping -> AttributeError. Public .deepcopy() and .to_dict() proposed/tested. The user subsequently approved the two-line patch, now applied; see S3FIX-01. |
| S4R-09 | Preserve native-positive-sequence-as-h convention while identifying its physical limits | Previously approved assumption; explanatory distinction | h^Hf is consistent internally; direct native Hf may differ. Fixture agreement does not recover the authors unreported mapping or prove legacy/current equality. |
| S4R-10 | Record local source/API fixture tests separately from supported-installation/actual-data evidence | Execution limitation | Local NumPy2.5.4 exceeds wheel bound; no PyTorch/GPU or full scenario here. 13 groups/16 invalid-input cases passed; no empirical result fabricated. |
| S4R-11 | Stop after Stage4 and wait before Stage5 | Explicit user stage boundary | Same notebook retained; no models/training. Kaggle transfer after all approved implementation stages. |

The user subsequently approved both S4R-08 compatibility corrections. They
are applied in `s3-generation`: public `.to_dict()` before JSON export and
public `.deepcopy()` before native generation. This does not alter any physical
parameter, equation, dataset choice, beam label or preprocessing rule. Original
failure evidence remains in `stage3_compatibility_findings.json`; current local
regressions are in `stage3_parameter_fix_verification.json`. JSON preserves
configuration values while representing NumPy arrays as lists. Clone mutations
must not affect the original arrays or nested mappings. The old proposed patch
is retained as historical review evidence.

**S3FIX-01 - approved runtime compatibility correction.** Apply native parameter
copying and plain-mapping JSON export with the same values. Independent nested
copies, complete JSON values and native-call execution were checked locally;
actual o1b_28/Kaggle execution remains pending.

The current Stage4 test report is `stage4_current_local_verification.json`.
`stage4_local_verification.json` remains the prior legacy-era historical report.
All fixture reports are mathematical-only, not DeepMIMO sample statistics.
The actual scenario, target supported package image, CUDA/DataLoader run, memory
and timing measurements and complete execution remain pending. No author neural
network code was consulted. Stage5 is not implemented.

## Current Stage 5 architecture decisions

Stage3 runtime fixes and Stage4 mathematical verification were approved; Stage5
was authorized. The following choices supersede earlier stage-boundary statements
only. Every previous code cell is preserved; no mathematical/data rule changed.

| ID | Decision | Evidence class | Limit / rationale |
|---|---|---|---|
| S5-01 | Use Fig8 prose path ablations within TableI Branch1, retaining common stem/post/head | Reported structure and explicit interpretation | Input1x16 follows IV-A. Legend references do not override prose. No external generic CNN/ViT copied or inferred. |
| S5-02 | Use one local Conv8x8x3 with no extra activation/BN | TableI specificity over generic Fig2 schematic | Stride1/same padding chosen for aligned Eq14 maps; additional local depth is unreported. |
| S5-03 | Use explicit four-head QKV with C8, d2, eight post-stem tokens | Reported and derived dimensions | No patch/CLS token, mask or extra encoder. Existing external64-to16 pooling is distinct from internal AP16-to8. |
| S5-04 | Default FFN ratio r1, configurable | Unreported conditional working assumption | Four attention projections + two MLP terms yield Eq16 coefficient6 if r1. This is not proof of authors setting; avoid silent standard r4. |
| S5-05 | Interpret Fig2 as U=Z+MSA(Z), T=U+MLP(LN(U)) | Figure-derived topology; norm type is implementation choice | One channel-wise LayerNorm before MLP; no second unshown norm. Equations alone omit skips/normalization. |
| S5-06 | No PE/dropout; include consistent biases and explicit BN/LN options | Unreported minimal assumptions | No PE makes the isolated core permutation equivariant; stem still uses ordered local structure. This may affect reproduction. |
| S5-07 | Gate gamma1 with sample scalar softmax weights; Eq14 aligned convex fusion | Reported mechanism; gamma numeric value assumed | GAP over length, C->gammaC->2, ReLU; gate0=CNN eta. No channel-wise gating, concatenation or extra alignment. |
| S5-08 | Single-path baselines remove gate and use surviving features unscaled | Disclosed ablation interpretation | Avoid unused parameters/extra half-scaling. All models use same input/splits/targets and output64 raw logits. |
| S5-09 | Match common/path initial values using copies into independent models | Unreported fairness/reproducibility policy | Float32 PyTorch defaults; CPU RNG isolated; JCT local/global loaded from corresponding baseline values. No shared parameters/pretraining. |
| S5-10 | Analytical parameter blueprints and explicit dominant MAC/2MAC-FLOP ledger | Static derivation, NOT observed Torch introspection | Defaults896/1144/1434 parameters and2944/5504/7120 MACs. Non-contraction costs disclosed separately; runtime cross-checks pending. |
| S5-11 | Prepare real Torch assertions but record them NOT_RUN locally | Local execution limitation | Torch absent. Forward/gradient/count/hook/gate/Dataset/GPU assertions not executed. Only source/config/schema/NumPy equation fixtures actually checked. |
| S5-12 | Use artificial tensors only for unit tests; discard fixture states; no training | Explicit user boundary | Backward tests have no optimizer/update. Fresh MODELS after tests; no fake accuracy/data or empirical source statistics. |
| S5-13 | Separate architecture_config.json from approved strict environment/dataset configs | Implementation/reproducibility choice | Same notebook self-contained; previous31 code cells unchanged; model/profiler installs unnecessary; Stage6 awaits approval. |

The 25-row architecture provenance table is also saved in
architecture_parameter_table.csv. Counts/shapes are analytical, never claimed
as executed Torch measurements. `stage5_local_verification.json` records actual
source/config/formula/NumPy checks and NOT_RUN statuses. The three network class
definitions, runtime tests and fresh untrained factory are in the same notebook.
No authors' network source was consulted; no optimizer, model fitting or accuracy
was produced. In particular r1/gamma1, one-LN skips, no PE/dropout and biases are
explicit reviewable assumptions, not facts recovered from the paper.
Stage6 requires explicit approval. Earlier Stage5-awaiting-approval statements
below belong to historical records and are superseded by this section.

## Current Stage 6 training/evaluation decisions

Stage5 was approved at the implementation level; its runtime tests remain
pending. Stage6 was authorized and is implemented without changing any prior
code cells. Earlier Stage6-awaiting-approval statements are historical stage
boundaries and are superseded by this section; Stage7 still requires approval.

| ID | Decision | Evidence class | Reason / limit |
|---|---|---|---|
| S6-01 | Use reported SGD/LR0.001/batch32/30epochs/CE and saved7:2:1 split | Paper IV-A p9442 | Full completes30; all architectures share protocol. No dataset/split/preprocessing change. |
| S6-02 | Expose unreported momentum/decay/schedule/init-selection settings | Explicit configurable implementation choices | Default momentum0, decay0, no scheduler; Stage5 matched initialization; no AMP, clipping or smoothing by default. |
| S6-03 | Treat Figure8 plotted split as unresolved; validation primary | Direct paper review, no silent inference | Overall top1 is default metric context. Fig7 explicitly says test; Fig8 caption/discussion does not. Optional full-mode epoch test diagnostics are separately logged and not used in decisions. |
| S6-04 | Validation-only best checkpoint, earliest tie, final held-out evaluation | Unreported explicit evaluation protocol | No early stopping; optional fixed-last checkpoint. Test is never passed to selection/optimizer/scheduler; smoke never accesses it. |
| S6-05 | Paired init seeds42-46 on fixed split; fixed epoch order seed31415 | Course minimum five seeds plus reproducibility choices | Record init/split/order seeds separately. Optional paired-by-seed ordering adds variability; never resplit by run. |
| S6-06 | Use mean batch CE gradients and sample-weighted epoch metrics | Standard mathematical derivation/PyTorch implementation | Raw logits -> stable CE; zero gradients first, finite checks before/after SGD; train accuracy online, validation/test fixed eval+no_grad. |
| S6-07 | Atomic epoch-boundary checkpoint with all state and identity | Implementation/reproducibility choice | Model/optimizer/scheduler/Python/NumPy/Torch CPU-CUDA RNG, best state and history; weights_only CPU loading. Partial epoch replay; no cross-hardware bitwise promise. |
| S6-08 | Gate experiments on actual Stage2-5/6 checks and real data; default execution disabled | Explicit user requirement and long-run control | Require matching artifacts/source/indices, finite data, Dataset interface and GPU checks; full requires matching smoke by default. No synthetic substitute. |
| S6-09 | Keep numerical results/diagnostics/protocols separated by mode and identity | Implementation storage choice | Checkpoint canonical; regenerate derived CSVs after interrupted writes. Aggregate only complete seed plans, no cherry-picking. Stage7-ready schemas without fabricated rows. |
| S6-10 | Across-seed sample SD and Student-t CI, conditional fixed-split scope | Statistical reporting choice | One-seed SD/CI null, intervals untruncated, not population/spatial uncertainty. |
| S6-11 | Measure synchronized epoch time and process-wide CUDA peaks only on execution | Implementation monitoring scope | Epoch timing excludes checkpoint I/O; CPU memory fields null. No local timing/GPU statistics or ETA fabricated. |
| S6-12 | Preserve earlier strict config schema using training sidecar and consolidated plan | Approved-code preservation choice | training_config.json for Stage6; experiment_plan.json for combined provenance; actual invocation records all effective settings. |
| S6-13 | Prepare Torch unit tests but report only actual local static/NumPy/file checks | Execution limitation | Torch/scenario absent. SGD/update/checkpoint/GPU tests are pending; artificial fixtures only for math/protocol tests. |
| S6-14 | Stop after Stage6; Stage7 plotting requires approval | Explicit user stage boundary | No training curves, empirical accuracy or Figure8 reproduction claim; Kaggle transfer after all implementation stages. |

Source/formula/file checks were actually executed; `stage6_local_verification.json`
records their scope. It does not record Torch training/update/checkpoint PASS.
`stage6_implementation_report.md` distinguishes reported settings, missing paper
details, the Figure8 split ambiguity and all target-runtime limitations.
`training_result_schema.json` specifies output contracts only, not experimental
values. No real-data smoke/full run, accuracy, runtime or GPU measurement exists
locally. Stage7 is not implemented; no intermediate Kaggle execution is required.

## Current Stage 7 plotting and comparison decisions

Stage6 was approved at the implementation level; all prior notebook cells are
unchanged. This section supersedes earlier Stage7-awaiting-approval boundaries,
which are retained as history. Actual experiments remain pending; Stage8 is
unimplemented. Figure8's dataset-split ambiguity is unresolved, with validation
explicitly chosen by the user as our primary curve.

| ID | Decision | Evidence class | Reason / limit |
|---|---|---|---|
| S7-01 | Preserve every prior notebook cell and append eight Stage7 cells | Explicit user requirement | All47 approved code cells and all previous Markdown/metadata remain exactly unchanged. Prior stop messages are historical; Stage8 requires approval. |
| S7-02 | Visually inspect supplied Figure8 and record sparse approximate reference points separately | Direct PDF reading plus disclosed approximation | Epochs5/10/20/30 only; final CNN~0.705, Transformer~0.722, JCT~0.772. Subjective +/-0.002 fraction reading tolerance, not exact reported data or a calibrated CI. No interpolation or digitized full curve. |
| S7-03 | Use validation top1 as primary reproduction and preserve split ambiguity | Explicit user metric decision plus unresolved paper detail | Original Figure8 does not explicitly name its split. Primary labels/CSVs say validation; final-test diagnostics remain separate. Approximate comparisons are descriptive, not a matched-protocol significance test. |
| S7-04 | Require the complete fixed full plan and paired seeds before empirical exports | Integrity/fairness implementation choice | All3 architectures,30 epochs and every planned seed, at least5. Reject duplicate/missing rows, altered subsets, percent-valued accuracies, nonfinite metrics and inconsistent per-run/combined artifacts; never drop failed runs. |
| S7-05 | Reuse Stage6 sample-SD/Student-t helper and approved Stage5 analytical counting | Consistency requirement | Mean, sample SD(ddof1), pointwise95% CI and n across seeds; raw CI bounds untruncated. Parameter/FLOP diagnostics analytical,2FLOPs/MAC with exclusions disclosed. |
| S7-06 | Match plot styles while keeping all means/intervals visible | Presentation implementation choice | Black open squares, green open diamonds, cyan open circles; lower-right legend and fractional units. Add explicit validation/CI/seed labels and expand y-axis when original0.60-0.80 range would hide data. |
| S7-07 | Separate signed, absolute pp and relative-percent final-epoch comparisons | Introduced mathematical reporting definitions | Use epoch30 validation mean, never best epoch/test. Relative denominator is approximate published accuracy. Zero denominator produces null; visual tolerance remains separate from seed CI. |
| S7-08 | Regenerate saved-result plots without channels, checkpoints, Torch or retraining | Explicit user export requirement | Use config/analytical/utility helper cells and Stage7. Resolve restored paths relative to selected full root; verify protocol/plan/source hashes and invocation snapshots. |
| S7-09 | Stage exports, fingerprint sources/outputs and commit completion manifest last | Reproducibility/implementation choice | PNG300DPI, PDF, statistics/comparison CSVs, six diagnostic figures, config/provenance metadata. Missing experiments report pending and create no final files; differing or stale exports require a fresh directory or explicit overwrite. |
| S7-10 | Verify mathematical/file/rendering fixtures locally with unambiguous names | Executed local verification | All8 new cells executed without Torch/data;9 unit-test groups plus6 static/config checks PASS. Temporary unit exports never use final figure names; PNG and rendered PDF inspected. Actual full-bundle integration remains pending. |
| S7-11 | Expose plotting_config.json and update consolidated experiment_plan.json | Configuration compatibility choice | Earlier strict environment/dataset/architecture/training configs unchanged; no dependency installation. Published-reference files separate from experimental tables. |
| S7-12 | Keep scientific reproduction status pending and stop before Stage8 | Explicit user stage boundary and evidence limit | No actual training, test inference, empirical comparison, Figure8 result or discrepancy attribution exists. Transfer complete notebook to Kaggle after all implementation stages. |

`stage7_local_verification.json` records actual executed fixture/static checks,
not experimental metrics. `stage7_implementation_report.md` explains the plot,
comparison, source integrity and pending real-data integration. No final result
figure or empirical comparison CSV has been generated. Stage7 local Python,
NumPy and Matplotlib are available; prior Torch-dependent checks remain pending.
The sparse published-reference readings are explicitly approximate, stored
separately and never substituted for reproduced values.

## Historical decision record before the approved current-API migration

The following text describes earlier stages and availability investigations.
Statements that Stage 2/3 code is unchanged, v4 is unadopted, or a legacy archive
is required are historical and are superseded by MIG-01–MIG-13 above.

# Implementation decisions and AI assistance record

Current scope: Stage 2 approved, Stage 3 conditionally approved, and Stage 4
communication mathematics implemented. Exact original dataset availability is
unresolved. Stage 5 awaits explicit approval. The user clarified that
Kaggle transfer/execution will occur after all implementation stages are complete;
intermediate Kaggle outputs are not a prerequisite for continued authoring.
All nine approved Stage 2 and eleven conditionally approved Stage 3 code cells
are preserved without changes.

| ID | Decision | Classification | Reason / limitation |
|---|---|---|---|
| S2-01 | Pin DeepMIMOv3 0.2.9 | AI-assisted implementation choice | Legacy row-oriented API; small universal wheel; archived release. Paper's generator version is unknown. Kaggle imports and eventual dataset generation require verification. |
| S2-02 | Reuse Kaggle's working PyTorch/CUDA and scientific stack | Implementation choice | Avoid unnecessary upgrades and ABI conflicts. Exact versions are observed at execution time. |
| S2-03 | Install DeepMIMO with --no-deps after prerequisite checks | Implementation choice | Prevent transitive changes to existing packages. Direct requirement metadata and API imports are checked afterward. |
| S2-04 | Optional torch install only when absent and explicitly configured | Implementation choice | No automatic guessed CUDA wheel or replacement of a broken installed stack. |
| S2-05 | Seed 42 by default | Configurable implementation choice | Paper does not report a seed. This is environment setup, not final multi-seed experimental design. |
| S2-06 | Deterministic algorithms enabled; cuDNN benchmark disabled; TF32 disabled; cuBLAS workspace :4096:8 | Configurable implementation choice | Make nondeterministic operations visible and reduce avoidable variability. Cross-version/device bitwise reproducibility is not promised. |
| S2-07 | Report rather than modify current-process PYTHONHASHSEED | Technical limitation | Setting it after interpreter startup does not change the process's hash salt. |
| S2-08 | Default GPU index 0 and require CUDA | Configurable implementation choice | List all devices but smoke-test only the selected device. No multi-GPU training is implemented. |
| S2-09 | Inputs /kaggle/input, outputs /kaggle/working/figure8 | Configurable implementation choice | No writes to dataset/input directories; unique diagnostic directory per execution. |
| S2-10 | dataset_dir unset | Deliberate unresolved value | No archive choice, dataset loading, or channel generation in Stage 2. |
| S2-11 | Save real execution reports and package snapshot | Implementation choice | Preserve evidence of actual runtime behavior. Delivered expected-output descriptions are not execution evidence. |
| S2-12 | Defer Kaggle execution until every implementation stage is complete; retain stage-by-stage approval | Explicit user workflow instruction | Local checks run wherever feasible. Target GPU execution and real experimental results remain pending; no runtime approval flag gates later implementation. |

No Stage 2 numerical setting above is claimed to be reported by the paper.

## Stage 3 dataset decisions

| ID | Decision | Classification | Reason / limitation |
|---|---|---|---|
| S3-01 | Legacy v2-format O1_28B, 28 GHz, physical BS 3 | Paper scenario plus explicit format selection | Official catalog confirms legacy download listing and BS identity. The catalog-listed ZIP returned HTML locally; successful archive download remains unverified. No ordinary O1, 3.5 GHz, v4, or synthetic substitute is used. |
| S3-02 | Paper rows 1-2751 map to Python rows 0-2750; persist zero-based original user IDs | Verified dependency convention | Pinned generator row API is zero based. Catalog adds 181 columns/row and BS coordinates (235.504,489.504,6) m; 497,931 is a derived grid expectation, not observed retained statistics. |
| S3-03 | Independently written legacy MAT reader; native DeepMIMO channel routine called in chunks | AI-assisted implementation choice | Format/units/coordinate conventions verified by inspecting installed dependency code. Real-data parser compatibility remains pending. Full raw streams still occupy CPU RAM. No authors' neural-network code consulted. |
| S3-04 | Coherent narrowband sum of time-domain ray coefficients; retain all available rays; unrotated horizontal y-axis ULA [64,1] | Explicit configurable assumptions | Paper has one channel vector but does not specify path cap, bandwidth/subcarriers or ULA global orientation. Native positive-TX coefficient sequence is interpreted as paper h, then conjugated in h^H f. Real-ray reconstruction is a pending runtime check. TD-only OFDM helper bookkeeping values do not define experimental bandwidth. |
| S3-05 | Uniform-angle codebook from Eqs. (4)-(5), span 180 degrees | Reported equations; assumed numeric span | Paper does not assign Pi_Tx. Do not silently replace with an orthogonal FFT grid. Codebook vectors/unit norms and agreement with native y-axis positive-phase steering are verified locally; no channel dataset is generated for that check. |
| S3-06 | Ps=1 reference power, x=1, added noise variance 0 | Explicit configurable measurement assumptions | Figure 8 SNR and transmit/noise powers are unreported. Optional fixed-variance complex AWGN affects measured powers only. Beam labels always use clean channel gain. |
| S3-07 | 64 narrow-beam power measurements, followed by 2x then 2x average pooling to 16 inputs | Paper feature-downsampling interpretation | Mean of powers is not power of mean complex amplitudes, 16 measured narrow beams, or measured wide beams. Internal model pooling remains for Stage 5. |
| S3-08 | Per-sample maximum scaling after pooling; optional train-only scalar standardization | Explicit configurable preprocessing choice | No Figure 8 normalization formula is given. Default uses only the 16 observable features and no labels/hidden 64-beam maximum. Learned statistics use training data only. |
| S3-09 | Seed-42 random user partition, 70/20/10 proportions, floor/floor/remainder sizes | Reported ratios; chosen method/seed/rounding | Save split indices, raw-ID mappings, source/config fingerprint. Identical split shared across models and training seeds. Nearby users can occur in different subsets; spatial generalization is not claimed. Duplicate coordinates cause a failure pending grouped-split review. |
| S3-10 | Fail nonfinite values; exclude zero-energy or no-valid-path users; lowest-index exact ties | Explicit quality and tie policies | Do not impute NaN, assign arbitrary labels to all-zero channels, or drop difficult nonzero samples. Counts, ties and LOS codes are measured only when actual data is loaded. |

Stage 3 artifacts and checks are implemented, but no actual O1_28B MAT data was
available locally. No real-channel statistics, LOS/NLOS distributions, retained
counts, sample plots, PyTorch DataLoader results or completed data-preparation
manifest have been fabricated. Local tests use codebook vectors and explicitly
labeled arithmetic/index fixtures, not a replacement channel dataset.

## Remaining uncertainty before final result interpretation

The original authors' angular span, SNR/power settings, generator/archive release,
ray truncation, channel bandwidth/subcarrier treatment, array orientation,
invalid-user policy, exact sample count/split indices and normalization are not
recoverable from the paper. Stage 3 implements the disclosed baseline choices
above, not claims of recovered settings. Legacy download availability and actual
file metadata/reader compatibility remain unresolved until the archive is obtained.
Convolution details, Transformer/gate expansion ratios, normalization/residual
interpretation and optimizer options remain open for their later approved stages.

## Stage 4 mathematical decisions and source follow-up

| ID | Decision | Classification | Reason / limitation |
|---|---|---|---|
| S4-01 | Transcribe Eqs. (1)-(6) from original PDF p. 9437, including the undefined printed l_u | Paper expression plus unresolved notation | Do not silently change lowercase l_u to L_u. Reference Eq. (1) helper requires an explicit cluster normalizer. |
| S4-02 | Small artificial vectors/channels only for deterministic mathematical tests | Explicit user authorization | Every fixture and saved math report is labeled; no fixture is a DeepMIMO sample, dataset substitute, or accuracy result. |
| S4-03 | Reuse Stage 3 codebook/amplitude/power/pooling helpers; preserve all 20 approved code cells | Explicit user instruction | Arbitrary-angle Eq. (2) and reference Eq. (1)/(3)/index wrappers supply missing mathematical interfaces; existing production helpers are not redefined. |
| S4-04 | Test Hermitian products, unit norms, matched-gain bound, exact ties and 1/0-based indices | Mathematical derivations and local verification | Known values independently detect transpose, phase-sign and indexing errors. No production correction was found necessary under the declared convention. |
| S4-05 | Relate native azimuth/zenith to paper angle through mu_y=sin(theta)*sin(psi), phi_eff=arcsin(mu_y) | Explanatory coordinate derivation | Pinned native horizontal-y steering agrees locally on deterministic vectors. This does not certify real-ray files, global orientation choices or other rotations. |
| S4-06 | Keep undefined notation, numerical angular span, SNR and physical dataset equivalence separate | Unresolved author settings / implementation assumptions | Mathematical consistency does not recover unreported experimental parameters or validate Figure 8 reproduction. |
| S4-07 | Investigate only official exact-scenario access methods; retain conditional Stage 3 source issue | Explicit user instruction | Both legacy Dropbox links show temporarily disabled. Official API rejects O1_28B.zip with HTTP 403, Scenario not approved for download. No bypass attempted. |
| S4-08 | Treat official v4 o1b_28 listing as an unadopted distribution candidate | Official metadata, equivalence unverified | API returns a redirect, but file-prefix transfer failed. No complete archive was obtained or installed; legacy ray/user equivalence and any adapter migration need separate verification/approval. |
| S4-09 | Defer Stage 5 pending explicit approval; keep Kaggle execution until complete implementation | Explicit user workflow | Ten Stage 4 cells and invalid-input guards executed locally; real-data, PyTorch/GPU and training checks remain pending. |
| S4-10 | Repair Markdown equation escaping and provide six labeled MathJax display blocks | Documentation-only correction | An earlier Stage 3 math explanation contained corrupted escape characters. Its intended formulas were restored; all approved Stage 2/3 code cells and mathematical conventions remain unchanged. |

Equation (1)'s fixture-specific l_u=L_u=2 choice is never applied to the Stage 3
DeepMIMO ray gains. Those relative gains already carry propagation attenuation,
so no extra cluster/path-loss normalization was added to approved dataset code.

Source investigation is recorded in `dataset_availability_investigation.json`
and appended to `dataset_source_manifest.json`. No source-maintainer message
or issue has been sent. Restored exact legacy access remains unresolved.

## Sources and disclosure

AI assistance was used for paper analysis, environment-cell authoring,
configuration design, dataset-adapter and preprocessing authoring, communication
equation explanations and deterministic mathematical unit tests,
troubleshooting documentation, and local verification.
The assistant consulted official DeepMIMO packaging/API metadata and migration
documentation, official PyTorch reproducibility guidance, and Kaggle's image
repository. The pinned DeepMIMO wheel's metadata and import surface were
inspected for package compatibility. In Stage 3, the pinned dependency's legacy
reader, channel-construction routine and constants were inspected to establish
record layouts, zero-based row selection, power conversion, phase signs,
antenna-axis mapping, LOS encoding and tensor dimensions. This is the dataset generator dependency,
not Wang et al.'s beam-prediction implementation. No code from the latter was
consulted or copied.

- https://pypi.org/project/DeepMIMOv3/0.2.9/
- https://github.com/DeepMIMO/DeepMIMO-python/blob/master/setup.py
- https://www.deepmimo.net/docs/tutorials/8_migration_guide.html
- https://docs.pytorch.org/docs/stable/notes/randomness.html
- https://github.com/Kaggle/docker-python
- https://www.deepmimo.net/api/scenarios
- https://www.deepmimo.net/scenarios/o1-blockage-scenario/
- https://www.deepmimo.net/docs/api/database.html
- https://github.com/DeepMIMO/DeepMIMO/blob/main/deepmimo/api/download.py
- https://www.deepmimo.net/scenarios/v4/o1b_28

Research sources checked 2026-12-09. Actual assistant-executed checks are in
`stage2_local_verification.json`, `stage3_local_verification.json` and
`stage4_local_verification.json`. Kaggle CUDA execution must be performed by the
user after all implementation stages are complete. Future project stages must
append decisions and retain this notebook. Final packaging does not by itself
establish successful GPU execution, training, or Figure 8 reproduction.


## Runtime fix RTF-01 - dependency failure and early diagnostics

User-run NumPy2.4.6 is outside the approved package's declared bound. The bound
remains unchanged. The saved inventory has CPU-only Torch/no GPU; compatible
runtime and GPU selection must be verified before proceeding. The error logger
previously assumed persistent storage existed; it now works before initialization
and preserves the primary exception even if every log destination fails. Only
that logger function changed. Six artificial regression check groups passed;
actual compatible Colab execution is pending. See runtime_logging_fix_verification.json
and the preserved runtime_failure_evidence.json. No automated dependency downgrade,
scientific change or architecture change was made.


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

## V2-B01: approved tail rebalancing and validation pilot (2026-12-12)

The user approved the proposed controlled V2 change after review of actual BN,
input-information and short-minibatch sensitivity diagnostics. For the fixed
341794-example training split, preserve nominal batch size 32, all examples,
shuffled order and update count, while repartitioning only the final 32+2
examples into 17+17. The general rule rebalances the final two batches when
the last remainder is below half the nominal batch size. This rule is our
implementation decision and is not reported in the paper.

The approved pilot is CNN/Transformer/JCT, one paired seed 42, 30 epochs each
from scratch, with the original saved split and initialization policy. Loss,
SGD/lr/momentum/decay/scheduler, models, channel generation, physical labels and
preprocessing are unchanged. No test Dataset/loader is constructed or evaluated.
The V1 main/tag and artifacts remain fixed. A V2 appendix and distinct runtime,
protocol/configuration, result and checkpoint paths prevent overwriting V1.

Batch-size and maximum gradient-norm records are observational. No clipping,
adaptive optimizer, early stopping, positional encoding or architectural change
is introduced. Original training/checkpoint code is reused from frozen V1, with
one reporting-only insertion in the fit routine. Current-runtime checks and
disposable real-data smoke are required before the explicit pilot launch.

Local CPU fixtures verify exact interruption/resume and monitoring equivalence.
Six disposable actual-data SGD steps occur per smoke-verification invocation;
no research epochs or test metrics have run locally. Local CPU initial hashes
differ from saved Colab hashes for an undetermined reason. Actual GPU preparation
requires exact V1 seed-42 initial hashes; this is pending Colab, not claimed passed.
See `v2/local_verification.json` and `v2/README.md` for evidence and limits.
