# DeepMIMO 4.0.5 / o1b_28 migration verification

The approved Stage 2/3 migration is implemented in the existing
`reproduce_figure8.ipynb`. Complete official scenario acquisition, real-data
preparation and Kaggle execution remain pending. No experimental dataset,
statistics, training output or Figure 8 accuracy has been fabricated.

## Completed changes

Stage 2 now inventories the untouched runtime before installing the pinned
DeepMIMO wheel. It checks Python and declared prerequisite bounds, uses
`--no-deps`, verifies public API imports, and retains existing PyTorch/CUDA.
Incompatible NumPy or missing prerequisites cause a clear stop without a guessed
dependency repair. Optional offline wheel installation remains configurable.

Stage 3 now uses public `dm.download`, `dm.load`, `ChannelParameters` and
`Dataset.compute_channels`. It can reuse an explicit or discovered complete
official `o1b_28` folder. Fresh downloads use isolated writable staging; failed
downloads, HTTP429, missing/empty files and corrupt-load errors stop without
automatic retry, overwrite or scene substitution. Logs redact signed URLs.
Transfer/extraction staging and scenario storage use separate directories to
avoid a same-path move in the released 4.0.5 downloader. Its public download and
extraction flow was tested with a tiny archive and mocked HTTP responses only.

Downloaded metadata must identify `TX_3` with original ID 3; the actual position
must match the official BS3 expectation. The catalog lists current set 2 for
TX_3 and set 3 for TX_1. The code resolves the mapping from actual metadata
instead of equating an index with a physical BS number.

User rows are derived from actual x/y lattice coordinates, with paper rows
1–2751 converted to y rows 0–2750. The mapper verifies expected axis counts,
0.2 m spacing, user height and unique positions. It handles reordered and
active-only storage without inventing absent users. Storage indices and
original grid IDs are saved separately. Catalog counts are expectations only.

Every channel-generation parameter is explicit. The implementation retains the
approved narrowband coherent sum, full-field isotropic arrays, y-axis ULA,
static t=0, configurable rotations, all available rays unless capped, and
documented TD API bookkeeping. Actual-ray checks verify the complex convention
before preprocessing, using users with valid rays. NaN padding is validated
separately from invalid genuine rays. Beam labels use clean Hermitian gains;
64 physical measurements are averaged to 16 Branch 1 features.

The verified codebook, beam-amplitude, measurement, pooling, normalization,
split, plotting and DataLoader helpers are unchanged. Existing Stage 4 cells
are also unchanged; their historical legacy-source notes are superseded by this
migration and their optional legacy-native comparison can skip. No new Stage 4
or Stage 5 development was performed.

Updated files include the notebook, requirements, environment and dataset JSON
configs, README, implementation assumptions, AI decision ledger, source manifest
and access-investigation record. Historical verification reports remain intact.

## Locally executed checks

Eleven check groups passed. Exact evidence and the current notebook hash are in
`migration_local_verification.json`; the repeatable check script is
`tmp/migration405/verify_migration.py`.

| Check | Observed result |
|---|---|
| Notebook v4.5 schema, unique IDs and compilation of all 30 code cells | PASS |
| Stage 2/3 purpose, expected-output, verification and troubleshooting Markdown; no stored outputs | PASS |
| Preserved helper and existing Stage 4 cell comparison against pre-migration snapshot | PASS |
| Embedded environment/dataset defaults match external JSON | PASS |
| Unsupported scenario, TD setting and split guards | PASS |
| Official 4.0.5 API signatures and complete explicit ChannelParameters | PASS |
| Installer rejects mocked NumPy 2.3 before any pip call | PASS |
| Current native y-axis steering versus unchanged codebook, unit norms and Hermitian products | PASS |
| Received powers, matched-beam labels, 0/1-based indices and average-pooling arithmetic | PASS |
| Row fixtures: ordered/reordered/active-only mapping, malformed lattice and duplicate rejection | PASS |
| Metadata fixtures: physical BS3→set2; wrong name/original ID/frequency rejection | PASS |
| Mocked HTTP429, URL redaction, no automatic retry, incomplete-copy rejection and local-copy reuse | PASS |
| Real public downloader/extractor with mocked HTTP ZIP and separate transfer/scenario directories | PASS |
| Official public trim/compute_channels on tiny artificial mathematical links | PASS |
| Complex TD dimensions, padded/no-path zeros, nonzero rotations, independent channel/gain checks | PASS |
| Seeded split replay, overlap rejection, frozen train-fitted scaling and split-file roundtrip | PASS |

Fixtures were limited to arithmetic vectors, small coordinate/metadata objects,
mocked downloader behavior and three artificial links for mathematical tests.
They were not used for model training, sample-distribution plots or a replacement
DeepMIMO dataset. Unit-test files were isolated and temporary. No actual-data
completion manifest was generated.

## Local environment limitations

The local interpreter is Python 3.15.2 with NumPy 2.5.4 and SciPy 1.18.1.
PyTorch and a usable pip installation are unavailable here. The exact official
4.0.5 wheel and pure-Python import dependencies were extracted into an isolated
workspace validation directory; no globally installed package was changed.
The wheel SHA-256 matches PyPI metadata:
`4470cd17654eccfe8ec837e987ee89ad516ee94acfd7a86ee6066738df12e035`.

Local NumPy is outside the package's declared `<2.3` range. Passing source/API
and mathematical fixture checks in this environment does **not** certify a
supported installation, performance or Kaggle compatibility. The notebook's
dependency guard will reject this local NumPy version. Full Stage 2 execution
and PyTorch/GPU/DataLoader checks could not be performed locally.

## Pending actual-scenario and Kaggle checks

1. Obtain a complete official o1b_28 archive/extraction. Earlier official access
   probes received download metadata followed by connection reset, then HTTP429
   daily-limit refusal. No repeated live download probe was performed during
   this migration.
2. Confirm real params.json frequency, original/current TX/RX IDs, BS position,
   scene metadata and actual matrix availability/encoding. Fixture checks do
   not verify the real archive.
3. Verify real user-grid coverage/order, row mapping, path masks and LOS coding;
   then run native/reference channel, beam-gain and label audits on actual rays.
4. Generate and inspect real sample counts, splits, distributions and plots.
   No particular retained sample count or LOS fraction is promised.
5. Execute Stage 2/3 on a compatible Kaggle image, including declared dependency
   checks, PyTorch CUDA/autograd checks, DataLoaders, reproducibility, actual
   CPU RAM/disk use and generation time. Source loading is not bounded by the
   channel chunk-size budget.
6. After all implementation stages are approved and completed, execute the
   complete notebook end to end in Kaggle. Train models and compare with Figure 8
   only in their later approved stages.

The current catalog names the same O1 Blockage 28 GHz scene, release v4.0.0a2.
That does not prove numerical equality with legacy O1_28B. No official archive
digest or paired legacy/current data comparison is available. Runtime hashes
record the consumed files without making an equality/authentication claim.

Further communication-mathematics work awaits explicit approval.
