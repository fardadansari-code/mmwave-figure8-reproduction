# mmWave Figure 8 reproduction — version 1.0.0

**V3 extension:** [measured-beam overhead notebook](v3/beam_training_overhead_v3.ipynb)
and [V3 guide](v3/README.md) are on `v3/beam-overhead-study`. It compares CNN,
Transformer and JCT with8/16/32 physical measurements, keeping64 output beams.
The self-contained notebook defaults to verification; training/test are off.
The [actual V3 preliminary10-epoch results](v3/results_archive/README.md) are now
archived (one seed, validation only; full/test study pending). V1/V2 are preserved separately.

**On `v2/figure8-diagnosis`:** the approved one-seed V2 pilot is ready for Colab.
Open [v2/reproduce_figure8.ipynb](v2/reproduce_figure8.ipynb), scroll to **V2 - Single-seed validation pilot**,
and follow V2.1-V2.4. Original cells/outputs are preserved. The new appendix is
disabled until explicitly launched. See [V2 instructions](v2/README.md).
The original byte-identical archive/notebook remain on main and v1.0.0; the V1
verification script applies to that frozen snapshot. V2 research training is pending.

This repository preserves the first completed independent PyTorch experiment
for Figure 8 of **Wang et al., Deep Learning Assisted mmWave Beam Prediction
With Flexible Network Architecture (2025)**. It includes the executed notebook,
the smoke and pilot runs, all 15 full runs, model checkpoints, figures,
configurations, provenance and verification records.

**Execution completed; numerical agreement with the published Figure 8 was not
achieved.** The results and reported JCT advantage must not be described as a
successful reproduction. This is the fixed baseline for later version-two work.

## Measured baseline

CNN, Transformer and JCT; MSN Branch 1 input `(B,1,16)`, 64 logits;
30 epochs; five paired seeds `42–46`; fixed saved 70/20/10 split.
DeepMIMO **4.0.5**, official **o1b_28**, physical BS 3 verified as named
`TX_3` / current set 2 / original ray-tracer ID 6, at
`[235.504,489.504,6.0]` m. Actual stored receiver z coordinates are 2.0 m.
The 1.5 m expectation in the original adapter was corrected before generation.

Epoch-30 **validation** accuracy across five seeds:

| Model | Measured mean | Sample SD (pp) | Paper approximate | Difference (pp) |
|---|---:|---:|---:|---:|
| CNN | 57.98% | 0.81 | 70.5% | -12.52 |
| Transformer | 59.20% | 4.07 | 72.2% | -13.00 |
| JCT | 58.03% | 4.29 | 77.2% | -19.17 |

Published entries are approximate visual readings, with about ±0.2 pp reading
tolerance; the paper does not clearly identify Figure 8's evaluation split.
Current/legacy scenario numerical equivalence is unverified. The comparison is
descriptive and these limitations remain unresolved.

![Measured version-one validation curves](drive_artifacts/figures/stage7/figure8_v1_8c1051061b4d_c919a9cd261f/figure8_reproduced.png)

[Full-precision comparison CSV](drive_artifacts/figures/stage7/figure8_v1_8c1051061b4d_c919a9cd261f/figure8_comparison.csv) ·
[Epoch statistics and 95% intervals](drive_artifacts/figures/stage7/figure8_v1_8c1051061b4d_c919a9cd261f/figure8_epoch_statistics.csv) ·
[Final held-out test statistics](drive_artifacts/figures/stage7/figure8_v1_8c1051061b4d_c919a9cd261f/diagnostic_final_test_statistics.csv) ·
[Figure PDF](drive_artifacts/figures/stage7/figure8_v1_8c1051061b4d_c919a9cd261f/figure8_reproduced.pdf)

## What is preserved

- `reproduce_figure8.ipynb`: byte-identical executed notebook, including outputs;
  archiving did not rerun cells or change scientific implementation.
- `drive_artifacts/`: all **268 smaller files** copied from the project Drive
  tree: results, 42 checkpoints including smoke/pilot, figures, configurations,
  original reports and failure-history records.
- `provenance/`: complete 270-file source inventory, copied-file SHA-256 values,
  saved hashes/locations for two external ZIPs, baseline and verification report.
- Root configuration files, assumptions, AI-assisted decisions and guides.
- `documentation/history/`: pre-execution README/package manifest retained as
  historical records. Earlier stage reports contain historical pending-check
  statements; actual Colab reports in `drive_artifacts/reports/` supersede them.

### Large archives remain in private Google Drive

The **17,982,021,016-byte original scenario archive** and
**920,926,267-byte prepared-dataset archive** are **not Git blobs or release
asset copies**. They remain at their original Drive locations. Both are listed
in [external_archives.json](provenance/external_archives.json), with canonical
Drive URLs and SHA-256 values from the saved runtime archive indexes.
Their sizes match the Drive listing, but their bytes were not independently
downloaded/rehashed during this repository snapshot. The repository therefore
preserves these two archives **by reference**, not as a second standalone backup.
Keep the original Drive files; a repository clone alone does not contain them.

GitHub blocks ordinary Git files above 100 MiB. The source archive also exceeds
the 2 GiB release-asset limit. No Git LFS storage/billing was enabled. See
[GitHub file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)
and [release limits](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases).

With the original Google Drive mounted, verify a prepared archive with:

```bash
python scripts/verify_external_archives.py --only prepared
```

Use `--only all` to stream-check both files (the scenario is about 18 GB).
Use `--copy-to /your/backup/folder` to make a verified additional copy without
changing the source. Verification reads actual bytes; no downloads or extraction
occur implicitly.

## Inspect or regenerate figures without training

The saved PNG/PDF/CSVs can be opened directly. To regenerate them in the notebook:

1. Open the notebook in Google Colab and mount the original Drive account.
2. In the first `C8CFG` cell set `execution.mode="plot"` and
   `execution.allow_training=False`.
3. Set `paths.plot_results_dir` to the saved Drive result directory:

```text
/content/drive/MyDrive/mmwave_figure8/results/stage6/figure8_v1/8c1051061b4deafb909210f6edd439ec76774235fac4c75990d46114a83ae9e8/full/c919a9cd261f
```

4. Run from the beginning through Stage 7, skipping the temporary troubleshooting
   cells retained in the executed snapshot. The temporary receiver-height
   diagnostic refers to a source variable that is deliberately deleted after a
   successful load; these troubleshooting cells are not project pipeline steps.
5. In the same still-connected kernel, the necessary definitions already exist:
   rerun the first control cell after changing mode, then Stage 7 directly.
6. Stage 7 verifies source files and all planned complete runs, then exports
   validation means, sample SD and pointwise Student-t 95% CIs. Existing matching
   exports are verified and reused. No training or data generation occurs in plot
   mode. A GPU is not needed solely to inspect the exported files.

The repository also contains the full-result copy at `drive_artifacts/results/stage6/figure8_v1/8c1051061b4deafb909210f6edd439ec76774235fac4c75990d46114a83ae9e8/full/c919a9cd261f`. To plot
that copy in Colab, use its actual mounted/cloned absolute path instead.

## Integrity and version-two workflow

Run `python scripts/verify_v1_snapshot.py` to check the repository-file hashes,
notebook identity and saved full-result/export evidence without loading models
or rerunning training. See [V1_VERIFICATION.md](V1_VERIFICATION.md).

On Windows, preserve the original deep artifact paths by enabling long paths
inside the checkout with `git config core.longpaths true`, or clone to a short
local directory. The archival checkout uses that local Git setting.

The intended frozen tag is **v1.0.0**, with release title **Version 1 — first
completed experiment baseline**. Publication is reported only after GitHub
readback confirms it. Version two must start on a separate branch/new experiment
tag, retain the original five-seed outcomes and document all changes. Do not
change curves, labels or checkpoints to make them resemble the paper.

No version-two scientific or architectural change has been implemented in this
snapshot. Open questions are listed in [V2_RESEARCH_NOTES.md](V2_RESEARCH_NOTES.md).

## Attribution and disclosure

This is an independent implementation, not the original authors' code. Official
DeepMIMO dependency source was consulted for API/convention compatibility; the
scope is recorded in `ai_assisted_decisions.json`. AI-assisted development and
runtime corrections are documented in that ledger and the assumptions file.
The supplied copyrighted PDF, original authors' implementation, temporary signed
download tickets and dependency vendor directories are not redistributed here.
External datasets remain subject to their original terms. No new open-source
license has been selected for this private research archive.
