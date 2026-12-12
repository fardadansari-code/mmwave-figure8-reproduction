# Version-one preservation verification

Checked locally on 2026-12-12 after downloading the project's Drive artifacts.
This audit did not execute notebook cells, load pickle/model files, generate
channels, train networks, rerun tests on Colab, or alter the approved notebook.

- 270 Drive files inventoried across 107 folders; 268 smaller files downloaded,
  compared with listed sizes and fingerprinted using SHA-256.
- All 23 Stage 7 output hashes match the saved export manifest.
- All 50 recorded full-training source hashes match plotting metadata.
- All 15 planned full runs report COMPLETE, with 450 unique epoch records,
  exactly seeds 42–46 and epochs 1–30 for every architecture.
- Epoch-30 means/sample standard deviations recomputed independently from the
  actual saved epoch CSV and match the exported comparison CSV.
- All 30 full-run best/latest checkpoint files are present as opaque bytes.
- The executed notebook is byte-identical to the workspace source; Python
  portions compile statically (IPython magic excluded).
- Both large archives have versioned Drive references and saved runtime checksums;
  their actual bytes were not independently downloaded/rehashed locally.
- The actual 300-DPI validation figure was opened for visual inspection. Its
  expanded axis preserves the measured early and late accuracies and intervals.

These are preservation checks. Earlier Colab mathematical/architecture/training
protocol tests are separately evidenced by their original saved runtime reports.
No success claim follows for numerical reproduction of the published figure.

See `provenance/v1_preservation_verification.json` and
`provenance/drive_artifact_manifest_v1.json` for exact evidence and limitations.
GitHub creation/push/tag/release require separate authenticated readback; a local
archive must not be described as an already published repository.
