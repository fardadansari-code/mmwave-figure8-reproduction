# V3 actual results archive: 10 epochs, seed42

Primary experiment: all three architectures at8/16/32 measured beams, one initialization seed42, ten epochs per model/budget. All9 runs completed, with90 unique epoch records. These are validation results, not held-out test accuracy or multi-seed estimates.

## Primary result at epoch10

| Measured beams | Count reduction vs64 | CNN | Transformer | JCT | Strongest measured beam |
|---:|---:|---:|---:|---:|---:|
| 8 | 87.5% | 26.61% | 29.21% | 29.88% | 6.26% |
| 16 | 75.0% | 48.82% | 47.27% | 49.28% | 22.72% |
| 32 | 50.0% | 51.73% | 54.08% | 54.17% | 46.78% |

Values above are rounded from the original full-precision CSVs; those files are preserved without transcoding. JCT is slightly ahead at epoch10, but the differences against the strongest other neural comparator are only about0.67/0.45/0.09pp. One seed cannot establish robustness or multi-seed SD/CI. Best-intermediate-checkpoint ranking differs at M8: Transformer reaches30.14% versus JCT29.93%. Do not describe final-epoch results as universal JCT superiority.

## Open the files

- [Primary final accuracy figure, PNG300DPI](drive/experiments/v3_overhead_v1/c0cea4eb17e4de962de845ff39ef54ba52885df0da73b40ed99e060b7938a43a/pilot/f0080ade4621/exports/v3_pilot_accuracy_vs_measured_beams_validation.png)
- [Primary final accuracy figure, PDF](drive/experiments/v3_overhead_v1/c0cea4eb17e4de962de845ff39ef54ba52885df0da73b40ed99e060b7938a43a/pilot/f0080ade4621/exports/v3_pilot_accuracy_vs_measured_beams_validation.pdf)
- [All actual epoch metrics](drive/experiments/v3_overhead_v1/c0cea4eb17e4de962de845ff39ef54ba52885df0da73b40ed99e060b7938a43a/pilot/f0080ade4621/all_epoch_metrics.csv)
- [Final-epoch budget statistics](drive/experiments/v3_overhead_v1/c0cea4eb17e4de962de845ff39ef54ba52885df0da73b40ed99e060b7938a43a/pilot/f0080ade4621/exports/budget_statistics_validation.csv)
- [Strongest-measured validation baseline](drive/experiments/v3_overhead_v1/c0cea4eb17e4de962de845ff39ef54ba52885df0da73b40ed99e060b7938a43a/pilot/f0080ade4621/baseline_validation.csv)
- [All primary results, checkpoints and learning-curve exports](drive/experiments/v3_overhead_v1/c0cea4eb17e4de962de845ff39ef54ba52885df0da73b40ed99e060b7938a43a/pilot/f0080ade4621)
- [Executed notebook snapshot](executed_notebook_v3_pilot10.ipynb)
- [Archive verification](archive_verification.json) and [checkpoint verification](checkpoint_verification.json)
- [Copied source-file hashes/Drive provenance](provenance/copied_drive_files.json)
- [Complete Drive inventory](provenance/drive_inventory.json)
- [Input-cache references](provenance/external_input_caches.json)

![Actual10-epoch validation results](drive/experiments/v3_overhead_v1/c0cea4eb17e4de962de845ff39ef54ba52885df0da73b40ed99e060b7938a43a/pilot/f0080ade4621/exports/v3_pilot_accuracy_vs_measured_beams_validation.png)

## What was archived

164 original Drive result/report/configuration files, copied byte-for-byte (4,373,105bytes), plus the exact executed notebook snapshot. The archive includes54 checkpoints across9 smoke,9 three-epoch pilot and9 ten-epoch pilot runs; all phases remain in separate directories. The earlier phases are provenance, not extra independent seeds or additional completed full experiments.

All90 primary records and their sample counts/tail policy, per-job CSVs, original export hashes, cached statistics and54 restricted checkpoint loads were verified. Checkpoint forwards used artificial zero tensors only; local verification did not recompute real-data accuracy or train any model. No held-out test was performed.

The three generated input .npy caches are retained privately in Drive by reference with exact hashes and sizes. They are input material, not result outputs, and were not uploaded to Git. The original prepared-power/scenario archives remain at their original Drive locations. GitHub is not a standalone backup of those input arrays.

## Notebook preservation

The executed notebook is archived byte-for-byte, including outputs and added user control cells. Some control cells arm training; it is an execution record and should not be blindly Run all. The canonical Git notebook remains the original reusable, unexecuted template. The local user-edited working notebook was not overwritten or reset. Its scientific definition cells match the original V3 core.

## Scope and limitations

The user explicitly reduced the plan to one seed/ten epochs because of the reporting deadline. This is a preliminary extension. The planned five-seed/30-epoch study and final held-out evaluation are not complete. No multi-seed confidence intervals, complete reproduction claim or live-radio airtime/energy savings are asserted. Measurement reductions describe counts only. No model/data/optimizer configuration was changed during archiving.

## Verify without training

From a full repository clone, run:

```
python v3/results_archive/verify_archive.py
# Optional, with existing PyTorch:
python v3/results_archive/verify_archive.py --check-checkpoints
```

The default verifier needs only the standard library; optional tensor checks use the existing v3.core model definitions. Both read saved artifacts and do not launch training/test evaluation.
