# V3 local verification report

Date:2026-12-13. Software implementation complete; real experiments pending.

Executed in an isolated CPU runtime: Python3.13.16, NumPy2.2.6, PyTorch2.11.0+cpu, SciPy1.16.3, Matplotlib3.10.0.

| Budget | Model | Trainable parameters | Declared matrix MACs/sample |
|---:|---|---:|---:|
| 8 | cnn | 896 | 1728 |
| 8 | transformer | 1144 | 2752 |
| 8 | jct | 1434 | 3600 |
| 16 | cnn | 896 | 2944 |
| 16 | transformer | 1144 | 5504 |
| 16 | jct | 1434 | 7120 |
| 32 | cnn | 896 | 5376 |
| 32 | transformer | 1144 | 12544 |
| 32 | jct | 1434 | 15696 |

MACs were independently cross-checked with actual Conv/Linear hooks plus the two attention matrix products. Nonlinear/normalization/pooling/fusion operations are excluded;2 FLOPs/MAC is not a complete hardware FLOP count.

Passed: measured-only invariance and no hidden-max normalization; nested indices; zero-vector retention; global labels; split guards; analytical CE/gradients/metrics; all9 forward/gradient/update cases; paired budget initialization; adaptive gate; attention reference; confidence intervals and malformed-record rejection; all9 interrupted/resumed artificial fits; completed best-checkpoint byte preservation; temporary artificial CSV/PNG/PDF rendering.

All three M16 network computations exactly match our frozen V1 on artificial inputs. This does not equate V3 selected16 measurements with V1 pooled64 measurements.

All 18 notebook code cells executed in explicit CPU unit mode. Delivered notebook has empty outputs. Drive/raw data are not loaded in this mode, research launch stays off, and no held-out test is used.

Pending: original64-power archive restoration, actual row/label/data checks, actual V3 zero-measurement/LOS/label distributions, Colab GPU checks, real smoke/pilot/full training, final test and hypothesis evaluation. No real V3 accuracy, curve or timing is asserted.

Raw source is unavailable locally; the notebook raises on missing/changed originals and rejects the prior pooled-input cache. Small artificial fixtures are unit tests only, not a substitute dataset.

Runtime reports and provenance: local_verification.json, notebook_verification.json, VERIFICATION_REPORT.json and dataset_provenance.json. V1/V2 source and artifacts remain unchanged; only this V3 folder and an index link are added.
