# V2-D1 result: BatchNorm recalibration does not explain the main gap

The user executed the pinned fresh-kernel diagnostic on actual V1 inputs and
checkpoints in Colab. The complete JSON/CSV was fetched from the verified private
Drive report folder and is preserved here byte-for-byte with provenance.

| Model | Original epoch30 validation mean | Train-only BN diagnostic mean | Change (pp) |
|---|---:|---:|---:|
| cnn | 57.978% | 58.023% | +0.045 |
| transformer | 59.204% | 59.118% | -0.086 |
| jct | 58.030% | 58.427% | +0.398 |

All15 original checkpoint validation scores exactly match the saved V1 history
at full precision. Data/model/split recovery and the frozen evaluator therefore
reproduce this baseline. No optimizer, trainable-weight update, test metric or
source-file overwrite occurred. Mean BN errors were small (maximum per-channel
mean error across models/seeds below0.027 training standard deviations).

The changes above are far smaller than the roughly 12.5-19.2 pp published-figure
gaps, and do not consistently improve the three architectures. Recalibration
is not adopted as a reproduction fix. This weakens the inference-statistics
hypothesis at the saved final checkpoints. It does not rule out effects at
unretained earlier checkpoints, nor prove the cause of their accuracy drops.

The remaining work separates two questions: episodic optimization instability
in Transformer/JCT, and the broader learning/accuracy gap also seen for CNN.
Next bounded checks should inspect saved-input information and short-minibatch
sensitivity on temporary model copies. They must remain clearly diagnostic,
use only training/validation data, and never replace the original V1 curves.
Scientific/architectural changes still require review before adoption.

The original archive exceeds the connector's 256 MiB limit. A smaller private
ZIP of the three cached input/split files was supplied and verified byte-for-byte
against V1 for local CPU diagnostics. Raw arrays remain outside Git; only reports
and code are versioned. No raw-input public sharing or different scenario is
introduced. Follow-up results are in `DIAGNOSIS_FINDINGS.md`.
