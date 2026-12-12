# Run V2-D1 in a fresh or existing Colab kernel

This revised cell replaces the first helper, which depended on V1 globals.
It now works after a kernel reset or in a new notebook: only installed PyTorch,
NumPy and access to the original saved Google Drive artifacts are required.
No DeepMIMO installation or Stages1?8 rerun is needed.

Add one cell below your existing notebook, or replace the failed diagnostic
cell. Run it and complete the ordinary Drive mount authorization if prompted.
You do not need to set C8CFG or enable training.

```python
# V2-D1 replacement: also works in a fresh Colab kernel.
from google.colab import drive
drive.mount("/content/drive")

import hashlib
import urllib.request
V2_HELPER_URL = 'https://raw.githubusercontent.com/fardadansari-code/mmwave-figure8-reproduction/4153c3c68e1f14cf3ed43ac3e8932809a820bf05/diagnostics/batchnorm_audit.py'
V2_EXPECTED_SHA256 = 'e2ac2d7b0770b43d4e5a0e19b5275e609f3b5426ba52fd40a82705f5e500f508'
with urllib.request.urlopen(V2_HELPER_URL, timeout=60) as response:
    V2_HELPER_SOURCE = response.read()
if hashlib.sha256(V2_HELPER_SOURCE).hexdigest() != V2_EXPECTED_SHA256:
    raise RuntimeError("Diagnostic checksum mismatch; nothing executed.")
V2_HELPER = {}
exec(compile(V2_HELPER_SOURCE, V2_HELPER_URL, "exec"), V2_HELPER)
V2_BN_REPORT = V2_HELPER["run_v2_bn_audit"](
    drive_root="/content/drive/MyDrive/mmwave_figure8"
)
```

The helper verifies and reconstructs only the original V1 inference definitions
from immutable source. It never executes notebook cells, pip installation,
channel generation or training entry points. It loads the saved complete
experiment manifest and restores only inputs.npy, labels.npy and split_indices.npz
from the original prepared ZIP if no valid cache remains. Selected member sizes,
CRC and SHA-256 values are checked; the full 0.92GB ZIP is not rehashed. The
original scenario archive is not read or downloaded.

The diagnostic reproduces all15 frozen epoch30 validation scores before
comparing temporary models with training-only BN moments. No optimizer,
trainable-weight update, test evaluation or checkpoint overwrite occurs. The
same saved split and approved model architecture are used. Full-precision math
flags match V1 during the call and are restored afterward.

Expected progress (not prefilled results): definitions restored, any needed
three-file cache recovery, fifteen original-versus-diagnostic comparison lines,
then a summary and a new report directory under:

```text
MyDrive/mmwave_figure8/diagnostics/v2_bn_audit_<timestamp>_<id>/
```

Stop on any error and share the traceback. Missing or changed manifests,
checksums, source definitions or baseline accuracy stop the diagnostic; never
disable checks or substitute another dataset. Default path arguments and
batch/tolerance settings are configurable on the public function. Baseline
accuracy tolerance is0.001 fraction (0.1pp), not an accuracy target.

Share the final three-model summary/report path. This is a diagnostic, not a
reproduction result or an approved scientific correction. It may improve,
leave unchanged or reduce validation accuracy. Local component/fixture tests
passed; actual-data validation/recalibration still requires Colab execution.
