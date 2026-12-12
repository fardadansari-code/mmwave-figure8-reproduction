# Run V2-D1 in the existing connected Colab session

This is a diagnostic, not a training or Figure 8 reproduction run. Keep the
current kernel and add **one code cell below the existing notebook**. You do not
need to rerun Stages1?8, reconnect, generate data, or alter C8CFG. Keeping
mode="plot" and allow_training=False is appropriate. The helper never calls
an optimizer or the experiment runner.

The cell downloads only our reviewed helper, pinned to an exact commit and
SHA-256, and executes it after verification. It reuses the original model
factory, Dataset, evaluator and saved fixed split already loaded in your kernel.

```python
# V2-D1: validation-only BatchNorm diagnostic; no retraining.
import hashlib
import urllib.request

V2_HELPER_URL = 'https://raw.githubusercontent.com/fardadansari-code/mmwave-figure8-reproduction/f28ce950a3305ac37da112d7f64b02f42ee681c5/diagnostics/batchnorm_audit.py'
V2_EXPECTED_SHA256 = 'c9ca3a2b08b1ceda3c2ab6074a42fc3cf214bf8a80bfcbefefa41752c481c4d9'
with urllib.request.urlopen(V2_HELPER_URL, timeout=30) as response:
    V2_HELPER_SOURCE = response.read()
if hashlib.sha256(V2_HELPER_SOURCE).hexdigest() != V2_EXPECTED_SHA256:
    raise RuntimeError("Diagnostic helper checksum mismatch; nothing executed.")
V2_HELPER = {}
exec(compile(V2_HELPER_SOURCE, V2_HELPER_URL, "exec"), V2_HELPER)
V2_BN_REPORT = V2_HELPER["run_v2_bn_audit"](globals())
```

Expected actual output: fifteen progress lines comparing each original frozen
validation score with a temporary train-only-BN diagnostic, then the diagnostic
summary and a JSON report path under:

```text
MyDrive/mmwave_figure8/diagnostics/v2_bn_audit_<timestamp>_<id>/
```

The JSON and CSV are new diagnostic files, not replacements for any V1 result.
The existing checkpoints, data, labels, splits and model weights are protected
by checks and remain unchanged. Only training activations set temporary-clone
BN buffers; no test loader or test metric is created. Results may improve,
remain similar, or decline. The real outcome is not prefilled.

If the helper reports missing globals, stale/mismatched fingerprints, a baseline
accuracy mismatch, missing files or any other error, stop and share the traceback.
Do not repair it by disabling checks, changing models or starting training.
The baseline comparison permits at most0.001 accuracy fraction (0.1pp) numerical
difference; this is configurable and is not an accuracy target.

After completion, share the three-model summary and the report path. The
connected Drive tools can read the report; no need to paste every progress line.
We will review the evidence before approving any significant scientific or
training change. Recalibrated values are diagnostic observations, never claimed
as paper-reported methodology or silently substituted into Figure8 curves.
