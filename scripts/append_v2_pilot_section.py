"""Append approved V2 cells without editing any existing notebook cell.

The four runtime cells fetch our reviewed modules at an immutable commit and
verify all hashes before import. Scientific definitions come from frozen V1.
This builder performs no notebook execution or training.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

COMMIT = 'be23df0567268fcb39098d53b5587f198bdfdef0'
MANIFEST_SHA = '2b8eb9e15f7f98d3924d3e9b08644091f3bfdbaaee219cb599f7426c0bc0e20b'

SETUP = '''# V2.1 - Restore the approved runtime and original saved inputs. No training.
import hashlib, importlib, json, os, sys, time, urllib.request
from pathlib import Path
from google.colab import drive

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
drive.mount("/content/drive")
V2_RUNTIME_COMMIT = "__COMMIT__"
V2_MANIFEST_SHA256 = "__MANIFEST_SHA__"
V2_RUNTIME_ROOT = Path("/content/figure8/v2_runtime") / V2_MANIFEST_SHA256[:16]
V2_RUNTIME_ROOT.mkdir(parents=True, exist_ok=True)
_v2_base = "https://raw.githubusercontent.com/fardadansari-code/mmwave-figure8-reproduction/" + V2_RUNTIME_COMMIT + "/"

def _v2_verified_file(relative, expected):
    target = V2_RUNTIME_ROOT / relative
    if target.is_file():
        payload = target.read_bytes()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise RuntimeError("Cached V2 file changed; choose a new V2_RUNTIME_ROOT: " + relative)
        return payload
    for attempt in range(3):
        try:
            with urllib.request.urlopen(_v2_base + relative, timeout=45) as response:
                payload = response.read(2 * 1024**2 + 1)
            break
        except (OSError, TimeoutError):
            if attempt == 2:
                raise RuntimeError("Cannot download pinned V2 runtime. Check Colab internet and rerun V2.1.") from None
            time.sleep(2 ** attempt)
    if len(payload) > 2 * 1024**2 or hashlib.sha256(payload).hexdigest() != expected:
        raise RuntimeError("V2 runtime checksum mismatch: " + relative)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)
    return payload

_v2_manifest = json.loads(_v2_verified_file("v2/runtime_manifest.json", V2_MANIFEST_SHA256))
_v2_names = {"v2/__init__.py", "v2/pilot.py", "v2/sampler.py", "v2/pilot_config.json", "diagnostics/batchnorm_audit.py"}
if set(_v2_manifest["files"]) != _v2_names:
    raise RuntimeError("Unexpected files in pinned V2 manifest")
for _name, _digest in _v2_manifest["files"].items():
    _v2_verified_file(_name, _digest)
if "v2" in sys.modules and Path(sys.modules["v2"].__file__).resolve() != (V2_RUNTIME_ROOT / "v2/__init__.py").resolve():
    raise RuntimeError("Another V2 package is already loaded. Restart the kernel and run V2.1 first.")
sys.path.insert(0, str(V2_RUNTIME_ROOT))
importlib.invalidate_caches()
from v2 import pilot as V2PILOT

V2CFG = V2PILOT.default_config()
# Configurable locations. Keep the same values when resuming this experiment.
V2CFG["drive_root"] = "/content/drive/MyDrive/mmwave_figure8"
V2CFG["cache_root"] = "/content/figure8/v2_diagnostic_cache"
V2CFG["prepared_run_dir"] = None  # Optional existing folder containing the three original arrays.
V2CFG["run_label"] = "pilot_seed42"
V2CFG["device_index"] = 0
V2_CONTEXT = V2PILOT.prepare_pilot(V2CFG)
'''.replace('__COMMIT__', COMMIT).replace('__MANIFEST_SHA__', MANIFEST_SHA)


def md(cid, source):
    return {'cell_type': 'markdown', 'id': cid, 'metadata': {}, 'source': source.strip().splitlines(keepends=True)}


def code(cid, source):
    ast.parse(source)
    return {'cell_type': 'code', 'id': cid, 'metadata': {}, 'execution_count': None,
            'outputs': [], 'source': source.strip().splitlines(keepends=True)}


def additions():
    banner = md('v2-pilot-start-here', '''# V2 pilot: start here

**Approved 2026-12-12:** one seed **42**, three architectures, **30 epochs each**.
Run only **V2.1 through V2.4 at the end of this notebook** for this new pilot.
Do not use Run all or change the earlier `C8CFG` controls for this route.
All original cells and their historical V1 outputs are preserved. Earlier
implementation-status text belongs to that archived workflow.

The approved scientific change is only final-minibatch rebalancing: **32+2 becomes
17+17**. Data, labels, splits, normalization, architectures, initialization policy,
SGD, learning rate and loss remain those of V1. Test evaluation is disabled.
This is a diagnostic pilot, not a five-seed reproduction or a reproduction-success claim.
''')
    cells = [md('v2-pilot-setup-explanation', r'''# V2 - Single-seed validation pilot

## V2.1 - Mount Drive and prepare the verified pilot

**Purpose:** recover the original saved inputs, labels and split in a fresh or
existing Colab GPU kernel. The pinned runtime consists of our own reviewed modules;
SHA-256 checks precede import. Frozen V1 definitions are reused without executing
old notebook cells. No package installation, source-scenario download or channel
generation occurs. The current runtime uses PyTorch and NumPy; DeepMIMO is not
needed again for this already-generated dataset.

**Approved mathematical change:** for $N=341794$ and nominal $b=32$, the original
remainder is $N\bmod b=2$. Only the last $32+2=34$ ordered examples are repartitioned
as $17+17$. Coverage, order and $\lceil N/b\rceil=10682$ updates are preserved.
All earlier batches stay at 32. The rule is our approved implementation decision,
not a setting reported by the paper. It applies identically to all architectures.

**Expected output:** `PREPARED_NO_TRAINING`, the plan `[cnn, transformer, jct]`,
seed `[42]`, 30 epochs, hardware details, new V2 result/checkpoint paths and
`test_evaluation: DISABLED`. No numerical accuracy output is expected here.

**Verification:** exact hashes of original arrays and saved V1 verification
records, fixed split identity, architecture/configuration equality, and untrained
initial-state comparison with V1 seed 42. Existing verified local arrays are reused;
otherwise only the three required members are restored from the prepared ZIP.
The 18 GB scenario is never restored by these cells.

**Possible errors:** CUDA unavailable -> select a GPU runtime. Missing Drive records
-> verify `drive_root` and mount the original account. Checksum/initialization mismatch
-> stop and share the full V2.1 error; do not bypass the guard or reinstall torch.
HTTP errors -> rerun V2.1 after checking internet. A previously initialized CUDA
kernel may need a restart if deterministic cuBLAS reports a workspace-setting error.
Paths are configurable below; the approved seed/epoch/model plan is deliberately fixed.
'''), code('v2-pilot-setup', SETUP),
        md('v2-pilot-verification-explanation', '''## V2.2 - Verify this runtime and execute disposable smoke checks

**Purpose:** test forward dimensions `(B,1,16) -> (B,64)`, CPU/device agreement,
finite gradients and updates, seed replay, checkpoint restoration and the next
update, identical behavior with gradient monitoring, and exact sampler coverage.
Artificial tensors are used only for unit tests. Then each fresh architecture
executes **two real training batches and two validation batches** as a smoke check.
These six real-data SGD updates are diagnostics; their weights are discarded.

**Expected output:** `V2 verification PASS` and the path to an actual saved JSON
report in Drive `diagnostics/v2_pilot_verification/`. Reported smoke metrics are
actual measurements of those small batches, not full-epoch or research results.

**Verification:** the report must say `PASS_V2_CURRENT_RUNTIME_AND_REAL_DATA_SMOKE`,
all three models must be present, and sampler tail sizes must be `[17,17]`.
No test Dataset or DataLoader is constructed. The launch cell requires this
same current-kernel verification and checks that source/configuration/data remain unchanged.

**Possible errors:** missing `V2_CONTEXT` -> run V2.1 first. Device mismatch,
nonfinite values, failed resume check or sampler mismatch -> stop and share the
V2.2 traceback; do not continue or change mathematical settings to suppress it.
'''), code('v2-pilot-verify', 'V2_VERIFICATION = V2PILOT.verify_pilot(V2_CONTEXT)\n'),
        md('v2-pilot-training-explanation', '''## V2.3 - Train or resume the approved pilot

**Purpose:** train **CNN, then Transformer, then JCT**, one seed **42**, **30 full
epochs per model**, from fresh initializations. No V1 learned checkpoint or smoke
weights are reused. The raw-logit cross-entropy, minibatch mean backward pass,
SGD lr 0.001, momentum 0, weight decay 0 and no scheduler remain unchanged.
The saved train/validation split and paired per-epoch shuffle order remain fixed.

**Explicit launch:** after V2.1 and V2.2 pass, change only `START_V2_PILOT` below
to `True` and run this cell. Its default is `False` to prevent accidental launches.
This route does not use the earlier `C8CFG`, `run_experiments` or Stage 6 launch cell.

**Expected output:** real log lines such as `pilot cnn seed=42 epoch=<n>/30 ...`,
followed sequentially by Transformer and JCT. Completion produces a V2 manifest
with `status: COMPLETE`, `execution_mode: pilot`, and `test_evaluation: DISABLED`.
There are **90 epoch records**, not 450. No invented expected accuracy is supplied.

**Verification:** every epoch must cover 341794 training and 97655 validation
examples, with 10682 updates and final batch sizes `[17,17]`. CSV/checkpoint history
also records maximum gradient L2 norm, actual batch sizes, loss, accuracy, timing
and GPU peaks. These observations do not clip or change gradients.

**Persistence and recovery:** canonical `last.pt` (weights, optimizer, RNG,
history and best state) is saved at every completed epoch to a new V2 Drive path.
`best_validation.pt`, epoch CSVs and summaries are saved separately from V1.
After a disconnect, reconnect with matching GPU/runtime versions, rerun V2.1/V2.2,
and run V2.3 with `True` using the same `run_label`. Finished epochs/models are
not retrained; a partial epoch is replayed from the preceding checkpoint.

**Possible errors:** failed verification -> rerun V2.2 and inspect its report.
Runtime/metadata mismatch on resume -> use the matching runtime; do not edit the
checkpoint. A new `run_label` starts a separate fresh pilot if a fresh run is
deliberately intended. Drive or interrupted-write errors -> retain the original
files and share the traceback. No full five-seed experiment is started automatically.
'''), code('v2-pilot-train', '''START_V2_PILOT = False  # Set True only after V2.1 and V2.2 pass.
if START_V2_PILOT:
    V2_PILOT_RESULT = V2PILOT.run_pilot(V2_CONTEXT, allow_training=True)
else:
    print("V2 pilot is prepared but disabled. Set START_V2_PILOT=True to train/resume.")
'''),
        md('v2-pilot-comparison-explanation', '''## V2.4 - Compare the actual completed pilot with V1 seed 42

**Purpose:** read saved CSVs and compare V2 versus V1 validation trajectories for
the same seed and architectures. No retraining occurs. This is a single-seed
diagnostic comparison; it has no multi-seed confidence interval or held-out test metric.

**Expected output:** before training, a clear pending message. After all three
30-epoch runs complete, a three-panel validation plot and final-epoch comparison
table. PNG (300 DPI), PDF and CSV are saved under Drive `figures/v2_pilot/`.
They have pilot-specific names and never overwrite final Figure 8 exports.

**Verification:** the reader requires all 90 unique model/seed/epoch records,
matching protocol and plan, finite fractional accuracies in `[0,1]`, and a
`COMPLETE` manifest. Missing, duplicate, failed or incomplete runs raise errors.

**Possible errors:** pending -> finish V2.3. Incomplete/failed manifest -> resume
training. Missing V1 CSV -> check the original Drive tree. Share the comparison
after completion so stability and accuracy can be reviewed before further experiments.
Do not run the old Stage 7 five-seed exporter for this single-seed pilot.
'''), code('v2-pilot-compare', 'V2_COMPARISON = V2PILOT.plot_pilot_comparison(V2_CONTEXT)\n')]
    return banner, cells


def update(path):
    path = Path(path)
    before_bytes = path.read_bytes()
    notebook = json.loads(before_bytes)
    banner, cells = additions()
    new_ids = {c['id'] for c in [banner, *cells]}
    if any(c.get('id') in new_ids for c in notebook['cells']):
        raise ValueError('V2 cells already exist; refusing to overwrite existing notebook work')
    old_cells = copy_cells = json.loads(json.dumps(notebook['cells']))
    notebook['cells'] = [banner, *notebook['cells'], *cells]
    current = {c['id']: c for c in notebook['cells']}
    assert all(current[c['id']] == c for c in copy_cells)
    path.write_bytes((json.dumps(notebook, indent=1, ensure_ascii=False) + '\n').encode('utf-8'))
    return {'path': str(path), 'before_sha256': hashlib.sha256(before_bytes).hexdigest(),
            'after_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
            'existing_cells_preserved': len(old_cells), 'new_cells': 1 + len(cells)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('notebooks', nargs='+')
    args = parser.parse_args()
    print(json.dumps([update(p) for p in args.notebooks], indent=2))
