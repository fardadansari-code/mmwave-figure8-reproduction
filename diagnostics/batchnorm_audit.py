"""Validation-only diagnosis of frozen V1 models; never optimize or write checkpoints."""
import copy
import ast
import csv
import hashlib
import json
import math
import time
import shutil
import urllib.request
import zipfile
from contextlib import contextmanager
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4


V1_COMMIT = '5581ce07e5a229c7000b4674b610f79b2fd1ef55'
V1_NOTEBOOK_SHA256 = '451bc338950e7bd90ecc05db5ade84d7f8bc8b614fee31e6fed70ea24480954b'
V1_PROTOCOL = '8c1051061b4deafb909210f6edd439ec76774235fac4c75990d46114a83ae9e8'
V1_DATASET_ID = '36eb0ef31465a3535cc30989f677e201b61d6ac950cd91d038b7142de102ba6c'
V1_PREPARATION_KEY = '212ee9a87bc85c3fddff6c69fd2308721fa6aa7b62a121b8d6ccf836c7c9b266'
V1_INDEX_SHA256 = '48c9367d05e12756aba783a1a84c0742c2f809de6394b3ccf1c0bbc70d97f06c'
V1_SELECTED_FILES = {
    'inputs.npy': {'bytes': 31249920, 'sha256': 'c6f5a51f5aab7e6a77f9647adefa2fabb1c39b9e248231c97664f6e3cbde8750'},
    'labels.npy': {'bytes': 3906352, 'sha256': 'b69f877b071e8e447b13a5e9e9a0c507967aaad980703d9161ac9bcce7b87809'},
    'split_indices.npz': {'bytes': 11721516, 'sha256': '45e0c474335ec677a488c7b3a7b4ac612e143fdd43b20a2f5c15629edc4dfb74'},
}


def _sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as handle:
        while block := handle.read(8 * 1024**2):
            value.update(block)
    return value.hexdigest()


def _parameter_hash(model):
    result = hashlib.sha256()
    for name, value in model.named_parameters():
        result.update(name.encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def calibrate_training_bn(model, training_loader, torch, device):
    """Set only the clone's stem BN buffers from unlabeled training activations.

    Chan/Welford aggregation produces the full-training mean and unbiased sample
    variance for each pre-BN channel. The original network weights are fixed.
    No validation/test observations or labels enter these moments.
    """
    model.eval()
    count, mean, m2 = 0, None, None
    with torch.inference_mode():
        for inputs, _ignored_training_labels in training_loader:
            values = model.stem_conv(inputs.to(device=device, dtype=torch.float32))
            values = values.to(dtype=torch.float64)
            n = values.shape[0] * values.shape[2]
            local_mean = values.mean(dim=(0, 2))
            local_m2 = ((values - local_mean[None, :, None]) ** 2).sum(dim=(0, 2))
            if mean is None:
                count, mean, m2 = n, local_mean, local_m2
            else:
                combined = count + n
                delta = local_mean - mean
                m2 = m2 + local_m2 + delta.square() * (count * n / combined)
                mean = mean + delta * (n / combined)
                count = combined
        if count < 2 or mean is None:
            raise ValueError('Need nonempty training-only activation statistics')
        variance = m2 / (count - 1)
        if not bool(torch.isfinite(mean).all() and torch.isfinite(variance).all()):
            raise FloatingPointError('Nonfinite calibration moments')
        if bool((variance < 0).any()):
            raise FloatingPointError('Negative calibration variance')
        model.stem_bn.running_mean.copy_(mean.to(model.stem_bn.running_mean))
        model.stem_bn.running_var.copy_(variance.to(model.stem_bn.running_var))
    return {'training_activation_values_per_channel': int(count),
            'mean': mean.cpu().tolist(), 'unbiased_variance': variance.cpu().tolist(),
            'method': 'Exact full-training pre-BN moments; Chan/Welford merge; variance ddof=1',
            'labels_used': False, 'validation_or_test_used': False}


def _evaluate_with_gate(model, loader, evaluator, criterion, torch, device):
    values = []
    handle = None
    if model.mode == 'jct':
        def observe(_module, _inputs, output):
            values.append(output.detach().cpu())
        handle = model.core.gate.register_forward_hook(observe)
    try:
        metrics = evaluator(model, loader, criterion, device, [1, 3, 5])
    finally:
        if handle is not None:
            handle.remove()
    gates = None
    if values:
        weights = torch.cat(values)
        gates = {'cnn_mean': float(weights[:, 0].mean()),
                 'transformer_mean': float(weights[:, 1].mean()),
                 'cnn_min': float(weights[:, 0].min()), 'cnn_max': float(weights[:, 0].max()),
                 'samples': len(weights)}
    return metrics, gates


def _run_v2_bn_audit_with_context(namespace, *, evaluation_batch_size=512,
                    calibration_batch_size=2048, baseline_tolerance=0.001):
    """Reuse the already loaded V1 model factory, Dataset and evaluator.

    This emits new diagnostic JSON/CSV only. Recalibrated validation metrics are
    explicitly diagnostic, never written into Stage 6/7 experimental results.
    """
    import numpy as np
    import torch
    from torch.utils.data import DataLoader
    required = ['S3_RUN_DIR', 'S5CFG', 'STAGE6_EXPERIMENT', 'T8_PERSIST_ROOT',
                'build_figure8_models', 'Branch1PowerDataset', 't6_evaluate', 't6_split_signature']
    missing = [name for name in required if name not in namespace]
    if missing:
        raise RuntimeError('Use the still-connected completed V1 session; missing: ' + ', '.join(missing))
    for size in (evaluation_batch_size, calibration_batch_size):
        if type(size) is not int or size < 1:
            raise ValueError('Diagnostic batch sizes must be positive integers')
    if not isinstance(baseline_tolerance, (int, float)) or not math.isfinite(baseline_tolerance) or not 0 <= baseline_tolerance <= 0.01:
        raise ValueError('Use an explicit finite baseline tolerance between 0 and 0.01')
    experiment = namespace['STAGE6_EXPERIMENT']
    if experiment.get('status') != 'COMPLETE' or experiment.get('execution_mode') != 'full':
        raise ValueError('Select the completed V1 full experiment, never smoke/pilot')
    if experiment.get('experiment_id') != 'figure8_v1_8c1051061b4d_c919a9cd261f':
        raise ValueError('This diagnostic targets the frozen first-version experiment only')
    result_root, checkpoint_root = Path(experiment['result_root']), Path(experiment['checkpoint_root'])
    prepared = Path(namespace['S3_RUN_DIR'])
    lock = json.loads((result_root / 'locked_protocol_and_plan.json').read_text(encoding='utf-8'))
    protocol = lock['protocol']
    runtime_arch = {k: v for k, v in namespace['S5CFG'].items() if k not in ('verification', 'initialization')}
    if runtime_arch != protocol['architecture']:
        raise ValueError('Live architecture differs from the locked V1 architecture')
    before = {}
    for name, field in [('inputs.npy', 'input_sha256'), ('labels.npy', 'label_sha256')]:
        before[str(prepared / name)] = _sha(prepared / name)
        if before[str(prepared / name)] != protocol['dataset'][field]:
            raise ValueError('Prepared input/label fingerprint differs from V1')
    before[str(prepared / 'split_indices.npz')] = _sha(prepared / 'split_indices.npz')
    with np.load(prepared / 'split_indices.npz', allow_pickle=False) as saved:
        if str(saved['dataset_id'].item()) != protocol['dataset']['dataset_id']:
            raise ValueError('Prepared dataset ID differs from V1')
        splits = {name: saved[name].copy() for name in ('train', 'validation', 'test')}
        signature = namespace['t6_split_signature'](splits, saved['valid_raw_ids'])
    if signature != protocol['dataset']['split_signature']:
        raise ValueError('Saved split fingerprint differs from V1')
    # Test indices are read only for the disjointness guard. Never build a test loader.
    dataset_type = namespace['Branch1PowerDataset']
    train = dataset_type(prepared / 'inputs.npy', prepared / 'labels.npy', splits['train'])
    validation = dataset_type(prepared / 'inputs.npy', prepared / 'labels.npy', splits['validation'])
    train_loader = DataLoader(train, batch_size=calibration_batch_size, shuffle=False, num_workers=0,
                              generator=torch.Generator(device='cpu').manual_seed(20261212))
    val_loader = DataLoader(validation, batch_size=evaluation_batch_size, shuffle=False, num_workers=0,
                            generator=torch.Generator(device='cpu').manual_seed(20261213))
    with (result_root / 'all_epoch_metrics.csv').open(newline='') as handle:
        history = list(csv.DictReader(handle))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    criterion = torch.nn.CrossEntropyLoss(reduction='sum')
    output = Path(namespace['T8_PERSIST_ROOT']) / 'diagnostics' / (
        'v2_bn_audit_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8])
    for source in (prepared, result_root, checkpoint_root):
        if output.resolve().is_relative_to(source.resolve()):
            raise ValueError('Keep diagnostic reports separate from original artifacts')
    output.mkdir(parents=True, exist_ok=False)
    rows, completed = [], []
    factory, evaluator = namespace['build_figure8_models'], namespace['t6_evaluate']
    architecture = copy.deepcopy(namespace['S5CFG'])
    for name in lock['plan']['models']:
        for seed in lock['plan']['seeds']:
            model_started = time.perf_counter()
            checkpoint_path = checkpoint_root / name / ('seed_' + str(seed)) / 'last.pt'
            before[str(checkpoint_path)] = _sha(checkpoint_path)
            # Load the user's selected V1 tensor/primitive payload with PyTorch's
            # restricted loader; no arbitrary custom checkpoint objects are accepted.
            saved = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
            if (saved['metadata']['model'] != name or saved['metadata']['seed'] != seed
                    or saved['metadata']['protocol_id'] != experiment['protocol_id']
                    or saved['metadata']['mode'] != 'full' or saved['epoch'] != 30):
                raise ValueError('Checkpoint identity mismatch')
            family = factory(architecture, seed=seed, device='cpu')
            model = family.pop(name).to(device)
            del family
            model.load_state_dict(saved['model_state'], strict=True)
            model.eval()
            frozen_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            parameters_before = _parameter_hash(model)
            metrics, gate = _evaluate_with_gate(model, val_loader, evaluator, criterion, torch, device)
            expected = [float(r['validation_accuracy']) for r in history
                        if r['model'] == name and int(r['seed']) == seed and int(r['epoch']) == 30]
            if len(expected) != 1 or abs(metrics['accuracy'] - expected[0]) > baseline_tolerance:
                raise ValueError('Original checkpoint validation was not reproduced within tolerance; stop before interpreting BN changes')
            clone = copy.deepcopy(model)
            moments = calibrate_training_bn(clone, train_loader, torch, device)
            recalibrated, recalibrated_gate = _evaluate_with_gate(clone, val_loader, evaluator, criterion, torch, device)
            if _parameter_hash(model) != parameters_before or _parameter_hash(clone) != parameters_before:
                raise AssertionError('Diagnostic must not change any trainable parameter')
            for key, value in model.state_dict().items():
                if not torch.equal(value.detach().cpu(), frozen_state[key]):
                    raise AssertionError('Original model buffer/weight mutated')
            old_mean, old_var = frozen_state['stem_bn.running_mean'], frozen_state['stem_bn.running_var']
            new_mean, new_var = clone.stem_bn.running_mean.detach().cpu(), clone.stem_bn.running_var.detach().cpu()
            row = {'model': name, 'seed': seed, 'epoch': 30,
                   'saved_v1_validation_accuracy': expected[0],
                   'original_checkpoint_validation_accuracy': metrics['accuracy'],
                   'diagnostic_train_only_bn_accuracy': recalibrated['accuracy'],
                   'diagnostic_change_percentage_points': 100 * (recalibrated['accuracy'] - metrics['accuracy']),
                   'original_validation_loss': metrics['loss'], 'diagnostic_validation_loss': recalibrated['loss'],
                   'max_bn_mean_error_in_train_std_units': float(((old_mean-new_mean).abs() / torch.sqrt(new_var+model.stem_bn.eps)).max()),
                   'validation_samples': metrics['samples'], 'trainable_parameters_unchanged': True}
            if device.type == 'cuda':
                torch.cuda.synchronize(device)
            row['diagnostic_elapsed_seconds'] = time.perf_counter() - model_started
            rows.append(row)
            completed.append({**row, 'training_only_calibration': moments,
                              'original_bn_mean': old_mean.tolist(), 'original_bn_variance': old_var.tolist(),
                              'original_validation_gate': gate, 'diagnostic_validation_gate': recalibrated_gate,
                              'checkpoint_sha256': before[str(checkpoint_path)]})
            print(f"{name} seed={seed}: original={metrics['accuracy']:.6f}, train-only BN diagnostic={recalibrated['accuracy']:.6f}, delta={row['diagnostic_change_percentage_points']:+.3f} pp", flush=True)
            del model, clone, saved
            if device.type == 'cuda':
                torch.cuda.empty_cache()
    for path, expected_hash in before.items():
        if _sha(path) != expected_hash:
            raise AssertionError('Original dataset/checkpoint bytes changed: ' + str(path))
    summaries = []
    for name in lock['plan']['models']:
        selected = [r for r in rows if r['model'] == name]
        summaries.append({'model': name, 'n': len(selected),
                          'original_mean_accuracy': sum(r['original_checkpoint_validation_accuracy'] for r in selected)/len(selected),
                          'diagnostic_mean_accuracy': sum(r['diagnostic_train_only_bn_accuracy'] for r in selected)/len(selected),
                          'mean_diagnostic_change_percentage_points': sum(r['diagnostic_change_percentage_points'] for r in selected)/len(selected)})
    report = {'record_type': 'VALIDATION_ONLY_BATCHNORM_DIAGNOSIS_NOT_REPRODUCTION_RESULTS',
              'status': 'DIAGNOSTIC_COMPLETE_NO_TRAINING', 'experiment_id': experiment['experiment_id'],
              'torch_version': str(torch.__version__), 'device': str(device),
              'training_samples': len(train), 'validation_samples': len(validation),
              'training_batch_size_v1': protocol['batch_size'],
              'last_training_batch_size_v1': len(train) % protocol['batch_size'] or protocol['batch_size'],
              'baseline_accuracy_tolerance_fraction': baseline_tolerance,
              'rows': completed, 'summary': summaries, 'original_file_hashes_reverified': before,
              'not_claimed': ['Cause of every earlier epoch drop', 'Complete explanation of paper accuracy gap',
                              'Paper specifies this recalibration method', 'Successful reproduction'],
              'restored_context': namespace.get('V2_BOOTSTRAP_PROVENANCE', {'mode': 'LIVE_CONTEXT'}),
              'safety': {'optimizer_created': False, 'trainable_weights_changed': False,
                         'test_loader_created': False, 'test_metrics_computed': False,
                         'original_checkpoints_or_results_written': False}}
    (output / 'v2_bn_audit_report.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    with (output / 'v2_bn_audit_rows.csv').open('w', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    print('Validation-only diagnostic report:', output / 'v2_bn_audit_report.json')
    print(json.dumps({'status': report['status'], 'summary': summaries}, indent=2))
    return report


def load_frozen_v1_definitions(notebook_bytes):
    """Restore only approved definitions, never run notebook cells or their calls."""
    import numpy as np
    import torch
    from torch import nn
    from torch.utils.data import Dataset, DataLoader
    if hashlib.sha256(notebook_bytes).hexdigest() != V1_NOTEBOOK_SHA256:
        raise ValueError('Frozen V1 notebook checksum mismatch; nothing executed')
    notebook = json.loads(notebook_bytes.decode('utf-8'))
    cells = {cell.get('id'): cell for cell in notebook['cells']}
    namespace = {'__name__': 'frozen_v1_diagnostic_definitions', 'torch': torch,
                 'nn': nn, 'np': np, 'Dataset': Dataset, 'DataLoader': DataLoader,
                 'math': math, 'copy': copy, 'Path': Path, 'hashlib': hashlib, 'json': json}
    selected = {
        's5-config': ['validate_architecture_config'],
        's5-cnn': ['CNNLocalFeatures'],
        's5-transformer': ['ExplicitMultiHeadAttention', 'TransformerGlobalFeatures'],
        's5-jct': ['AdaptiveFeatureGate', 'JointCNNTransformerFeatures'],
        's5-models': ['Figure8Branch1', 'CNNBeamPredictor', 'TransformerBeamPredictor',
                      'JCTBeamPredictor', 'build_figure8_models'],
        's3-loaders': ['Branch1PowerDataset'],
        's6-core': ['t6_checked_logits', 't6_batch_counts', 't6_finish_metrics', 't6_evaluate'],
        's6-utilities': ['t6_json_hash', 't6_split_signature'],
    }
    for cell_id, names in selected.items():
        tree = ast.parse(''.join(cells[cell_id]['source']))
        if len(tree.body) != 1 or not isinstance(tree.body[0], ast.If):
            raise ValueError('Unexpected frozen notebook wrapper: ' + cell_id)
        guarded = tree.body[0].body
        if len(guarded) != 1 or not isinstance(guarded[0], ast.Try):
            raise ValueError('Unexpected frozen notebook error boundary: ' + cell_id)
        body = guarded[0].body
        definitions = [node for node in body if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in names]
        if {node.name for node in definitions} != set(names):
            raise ValueError('Missing frozen definition: ' + cell_id)
        for node in body:
            if isinstance(node, ast.Assign):
                targets = [target.id for target in node.targets if isinstance(target, ast.Name)]
                if cell_id == 's5-config' and targets == ['S5CFG']:
                    namespace['S5CFG'] = ast.literal_eval(node.value)
                if cell_id == 's5-cnn' and targets == ['S5_FACTORY_KWARGS']:
                    # This assignment is part of the checksum-verified original code.
                    exec(compile(ast.Module(body=[node], type_ignores=[]), cell_id, 'exec'), namespace)
        exec(compile(ast.Module(body=definitions, type_ignores=[]), cell_id, 'exec'), namespace)
    namespace['validate_architecture_config'](namespace['S5CFG'])
    if any(name in namespace for name in ('t6_train_epoch', 't6_fit_one', 'run_stage6_experiments')):
        raise AssertionError('Bootstrap must not import training entry points')
    return namespace


def _selected_cache_matches(folder, expected_files):
    folder = Path(folder)
    return all((folder / name).is_file() and (folder / name).stat().st_size == item['bytes']
               and _sha(folder / name) == item['sha256'] for name, item in expected_files.items())


def restore_selected_archive_members(archive, destination, expected_files):
    """Copy only explicitly named, size/hash-checked members to a new local cache."""
    archive, destination = Path(archive), Path(destination)
    if _selected_cache_matches(destination, expected_files):
        return {'method': 'VERIFIED_EXISTING_SELECTED_CACHE', 'directory': str(destination)}
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as source:
        for name, expected in expected_files.items():
            if Path(name).name != name or '/' in name or '\\' in name or name in ('.', '..'):
                raise ValueError('Only simple selected member filenames are allowed')
            path = destination / name
            if path.exists():
                if path.stat().st_size == expected['bytes'] and _sha(path) == expected['sha256']:
                    continue
                raise FileExistsError('Existing diagnostic cache differs; choose another cache_root: ' + str(path))
            info = source.getinfo(name)
            if info.is_dir() or info.file_size != expected['bytes'] or info.file_size > 128 * 1024**2:
                raise ValueError('Unexpected selected ZIP member size/type: ' + name)
            temporary = path.with_name(path.name + '.partial_' + uuid4().hex)
            with source.open(info) as inp, temporary.open('xb') as out:
                shutil.copyfileobj(inp, out, length=1024**2)
            if temporary.stat().st_size != expected['bytes'] or _sha(temporary) != expected['sha256']:
                raise ValueError('Selected member checksum mismatch; original archive unchanged: ' + name)
            temporary.rename(path)
            print('Restored and verified diagnostic input:', name, flush=True)
    if not _selected_cache_matches(destination, expected_files):
        raise AssertionError('Selected diagnostic cache verification failed')
    return {'method': 'SELECTED_ORIGINAL_ZIP_MEMBERS_RESTORED', 'directory': str(destination),
            'members': sorted(expected_files), 'whole_archive_rehashed': False,
            'member_size_crc_and_sha256_verified': True}


def prepare_v1_diagnostic_context(namespace=None, *, drive_root=None, cache_root=None,
                                   frozen_notebook_path=None):
    """Recover inference prerequisites in a fresh Colab kernel, without training."""
    prior = namespace or {}
    persistent = Path(drive_root or prior.get('T8_PERSIST_ROOT') or '/content/drive/MyDrive/mmwave_figure8')
    if not persistent.is_dir():
        raise FileNotFoundError('Mount the original Google Drive first, or configure drive_root: ' + str(persistent))
    cache = Path(cache_root or '/content/figure8/v2_diagnostic_cache')
    cache.mkdir(parents=True, exist_ok=True)
    if frozen_notebook_path is not None:
        source_bytes = Path(frozen_notebook_path).read_bytes()
    else:
        source_path = cache / ('frozen_v1_' + V1_COMMIT + '.ipynb')
        if source_path.is_file():
            source_bytes = source_path.read_bytes()
        else:
            url = ('https://raw.githubusercontent.com/fardadansari-code/'
                   'mmwave-figure8-reproduction/' + V1_COMMIT + '/reproduce_figure8.ipynb')
            with urllib.request.urlopen(url, timeout=60) as response:
                source_bytes = response.read()
            if hashlib.sha256(source_bytes).hexdigest() != V1_NOTEBOOK_SHA256:
                raise ValueError('Downloaded frozen notebook checksum mismatch')
            with source_path.open('xb') as handle:
                handle.write(source_bytes)
    restored = load_frozen_v1_definitions(source_bytes)
    print('Frozen V1 inference definitions restored; no notebook cells executed.', flush=True)
    relative = Path('stage6') / 'figure8_v1' / V1_PROTOCOL / 'full' / 'c919a9cd261f'
    result_root, checkpoint_root = persistent / 'results' / relative, persistent / 'models' / relative
    manifest_path = result_root / 'experiment_manifest.json'
    if not manifest_path.is_file():
        raise FileNotFoundError('Completed V1 results missing in the mounted Drive: ' + str(manifest_path))
    experiment = json.loads(manifest_path.read_text(encoding='utf-8'))
    if (experiment.get('experiment_id') != 'figure8_v1_8c1051061b4d_c919a9cd261f'
            or experiment.get('status') != 'COMPLETE' or experiment.get('execution_mode') != 'full'):
        raise ValueError('Expected the frozen complete V1 experiment manifest')
    # Rebase paths rather than trusting stale absolute /content paths in the JSON.
    experiment = copy.deepcopy(experiment)
    experiment['result_root'], experiment['checkpoint_root'] = str(result_root), str(checkpoint_root)
    candidates = []
    if prior.get('S3_RUN_DIR') is not None:
        candidates.append(Path(prior['S3_RUN_DIR']))
    candidates.extend([cache / V1_DATASET_ID,
                       Path('/content/figure8/restored_prepared') / V1_DATASET_ID])
    prepared = next((path for path in candidates if _selected_cache_matches(path, V1_SELECTED_FILES)), None)
    if prepared is None:
        index_path = persistent / 'prepared' / V1_PREPARATION_KEY / 'index.json'
        if not index_path.is_file() or _sha(index_path) != V1_INDEX_SHA256:
            raise ValueError('Original prepared-data index missing or changed: ' + str(index_path))
        index = json.loads(index_path.read_text(encoding='utf-8'))
        if index.get('dataset_id') != V1_DATASET_ID:
            raise ValueError('Prepared-data index belongs to another dataset')
        bundle = index['bundle']
        if any(bundle['files'].get(name) != expected for name, expected in V1_SELECTED_FILES.items()):
            raise ValueError('Selected member fingerprints differ from frozen V1')
        archive = index_path.parent / Path(bundle['archive']).name
        if not archive.is_file() or archive.stat().st_size != bundle['bytes']:
            raise FileNotFoundError('Original prepared ZIP missing or incomplete: ' + str(archive))
        prepared = cache / V1_DATASET_ID
        recovery = restore_selected_archive_members(archive, prepared, V1_SELECTED_FILES)
    else:
        recovery = {'method': 'VERIFIED_EXISTING_SELECTED_CACHE', 'directory': str(prepared)}
    restored.update(S3_RUN_DIR=prepared, STAGE6_EXPERIMENT=experiment, T8_PERSIST_ROOT=persistent,
                    V2_BOOTSTRAP_PROVENANCE={
                        'mode': 'FROZEN_V1_DEFINITIONS_AND_SAVED_ARTIFACTS',
                        'notebook_commit': V1_COMMIT, 'notebook_sha256': V1_NOTEBOOK_SHA256,
                        'notebook_cells_executed': False, 'training_entry_points_loaded': False,
                        'dataset_generation': False, 'dependencies_installed': False,
                        'prepared_data_recovery': recovery})
    print('Diagnostic context ready:', prepared, flush=True)
    return restored


@contextmanager
def _fp32_diagnostic_math():
    """Match V1's full-precision policy for this call, then restore caller flags."""
    import torch
    old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        yield
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = old


def run_v2_bn_audit(namespace=None, *, evaluation_batch_size=512,
                    calibration_batch_size=2048, baseline_tolerance=0.001,
                    drive_root=None, cache_root=None, frozen_notebook_path=None):
    """Run in a fresh or existing kernel; restore exact saved prerequisites first."""
    context = prepare_v1_diagnostic_context(namespace, drive_root=drive_root,
                                            cache_root=cache_root,
                                            frozen_notebook_path=frozen_notebook_path)
    with _fp32_diagnostic_math():
        return _run_v2_bn_audit_with_context(context,
            evaluation_batch_size=evaluation_batch_size,
            calibration_batch_size=calibration_batch_size,
            baseline_tolerance=baseline_tolerance)
