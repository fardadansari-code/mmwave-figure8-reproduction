"""Validation-only diagnosis of frozen V1 models; never optimize or write checkpoints."""
import copy
import csv
import hashlib
import json
import math
import time
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4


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


def run_v2_bn_audit(namespace, *, evaluation_batch_size=512,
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
