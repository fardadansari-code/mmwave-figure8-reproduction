# %% environment
"""Self-contained implementation embedded verbatim in the V3 notebook.

Research question/extension: user. Implementation and checks: AI assisted.
No authors' implementation is copied. Importing starts no I/O or experiments.
"""
import copy
import csv
import hashlib
import importlib.metadata
import itertools
import json
import math
import os
import platform
import random
import shutil
import tempfile
import time
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader, RandomSampler, BatchSampler

ENGINE = 'v3_native_measurements_1'
SOURCE_SHA256 = None  # Notebook builder/test driver sets the actual core.py hash.
DATASET_ID = '36eb0ef31465a3535cc30989f677e201b61d6ac950cd91d038b7142de102ba6c'
PREPARATION_KEY = '212ee9a87bc85c3fddff6c69fd2308721fa6aa7b62a121b8d6ccf836c7c9b266'
INDEX_SHA256 = '48c9367d05e12756aba783a1a84c0742c2f809de6394b3ccf1c0bbc70d97f06c'
SPLIT_SIGNATURE = '240a0b4f2d1ae717145261b4b1175de000985a08d3b193cb34fda58e37d55179'
SOURCE_FILES = {'raw_power.npy': {'bytes': 254940800,
                   'sha256': 'a4a5d04d8505ffe997319e6601981a4e9d291ec16b5b3701d990e04d19c6dc3f'},
 'valid_candidate_rows.npy': {'bytes': 3906352,
                              'sha256': '0244fccbec77cdc5252737465a84283d838a09de7ada96a548f041f66892fe91'},
 'labels.npy': {'bytes': 3906352,
                'sha256': 'b69f877b071e8e447b13a5e9e9a0c507967aaad980703d9161ac9bcce7b87809'},
 'split_indices.npz': {'bytes': 11721516,
                       'sha256': '45e0c474335ec677a488c7b3a7b4ac612e143fdd43b20a2f5c15629edc4dfb74'},
 'raw_valid.npy': {'bytes': 498059,
                   'sha256': '9a4eef80fac0ad8dca379a20845b12385136c501248b47ff96fb8517b7a2eacb'},
 'raw_los.npy': {'bytes': 498059,
                 'sha256': '77728732fb4b7f2d01cde636c55e2ba7a8682dd46666cd4bfb7fd0c45319d2a5'},
 'codebook.npy': {'bytes': 65664,
                  'sha256': '19076195651b59b6e32f36d35e74be96d9615765f4665bcfeaee13db8e8af245'},
 'preparation_manifest.json': {'bytes': 18536,
                               'sha256': '9dc1a166a176e34f8161165cd343a5ba753ea6b7eb3b5c858b72cd2b2d920d70'}}


def default_config():
    return {
        'execution': {'mode': 'verify', 'allow_training': False, 'allow_final_test': False,
                      'run_label': 'v3_overhead_v1', 'resume': True},
        'paths': {'drive_root': '/content/drive/MyDrive/mmwave_figure8',
                  'drive_mountpoint': '/content/drive',
                  'local_root': '/content/figure8/v3', 'prepared_source_dir': None,
                  'output_root': None, 'plot_results_dir': None, 'mount_drive': True, 'persist_features': True},
        'measurement': {'budgets': [8, 16, 32], 'candidate_count': 64,
                        'selection': 'nested_uniform_zero_offset', 'offset': 0,
                        'normalization': 'measured_max', 'zero_measurement_policy': 'keep_zero_vector'},
        'model': {'width': 8, 'heads': 4, 'mlp_ratio': 1, 'gate_ratio': 1,
                  'positional_encoding': 'none', 'dropout': 0.0,
                  'batchnorm_eps': 1e-5, 'batchnorm_momentum': 0.1, 'layernorm_eps': 1e-5},
        'training': {'batch_size': 32, 'learning_rate': .001, 'momentum': 0.0,
                     'weight_decay': 0.0, 'scheduler': 'none', 'label_smoothing': 0.0,
                     'order_seed': 31415, 'tail_policy': 'rebalance_small_tail',
                     'smoke': {'epochs': 1, 'seeds': [42], 'train_batches': 2, 'validation_batches': 2},
                     'pilot': {'epochs': 3, 'seeds': [42]},
                     'full': {'epochs': 30, 'seeds': [42, 43, 44, 45, 46]}},
        'runtime': {'require_cuda': True, 'device_index': 0, 'num_workers': 0,
                    'feature_chunk_size': 4096, 'evaluation_batch_size': 256},
        'evaluation': {'top_k': [1, 3, 5], 'confidence': .95, 'selection': 'best_validation_accuracy',
                       'normalized_beam_gain': True, 'paired_intervals': 'unadjusted_exploratory'},
    }


def merge_config(base, override):
    for key, value in override.items():
        if key not in base:
            raise KeyError('Unknown configuration key: ' + key)
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise TypeError('Expected configuration object: ' + key)
            merge_config(base[key], value)
        else:
            base[key] = value
    return base


def validate_config(cfg):
    mode = cfg['execution']['mode']
    if mode not in ('unit_test', 'verify', 'smoke', 'pilot', 'full', 'plot'):
        raise ValueError('Invalid execution mode')
    for key in ('allow_training', 'allow_final_test', 'resume'):
        if type(cfg['execution'][key]) is not bool:
            raise TypeError('Execution flags must be Boolean')
    if any(type(cfg['paths'][key]) is not bool for key in ('mount_drive', 'persist_features')):
        raise TypeError('Storage flags must be Boolean')
    label = cfg['execution']['run_label']
    if not isinstance(label, str) or not label or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for c in label):
        raise ValueError('run_label must be a simple nonempty identifier')
    m = cfg['measurement']
    if m['candidate_count'] != 64 or m['selection'] != 'nested_uniform_zero_offset' or m['offset'] != 0:
        raise ValueError('This V3 protocol uses 64 candidates and fixed nested zero-offset subsets')
    budgets = m['budgets']
    if not isinstance(budgets, list) or not budgets or len(set(budgets)) != len(budgets) or any(type(x) is not int or x not in (8, 16, 32, 64) for x in budgets):
        raise ValueError('Unique budgets must be drawn from 8,16,32,64; 64 is an optional reference')
    if m['normalization'] != 'measured_max' or m['zero_measurement_policy'] != 'keep_zero_vector':
        raise ValueError('Review preprocessing scientifically before changing this protocol')
    model = cfg['model']
    if any(type(model[k]) is not int or model[k] < 1 for k in ('width', 'heads', 'mlp_ratio', 'gate_ratio')) or model['width'] % model['heads']:
        raise ValueError('Positive model widths/ratios and divisible head count required')
    if model['positional_encoding'] != 'none' or model['dropout'] != 0:
        raise ValueError('Positional encoding/dropout changes require a distinct reviewed model protocol')
    if any(not math.isfinite(model[k]) or model[k] <= 0 for k in ('batchnorm_eps', 'layernorm_eps')) or not 0 < model['batchnorm_momentum'] <= 1:
        raise ValueError('Invalid normalization constants')
    t = cfg['training']
    if t['batch_size'] != 32 or t['scheduler'] != 'none' or t['tail_policy'] != 'rebalance_small_tail':
        raise ValueError('Baseline uses batch32, no schedule and explicitly rebalanced tails')
    if any(not math.isfinite(t[k]) or t[k] < 0 for k in ('learning_rate', 'momentum', 'weight_decay', 'label_smoothing')) or t['learning_rate'] <= 0 or not 0 <= t['label_smoothing'] < 1:
        raise ValueError('Invalid SGD/loss configuration')
    for name in ('smoke', 'pilot', 'full'):
        plan = t[name]
        if type(plan['epochs']) is not int or not 1 <= plan['epochs'] <= 30:
            raise ValueError('Epoch counts must be integers in1..30')
        seeds = plan['seeds']
        if not seeds or len(set(seeds)) != len(seeds) or any(type(s) is not int or not 0 <= s < 2**32 for s in seeds):
            raise ValueError('Unique explicit seeds required')
    if t['full']['epochs'] != 30 or len(t['full']['seeds']) < 5 or len(t['pilot']['seeds']) != 1:
        raise ValueError('Full:30 epochs and >=5 seeds; pilot:one seed')
    if any(type(t['smoke'][k]) is not int or t['smoke'][k] < 1 for k in ('train_batches', 'validation_batches')):
        raise ValueError('Smoke batch caps must be positive integers')
    r = cfg['runtime']
    if type(r['require_cuda']) is not bool or type(r['device_index']) is not int or r['device_index'] < 0:
        raise ValueError('Invalid runtime configuration')
    if r['num_workers'] != 0 or any(type(r[k]) is not int or r[k] < 1 for k in ('feature_chunk_size', 'evaluation_batch_size')):
        raise ValueError('Use explicit worker0 policy and positive chunk/evaluation sizes')
    if not 0 < cfg['evaluation']['confidence'] < 1 or cfg['evaluation']['selection'] != 'best_validation_accuracy':
        raise ValueError('Use validation selection and confidence in(0,1)')
    ks = cfg['evaluation']['top_k']
    if not ks or 1 not in ks or len(set(ks)) != len(ks) or any(type(k) is not int or not 1 <= k <= 64 for k in ks):
        raise ValueError('Invalid top-k metrics')
    if cfg['evaluation']['paired_intervals'] != 'unadjusted_exploratory':
        raise ValueError('This implementation labels paired intervals as exploratory, without multiplicity correction')
    return cfg


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        while block := stream.read(8 * 1024**2):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial_' + uuid4().hex)
    with temporary.open('w', encoding='utf-8') as out:
        json.dump(value, out, indent=2, allow_nan=False)
    os.replace(temporary, path)


def atomic_csv(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial_' + uuid4().hex)
    with temporary.open('w', newline='', encoding='utf-8') as out:
        writer = csv.DictWriter(out, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def setup_environment(cfg):
    validate_config(cfg)
    if os.environ.get('CUBLAS_WORKSPACE_CONFIG') != ':4096:8':
        raise RuntimeError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before CUDA initialization and restart')
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    index = cfg['runtime']['device_index']
    device = torch.device('cuda', index) if torch.cuda.is_available() else torch.device('cpu')
    if device.type == 'cuda' and index >= torch.cuda.device_count():
        raise RuntimeError('CUDA device index unavailable')
    if cfg['runtime']['require_cuda'] and device.type != 'cuda':
        raise RuntimeError('Select a Colab GPU; no PyTorch/CUDA replacement is performed')
    bridge = torch.from_numpy(np.array([1, 2], dtype=np.float32))
    assert torch.equal(bridge, torch.tensor([1., 2.]))
    x = torch.arange(4., device=device, requires_grad=True)
    (x.square().sum()).backward()
    torch.testing.assert_close(x.grad, 2 * x.detach())
    versions = {}
    for name in ('numpy', 'torch', 'scipy', 'matplotlib', 'DeepMIMO'):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = 'NOT_INSTALLED'
    report = {'status': 'PASS_CURRENT_ARITHMETIC_AND_AUTOGRAD', 'python': platform.python_version(),
              'packages': versions, 'torch': str(torch.__version__), 'numpy': np.__version__,
              'cuda_build': torch.version.cuda, 'device': str(device),
              'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
              'gpu_total_bytes': torch.cuda.get_device_properties(device).total_memory if device.type == 'cuda' else None,
              'visible_cuda_count': torch.cuda.device_count(), 'packages_installed_by_notebook': False,
              'deepmimo_requirement': 'Original powers were generated with4.0.5; library is not needed again for cached-power study'}
    local = Path(cfg['paths']['local_root'])
    local.mkdir(parents=True, exist_ok=True)
    report['local_disk_free_bytes'] = shutil.disk_usage(local).free
    if device.type == 'cuda':
        report['gpu_free_bytes_at_check'] = torch.cuda.mem_get_info(device)[0]
    try:
        import psutil
        report['system_ram_available_bytes'] = psutil.virtual_memory().available
    except ImportError:
        report['system_ram_available_bytes'] = None
    print(json.dumps(report, indent=2))
    return device, report


# %% source_data
def expected_source_files():
    if not SOURCE_FILES:
        raise RuntimeError('Load the supplied frozen dataset provenance before restoring data')
    return SOURCE_FILES


def complete_files(folder, files):
    return all((Path(folder) / name).is_file() and (Path(folder) / name).stat().st_size == info['bytes']
               and file_hash(Path(folder) / name) == info['sha256'] for name, info in files.items())


def restore_power_source(cfg):
    """Restore only original members; no replacement/synthetic dataset fallback."""
    started = time.perf_counter()
    files = expected_source_files()
    root = Path(cfg['paths']['drive_root']).expanduser()
    destination = Path(cfg['paths']['local_root']) / 'original_power_source' / DATASET_ID
    explicit = cfg['paths']['prepared_source_dir']
    if explicit is not None:
        folder = Path(explicit).expanduser()
        if not complete_files(folder, files):
            raise ValueError('V3 requires original raw_power.npy (64 columns), row mapping and provenance. Pooled inputs.npy cannot substitute.')
        return folder, {'method': 'EXPLICIT_VERIFIED_ORIGINAL_MEMBERS', 'seconds': time.perf_counter() - started}
    if complete_files(destination, files):
        return destination, {'method': 'EXISTING_HASH_VERIFIED_LOCAL_CACHE', 'seconds': time.perf_counter() - started}
    index_path = root / 'prepared' / PREPARATION_KEY / 'index.json'
    if not index_path.is_file() or file_hash(index_path) != INDEX_SHA256:
        raise FileNotFoundError('Original prepared index missing/changed. Mount the original Drive and configure drive_root.')
    index = json.loads(index_path.read_text())
    if index['dataset_id'] != DATASET_ID or any(index['bundle']['files'][k] != v for k, v in files.items()):
        raise ValueError('Original source-member provenance differs')
    archive = index_path.parent / Path(index['bundle']['archive']).name
    if not archive.is_file() or archive.stat().st_size != index['bundle']['bytes']:
        raise FileNotFoundError('Original prepared ZIP is missing or incomplete: ' + str(archive))
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as zipped:
        for name, expected in files.items():
            if Path(name).name != name:
                raise ValueError('Unsafe member name')
            target = destination / name
            if target.exists():
                if target.stat().st_size == expected['bytes'] and file_hash(target) == expected['sha256']:
                    continue
                raise ValueError('Incomplete/corrupted cache member; inspect or select another local_root: ' + str(target))
            info = zipped.getinfo(name)
            if info.file_size != expected['bytes']:
                raise ValueError('Unexpected original ZIP member size: ' + name)
            temporary = target.with_name(name + '.partial_' + uuid4().hex)
            with zipped.open(info) as source, temporary.open('wb') as out:
                shutil.copyfileobj(source, out, length=8 * 1024**2)
            if file_hash(temporary) != expected['sha256']:
                raise ValueError('Original selected-member hash mismatch: ' + name)
            os.replace(temporary, target)
    return destination, {'method': 'ORIGINAL_ZIP_SELECTED_MEMBERS', 'seconds': time.perf_counter() - started,
                         'whole_zip_rehashed': False, 'all_selected_member_size_crc_sha256_checked': True}


def split_signature(splits, raw_ids):
    ids = np.asarray(raw_ids, dtype='<i8')
    joined = np.concatenate([splits[k] for k in ('train', 'validation', 'test')])
    if len(np.unique(ids)) != len(ids) or not np.array_equal(np.sort(joined), np.arange(len(ids))):
        raise ValueError('Splits must be an exhaustive disjoint partition with unique raw IDs')
    digest = hashlib.sha256(ids.tobytes())
    for name in ('train', 'validation', 'test'):
        index = np.asarray(splits[name], dtype='<i8')
        if index.ndim != 1 or not len(index):
            raise ValueError('Empty/invalid split')
        digest.update(name.encode()); digest.update(index.tobytes()); digest.update(ids[index].tobytes())
    return digest.hexdigest()


def beam_subset(budget):
    if type(budget) is not int or budget not in (8, 16, 32, 64):
        raise ValueError('Supported budgets are8,16,32,64')
    return np.arange(0, 64, 64 // budget, dtype=np.int64)


def measurement_features(full_powers, subset):
    """Only selected columns enter features and their normalization denominator."""
    measured = np.asarray(full_powers[:, subset], dtype=np.float64)
    if not np.isfinite(measured).all() or np.any(measured < 0):
        raise ValueError('Measured powers must be finite and nonnegative')
    maximum = measured.max(axis=1, keepdims=True)
    result = np.divide(measured, maximum, out=np.zeros_like(measured), where=maximum > 0)
    return result[:, None, :].astype(np.float32), int(np.sum(maximum[:, 0] == 0))


def strongest_measured(full_powers, subset):
    # subset is sorted; np.argmax implements the documented lowest-index tie rule.
    return np.asarray(subset)[np.asarray(full_powers)[:, subset].argmax(axis=1)]


def check_power_labels(powers, rows, labels, chunk_size):
    for start in range(0, len(rows), chunk_size):
        stop = min(start + chunk_size, len(rows))
        p = np.asarray(powers[rows[start:stop]])
        if p.ndim != 2 or p.shape[1] != 64 or not np.isfinite(p).all() or np.any(p < 0) or np.any(p.max(axis=1) <= 0):
            raise ValueError('Invalid retained original powers')
        if not np.array_equal(p.argmax(axis=1), labels[start:stop]):
            raise ValueError('Labels differ from argmax over all64 physical powers or row mapping')


def prepare_data(cfg):
    """Verify original physical targets, then build native-M inputs without pooling."""
    validate_config(cfg)
    source, acquisition = restore_power_source(cfg)
    manifest = json.loads((source / 'preparation_manifest.json').read_text())
    metadata = manifest['source_metadata']
    if (manifest['dataset_id'] != DATASET_ID or manifest['status'] != 'REAL_DATA_PREPARATION_AND_CHECKS_COMPLETE'
            or metadata['scenario_identifier'] != 'o1b_28' or metadata['physical_bs_id'] != 3
            or metadata['deepmimo_version'] != '4.0.5'):
        raise ValueError('Unapproved scenario/physical BS/preparation provenance')
    powers = np.load(source / 'raw_power.npy', mmap_mode='r', allow_pickle=False)
    rows = np.load(source / 'valid_candidate_rows.npy', allow_pickle=False)
    labels = np.load(source / 'labels.npy', mmap_mode='r', allow_pickle=False)
    valid = np.load(source / 'raw_valid.npy', mmap_mode='r', allow_pickle=False)
    los = np.load(source / 'raw_los.npy', mmap_mode='r', allow_pickle=False)
    codebook = np.load(source / 'codebook.npy', allow_pickle=False)
    if powers.shape != (497931, 64) or powers.dtype != np.float64 or rows.shape != (488278,) or rows.dtype != np.int64:
        raise ValueError('Unexpected original power/retained-row dimensions or dtype')
    if labels.shape != rows.shape or labels.dtype != np.int64 or len(np.unique(rows)) != len(rows) or np.any((rows < 0) | (rows >= len(powers))):
        raise ValueError('Invalid retained row mapping or label shape')
    if valid.shape != (len(powers),) or not np.all(valid[rows]) or codebook.shape != (64, 64):
        raise ValueError('Invalid original validity mask/codebook')
    np.testing.assert_allclose(np.linalg.norm(codebook, axis=0), 1, rtol=1e-12, atol=1e-12)
    with np.load(source / 'split_indices.npz', allow_pickle=False) as z:
        splits = {k: z[k].copy() for k in ('train', 'validation', 'test')}
        if str(z['dataset_id'].item()) != DATASET_ID or split_signature(splits, z['valid_raw_ids']) != SPLIT_SIGNATURE:
            raise ValueError('Original saved split fingerprint mismatch')
    chunk = cfg['runtime']['feature_chunk_size']
    output_root = Path(cfg['paths']['output_root'] or Path(cfg['paths']['drive_root']) / 'v3')
    cache_root = Path(cfg['paths']['local_root']) / 'budget_features'
    cache_root.mkdir(parents=True, exist_ok=True)
    profile = {'dataset_id': DATASET_ID, 'source_members': expected_source_files(),
               'measurement': cfg['measurement'], 'input_layout': 'N,1,M', 'dtype': 'float32',
               'no_external_average_pooling': True, 'feature_format': 'v3_measured_max_v1'}
    data_id = fingerprint(profile)
    destination = cache_root / data_id
    destination.mkdir(parents=True, exist_ok=True)
    feature_paths, feature_hashes, zero_counts = {}, {}, {}
    persistent = output_root / 'prepared_features' / data_id
    prior_manifest = persistent / 'manifest.json'
    previous = json.loads(prior_manifest.read_text()) if prior_manifest.is_file() else None
    if previous and previous.get('profile') != profile:
        raise ValueError('Persistent feature profile mismatch')
    local_path = destination / 'manifest.json'
    local_previous = json.loads(local_path.read_text()) if local_path.is_file() else None
    if local_previous and local_previous.get('profile') != profile:
        raise ValueError('Local feature profile mismatch')
    # Validate ground truth in chunks for every retained sample; no label refit.
    check_power_labels(powers, rows, labels, chunk)
    for budget in cfg['measurement']['budgets']:
        name = f'measured_{budget}.npy'
        path = destination / name
        old = previous['features'].get(str(budget)) if previous else None
        if old is None and local_previous:
            old = local_previous['features'].get(str(budget))
        if old and not path.exists() and (persistent / name).is_file() and file_hash(persistent / name) == old['sha256']:
            shutil.copyfile(persistent / name, path)
        if path.exists():
            if not old or file_hash(path) != old['sha256']:
                # Accept only a fully sealed matching local manifest, never partial arrays.
                local_manifest = destination / 'manifest.json'
                local = json.loads(local_manifest.read_text()) if local_manifest.is_file() else None
                info = local['features'].get(str(budget)) if local and local.get('profile') == profile else None
                if not info or file_hash(path) != info['sha256']:
                    raise ValueError('Unsealed or changed feature cache. Choose another local_root; do not silently reuse it.')
                old = info
            zero = old['zero_measured_samples']
        else:
            temporary = path.with_name(path.name + '.partial_' + uuid4().hex)
            out = np.lib.format.open_memmap(temporary, mode='w+', dtype=np.float32, shape=(len(rows), 1, budget))
            zero = 0
            for start in range(0, len(rows), chunk):
                stop = min(start + chunk, len(rows))
                features, count = measurement_features(powers[rows[start:stop]], beam_subset(budget))
                out[start:stop] = features
                zero += count
            out.flush(); del out
            os.replace(temporary, path)
        feature_paths[budget] = path
        feature_hashes[str(budget)] = {'sha256': file_hash(path), 'bytes': path.stat().st_size,
                                      'shape': [len(rows), 1, budget], 'zero_measured_samples': int(zero)}
        zero_counts[budget] = int(zero)
        progress = {'status': 'INCOMPLETE_BUDGET_PREPARATION', 'profile': profile, 'features': feature_hashes}
        atomic_json(destination / 'manifest.json', progress)
        if cfg['paths']['persist_features']:
            persistent.mkdir(parents=True, exist_ok=True)
            target = persistent / name
            if not target.exists() or file_hash(target) != feature_hashes[str(budget)]['sha256']:
                temporary = target.with_name(name + '.partial_' + uuid4().hex)
                shutil.copyfile(path, temporary)
                if file_hash(temporary) != feature_hashes[str(budget)]['sha256']:
                    raise IOError('Persistent feature copy failed verification')
                os.replace(temporary, target)
            atomic_json(persistent / 'manifest.json', progress)
    seal = {'status': 'VERIFIED_REAL_ORIGINAL_POWERS_AND_MEASURED_ONLY_FEATURES',
            'profile': profile, 'data_id': data_id, 'features': feature_hashes,
            'split_counts': {k: len(v) for k, v in splits.items()}, 'split_signature': SPLIT_SIGNATURE,
            'beam_indices_zero_based': {str(m): beam_subset(m).tolist() for m in feature_paths},
            'acquisition': acquisition, 'los_codes_and_counts': {str(int(k)): int(v) for k, v in zip(*np.unique(los[rows], return_counts=True))},
            'label_distribution': np.bincount(labels, minlength=64).tolist(),
            'legacy_current_equivalence': 'NOT_VERIFIED', 'radio_noise': 'Original noiseless power inputs; no new noise simulation'}
    atomic_json(destination / 'manifest.json', seal)
    if cfg['paths']['persist_features']:
        atomic_json(persistent / 'manifest.json', seal)
    output_root.mkdir(parents=True, exist_ok=True)
    atomic_json(output_root / 'reports' / ('preparation_' + data_id + '.json'), seal)
    print(json.dumps({'status': seal['status'], 'data_id': data_id, 'split_counts': seal['split_counts'],
                      'feature_shapes': {k: v['shape'] for k, v in feature_hashes.items()},
                      'zero_measured_samples_kept': zero_counts}, indent=2))
    return {'source': source, 'powers': powers, 'rows': rows, 'labels': labels, 'splits': splits,
            'features': feature_paths, 'manifest': seal, 'output_root': output_root,
            'data_id': data_id, 'unit_report': None, 'runtime_report': None}


class BeamMeasurementDataset(Dataset):
    def __init__(self, feature_path, labels_path, indices, budget):
        self.features = np.load(feature_path, mmap_mode='r', allow_pickle=False)
        self.labels = np.load(labels_path, mmap_mode='r', allow_pickle=False)
        self.indices = np.asarray(indices, dtype=np.int64).copy()
        self.budget = budget
        if self.features.shape != (len(self.labels), 1, budget) or self.features.dtype != np.float32 or self.labels.dtype != np.int64:
            raise ValueError('Feature/label contract mismatch')
        if self.indices.ndim != 1 or np.any((self.indices < 0) | (self.indices >= len(self.labels))):
            raise ValueError('Invalid subset indices')

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        i = self.indices[item]
        return torch.from_numpy(np.array(self.features[i], copy=True)), torch.tensor(int(self.labels[i]), dtype=torch.int64)


def illustrate_actual_measurements(data, cfg):
    """Only actual retained training users; full sweep is offline visual reference."""
    import matplotlib.pyplot as plt
    selected = data['splits']['train'][:3]
    fig, axes = plt.subplots(1, len(selected), figsize=(13, 3.8), squeeze=False)
    for ax, index in zip(axes[0], selected):
        p = np.asarray(data['powers'][data['rows'][index]])
        reference = p.max()
        relative_db = 10 * np.log10(np.maximum(p / reference, 1e-12))
        ax.plot(np.arange(64), relative_db, color='0.65', label='Offline64-beam reference')
        for m in cfg['measurement']['budgets']:
            s = beam_subset(m)
            ax.scatter(s, relative_db[s], s=15, label=f'M={m}')
        ax.axvline(int(data['labels'][index]), color='k', linestyle=':', label='Global target')
        ax.set_title(f'Actual retained training user {int(index)}')
        ax.set_xlabel('Global beam index (Python0-based)'); ax.set_ylabel('Power (dB relative to full-sweep max; illustration only)')
        ax.grid(alpha=.2)
    axes[0, -1].legend(fontsize=7)
    fig.tight_layout()
    out = data['output_root'] / 'data_verification'
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / 'v3_actual_training_power_examples.png', dpi=300)
    fig.savefig(out / 'v3_actual_training_power_examples.pdf')
    plt.show(); plt.close(fig)
    return str(out)


# %% models
class LocalFeatures(nn.Module):
    def __init__(self, model_cfg):
        super().__init__()
        c = model_cfg['width']
        self.conv = nn.Conv1d(c, c, 3, padding=1, bias=True, device='cpu', dtype=torch.float32)

    def forward(self, x):
        return self.conv(x)


class MultiHeadAttention(nn.Module):
    def __init__(self, model_cfg):
        super().__init__()
        self.width, self.heads = model_cfg['width'], model_cfg['heads']
        self.head_dim = self.width // self.heads
        self.q_proj = nn.Linear(self.width, self.width, device='cpu', dtype=torch.float32)
        self.k_proj = nn.Linear(self.width, self.width, device='cpu', dtype=torch.float32)
        self.v_proj = nn.Linear(self.width, self.width, device='cpu', dtype=torch.float32)
        self.out_proj = nn.Linear(self.width, self.width, device='cpu', dtype=torch.float32)

    def forward(self, tokens):
        b, r, c = tokens.shape
        def project(layer):
            return layer(tokens).reshape(b, r, self.heads, self.head_dim).transpose(1, 2)
        q, k, v = project(self.q_proj), project(self.k_proj), project(self.v_proj)
        attention = torch.softmax((q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim), dim=-1)
        out = (attention @ v).transpose(1, 2).contiguous().reshape(b, r, c)
        return self.out_proj(out)


class GlobalFeatures(nn.Module):
    def __init__(self, model_cfg):
        super().__init__()
        c, hidden = model_cfg['width'], model_cfg['width'] * model_cfg['mlp_ratio']
        self.attention = MultiHeadAttention(model_cfg)
        self.norm = nn.LayerNorm(c, eps=model_cfg['layernorm_eps'], device='cpu', dtype=torch.float32)
        self.fc1 = nn.Linear(c, hidden, device='cpu', dtype=torch.float32)
        self.activation = nn.GELU(approximate='none')
        self.fc2 = nn.Linear(hidden, c, device='cpu', dtype=torch.float32)

    def forward(self, x):
        tokens = x.transpose(1, 2)
        residual = tokens + self.attention(tokens)
        return (residual + self.fc2(self.activation(self.fc1(self.norm(residual))))).transpose(1, 2).contiguous()


class FeatureGate(nn.Module):
    def __init__(self, model_cfg):
        super().__init__()
        c, hidden = model_cfg['width'], model_cfg['width'] * model_cfg['gate_ratio']
        self.fc1 = nn.Linear(c, hidden, device='cpu', dtype=torch.float32)
        self.activation = nn.ReLU()
        self.fc2 = nn.Linear(hidden, 2, device='cpu', dtype=torch.float32)

    def forward(self, x):
        return torch.softmax(self.fc2(self.activation(self.fc1(x.mean(dim=-1)))), dim=-1)


class JointFeatures(nn.Module):
    def __init__(self, model_cfg):
        super().__init__()
        self.local = LocalFeatures(model_cfg)
        self.global_branch = GlobalFeatures(model_cfg)
        self.gate = FeatureGate(model_cfg)

    def forward(self, x):
        weights = self.gate(x)
        return weights[:, 0, None, None] * self.local(x) + weights[:, 1, None, None] * self.global_branch(x)


class BudgetBeamPredictor(nn.Module):
    """Same feature width/parameter capacity for every M; native length is M."""
    def __init__(self, kind, budget, model_cfg):
        super().__init__()
        if kind not in ('cnn', 'transformer', 'jct'):
            raise ValueError('Unknown model kind')
        beam_subset(budget)
        self.kind, self.budget = kind, budget
        c = model_cfg['width']
        self.stem_conv = nn.Conv1d(1, c, 3, padding=1, device='cpu', dtype=torch.float32)
        self.stem_bn = nn.BatchNorm1d(c, eps=model_cfg['batchnorm_eps'], momentum=model_cfg['batchnorm_momentum'],
                                      device='cpu', dtype=torch.float32)
        self.stem_relu = nn.ReLU()
        self.stem_pool = nn.AvgPool1d(2, stride=2)
        self.post_conv = nn.Conv1d(c, c, 1, device='cpu', dtype=torch.float32)
        self.head = nn.Linear(c, 64, device='cpu', dtype=torch.float32)
        self.core = {'cnn': LocalFeatures, 'transformer': GlobalFeatures, 'jct': JointFeatures}[kind](model_cfg)

    def forward(self, x, return_shapes=False):
        if x.ndim != 3 or x.shape[1:] != (1, self.budget) or x.dtype != torch.float32 or not bool(torch.isfinite(x).all()):
            raise ValueError('Expected finite float32 input(B,1,M) for this measurement budget')
        stem = self.stem_conv(x)
        activated = self.stem_relu(self.stem_bn(stem))
        pooled = self.stem_pool(activated)
        features = self.core(pooled)
        post = self.post_conv(features)
        gap = post.mean(dim=-1)
        logits = self.head(gap)
        if return_shapes:
            return logits, {name: list(value.shape) for name, value in
                [('input', x), ('stem_conv', stem), ('stem_activation', activated), ('stem_pool', pooled),
                 ('core', features), ('post_conv', post), ('global_average', gap), ('logits', logits)]}
        return logits


def build_models(budget, cfg, seed, device='cpu'):
    models = {}
    for kind in ('cnn', 'transformer', 'jct'):
        with torch.random.fork_rng(devices=[]):
            torch.set_rng_state(torch.Generator(device='cpu').manual_seed(seed).get_state())
            models[kind] = BudgetBeamPredictor(kind, budget, cfg['model'])
    models['jct'].core.local.load_state_dict(models['cnn'].core.state_dict())
    models['jct'].core.global_branch.load_state_dict(models['transformer'].core.state_dict())
    return {name: model.to(device=device) for name, model in models.items()}


def parameter_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_cost(kind, budget, cfg):
    """Per-sample conv/linear/attention matrix MACs; nonlinear operations excluded."""
    c, r = cfg['model']['width'], budget // 2
    stem, post, head = budget * c * 3, r * c * c, c * 64
    local = r * c * c * 3
    global_mac = 4 * r * c * c + 2 * r * r * c + 2 * r * c * c * cfg['model']['mlp_ratio']
    gate = c * c * cfg['model']['gate_ratio'] + 2 * c * cfg['model']['gate_ratio']
    core = {'cnn': local, 'transformer': global_mac, 'jct': local + global_mac + gate}[kind]
    return {'matrix_macs_per_sample': stem + core + post + head,
            'matrix_flops_2_per_mac': 2 * (stem + core + post + head),
            'excluded': 'bias,softmax,GELU,ReLU,norm,pooling,gate/fusion elementwise operations; not total hardware FLOPs'}


# %% training_core
class RebalancedBatchSampler:
    def __init__(self, sampler, batch_size=32):
        self.original = BatchSampler(sampler, batch_size, drop_last=False)
        self.batch_size = batch_size

    def __len__(self):
        return len(self.original)

    def __iter__(self):
        previous = None
        for batch in self.original:
            if previous is None:
                previous = batch
            elif len(batch) < self.batch_size / 2:
                combined = previous + batch
                midpoint = len(combined) // 2
                yield combined[:midpoint]
                yield combined[midpoint:]
                previous = None
            else:
                yield previous
                previous = batch
        if previous is not None:
            yield previous


def order_seed(cfg, epoch):
    # Excludes budget, architecture and initialization seed: paired sample order.
    return int(fingerprint(['v3_training_order', cfg['training']['order_seed'], epoch])[:8], 16)


def make_loaders(data, budget, cfg, epoch, include_test=False):
    datasets = {name: BeamMeasurementDataset(data['features'][budget], data['source'] / 'labels.npy',
                data['splits'][name], budget) for name in ('train', 'validation')}
    generator = torch.Generator().manual_seed(order_seed(cfg, epoch))
    loaders = {'train': DataLoader(datasets['train'], batch_sampler=RebalancedBatchSampler(
                RandomSampler(datasets['train'], generator=generator), cfg['training']['batch_size']),
                generator=generator, num_workers=0, pin_memory=torch.cuda.is_available()),
               'validation': DataLoader(datasets['validation'], batch_size=cfg['runtime']['evaluation_batch_size'],
                shuffle=False, num_workers=0, generator=torch.Generator().manual_seed(1), pin_memory=torch.cuda.is_available())}
    if include_test:
        raise RuntimeError('Test loading is isolated in the explicit final-test function')
    return loaders


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def state_hash(state):
    result = hashlib.sha256()
    for name, value in sorted(state.items()):
        result.update(name.encode())
        result.update(str(value.dtype).encode())
        result.update(value.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def to_cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {k: to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(to_cpu(v) for v in value)
    return value


def capture_rng():
    state = np.random.get_state()
    return {'python': random.getstate(), 'numpy': {'algorithm': state[0], 'keys': state[1].tolist(),
        'position': state[2], 'gauss_flag': state[3], 'gauss': state[4]},
        'cpu': torch.get_rng_state(), 'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(rng):
    random.setstate(rng['python'])
    n = rng['numpy']
    np.random.set_state((n['algorithm'], np.asarray(n['keys'], dtype=np.uint32), n['position'], n['gauss_flag'], n['gauss']))
    torch.set_rng_state(rng['cpu'].cpu())
    if rng['cuda']:
        if len(rng['cuda']) != torch.cuda.device_count():
            raise RuntimeError('Resume requires the same visible GPU count')
        torch.cuda.set_rng_state_all([s.cpu() for s in rng['cuda']])


def save_checkpoint(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.partial_' + uuid4().hex)
    torch.save(to_cpu(payload), temporary)
    os.replace(temporary, path)


def runtime_identity(device):
    return {'python': platform.python_version(), 'torch': str(torch.__version__), 'numpy': np.__version__,
            'cuda': torch.version.cuda, 'device': str(device),
            'gpu_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else None,
            'capability': list(torch.cuda.get_device_capability(device)) if device.type == 'cuda' else None,
            'visible_cuda_count': torch.cuda.device_count(),
            'deterministic': torch.are_deterministic_algorithms_enabled(), 'tf32': torch.backends.cuda.matmul.allow_tf32}


def optimizer_for(model, cfg):
    t = cfg['training']
    return torch.optim.SGD(model.parameters(), lr=t['learning_rate'], momentum=t['momentum'],
        weight_decay=t['weight_decay'], dampening=0, nesterov=False, foreach=False)


def criterion_for(cfg):
    return nn.CrossEntropyLoss(reduction='sum', label_smoothing=cfg['training']['label_smoothing'])


def checked_logits(model, x, y, device):
    if x.dtype != torch.float32 or y.dtype != torch.int64 or y.shape != (len(x),) or bool(((y < 0) | (y >= 64)).any()):
        raise ValueError('Expected float32 inputs and global int64 labels0..63')
    x, y = x.to(device), y.to(device)
    logits = model(x)
    if logits.shape != (len(y), 64) or not bool(torch.isfinite(logits).all()):
        raise FloatingPointError('Invalid/nonfinite global64-class logits')
    return logits, y


def correct_counts(logits, y, top_k):
    ranked = torch.argsort(logits.detach(), dim=1, descending=True, stable=True)
    return {str(k): int((ranked[:, :k] == y[:, None]).any(dim=1).sum()) for k in top_k}


def finish_metrics(loss_sum, samples, counts):
    if samples <= 0 or not math.isfinite(loss_sum) or loss_sum < 0 or any(not 0 <= c <= samples for c in counts.values()):
        raise FloatingPointError('Invalid metric accumulation')
    return {'loss': loss_sum / samples, 'accuracy': counts['1'] / samples, 'samples': samples,
            'top_k': {k: v / samples for k, v in counts.items()}}


def train_epoch(model, loader, optimizer, criterion, device, cfg, max_batches=None):
    model.train()
    total, samples, counts, norms, sizes = 0., 0, {'1': 0}, [], []
    stream = loader if max_batches is None else itertools.islice(loader, max_batches)
    for x, y in stream:
        optimizer.zero_grad(set_to_none=True)
        logits, y = checked_logits(model, x, y, device)
        loss = criterion(logits, y)
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError('Nonfinite training cross entropy')
        (loss / len(y)).backward()
        gradients = []
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                if parameter.grad is None:
                    raise RuntimeError('Disconnected parameter: ' + name)
                gradients.append(parameter.grad.detach().reshape(-1))
        gradient = torch.cat(gradients)
        if not bool(torch.isfinite(gradient).all()):
            raise FloatingPointError('Nonfinite gradient; no optimizer update performed')
        norms.append(float(gradient.double().norm()))
        optimizer.step()
        floating_state = torch.cat([value.detach().reshape(-1) for value in model.state_dict().values() if value.is_floating_point()])
        if not bool(torch.isfinite(floating_state).all()):
            raise FloatingPointError('Nonfinite model state after update')
        total += float(loss.detach())
        samples += len(y); counts['1'] += correct_counts(logits, y, [1])['1']; sizes.append(len(y))
    result = finish_metrics(total, samples, counts)
    result.update(max_gradient_l2_norm=max(norms), zero_gradient_batches=sum(n == 0 for n in norms),
                  train_batch_count=len(sizes), train_batch_size_min=min(sizes), train_batch_size_max=max(sizes),
                  train_tail_batch_sizes_json=json.dumps(sizes[-2:]))
    return result


def evaluate(model, loader, criterion, device, top_k, max_batches=None):
    model.eval()
    total, samples, counts = 0., 0, {str(k): 0 for k in top_k}
    stream = loader if max_batches is None else itertools.islice(loader, max_batches)
    with torch.no_grad():
        for x, y in stream:
            logits, y = checked_logits(model, x, y, device)
            loss = criterion(logits, y)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Nonfinite evaluation cross entropy')
            local = correct_counts(logits, y, top_k)
            total += float(loss); samples += len(y)
            for k in counts:
                counts[k] += local[k]
    return finish_metrics(total, samples, counts)


# %% experiment_runner
HISTORY_FIELDS = ['mode', 'budget', 'model', 'seed', 'epoch', 'batch_order_seed', 'train_loss',
    'train_accuracy', 'train_samples', 'validation_loss', 'validation_accuracy', 'validation_samples',
    'validation_top_k_json', 'learning_rate', 'train_seconds', 'validation_seconds',
    'gpu_peak_allocated_bytes', 'gpu_peak_reserved_bytes', 'max_gradient_l2_norm',
    'zero_gradient_batches', 'train_batch_count', 'train_batch_size_min', 'train_batch_size_max',
    'train_tail_batch_sizes_json']


def scientific_protocol(cfg, data):
    if not isinstance(SOURCE_SHA256, str) or len(SOURCE_SHA256) != 64:
        raise RuntimeError('The notebook/build must record the actual V3 source hash')
    return {'engine': ENGINE, 'source_sha256': SOURCE_SHA256, 'data_id': data['data_id'],
            'dataset_id': DATASET_ID, 'split_signature': SPLIT_SIGNATURE,
            'features': data['manifest']['features'], 'measurement': cfg['measurement'], 'model': cfg['model'],
            'training': {k: v for k, v in cfg['training'].items() if k not in ('smoke', 'pilot', 'full')},
            'evaluation': cfg['evaluation'], 'input': 'native_measured_M_only_B1M', 'classes': 64}


def experiment_paths(cfg, data, mode=None):
    mode = cfg['execution']['mode'] if mode is None else mode
    if mode not in ('smoke', 'pilot', 'full'):
        raise ValueError('Experiment mode must be smoke, pilot or full')
    protocol = scientific_protocol(cfg, data)
    plan = {'mode': mode, 'budgets': cfg['measurement']['budgets'], 'models': ['cnn', 'transformer', 'jct'],
            **cfg['training'][mode]}
    pid, plan_id = fingerprint(protocol), fingerprint(plan)[:12]
    root = data['output_root'] / 'experiments' / cfg['execution']['run_label'] / pid / mode / plan_id
    return root, protocol, plan


def current_preflight(cfg, data, device):
    validate_config(cfg)
    if device.type != 'cuda' or not cfg['runtime']['require_cuda']:
        raise RuntimeError('Research experiments require verified CUDA; CPU runs are unit fixtures only')
    if (not torch.are_deterministic_algorithms_enabled() or torch.backends.cuda.matmul.allow_tf32
            or torch.backends.cudnn.allow_tf32 or torch.backends.cudnn.benchmark):
        raise RuntimeError('Restore the declared deterministic float32 runtime policy')
    unit = data.get('unit_report')
    if not unit or unit['status'] != 'PASS_ARTIFICIAL_V3_UNIT_TESTS_ONLY' or unit['model_config'] != cfg['model'] or unit['budgets'] != cfg['measurement']['budgets'] or unit['device'] != str(device):
        raise RuntimeError('Run the matching current-device V3 verification cell first')
    if not data.get('runtime_report') or data['runtime_report']['status'] != 'PASS_CURRENT_ARITHMETIC_AND_AUTOGRAD':
        raise RuntimeError('Run current environment verification first')
    if data['manifest']['status'] != 'VERIFIED_REAL_ORIGINAL_POWERS_AND_MEASURED_ONLY_FEATURES':
        raise RuntimeError('Original dataset verification has not completed')
    if not complete_files(data['source'], expected_source_files()):
        raise ValueError('Original source bytes changed after preparation')
    for budget, path in data['features'].items():
        if file_hash(path) != data['manifest']['features'][str(budget)]['sha256']:
            raise ValueError('Prepared measured-only input bytes changed')
    return 'PASS_VERIFIED_ORIGINAL_DATA_CURRENT_RUNTIME_AND_ARCHITECTURES'


def fit_one(data, cfg, device, root, protocol, plan, budget, kind, seed):
    """Atomic epoch checkpoints; test observations never enter this routine."""
    seed_all(seed)
    family = build_models(budget, cfg, seed)
    model = family.pop(kind).to(device)
    del family
    optimizer, criterion = optimizer_for(model, cfg), criterion_for(cfg)
    folder = root / f'M{budget}' / kind / f'seed_{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    last = folder / 'last.pt'
    metadata = {'protocol_id': fingerprint(protocol), 'mode': plan['mode'], 'budget': budget,
                'model': kind, 'seed': seed, 'epochs': plan['epochs'], 'runtime': runtime_identity(device),
                'initial_state_hash': state_hash(model.state_dict())}
    history, best_state, best_accuracy, best_epoch = [], None, None, None
    start_epoch = 1
    if last.exists():
        if not cfg['execution']['resume']:
            raise FileExistsError('Checkpoint exists; enable matching resume or choose another run_label')
        saved = torch.load(last, map_location='cpu', weights_only=True)
        if saved['schema'] != ENGINE or saved['metadata'] != metadata:
            raise ValueError('Checkpoint protocol/runtime/initialization mismatch; do not overwrite it')
        model.load_state_dict(saved['model_state'], strict=True)
        optimizer.load_state_dict(saved['optimizer_state'])
        restore_rng(saved['rng'])
        history, best_state = saved['history'], saved['best_state']
        best_accuracy, best_epoch = saved['best_accuracy'], saved['best_epoch']
        start_epoch = saved['epoch'] + 1
        if [r['epoch'] for r in history] != list(range(1, start_epoch)):
            raise ValueError('Checkpoint history has missing or duplicate epochs')
        atomic_csv(folder / 'epochs.csv', history, HISTORY_FIELDS)
    elif any((folder / name).exists() for name in ('epochs.csv', 'run_summary.json', 'best_validation.pt')):
        raise RuntimeError('Derived results exist without last.pt; restore matching checkpoint')
    for epoch in range(start_epoch, plan['epochs'] + 1):
        loaders = make_loaders(data, budget, cfg, epoch)
        if device.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        train = train_epoch(model, loaders['train'], optimizer, criterion, device, cfg,
                            plan.get('train_batches'))
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        train_seconds = time.perf_counter() - started
        started = time.perf_counter()
        validation = evaluate(model, loaders['validation'], criterion, device, cfg['evaluation']['top_k'],
                              plan.get('validation_batches'))
        if device.type == 'cuda':
            torch.cuda.synchronize(device)
        validation_seconds = time.perf_counter() - started
        if plan['mode'] != 'smoke' and (train['samples'] != len(data['splits']['train']) or validation['samples'] != len(data['splits']['validation'])):
            raise RuntimeError('Every full epoch must cover the exact saved train/validation split')
        if best_accuracy is None or validation['accuracy'] > best_accuracy:
            best_accuracy, best_epoch = validation['accuracy'], epoch
            best_state = to_cpu(model.state_dict())
        row = {'mode': plan['mode'], 'budget': budget, 'model': kind, 'seed': seed, 'epoch': epoch,
            'batch_order_seed': order_seed(cfg, epoch), 'train_loss': train['loss'], 'train_accuracy': train['accuracy'],
            'train_samples': train['samples'], 'validation_loss': validation['loss'],
            'validation_accuracy': validation['accuracy'], 'validation_samples': validation['samples'],
            'validation_top_k_json': json.dumps(validation['top_k']), 'learning_rate': optimizer.param_groups[0]['lr'],
            'train_seconds': train_seconds, 'validation_seconds': validation_seconds,
            'gpu_peak_allocated_bytes': torch.cuda.max_memory_allocated(device) if device.type == 'cuda' else None,
            'gpu_peak_reserved_bytes': torch.cuda.max_memory_reserved(device) if device.type == 'cuda' else None,
            **{key: train[key] for key in HISTORY_FIELDS if key in train and key not in ('train_loss', 'train_accuracy')}}
        history.append(row)
        save_checkpoint(last, {'schema': ENGINE, 'metadata': metadata, 'epoch': epoch,
            'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(), 'rng': capture_rng(),
            'history': history, 'best_accuracy': best_accuracy, 'best_epoch': best_epoch, 'best_state': best_state})
        atomic_csv(folder / 'epochs.csv', history, HISTORY_FIELDS)
        print(f"{plan['mode']} M={budget} {kind} seed={seed} epoch={epoch}/{plan['epochs']} "
              f"train_loss={train['loss']:.5f} val_acc={validation['accuracy']:.6f} "
              f"max_grad={train['max_gradient_l2_norm']:.3f}", flush=True)
    if len(history) != plan['epochs'] or best_state is None:
        raise RuntimeError('Incomplete run history')
    best_path = folder / 'best_validation.pt'
    if best_path.is_file():
        previous = torch.load(best_path, map_location='cpu', weights_only=True)
        if (previous['schema'] != ENGINE or previous['metadata'] != metadata or previous['selected_epoch'] != best_epoch
                or state_hash(previous['model_state']) != state_hash(best_state)):
            raise ValueError('Existing best checkpoint differs; preserve it for inspection')
        # Preserve exact checkpoint bytes so cached held-out results stay valid.
    else:
        save_checkpoint(best_path, {'schema': ENGINE, 'metadata': metadata,
                        'selected_epoch': best_epoch, 'model_state': best_state})
    summary = {'status': 'COMPLETE', **metadata, 'epochs_completed': len(history),
               'best_validation_epoch': best_epoch, 'best_validation_accuracy': best_accuracy,
               'test_evaluated': False, 'directory': str(folder)}
    atomic_json(folder / 'run_summary.json', summary)
    del model, optimizer
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return summary, history


def evaluate_measurement_baseline(data, cfg, split):
    if split not in ('validation', 'test'):
        raise ValueError('Only clearly identified validation or held-out baseline')
    indices = data['splits'][split]
    result = []
    for budget in cfg['measurement']['budgets']:
        subset = beam_subset(budget)
        correct, coverage, gain_sum = 0, 0, 0.
        for start in range(0, len(indices), cfg['runtime']['feature_chunk_size']):
            selected = indices[start:start + cfg['runtime']['feature_chunk_size']]
            powers = np.asarray(data['powers'][data['rows'][selected]])
            y = np.asarray(data['labels'][selected])
            predicted = strongest_measured(powers, subset)
            correct += int(np.sum(predicted == y))
            coverage += int(np.isin(y, subset).sum())
            gain_sum += float((powers[np.arange(len(predicted)), predicted] / powers.max(axis=1)).sum())
        result.append({'budget': budget, 'split': split, 'samples': len(indices),
            'strongest_measured_accuracy': correct / len(indices), 'target_in_measured_subset_fraction': coverage / len(indices),
            'normalized_beam_gain': gain_sum / len(indices), 'measurement_fraction': budget / 64,
            'measurement_count_reduction_fraction': 1 - budget / 64})
    return result


def run_experiments(cfg, data, device):
    if cfg['execution']['mode'] not in ('smoke', 'pilot', 'full') or not cfg['execution']['allow_training']:
        print('V3 training is disabled; no research experiment started.')
        return {'status': 'NOT_RUN_DISABLED'}
    current_preflight(cfg, data, device)
    root, protocol, plan = experiment_paths(cfg, data)
    if plan['mode'] in ('pilot', 'full'):
        smoke_root, smoke_protocol, smoke_plan = experiment_paths(cfg, data, 'smoke')
        path = smoke_root / 'experiment_manifest.json'
        if not path.is_file():
            raise RuntimeError('First complete the matching real-data smoke plan for all budgets/models')
        smoke = json.loads(path.read_text())
        if smoke.get('status') != 'COMPLETE' or smoke.get('protocol_id') != fingerprint(protocol) or smoke.get('plan') != smoke_plan:
            raise RuntimeError('Smoke evidence is incomplete or differs from the current protocol')
        validate_run_matrix(smoke)
    root.mkdir(parents=True, exist_ok=True)
    lock = {'protocol': protocol, 'plan': plan}
    lock_path = root / 'locked_protocol_and_plan.json'
    if lock_path.is_file() and json.loads(lock_path.read_text()) != lock:
        raise ValueError('Existing experiment lock differs')
    atomic_json(lock_path, lock)
    atomic_json(root / ('invocation_' + uuid4().hex + '.json'), {'utc': datetime.now(timezone.utc).isoformat(),
        'config': cfg, 'runtime': runtime_identity(device), 'data_manifest': data['manifest']})
    costs = []
    for budget in plan['budgets']:
        for kind, model in build_models(budget, cfg, plan['seeds'][0]).items():
            costs.append({'budget': budget, 'model': kind, 'parameters': parameter_count(model), **model_cost(kind, budget, cfg)})
    old_manifest = json.loads((root / 'experiment_manifest.json').read_text()) if (root / 'experiment_manifest.json').is_file() else None
    prior_test = old_manifest.get('test_evaluation', 'NOT_RUN') if old_manifest and old_manifest.get('plan') == plan and old_manifest.get('protocol_id') == fingerprint(protocol) else 'NOT_RUN'
    manifest = {'status': 'RUNNING', 'record_type': 'REAL_DATA_V3_BEAM_OVERHEAD_STUDY',
        'protocol_id': fingerprint(protocol), 'plan': plan, 'runs': [], 'architecture_costs': costs,
        'result_root': str(root), 'test_evaluation': prior_test, 'reproduction_claim': 'NOT_A_FIGURE8_REPRODUCTION',
        'hypothesis_status': 'JCT_ADVANTAGE_NOT_ASSUMED'}
    all_history = []
    atomic_json(root / 'experiment_manifest.json', manifest)
    try:
        for budget in plan['budgets']:
            for kind in plan['models']:
                for seed in plan['seeds']:
                    summary, history = fit_one(data, cfg, device, root, protocol, plan, budget, kind, seed)
                    manifest['runs'].append(summary)
                    all_history.extend(history)
                    atomic_csv(root / 'all_epoch_metrics.csv', all_history, HISTORY_FIELDS)
                    atomic_json(root / 'experiment_manifest.json', manifest)
        expected = len(plan['budgets']) * 3 * len(plan['seeds']) * plan['epochs']
        if len(all_history) != expected:
            raise ValueError('Incomplete epoch matrix; no successful completion claim')
        if plan['mode'] != 'smoke':
            baseline = evaluate_measurement_baseline(data, cfg, 'validation')
            atomic_csv(root / 'baseline_validation.csv', baseline, list(baseline[0]))
        manifest['status'] = 'COMPLETE'
    except BaseException as exc:
        manifest['status'] = 'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED'
        manifest['failure_type'] = type(exc).__name__
        atomic_json(root / 'experiment_manifest.json', manifest)
        raise
    atomic_json(root / 'experiment_manifest.json', manifest)
    print('Actual V3 plan complete:', root)
    return manifest


# %% held_out_test
def finalize_test(cfg, data, device):
    """Explicit one-time held-out evaluation after the complete frozen full plan."""
    if not cfg['execution']['allow_final_test']:
        print('Held-out test is disabled. Freeze/review the full protocol before enabling it.')
        return None
    if cfg['execution']['mode'] != 'full':
        raise RuntimeError('Final test requires the full >=5-seed study, never smoke/pilot')
    current_preflight(cfg, data, device)
    root, protocol, plan = experiment_paths(cfg, data, 'full')
    path = root / 'experiment_manifest.json'
    if not path.is_file():
        raise FileNotFoundError('No full experiment exists')
    manifest = json.loads(path.read_text())
    validate_run_matrix(manifest)
    expected = {(m, k, s) for m in plan['budgets'] for k in plan['models'] for s in plan['seeds']}
    if manifest['status'] != 'COMPLETE' or manifest['protocol_id'] != fingerprint(protocol) or manifest['plan'] != plan or len(manifest['runs']) != len(expected) or {(r['budget'], r['model'], r['seed']) for r in manifest['runs']} != expected:
        raise RuntimeError('Only the complete matching full plan can use the test set')
    results = []
    for budget, kind, seed in sorted(expected):
        folder = root / f'M{budget}' / kind / f'seed_{seed}'
        cp = folder / 'best_validation.pt'
        identity = {'protocol_id': manifest['protocol_id'], 'checkpoint_sha256': file_hash(cp),
                    'budget': budget, 'model': kind, 'seed': seed, 'split_signature': SPLIT_SIGNATURE}
        target = folder / 'final_test.json'
        if target.is_file():
            result = json.loads(target.read_text())
            if result['identity'] != identity:
                raise ValueError('Existing final test belongs to different frozen weights/data; do not overwrite it')
        else:
            saved = torch.load(cp, map_location='cpu', weights_only=True)
            metadata = saved['metadata']
            if saved['schema'] != ENGINE or any(metadata[k] != identity[k] for k in ('protocol_id', 'budget', 'model', 'seed')):
                raise ValueError('Held-out checkpoint identity mismatch')
            model = build_models(budget, cfg, seed)[kind].to(device)
            model.load_state_dict(saved['model_state'], strict=True)
            model.eval()
            test = BeamMeasurementDataset(data['features'][budget], data['source'] / 'labels.npy', data['splits']['test'], budget)
            loader = DataLoader(test, batch_size=cfg['runtime']['evaluation_batch_size'], shuffle=False,
                                num_workers=0, generator=torch.Generator().manual_seed(2026))
            loss, total, counts, gain_sum, offset = criterion_for(cfg), 0., {str(k): 0 for k in cfg['evaluation']['top_k']}, 0., 0
            with torch.no_grad():
                for x, y in loader:
                    logits, y = checked_logits(model, x, y, device)
                    total += float(loss(logits, y))
                    local = correct_counts(logits, y, cfg['evaluation']['top_k'])
                    for key in counts:
                        counts[key] += local[key]
                    if cfg['evaluation']['normalized_beam_gain']:
                        global_idx = data['splits']['test'][offset:offset + len(y)]
                        powers = np.asarray(data['powers'][data['rows'][global_idx]])
                        pred = logits.argmax(dim=1).cpu().numpy()
                        gain_sum += float((powers[np.arange(len(y)), pred] / powers.max(axis=1)).sum())
                    offset += len(y)
            if offset != len(test):
                raise RuntimeError('Incomplete held-out evaluation')
            metrics = finish_metrics(total, offset, counts)
            result = {'identity': identity, 'selected_epoch': saved['selected_epoch'], 'metrics': metrics,
                      'normalized_beam_gain': gain_sum / offset if cfg['evaluation']['normalized_beam_gain'] else None,
                      'runtime': runtime_identity(device), 'used_for_selection': False}
            atomic_json(target, result)
            del model
        results.append({'budget': budget, 'model': kind, 'seed': seed, 'selected_epoch': result['selected_epoch'],
                        'test_accuracy': result['metrics']['accuracy'], 'test_loss': result['metrics']['loss'],
                        'test_samples': result['metrics']['samples'], 'normalized_beam_gain': result['normalized_beam_gain']})
    atomic_csv(root / 'final_test_per_seed.csv', results, list(results[0]))
    baseline_path = root / 'baseline_test.csv'
    if not baseline_path.is_file():
        baseline = evaluate_measurement_baseline(data, cfg, 'test')
        atomic_csv(baseline_path, baseline, list(baseline[0]))
    manifest['test_evaluation'] = 'COMPLETE_CACHED_FINAL_HELD_OUT_EVALUATION'
    atomic_json(path, manifest)
    print('Actual frozen held-out evaluation saved:', root)
    return results


# %% statistics_plotting
def seed_summary(values, confidence=.95):
    from scipy.stats import t as student_t
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or not 0 < confidence < 1:
        raise ValueError('Need nonempty finite per-seed values and valid confidence')
    n, mean = len(x), float(x.mean())
    if n == 1:
        return {'n': 1, 'mean': mean, 'sample_std': None, 'ci_lower': None, 'ci_upper': None}
    std = float(x.std(ddof=1))
    half = float(student_t.ppf((1 + confidence) / 2, n - 1)) * std / math.sqrt(n)
    return {'n': n, 'mean': mean, 'sample_std': std, 'ci_lower': mean - half, 'ci_upper': mean + half}


def validate_epoch_records(rows, plan):
    expected = {(m, k, s, e) for m in plan['budgets'] for k in plan['models']
                for s in plan['seeds'] for e in range(1, plan['epochs'] + 1)}
    keys = [(int(r['budget']), r['model'], int(r['seed']), int(r['epoch'])) for r in rows]
    if len(keys) != len(expected) or set(keys) != expected:
        raise ValueError('Missing, duplicate or unexpected model/budget/seed/epoch records')
    for row in rows:
        if row['mode'] != plan['mode']:
            raise ValueError('Mixed execution modes')
        if plan['mode'] in ('pilot', 'full') and (int(row['train_samples']) != 341794 or int(row['validation_samples']) != 97655):
            raise ValueError('A full-data epoch must use the exact original train/validation cohort')
        for key in ('train_accuracy', 'validation_accuracy'):
            value = float(row[key])
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError('Accuracy must be finite fractions, not percentages')
        for key in ('train_loss', 'validation_loss'):
            value = float(row[key])
            if not math.isfinite(value) or value < 0:
                raise ValueError('Loss must be finite and nonnegative')
    return True


def validate_run_matrix(manifest):
    plan = manifest['plan']
    if (len(plan['budgets']) != len(set(plan['budgets'])) or len(plan['seeds']) != len(set(plan['seeds']))
            or plan['models'] != ['cnn', 'transformer', 'jct']):
        raise ValueError('Duplicate budgets/seeds or unexpected models in plan')
    expected = {(m, k, s) for m in plan['budgets'] for k in plan['models'] for s in plan['seeds']}
    runs = manifest['runs']
    keys = [(int(r['budget']), r['model'], int(r['seed'])) for r in runs]
    if (manifest['status'] != 'COMPLETE' or len(keys) != len(expected) or set(keys) != expected
            or any(r['status'] != 'COMPLETE' or r['epochs_completed'] != plan['epochs']
                   or r['mode'] != plan['mode'] or r['protocol_id'] != manifest['protocol_id'] for r in runs)):
        raise ValueError('Incomplete or failed run matrix cannot enter reported statistics')
    return True


def read_completed_results(root):
    root = Path(root)
    if not (root / 'experiment_manifest.json').is_file():
        raise FileNotFoundError('Results pending: no actual experiment manifest at ' + str(root))
    manifest = json.loads((root / 'experiment_manifest.json').read_text())
    if manifest.get('record_type') != 'REAL_DATA_V3_BEAM_OVERHEAD_STUDY':
        raise ValueError('Only actual V3 experiment records can generate research figures')
    validate_run_matrix(manifest)
    plan = manifest['plan']
    if plan['mode'] == 'smoke':
        raise ValueError('Smoke minibatch metrics are not research learning curves')
    if plan['mode'] == 'full' and (plan['epochs'] != 30 or len(plan['seeds']) < 5):
        raise ValueError('Full study requires30 epochs and >=5 paired seeds')
    lock = json.loads((root / 'locked_protocol_and_plan.json').read_text())
    if lock['plan'] != plan or fingerprint(lock['protocol']) != manifest['protocol_id']:
        raise ValueError('Result manifest differs from locked protocol')
    with (root / 'all_epoch_metrics.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    validate_epoch_records(rows, plan)
    return manifest, lock, rows


def summarize_results(root, split='validation'):
    manifest, lock, rows = read_completed_results(root)
    root = Path(root)
    plan, confidence = manifest['plan'], lock['protocol']['evaluation']['confidence']
    epochs = []
    for m in plan['budgets']:
        for kind in plan['models']:
            for epoch in range(1, plan['epochs'] + 1):
                selected = [r for r in rows if int(r['budget']) == m and r['model'] == kind and int(r['epoch']) == epoch]
                for prefix in ('train', 'validation'):
                    for metric in ('loss', 'accuracy'):
                        epochs.append({'budget': m, 'model': kind, 'epoch': epoch, 'split': prefix,
                            'metric': metric, **seed_summary([float(r[prefix + '_' + metric]) for r in selected], confidence)})
    if split == 'validation':
        values = {(m, k, s): float(next(r for r in rows if int(r['budget']) == m and r['model'] == k
                    and int(r['seed']) == s and int(r['epoch']) == plan['epochs'])['validation_accuracy'])
                  for m in plan['budgets'] for k in plan['models'] for s in plan['seeds']}
        definition = 'Validation accuracy at final planned epoch; not best-checkpoint/test accuracy'
    elif split == 'test':
        if manifest['test_evaluation'] != 'COMPLETE_CACHED_FINAL_HELD_OUT_EVALUATION':
            raise RuntimeError('Primary held-out figures pending explicit final-test completion; no validation fallback')
        with (root / 'final_test_per_seed.csv').open(newline='') as f:
            test = list(csv.DictReader(f))
        keys = [(int(r['budget']), r['model'], int(r['seed'])) for r in test]
        expected = {(m, k, s) for m in plan['budgets'] for k in plan['models'] for s in plan['seeds']}
        if len(keys) != len(expected) or set(keys) != expected:
            raise ValueError('Missing/duplicate final held-out runs')
        values = {key: float(row['test_accuracy']) for key, row in zip(keys, test)}
        if any(int(row['test_samples']) != 48829 for row in test):
            raise ValueError('Incorrect held-out sample count')
        if any(not math.isfinite(v) or not 0 <= v <= 1 for v in values.values()):
            raise ValueError('Invalid held-out accuracy units')
        definition = 'Final held-out accuracy at each validation-selected checkpoint'
    else:
        raise ValueError('Select explicitly labeled validation or test accuracy')
    budget_stats, paired, budget_changes = [], [], []
    for m in plan['budgets']:
        for kind in plan['models']:
            budget_stats.append({'budget': m, 'model': kind, 'split': split, 'metric_definition': definition,
                'measurement_fraction': m / 64, 'measurement_count_reduction_fraction': 1 - m / 64,
                **seed_summary([values[m, kind, s] for s in plan['seeds']], confidence)})
        for other in ('cnn', 'transformer'):
            differences = [100 * (values[m, 'jct', s] - values[m, other, s]) for s in plan['seeds']]
            paired.append({'budget': m, 'split': split, 'comparison': 'jct_minus_' + other,
                'units': 'percentage_points', 'interval_policy': 'UNADJUSTED_EXPLORATORY_MULTIPLE_COMPARISONS',
                **seed_summary(differences, confidence)})
    reference_budget = max(plan['budgets'])
    for m in plan['budgets']:
        if m == reference_budget:
            continue
        for kind in plan['models']:
            changes = [100 * (values[m, kind, s] - values[reference_budget, kind, s]) for s in plan['seeds']]
            budget_changes.append({'budget': m, 'reference_budget': reference_budget, 'model': kind, 'split': split,
                'units': 'percentage_points', 'interval_policy': 'UNADJUSTED_EXPLORATORY_MULTIPLE_COMPARISONS',
                **seed_summary(changes, confidence)})
    output = root / 'exports'
    output.mkdir(exist_ok=True)
    atomic_csv(output / 'epoch_statistics.csv', epochs, list(epochs[0]))
    atomic_csv(output / f'budget_statistics_{split}.csv', budget_stats, list(budget_stats[0]))
    atomic_csv(output / f'paired_jct_differences_{split}.csv', paired, list(paired[0]))
    if budget_changes:
        atomic_csv(output / f'paired_budget_changes_{split}.csv', budget_changes, list(budget_changes[0]))
    atomic_json(output / 'experiment_metadata.json', {'manifest': manifest, 'lock': lock,
                'conditional_uncertainty': 'Across initialization seeds on one fixed split and one fixed subset design; not spatial/population or beam-selection uncertainty'})
    return manifest, epochs, budget_stats, paired


def plot_summary_panel(ax, stats, kind, label=None):
    selected = sorted([r for r in stats if r['model'] == kind], key=lambda r: r['budget'])
    x, y = [r['budget'] for r in selected], [100 * r['mean'] for r in selected]
    line = ax.plot(x, y, marker='o', label=label or kind.upper())[0]
    if all(r['ci_lower'] is not None for r in selected):
        ax.fill_between(x, [100 * r['ci_lower'] for r in selected], [100 * r['ci_upper'] for r in selected],
                        alpha=.15, color=line.get_color())
    return line


def export_figures(root, split='validation'):
    import matplotlib.pyplot as plt
    manifest, epochs, budgets, paired = summarize_results(root, split)
    root = Path(root)
    out = root / 'exports'
    prefix = 'v3_' + manifest['plan']['mode']
    plt.rcParams.update({'font.size': 10})
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for kind in ('cnn', 'transformer', 'jct'):
        plot_summary_panel(ax, budgets, kind)
    baseline = root / ('baseline_' + split + '.csv')
    if baseline.is_file():
        with baseline.open(newline='') as stream:
            b = sorted(csv.DictReader(stream), key=lambda r: int(r['budget']))
        ax.plot([int(r['budget']) for r in b], [100 * float(r['strongest_measured_accuracy']) for r in b],
                'k--s', label='Strongest measured beam')
    ax.set_xlabel('Number of physically measured beams M')
    ax.set_ylabel(split.capitalize() + ' top-1 accuracy (%)')
    ax.set_xticks(sorted(manifest['plan']['budgets']))
    ax.set_title('V3 overhead study; ' + str(len(manifest['plan']['seeds'])) + ' seed(s)')
    ax.grid(alpha=.25); ax.legend()
    fig.tight_layout()
    fig.savefig(out / f'{prefix}_accuracy_vs_measured_beams_{split}.png', dpi=300)
    fig.savefig(out / f'{prefix}_accuracy_vs_measured_beams_{split}.pdf')
    plt.show(); plt.close(fig)
    for m in manifest['plan']['budgets']:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for kind in manifest['plan']['models']:
            for ax, metric in zip(axes, ('accuracy', 'loss')):
                group = sorted([r for r in epochs if r['budget'] == m and r['model'] == kind
                                and r['split'] == 'validation' and r['metric'] == metric], key=lambda r: r['epoch'])
                line = ax.plot([r['epoch'] for r in group], [r['mean'] for r in group], label=kind.upper())[0]
                if all(r['ci_lower'] is not None for r in group):
                    ax.fill_between([r['epoch'] for r in group], [r['ci_lower'] for r in group],
                                    [r['ci_upper'] for r in group], alpha=.15, color=line.get_color())
                ax.set_xlabel('Epoch'); ax.set_ylabel('Validation ' + metric); ax.grid(alpha=.25); ax.legend()
        fig.suptitle(f'M={m}: actual validation learning curves')
        fig.tight_layout(); fig.savefig(out / f'{prefix}_learning_M{m}.png', dpi=300)
        fig.savefig(out / f'{prefix}_learning_M{m}.pdf'); plt.show(); plt.close(fig)
    costs = manifest['architecture_costs']
    atomic_csv(out / 'architecture_costs.csv', costs, list(costs[0]))
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for kind in manifest['plan']['models']:
        group = sorted([r for r in costs if r['model'] == kind], key=lambda r: r['budget'])
        ax.plot([r['budget'] for r in group], [r['matrix_macs_per_sample'] for r in group], '-o', label=kind.upper())
    ax.set_xlabel('Measured beams M'); ax.set_ylabel('Matrix MACs/sample (declared partial count)')
    ax.grid(alpha=.25); ax.legend(); fig.tight_layout()
    fig.savefig(out / f'{prefix}_matrix_compute.png', dpi=300); fig.savefig(out / f'{prefix}_matrix_compute.pdf')
    plt.show(); plt.close(fig)
    atomic_json(out / f'export_manifest_{split}.json', {p.name: file_hash(p) for p in out.iterdir() if p.suffix in ('.png', '.pdf', '.csv')})
    print('Actual V3 exports:', out)
    return {'output_directory': str(out), 'budget_statistics': budgets, 'paired_differences': paired}


def estimate_full_from_pilot(root, cfg):
    manifest, lock, rows = read_completed_results(root)
    if manifest['plan']['mode'] != 'pilot' or manifest['plan']['epochs'] < 2:
        raise ValueError('Resource extrapolation needs an actual completed pilot with >=2 epochs')
    planned_training = {k: value for k, value in cfg['training'].items() if k not in ('smoke', 'pilot', 'full')}
    if (lock['protocol']['measurement'] != cfg['measurement'] or lock['protocol']['model'] != cfg['model']
            or lock['protocol']['training'] != planned_training):
        raise ValueError('Resource extrapolation requires matching future measurement/model/training settings')
    groups = []
    for m in manifest['plan']['budgets']:
        for kind in manifest['plan']['models']:
            selected = [r for r in rows if int(r['budget']) == m and r['model'] == kind and int(r['epoch']) > 1]
            mean = float(np.mean([float(r['train_seconds']) + float(r['validation_seconds']) for r in selected]))
            groups.append({'budget': m, 'model': kind, 'post_warmup_observed_epochs': len(selected),
                'observed_mean_epoch_seconds_excluding_checkpoint_io': mean,
                'planned_full_model_epochs': cfg['training']['full']['epochs'] * len(cfg['training']['full']['seeds']),
                'extrapolated_seconds': mean * cfg['training']['full']['epochs'] * len(cfg['training']['full']['seeds'])})
    result = {'record_type': 'EXTRAPOLATION_FROM_ACTUAL_PILOT_NOT_A_RESOURCE_GUARANTEE', 'groups': groups,
              'estimated_total_seconds_excluding_io': sum(r['extrapolated_seconds'] for r in groups),
              'limits': 'Assumes same data,batch,GPU/runtime and protocol; excludes Drive/checkpoint I/O,source recovery,final test and service availability; not a billing quote.'}
    atomic_json(Path(root) / 'pilot_resource_extrapolation.json', result)
    return result


# %% unit_tests
def run_unit_tests(cfg, device):
    """Artificial vectors/index fixtures only; no DeepMIMO source is substituted."""
    global save_checkpoint
    checks, model_reports = {}, []
    original_rng = capture_rng()
    seed_all(2026)
    # Selected-column invariance, zero measurements, subset nesting and indexing.
    p = np.full((4, 64), .01, dtype=np.float64)
    p[:, beam_subset(8)] = np.arange(1., 9.)
    x, zero = measurement_features(p, beam_subset(8))
    changed = p.copy(); changed[:, 1::8] = 1e9
    np.testing.assert_array_equal(measurement_features(changed, beam_subset(8))[0], x)
    np.testing.assert_allclose(x[:, 0], np.tile(np.arange(1., 9.) / 8, (4, 1)), atol=1e-7)
    assert zero == 0 and x.shape == (4, 1, 8)
    assert not set(beam_subset(8)) - set(beam_subset(16)) and not set(beam_subset(16)) - set(beam_subset(32))
    zeros, count = measurement_features(np.zeros((2, 64)), beam_subset(8))
    assert count == 2 and np.array_equal(zeros, np.zeros((2, 1, 8), dtype=np.float32))
    assert np.array_equal(strongest_measured(p, beam_subset(8)), np.full(4, 56))
    probe = np.full((3, 64), .01)
    probe[np.arange(3), [0, 31, 63]] = 5
    mapping = np.array([2, 0, 1])
    check_power_labels(probe, mapping, np.array([63, 0, 31]), 2)
    try:
        check_power_labels(probe, mapping, np.array([0, 31, 63]), 2)
    except ValueError:
        pass
    else:
        raise AssertionError('Wrong retained-row mapping accepted')
    for invalid in (np.nan, np.inf, -1.):
        bad = p.copy(); bad[0, 0] = invalid
        try:
            measurement_features(bad, beam_subset(8))
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid measured power accepted')
    checks['measured_only_normalization_no_hidden_power_leakage_zero_policy_nested_subsets_and_global_labels'] = 'PASS'
    ids = np.array([10, 11, 12, 13, 14, 15])
    disjoint = {'train': np.array([0, 2, 5]), 'validation': np.array([1, 4]), 'test': np.array([3])}
    assert len(split_signature(disjoint, ids)) == 64
    try:
        split_signature(dict(disjoint, test=np.array([0])), ids)
    except ValueError:
        pass
    else:
        raise AssertionError('Overlapping partitions accepted')
    checks['disjoint_exhaustive_saved_split_signature_guard'] = 'PASS'
    # Raw-logit CE, known analytical gradient and sample-weighted metric accounting.
    logits = torch.zeros(2, 64, dtype=torch.float64, requires_grad=True)
    targets = torch.tensor([0, 63])
    loss = nn.CrossEntropyLoss(reduction='sum')(logits, targets) / 2
    torch.testing.assert_close(loss, torch.tensor(math.log(64), dtype=torch.float64))
    loss.backward()
    known = torch.full((2, 64), 1 / 128, dtype=torch.float64)
    known[0, 0] -= .5; known[1, 63] -= .5
    torch.testing.assert_close(logits.grad, known)
    metric = finish_metrics(8., 4, {'1': 3, '3': 4})
    assert metric['loss'] == 2 and metric['accuracy'] == .75
    tie = correct_counts(torch.zeros(1, 64), torch.tensor([0]), [1, 3])
    assert tie == {'1': 1, '3': 1}
    checks['raw_logit_CE_known_gradient_weighted_metrics_and_low_index_ties'] = 'PASS'
    # Exact DataLoader order, coverage and tail policy without data vectors.
    for n in (1, 32, 34, 48, 64, 98, 341794):
        indices = torch.arange(n)
        a = list(DataLoader(indices, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(17)))
        gen = torch.Generator().manual_seed(17)
        b = list(DataLoader(indices, batch_sampler=RebalancedBatchSampler(RandomSampler(indices, generator=gen), 32), generator=gen))
        assert torch.equal(torch.cat(a), torch.cat(b)) and len(a) == len(b)
        assert len(torch.unique(torch.cat(b))) == n
        if n in (34, 98, 341794):
            assert [len(v) for v in b[-2:]] == [17, 17]
    checks['sampler_same_order_coverage_updates_and_rebalanced_tail'] = 'PASS'
    cfg_model = cfg['model']; c, r, g = cfg_model['width'], cfg_model['mlp_ratio'], cfg_model['gate_ratio']
    expected_params = {'cnn': 4*c*c + 72*c + 64,
                       'transformer': (5+2*r)*c*c + (78+r)*c + 64,
                       'jct': (8+2*r+g)*c*c + (79+r+3*g)*c + 66}
    initial_hashes = {}
    for budget in cfg['measurement']['budgets']:
        models = build_models(budget, cfg, 42)
        assert len({m.stem_conv.weight.data_ptr() for m in models.values()}) == 3
        for kind, cpu in models.items():
            assert parameter_count(cpu) == expected_params[kind]
            h = state_hash(cpu.state_dict())
            if kind in initial_hashes:
                assert h == initial_hashes[kind], 'Initial weights must match across budgets for a paired seed'
            initial_hashes[kind] = h
            fx = torch.linspace(0, 1, 4 * budget).reshape(4, 1, budget)
            fy = torch.tensor([0, 63, 2, 62], dtype=torch.int64)
            cpu.eval()
            with torch.no_grad():
                reference, shapes = cpu(fx, return_shapes=True)
            model = copy.deepcopy(cpu).to(device)
            model.eval()
            before = state_hash(model.state_dict())
            with torch.no_grad():
                actual = model(fx.to(device)).cpu()
            torch.testing.assert_close(actual, reference, rtol=2e-4, atol=2e-5)
            assert actual.shape == (4, 64) and state_hash(model.state_dict()) == before
            assert shapes['stem_pool'] == [4, c, budget // 2]
            opt = optimizer_for(model, cfg)
            original_parameters = [p.detach().clone() for p in model.parameters()]
            batch = [(fx, fy)]
            metrics = train_epoch(model, batch, opt, criterion_for(cfg), device, cfg)
            assert metrics['max_gradient_l2_norm'] > 0 and metrics['zero_gradient_batches'] == 0
            assert any(not torch.equal(a, b) for a, b in zip(original_parameters, model.parameters()))
            assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
            model_reports.append({'budget': budget, 'model': kind, 'parameters': parameter_count(cpu),
                                  'shapes': shapes, **model_cost(kind, budget, cfg)})
        attention = models['transformer'].core.attention
        tokens = torch.linspace(0, 1, 3 * c).reshape(1, 3, c)
        q = attention.q_proj(tokens).reshape(1, 3, attention.heads, attention.head_dim).transpose(1, 2)
        k = attention.k_proj(tokens).reshape(1, 3, attention.heads, attention.head_dim).transpose(1, 2)
        v = attention.v_proj(tokens).reshape(1, 3, attention.heads, attention.head_dim).transpose(1, 2)
        reference = torch.nn.functional.scaled_dot_product_attention(q, k, v, dropout_p=0)
        reference = attention.out_proj(reference.transpose(1, 2).reshape(1, 3, c))
        torch.testing.assert_close(attention(tokens), reference, rtol=1e-5, atol=1e-6)
    gate = copy.deepcopy(build_models(8, cfg, 42)['jct'].core.gate)
    with torch.no_grad():
        for parameter in gate.parameters():
            parameter.zero_()
        gate.fc1.weight[:c, :c] = torch.eye(c)
        gate.fc2.weight[0, :c] = 1
        gate.fc2.weight[1, :c] = -1
        weights = gate(torch.stack([torch.zeros(c, 4), torch.ones(c, 4)]))
    torch.testing.assert_close(weights.sum(dim=1), torch.ones(2))
    assert bool(((weights >= 0) & (weights <= 1)).all()) and weights[1, 0] > weights[0, 0]
    checks['all_budgets_models_shapes_parameters_paired_initialization_finite_gradients_updates_eval_and_attention_gate'] = 'PASS'
    # Known df1 Student-t critical value equals cot(pi*alpha/2).
    interval = seed_summary([.2, .4], .95)
    half = .1 / math.tan(math.pi * .025)
    assert abs(interval['ci_lower'] - (.3 - half)) < 1e-8 and abs(interval['ci_upper'] - (.3 + half)) < 1e-8
    assert seed_summary([.3])['sample_std'] is None
    fixture_plan = {'mode': 'unit_test', 'budgets': [8, 16], 'models': ['cnn', 'transformer', 'jct'], 'seeds': [1, 2], 'epochs': 2}
    rows = [{'budget': m, 'model': k, 'seed': s, 'epoch': e, 'mode': 'unit_test',
             'train_accuracy': .25, 'validation_accuracy': .5, 'train_loss': 2., 'validation_loss': 1.}
            for m in fixture_plan['budgets'] for k in fixture_plan['models'] for s in fixture_plan['seeds'] for e in (1, 2)]
    validate_epoch_records(rows, fixture_plan)
    for bad in (rows[:-1], rows + [rows[0]], [dict(x, validation_accuracy=50.) for x in rows], [dict(x, train_loss=float('nan')) for x in rows]):
        try:
            validate_epoch_records(bad, fixture_plan)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid epoch records accepted')
    checks['Student_t_interval_single_seed_missing_duplicate_units_and_nonfinite_rejection'] = 'PASS'
    # Full lower-level fit/checkpoint path, exclusively on artificial temp arrays.
    unit_root = Path(cfg['paths']['local_root']) / 'unit_test_temp'
    unit_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='artificial_only_', dir=unit_root) as folder:
        folder = Path(folder)
        np.save(folder / 'labels.npy', np.arange(114, dtype=np.int64) % 64)
        fixture = {'source': folder, 'splits': {'train': np.arange(98), 'validation': np.arange(98, 114)}, 'features': {}}
        fixture_protocol = {'evidence_type': 'ARTIFICIAL_PROTOCOL_FIXTURES_ONLY'}
        plan = {'mode': 'unit_test', 'epochs': 2}
        for budget in cfg['measurement']['budgets']:
            path = folder / f'fixture_M{budget}.npy'
            np.save(path, np.linspace(0, 1, 114 * budget, dtype=np.float32).reshape(114, 1, budget))
            fixture['features'][budget] = path
            for kind in ('cnn', 'transformer', 'jct'):
                continuous, interrupted = folder / 'continuous', folder / 'interrupted'
                _, continuous_history = fit_one(fixture, cfg, device, continuous, fixture_protocol, plan, budget, kind, 42)
                real_save = save_checkpoint
                class InterruptionFixture(Exception):
                    pass
                def interrupt(path, payload):
                    real_save(path, payload)
                    if Path(path).name == 'last.pt' and payload['epoch'] == 1:
                        raise InterruptionFixture()
                save_checkpoint = interrupt
                try:
                    fit_one(fixture, cfg, device, interrupted, fixture_protocol, plan, budget, kind, 42)
                except InterruptionFixture:
                    pass
                else:
                    raise AssertionError('Interruption did not occur')
                finally:
                    save_checkpoint = real_save
                _, resumed_history = fit_one(fixture, cfg, device, interrupted, fixture_protocol, plan, budget, kind, 42)
                relative = Path(f'M{budget}') / kind / 'seed_42'
                a = torch.load(continuous / relative / 'last.pt', map_location='cpu', weights_only=True)
                b = torch.load(interrupted / relative / 'last.pt', map_location='cpu', weights_only=True)
                assert state_hash(a['model_state']) == state_hash(b['model_state'])
                for left, right in zip(continuous_history, resumed_history):
                    for key in ('train_loss', 'validation_loss', 'train_accuracy', 'validation_accuracy', 'max_gradient_l2_norm', 'train_tail_batch_sizes_json'):
                        assert left[key] == right[key]
                best = interrupted / relative / 'best_validation.pt'
                before = file_hash(best)
                fit_one(fixture, cfg, device, interrupted, fixture_protocol, plan, budget, kind, 42)
                assert file_hash(best) == before, 'Completed resume must preserve frozen checkpoint bytes'
        try:
            read_completed_results(folder / 'no_actual_results')
        except FileNotFoundError:
            pass
        else:
            raise AssertionError('Missing experimental files were not rejected')
    checks['artificial_all_model_budget_checkpoint_interruption_exact_resume_and_best_byte_preservation'] = 'PASS'
    restore_rng(original_rng)
    report = {'status': 'PASS_ARTIFICIAL_V3_UNIT_TESTS_ONLY', 'device': str(device),
              'torch': str(torch.__version__), 'numpy': np.__version__, 'model_config': cfg['model'],
              'budgets': cfg['measurement']['budgets'], 'checks': checks, 'models': model_reports,
              'no_DeepMIMO_substitution': True, 'real_dataset_training_or_test_evaluation': False,
              'actual_full64_power_data_validation': 'SEPARATE_PENDING_ORIGINAL_SOURCE_ACCESS',
              'fixture_disclosure': 'Small artificial tensors, indices and temporary files only; optimizer steps are protocol unit tests, never research runs'}
    print('V3 artificial verification PASS; no research training performed.')
    return report
