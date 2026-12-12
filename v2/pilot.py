"""One-seed, three-architecture validation pilot using frozen V1 science.

Reuse checksum-verified original model, Dataset, SGD/CE, train/evaluation and
checkpoint definitions. Only batching changes scientifically. Instrumentation
records batch sizes and gradient norms without modifying gradients. Original
fit code gains reporting fields through one checked AST insertion, and runs
only its existing non-test `pilot` path. No notebook cell is executed on import.
"""
import ast
import copy
import csv
import hashlib
import importlib.util
import itertools
import json
import math
import os
import platform
import random
import shutil
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('v2_frozen_recovery', ROOT / 'diagnostics/batchnorm_audit.py')
frozen = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frozen)

ENGINE = 'figure8_training_v2_tail_rebalanced_v1'
TAG = 'figure8_v2_tail_rebalanced'
EXTRA_FIELDS = ['max_gradient_l2_norm', 'train_batch_size_min', 'train_batch_size_max',
                'train_batch_count', 'train_tail_batch_sizes_json']
EVIDENCE = {
    'reports/stage2_20261210T144044Z_f2a2e050/environment_report.json':
        '913ee408e29d149594492ed91231517f8bb410fe2df911885a12612dee6f335c',
    'reports/stage4_math_20261210T144633Z_d4459225.json':
        '881f47b39e9e32e7c8e174160c48a989a7000c24f8e4971b59177b8432f19dcc',
    'reports/stage5_20261210T144044Z_f2a2e050/architecture_runtime_tests.json':
        'bcb3908940f59029cf59efe0c88c4dc44bfc85131ea8d9e7fe258c7e148d48d9',
    'reports/stage6_unit_20261210T144044Z_f2a2e050/stage6_runtime_unit_tests.json':
        'aeb65831f347c3fe019daa926722e3d8e0c484726f18b7de5a19a90e5c6aef07',
    'results/stage6/figure8_v1/' + frozen.V1_PROTOCOL + '/full/c919a9cd261f/locked_protocol_and_plan.json':
        'd46882b955b010db099dc80d0d2708e17681928a0ea5691693655b0ad9be9695',
    'results/stage6/figure8_v1/' + frozen.V1_PROTOCOL + '/full/c919a9cd261f/experiment_manifest.json':
        'f0aee585d4b1b1a8eb17cc21d8fe6bbce04c45282b0c2204320d605b21b28aee',
}


def default_config():
    return {'drive_root': '/content/drive/MyDrive/mmwave_figure8',
            'cache_root': '/content/figure8/v2_diagnostic_cache',
            'prepared_run_dir': None, 'frozen_notebook_path': None,
            'run_label': 'pilot_seed42', 'epochs': 30, 'seed': 42,
            'models': ['cnn', 'transformer', 'jct'],
            'require_cuda': True, 'device_index': 0}


def _validate_config(config):
    if set(config) != set(default_config()):
        raise ValueError('Use exactly the documented V2 configuration keys')
    if config['epochs'] != 30 or type(config['epochs']) is not int or config['seed'] != 42 or type(config['seed']) is not int:
        raise ValueError('Approved pilot is 30 epochs, one paired seed 42')
    if config['models'] != ['cnn', 'transformer', 'jct']:
        raise ValueError('Pilot compares all three architectures identically')
    if type(config['require_cuda']) is not bool:
        raise TypeError('require_cuda must be Boolean')
    if type(config['device_index']) is not int or config['device_index'] < 0:
        raise ValueError('device_index must be a nonnegative integer')
    label = config['run_label']
    if not isinstance(label, str) or not label or any(ch not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for ch in label):
        raise ValueError('run_label must contain only letters, digits, underscore or hyphen')


def load_training_definitions(source, namespace=None):
    """Restore original code; insert only five extra per-epoch reporting fields."""
    ns = frozen.load_frozen_v1_definitions(source) if namespace is None else namespace
    if hashlib.sha256(source).hexdigest() != frozen.V1_NOTEBOOK_SHA256:
        raise ValueError('Only exact frozen V1 source is accepted')
    import numpy as np
    import torch
    ns.update(os=os, csv=csv, hashlib=hashlib, random=random, time=time,
              datetime=datetime, timezone=timezone, uuid4=uuid4, Path=Path)
    selected = {
        's2-seeds': ['seed_everything'],
        's6-config': ['validate_training_config'],
        's6-utilities': ['t6_atomic_json', 't6_atomic_csv', 't6_epoch_order_seed', 't6_better_validation'],
        's6-core': ['t6_make_optimizer', 't6_make_scheduler', 't6_make_loss', 't6_synchronize',
                    't6_state_hash', 't6_to_cpu', 't6_capture_rng', 't6_restore_rng',
                    't6_save_checkpoint', 't6_load_checkpoint', 't6_train_epoch'],
        's6-preflight': ['t6_runtime_identity'],
        's6-fit': ['t6_new_model', 't6_write_history', 't6_fit_one'],
    }
    cells = {c['id']: c for c in json.loads(source)['cells'] if 'id' in c}
    insertions = 0
    for cid, names in selected.items():
        body = ast.parse(''.join(cells[cid]['source'])).body[0].body[0].body
        nodes = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
        if {n.name for n in nodes} != set(names):
            raise ValueError('Missing frozen definitions: ' + cid)
        for node in body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                name = node.targets[0].id
                if name in ('S6CFG', 'T6_HISTORY_FIELDS', 'T6_TEST_DIAGNOSTIC_FIELDS'):
                    ns[name] = ast.literal_eval(node.value)
        if cid == 's6-fit':
            fit = next(n for n in nodes if n.name == 't6_fit_one')
            epoch_loop = next(n for n in fit.body if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == 'epoch')
            for i, statement in enumerate(epoch_loop.body):
                if (isinstance(statement, ast.Assign) and len(statement.targets) == 1
                        and isinstance(statement.targets[0], ast.Name) and statement.targets[0].id == 'row'):
                    insertion = ast.parse('row.update({key: train[key] for key in V2_EXTRA_FIELDS})').body[0]
                    epoch_loop.body.insert(i + 1, insertion)
                    insertions += 1
                    break
        module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
        exec(compile(module, 'frozen_v1_' + cid + '_v2_reporting_only', 'exec'), ns)
    if insertions != 1:
        raise AssertionError('Expected exactly one reporting-only fit adaptation')
    ns['S6_ENGINE_VERSION'] = ENGINE
    ns['V2_EXTRA_FIELDS'] = EXTRA_FIELDS
    ns['T6_HISTORY_FIELDS'] += EXTRA_FIELDS
    ns['_v1_train_epoch'] = ns['t6_train_epoch']
    ns['t6_train_epoch'] = lambda *args, **kwargs: monitored_train_epoch(ns, *args, **kwargs)
    return ns


def monitored_train_epoch(ns, model, loader, optimizer, criterion, device, config, max_batches=None):
    """Observe the original backward/SGD path without changing any gradient."""
    import torch
    sizes, gradient_norms = [], []

    def batches():
        stream = loader if max_batches is None else itertools.islice(loader, max_batches)
        for x, y in stream:
            sizes.append(len(y))
            yield x, y

    def observe_step(_optimizer, _args, _kwargs):
        squared = torch.stack([p.grad.detach().double().square().sum()
                               for p in model.parameters() if p.grad is not None]).sum()
        value = float(squared.sqrt())
        if not math.isfinite(value):
            raise FloatingPointError('Nonfinite gradient norm')
        gradient_norms.append(value)

    hook = optimizer.register_step_pre_hook(observe_step)
    try:
        result = ns['_v1_train_epoch'](model, batches(), optimizer, criterion, device, config)
    finally:
        hook.remove()
    if len(sizes) != len(gradient_norms) or not sizes:
        raise AssertionError('Gradient monitor must observe every update exactly once')
    result.update(max_gradient_l2_norm=max(gradient_norms), train_batch_size_min=min(sizes),
                  train_batch_size_max=max(sizes), train_batch_count=len(sizes),
                  train_tail_batch_sizes_json=json.dumps(sizes[-2:]))
    return result


def _check_saved_evidence(root):
    checked = {}
    for relative, expected in EVIDENCE.items():
        path = root / relative
        if not path.is_file() or frozen._sha(path) != expected:
            raise ValueError('Frozen V1 verification record missing or modified: ' + str(path))
        checked[relative] = expected
    return checked


def make_loaders(context, order_seed):
    import torch
    from torch.utils.data import DataLoader, RandomSampler
    from v2.sampler import RebalancedTailBatchSampler
    generator = torch.Generator(device='cpu').manual_seed(int(order_seed))
    train = context['datasets']['train']
    sampler = RandomSampler(train, generator=generator)
    return {
        'train': DataLoader(train, batch_sampler=RebalancedTailBatchSampler(sampler, 32),
                            generator=generator, num_workers=0, pin_memory=context['device'].type == 'cuda'),
        'validation': DataLoader(context['datasets']['validation'], batch_size=32, shuffle=False,
                                 generator=torch.Generator(device='cpu').manual_seed((int(order_seed) + 1) % 2**32),
                                 num_workers=0, pin_memory=context['device'].type == 'cuda'),
    }


def prepare_pilot(config):
    """Read-only restoration plus config/hardware checks; no optimizer steps."""
    _validate_config(config)
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    if os.environ['CUBLAS_WORKSPACE_CONFIG'] != ':4096:8':
        raise RuntimeError('Set CUBLAS_WORKSPACE_CONFIG=:4096:8 and restart before this pilot')
    prior = {} if config['prepared_run_dir'] is None else {'S3_RUN_DIR': Path(config['prepared_run_dir'])}
    restored = frozen.prepare_v1_diagnostic_context(prior, drive_root=config['drive_root'],
                    cache_root=config['cache_root'], frozen_notebook_path=config['frozen_notebook_path'])
    source_path = (Path(config['frozen_notebook_path']) if config['frozen_notebook_path'] else
                   Path(config['cache_root']) / ('frozen_v1_' + frozen.V1_COMMIT + '.ipynb'))
    ns = load_training_definitions(source_path.read_bytes(), restored)
    torch, np = ns['torch'], ns['np']
    device = torch.device('cuda', config['device_index']) if torch.cuda.is_available() else torch.device('cpu')
    if device.type == 'cuda' and config['device_index'] >= torch.cuda.device_count():
        raise RuntimeError('Configured CUDA device index is unavailable')
    if config['require_cuda'] and device.type != 'cuda':
        raise RuntimeError('CUDA unavailable. Select a Colab GPU runtime; no packages are reinstalled.')
    root = Path(config['drive_root']).resolve()
    checked = _check_saved_evidence(root)
    lock_path = root / ('results/stage6/figure8_v1/' + frozen.V1_PROTOCOL + '/full/c919a9cd261f/locked_protocol_and_plan.json')
    baseline = json.loads(lock_path.read_text())['protocol']
    assert {k: v for k, v in ns['S5CFG'].items() if k not in ('verification', 'initialization')} == baseline['architecture']
    cfg = copy.deepcopy(ns['S6CFG'])
    for key in ('optimizer', 'scheduler', 'loss', 'batch_size', 'reproducibility', 'evaluation', 'numerics'):
        if cfg[key] != baseline[key]:
            raise ValueError('Frozen configuration differs from actual V1: ' + key)
    cfg['pilot'] = {'epochs': 30, 'seeds': [42]}
    cfg['execution'].update(mode='pilot', experiment_tag=TAG, resume=True, run_experiments=True)
    ns['validate_training_config'](cfg)
    # Reuse the same *untrained* seed-42 initial states as V1, never its learned
    # checkpoints. A library change affecting initialization must stop here.
    initial = ns['build_figure8_models'](ns['S5CFG'], seed=42, device='cpu')
    old_runs = ns['STAGE6_EXPERIMENT']['runs']
    initialization_hashes = {}
    for name, model in initial.items():
        matches = [r['initial_state_hash'] for r in old_runs if r['model'] == name and r['seed'] == 42]
        current = ns['t6_state_hash'](model.state_dict())
        initialization_hashes[name] = {'current': current, 'v1_colab': matches[0] if len(matches) == 1 else None,
                                       'exact_match': len(matches) == 1 and current == matches[0]}
        if len(matches) != 1 or (config['require_cuda'] and current != matches[0]):
            raise RuntimeError('Untrained initialization no longer matches V1 seed 42: ' + name)
    del initial
    protocol = copy.deepcopy(baseline)
    source_hashes = {relative: frozen._sha(ROOT / relative) for relative in
                     ('v2/pilot.py', 'v2/sampler.py', 'diagnostics/batchnorm_audit.py')}
    protocol.update(engine=ENGINE, batching={'policy': 'rebalance_final_two_if_remainder_below_half',
                     'nominal_batch_size': 32, 'drop_last': False, 'preserve_order': True,
                     'preserve_all_samples': True, 'preserve_update_count': True},
                     evaluation_scope='VALIDATION_ONLY_PILOT_NO_TEST_EVALUATION',
                     v2_implementation_sha256=source_hashes)
    plan = {'mode': 'pilot', 'models': config['models'], 'seeds': [42], 'epochs': 30,
            'batch_caps': None, 'run_label': config['run_label']}
    pid = ns['t6_json_hash'](protocol)
    plan_id = ns['t6_json_hash'](plan)[:12]
    relative = Path(TAG) / pid / 'pilot' / plan_id
    result_root = root / 'results/stage6' / relative
    model_root = root / 'models/stage6' / relative
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    environment = json.loads((root / next(iter(EVIDENCE))).read_text())
    ns['CFG'] = {'runtime': copy.deepcopy(environment['config']['runtime'])}
    ns['CFG']['runtime']['device_index'] = config['device_index']
    ns['DEVICE'] = device
    prepared = Path(ns['S3_RUN_DIR'])
    with np.load(prepared / 'split_indices.npz', allow_pickle=False) as z:
        splits = {name: z[name].copy() for name in ('train', 'validation', 'test')}
        if str(z['dataset_id'].item()) != frozen.V1_DATASET_ID:
            raise ValueError('Dataset ID mismatch')
        signature = ns['t6_split_signature'](splits, z['valid_raw_ids'])
    if signature != baseline['dataset']['split_signature']:
        raise ValueError('Frozen split changed')
    datasets = {name: ns['Branch1PowerDataset'](prepared / 'inputs.npy', prepared / 'labels.npy', splits[name])
                for name in ('train', 'validation')}  # Never create a test Dataset/loader.
    if [len(datasets[k]) for k in ('train', 'validation')] != [341794, 97655]:
        raise ValueError('Expected exact saved V1 training/validation sample counts')
    ns.update(S6CFG=cfg, DATASETS=datasets)
    context = {'namespace': ns, 'config': copy.deepcopy(config), 'training_config': cfg,
               'device': device, 'datasets': datasets, 'prepared': prepared,
               'protocol': protocol, 'protocol_id': pid, 'plan': plan,
               'result_root': result_root, 'model_root': model_root,
               'experiment_id': TAG + '_' + pid[:12] + '_' + plan_id,
               'preflight': {'protocol_id': pid, 'dataset': baseline['dataset']},
               'saved_evidence_sha256': checked, 'verification': None}
    context['initialization_hash_comparison'] = initialization_hashes
    ns['make_stage3_loaders'] = lambda seed: make_loaders(context, seed)
    ns['print'] = print
    hardware = {'python': platform.python_version(), **ns['t6_runtime_identity'](device),
                'local_disk_free_bytes': shutil.disk_usage(prepared).free,
                'device_total_memory_bytes': torch.cuda.get_device_properties(device).total_memory if device.type == 'cuda' else None}
    try:
        import psutil
        hardware['system_ram_available_bytes'] = psutil.virtual_memory().available
    except ImportError:
        hardware['system_ram_available_bytes'] = None
    context['hardware'] = hardware
    print(json.dumps({'status': 'PREPARED_NO_TRAINING', 'experiment_id': context['experiment_id'],
                      'plan': plan, 'hardware': hardware, 'result_root': str(result_root),
                      'checkpoint_root': str(model_root), 'test_evaluation': 'DISABLED'}, indent=2))
    return context


def verify_pilot(context):
    """Current-runtime artificial checks and six disposable real-data smoke steps."""
    ns = context['namespace']
    torch, np, device, cfg = ns['torch'], ns['np'], context['device'], context['training_config']
    from torch.utils.data import DataLoader, TensorDataset, RandomSampler
    from v2.sampler import RebalancedTailBatchSampler
    checks = {}
    fixture_x = torch.linspace(0, 1, 8 * 16).reshape(8, 1, 16)
    fixture_y = torch.arange(8, dtype=torch.int64)
    fixture_loader = DataLoader(TensorDataset(fixture_x, fixture_y), batch_size=4, shuffle=False,
                                generator=torch.Generator().manual_seed(1))
    models = ns['build_figure8_models'](ns['S5CFG'], seed=42, device='cpu')
    for name, original in models.items():
        original.eval()
        target = copy.deepcopy(original).to(device).eval()
        with torch.no_grad():
            reference = original(fixture_x)
            actual = target(fixture_x.to(device)).cpu()
        torch.testing.assert_close(reference, actual, rtol=2e-4, atol=2e-5)
        assert reference.shape == (8, 64) and bool(torch.isfinite(actual).all())
        replay = ns['build_figure8_models'](ns['S5CFG'], seed=42, device='cpu')[name]
        assert ns['t6_state_hash'](replay.state_dict()) == ns['t6_state_hash'](original.state_dict())
        # Monitoring must preserve the original train/update behavior exactly.
        a, b = copy.deepcopy(original).to(device), copy.deepcopy(original).to(device)
        ao, bo = ns['t6_make_optimizer'](a, cfg), ns['t6_make_optimizer'](b, cfg)
        criterion = ns['t6_make_loss'](cfg)
        before = ns['t6_state_hash'](a.state_dict())
        ns['_v1_train_epoch'](a, fixture_loader, ao, criterion, device, cfg)
        monitored = ns['t6_train_epoch'](b, fixture_loader, bo, criterion, device, cfg)
        assert ns['t6_state_hash'](a.state_dict()) == ns['t6_state_hash'](b.state_dict()) != before
        assert monitored['train_batch_count'] == 2 and math.isfinite(monitored['max_gradient_l2_norm'])
        # Check restricted checkpoint loading and the next update on this actual
        # device, using artificial data only. No pilot checkpoint is created.
        with tempfile.TemporaryDirectory(prefix='v2_checkpoint_fixture_', dir=context['prepared'].parent) as folder:
            path = Path(folder) / 'fixture.pt'
            metadata = {'fixture': name, 'purpose': 'CURRENT_DEVICE_RESUME_UNIT_TEST_ONLY'}
            ns['t6_save_checkpoint'](path, {'schema': ENGINE, 'metadata': metadata,
                'model_state': b.state_dict(), 'optimizer_state': bo.state_dict(),
                'scheduler_state': None, 'rng_state': ns['t6_capture_rng']()})
            resumed = copy.deepcopy(original).to(device)
            resumed_opt = ns['t6_make_optimizer'](resumed, cfg)
            ns['t6_load_checkpoint'](path, metadata, resumed, resumed_opt, None)
            ns['_v1_train_epoch'](b, fixture_loader, bo, criterion, device, cfg)
            ns['_v1_train_epoch'](resumed, fixture_loader, resumed_opt, criterion, device, cfg)
            assert ns['t6_state_hash'](b.state_dict()) == ns['t6_state_hash'](resumed.state_dict())
        checks[name] = 'PASS_CURRENT_FORWARD_GRADIENT_UPDATE_REPLAY_AND_MONITOR_EQUIVALENCE'
    # Current PyTorch sampler order and coverage, without loading data examples.
    n = len(context['datasets']['train'])
    idx = torch.arange(n)
    seed = ns['t6_epoch_order_seed'](cfg, 42, 19)
    gen = torch.Generator().manual_seed(seed)
    old = list(DataLoader(idx, batch_size=32, shuffle=True, generator=gen))
    gen = torch.Generator().manual_seed(seed)
    new = list(DataLoader(idx, batch_sampler=RebalancedTailBatchSampler(RandomSampler(idx, generator=gen), 32), generator=gen))
    assert torch.equal(torch.cat(old), torch.cat(new))
    assert len(old) == len(new) == math.ceil(n / 32)
    assert [len(b) for b in new[-2:]] == [17, 17]
    assert len(torch.unique(torch.cat(new))) == n
    del old, new
    # Fresh disposable models, two real train batches and two validation batches.
    smoke = {}
    for name in cfg['models']:
        ns['seed_everything'](42)
        model = ns['build_figure8_models'](ns['S5CFG'], seed=42, device='cpu')[name].to(device)
        loaders = make_loaders(context, ns['t6_epoch_order_seed'](cfg, 42, 1))
        opt, loss = ns['t6_make_optimizer'](model, cfg), ns['t6_make_loss'](cfg)
        train = ns['t6_train_epoch'](model, loaders['train'], opt, loss, device, cfg, max_batches=2)
        validation = ns['t6_evaluate'](model, loaders['validation'], loss, device, cfg['evaluation']['top_k'], max_batches=2)
        assert train['samples'] == validation['samples'] == 64
        smoke[name] = {'train': train, 'validation': validation,
                       'disposable_model_not_reused_for_pilot': True}
        del model, opt
    report = {'status': 'PASS_V2_CURRENT_RUNTIME_AND_REAL_DATA_SMOKE',
              'protocol_id': context['protocol_id'], 'experiment_id': context['experiment_id'],
              'hardware': context['hardware'], 'saved_v1_evidence_sha256': context['saved_evidence_sha256'],
              'initialization_hash_comparison': context['initialization_hash_comparison'],
              'artificial_current_runtime_checks': checks, 'sampler_exact_order_coverage_and_17_17_tail': 'PASS',
              'artificial_checkpoint_and_next_update_on_current_device': 'PASS',
              'real_data_smoke': smoke, 'real_data_smoke_optimizer_steps': 6,
              'test_dataset_or_loader_created': False, 'pilot_training_started': False}
    directory = Path(context['config']['drive_root']) / 'diagnostics/v2_pilot_verification' / context['protocol_id']
    path = directory / ('verification_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ') + '_' + uuid4().hex[:8] + '.json')
    ns['t6_atomic_json'](path, report)
    context['verification'] = {'report': report, 'path': path, 'sha256': frozen._sha(path)}
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    print('V2 verification PASS; disposable smoke models discarded. Report:', path)
    return report


def run_pilot(context, *, allow_training=False):
    """The only public launch path: fixed one-seed pilot, never full/test mode."""
    if allow_training is not True:
        raise RuntimeError('Training disabled. Explicitly pass allow_training=True after verification.')
    _validate_config(context['config'])
    ns, cfg = context['namespace'], context['training_config']
    if context['device'].type != 'cuda' or not context['config']['require_cuda']:
        raise RuntimeError('Research pilot requires verified CUDA; CPU is for unit checks only')
    verification = context['verification']
    if not verification or frozen._sha(verification['path']) != verification['sha256']:
        raise RuntimeError('Run V2 current-runtime verification and real-data smoke first')
    if verification['report']['status'] != 'PASS_V2_CURRENT_RUNTIME_AND_REAL_DATA_SMOKE':
        raise RuntimeError('V2 verification has not passed')
    if verification['report']['protocol_id'] != context['protocol_id']:
        raise RuntimeError('Verification belongs to another protocol')
    if ns['t6_json_hash'](context['protocol']) != context['protocol_id']:
        raise RuntimeError('Protocol modified since preparation')
    if any(frozen._sha(ROOT / relative) != expected
           for relative, expected in context['protocol']['v2_implementation_sha256'].items()):
        raise RuntimeError('V2 implementation changed after preparation; restore the pinned package')
    if cfg['pilot'] != {'epochs': 30, 'seeds': [42]} or cfg['models'] != ['cnn', 'transformer', 'jct']:
        raise RuntimeError('Approved pilot plan changed since preparation')
    for key in ('optimizer', 'scheduler', 'loss', 'batch_size', 'reproducibility', 'evaluation', 'numerics'):
        if cfg[key] != context['protocol'][key]:
            raise RuntimeError('Training configuration changed after verification: ' + key)
    architecture = {k: v for k, v in ns['S5CFG'].items() if k not in ('verification', 'initialization')}
    if architecture != context['protocol']['architecture']:
        raise RuntimeError('Architecture changed after verification')
    torch = ns['torch']
    if (not torch.are_deterministic_algorithms_enabled() or torch.backends.cudnn.benchmark
            or not torch.backends.cudnn.deterministic or torch.backends.cuda.matmul.allow_tf32
            or torch.backends.cudnn.allow_tf32):
        raise RuntimeError('Restore verified deterministic float32 runtime settings')
    _check_saved_evidence(Path(context['config']['drive_root']))
    if not frozen._selected_cache_matches(context['prepared'], frozen.V1_SELECTED_FILES):
        raise RuntimeError('Saved training inputs changed since preparation')
    result_root, model_root = context['result_root'], context['model_root']
    result_root.mkdir(parents=True, exist_ok=True)
    model_root.mkdir(parents=True, exist_ok=True)
    lock = {'protocol': context['protocol'], 'plan': context['plan']}
    lock_path = result_root / 'locked_protocol_and_plan.json'
    if lock_path.exists() and json.loads(lock_path.read_text()) != lock:
        raise ValueError('V2 experiment lock differs; never overwrite it')
    ns['t6_atomic_json'](lock_path, lock)
    ns['t6_atomic_json'](result_root / ('invocation_' + uuid4().hex + '.json'), {
        'record_type': 'ACTUAL_V2_PILOT_INVOCATION', 'utc': datetime.now(timezone.utc).isoformat(),
        'launch_allow_training': True,
        'config': context['config'], 'training': cfg, 'hardware': context['hardware'],
        'verification_sha256': verification['sha256'], 'test_evaluation': 'DISABLED'})
    manifest = {'status': 'RUNNING', 'record_type': 'REAL_DATA_V2_VALIDATION_PILOT',
                'experiment_id': context['experiment_id'], 'protocol_id': context['protocol_id'],
                'execution_mode': 'pilot', 'plan': context['plan'], 'runs': [],
                'result_root': str(result_root), 'checkpoint_root': str(model_root),
                'test_evaluation': 'DISABLED', 'figure8_eligible_full_experiment': False,
                'reproduction_status': 'NOT_ESTABLISHED', 'resume_granularity': 'COMPLETED_EPOCH'}
    ns['t6_atomic_json'](result_root / 'experiment_manifest.json', manifest)
    histories = []
    try:
        for name in ('cnn', 'transformer', 'jct'):
            relative = Path(name) / 'seed_42'
            summary, history, diagnostic = ns['t6_fit_one'](name, 42, cfg, context['preflight'], 'pilot',
                result_root / relative, model_root / relative, context['experiment_id'])
            if diagnostic or summary['final_test'] is not None:
                raise AssertionError('Pilot must never evaluate the test partition')
            if len(history) != 30 or any(row['train_samples'] != 341794 or row['validation_samples'] != 97655
                    or json.loads(row['train_tail_batch_sizes_json']) != [17, 17]
                    or row['train_batch_count'] != math.ceil(341794 / 32) for row in history):
                raise AssertionError('Incomplete pilot or incorrect minibatch policy')
            manifest['runs'].append(summary)
            histories.extend(history)
            ns['t6_atomic_csv'](result_root / 'all_epoch_metrics.csv', histories, ns['T6_HISTORY_FIELDS'])
            ns['t6_atomic_json'](result_root / 'experiment_manifest.json', manifest)
        if len(histories) != 90:
            raise AssertionError('Expected 3 architectures x 30 epochs')
        manifest['status'] = 'COMPLETE'
    except BaseException as exc:
        manifest['status'] = 'INTERRUPTED' if isinstance(exc, KeyboardInterrupt) else 'FAILED'
        manifest['failure_type'] = type(exc).__name__
        ns['t6_atomic_json'](result_root / 'experiment_manifest.json', manifest)
        raise
    ns['t6_atomic_json'](result_root / 'experiment_manifest.json', manifest)
    print(json.dumps(manifest, indent=2))
    return manifest


def plot_pilot_comparison(context):
    """Plot actual completed V2 versus V1 seed-42 validation, without retraining."""
    manifest_path = context['result_root'] / 'experiment_manifest.json'
    if not manifest_path.is_file():
        print('V2 pilot figures pending: no experiment manifest exists yet.')
        return None
    manifest = json.loads(manifest_path.read_text())
    if (manifest.get('status') != 'COMPLETE' or manifest.get('protocol_id') != context['protocol_id']
            or manifest.get('plan') != context['plan']):
        raise RuntimeError('Complete the matching V2 pilot before comparison; failed/incomplete runs are excluded')
    with (context['result_root'] / 'all_epoch_metrics.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    expected = {(name, 42, epoch) for name in ('cnn', 'transformer', 'jct') for epoch in range(1, 31)}
    keys = [(r['model'], int(r['seed']), int(r['epoch'])) for r in rows]
    if len(keys) != 90 or set(keys) != expected:
        raise ValueError('Missing or duplicate V2 epoch/seed records')
    for row in rows:
        accuracy, loss = float(row['validation_accuracy']), float(row['validation_loss'])
        if not math.isfinite(accuracy) or not 0 <= accuracy <= 1 or not math.isfinite(loss) or loss < 0:
            raise ValueError('Expected finite fractional accuracy and nonnegative loss')
    root = Path(context['config']['drive_root'])
    baseline = root / ('results/stage6/figure8_v1/' + frozen.V1_PROTOCOL + '/full/c919a9cd261f/all_epoch_metrics.csv')
    with baseline.open(newline='') as f:
        old = [r for r in csv.DictReader(f) if int(r['seed']) == 42]
    old_keys = [(r['model'], int(r['seed']), int(r['epoch'])) for r in old]
    if len(old_keys) != 90 or set(old_keys) != expected:
        raise ValueError('Missing or duplicate V1 seed-42 records')
    import matplotlib.pyplot as plt
    output = root / 'figures/v2_pilot' / context['experiment_id']
    output.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharex=True, sharey=True)
    comparison = []
    for ax, name, color in zip(axes, ('cnn', 'transformer', 'jct'), ('tab:blue', 'tab:orange', 'tab:green')):
        a = sorted([r for r in old if r['model'] == name], key=lambda r: int(r['epoch']))
        b = sorted([r for r in rows if r['model'] == name], key=lambda r: int(r['epoch']))
        ax.plot(range(1, 31), [100 * float(r['validation_accuracy']) for r in a], '--', color='0.5', label='V1 seed 42')
        ax.plot(range(1, 31), [100 * float(r['validation_accuracy']) for r in b], '-', color=color, label='V2 pilot seed 42')
        ax.set_title(name.upper() if name != 'transformer' else 'Transformer')
        ax.set_xlabel('Training epoch')
        ax.grid(alpha=.25)
        ax.legend(fontsize=8)
        comparison.append({'model': name, 'seed': 42, 'epoch': 30,
            'v1_validation_accuracy': float(a[-1]['validation_accuracy']),
            'v2_validation_accuracy': float(b[-1]['validation_accuracy']),
            'delta_percentage_points': 100 * (float(b[-1]['validation_accuracy']) - float(a[-1]['validation_accuracy']))})
    axes[0].set_ylabel('Validation top-1 accuracy (%)')
    fig.suptitle('Single-seed validation pilot; no multi-seed uncertainty or reproduction claim')
    fig.tight_layout()
    fig.savefig(output / 'v2_pilot_seed42_validation.png', dpi=300)
    fig.savefig(output / 'v2_pilot_seed42_validation.pdf')
    plt.show()
    plt.close(fig)
    context['namespace']['t6_atomic_csv'](output / 'v2_pilot_seed42_comparison.csv', comparison, list(comparison[0]))
    print('Actual pilot comparison exports:', output)
    return comparison
