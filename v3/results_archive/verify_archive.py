"""Verify saved V3 result bytes and statistics, without training or test access.

Default checks use only the standard library. Optional --check-checkpoints uses
installed PyTorch to validate restricted tensor payloads and artificial forwards.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parent
REPO = ARCHIVE.parents[1]
PRIMARY_PLAN = 'f0080ade4621'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def load_csv(path):
    with path.open(newline='', encoding='utf-8') as stream:
        return list(csv.DictReader(stream))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-checkpoints', action='store_true')
    args = parser.parse_args()
    source_inventory = load_json(ARCHIVE / 'provenance/drive_inventory.json')
    copied = load_json(ARCHIVE / 'provenance/copied_drive_files.json')
    expected = {f['relative'] for f in source_inventory['files'] if not f['relative'].endswith('.npy')}
    actual = {r['source_drive_relative_path'].removeprefix('v3/') for r in copied['files']}
    assert source_inventory['complete_pagination'] and actual == expected and len(actual) == len(copied['files']) == 164
    for record in copied['files']:
        path = (REPO / record['repository_path']).resolve()
        assert path.is_relative_to((ARCHIVE / 'drive').resolve())
        assert path.stat().st_size == record['bytes'] and sha(path) == record['sha256'], record['repository_path']
    external = load_json(ARCHIVE / 'provenance/external_input_caches.json')
    assert len(external['files']) == 3 and not list(ARCHIVE.rglob('*.npy'))
    notebook_record = load_json(ARCHIVE / 'provenance/executed_notebook_provenance.json')
    notebook = REPO / notebook_record['archive_path']
    assert sha(notebook) == notebook_record['sha256']
    nb = load_json(notebook)
    assert nb['metadata']['v3_source_sha256'] == sha(REPO / 'v3/core.py')
    # Match original scientific code sections without requiring a blank working notebook.
    import re
    parts = re.split(r'^# %% (\w+)\s*\n', (REPO / 'v3/core.py').read_text(), flags=re.M)
    lookup = {c['id']: c for c in nb['cells']}
    for name, code in zip(parts[1::2], parts[2::2]):
        cid = 'v3-environment-definitions' if name == 'environment' else 'v3-' + name + '-definitions'
        assert ''.join(lookup[cid]['source']).strip() == code.strip(), cid
    experiments, export_files, primary_rows, primary_root = [], 0, None, None
    manifests = sorted((ARCHIVE / 'drive/experiments').rglob('experiment_manifest.json'))
    assert len(manifests) == 3
    for path in manifests:
        root = path.parent
        manifest = load_json(path)
        lock = load_json(root / 'locked_protocol_and_plan.json')
        plan = manifest['plan']
        assert manifest['status'] == 'COMPLETE' and manifest['test_evaluation'] == 'NOT_RUN'
        assert lock['plan'] == plan
        assert hashlib.sha256(json.dumps(lock['protocol'], sort_keys=True, allow_nan=False).encode()).hexdigest() == manifest['protocol_id']
        assert manifest['protocol_id'] == 'c0cea4eb17e4de962de845ff39ef54ba52885df0da73b40ed99e060b7938a43a'
        expected_runs = {(m, k, s) for m in plan['budgets'] for k in plan['models'] for s in plan['seeds']}
        assert len(manifest['runs']) == len(expected_runs) == 9
        assert {(r['budget'], r['model'], r['seed']) for r in manifest['runs']} == expected_runs
        assert all(r['status'] == 'COMPLETE' and r['epochs_completed'] == plan['epochs'] and not r['test_evaluated'] for r in manifest['runs'])
        rows = load_csv(root / 'all_epoch_metrics.csv')
        expected_epochs = {(m, k, s, e) for m, k, s in expected_runs for e in range(1, plan['epochs'] + 1)}
        keys = [(int(r['budget']), r['model'], int(r['seed']), int(r['epoch'])) for r in rows]
        assert len(keys) == len(expected_epochs) and set(keys) == expected_epochs
        for row in rows:
            assert row['mode'] == plan['mode']
            for key in ('train_accuracy', 'validation_accuracy'):
                assert math.isfinite(float(row[key])) and 0 <= float(row[key]) <= 1
            for key in ('train_loss', 'validation_loss', 'max_gradient_l2_norm'):
                assert math.isfinite(float(row[key])) and float(row[key]) >= 0
            if plan['mode'] == 'pilot':
                assert int(row['train_samples']) == 341794 and int(row['validation_samples']) == 97655
                assert int(row['train_batch_count']) == 10682
                assert json.loads(row['train_tail_batch_sizes_json']) == [17, 17]
        for m, k, seed in sorted(expected_runs):
            part = root / f'M{m}' / k / f'seed_{seed}'
            individual = load_csv(part / 'epochs.csv')
            assert individual == [r for r in rows if int(r['budget']) == m and r['model'] == k and int(r['seed']) == seed]
            assert load_json(part / 'run_summary.json')['epochs_completed'] == plan['epochs']
        exported = root / 'exports/export_manifest_validation.json'
        if exported.is_file():
            hashes = load_json(exported)
            for name, expected_sha in hashes.items():
                assert sha(exported.parent / name) == expected_sha, name
            export_files += len(hashes)
            statistics = load_csv(exported.parent / 'budget_statistics_validation.csv')
            assert len(statistics) == 9
            for stat in statistics:
                last = next(r for r in rows if int(r['budget']) == int(stat['budget']) and r['model'] == stat['model'] and int(r['epoch']) == plan['epochs'])
                assert abs(float(stat['mean']) - float(last['validation_accuracy'])) < 1e-14
                assert stat['n'] == '1' and stat['sample_std'] == stat['ci_lower'] == stat['ci_upper'] == ''
        experiments.append({'mode': plan['mode'], 'epochs': plan['epochs'], 'seeds': plan['seeds'],
            'runs': len(expected_runs), 'epoch_records': len(rows), 'plan_id': root.name,
            'test_evaluated': False})
        if root.name == PRIMARY_PLAN:
            primary_rows, primary_root = rows, root
    assert primary_rows is not None and len(primary_rows) == 90
    assert not list((ARCHIVE / 'drive/experiments').rglob('final_test.json'))
    checkpoints = sorted((ARCHIVE / 'drive').rglob('*.pt'))
    assert len(checkpoints) == 54
    checkpoint_checks = []
    if args.check_checkpoints:
        import torch
        sys.path.insert(0, str(REPO))
        from v3 import core
        torch.set_num_threads(2)
        cfg = core.default_config()
        for path in checkpoints:
            saved = torch.load(path, map_location='cpu', weights_only=True)
            metadata = saved['metadata']
            assert saved['schema'] == core.ENGINE
            assert metadata['protocol_id'] == 'c0cea4eb17e4de962de845ff39ef54ba52885df0da73b40ed99e060b7938a43a'
            assert metadata['mode'] in ('smoke', 'pilot') and metadata['seed'] == 42
            assert all(bool(torch.isfinite(t).all()) for t in saved['model_state'].values() if t.is_floating_point())
            model = core.build_models(metadata['budget'], cfg, 42)[metadata['model']]
            model.load_state_dict(saved['model_state'], strict=True)
            model.eval()
            with torch.no_grad():
                logits = model(torch.zeros(2, 1, metadata['budget']))
                assert logits.shape == (2, 64) and bool(torch.isfinite(logits).all())
            if path.name == 'last.pt':
                assert saved['epoch'] == metadata['epochs']
                assert [r['epoch'] for r in saved['history']] == list(range(1, metadata['epochs'] + 1))
                summary = load_json(path.parent / 'run_summary.json')
                best = torch.load(path.parent / 'best_validation.pt', map_location='cpu', weights_only=True)
                assert best['selected_epoch'] == saved['best_epoch'] == summary['best_validation_epoch']
                assert core.state_hash(best['model_state']) == core.state_hash(saved['best_state'])
                assert saved['history'][-1]['train_samples'] > 0
            checkpoint_checks.append({'path': path.relative_to(ARCHIVE).as_posix(),
                'restricted_load_finite_state_and_artificial_forward': 'PASS', 'parameters': core.parameter_count(model)})
    baseline = load_csv(primary_root / 'baseline_validation.csv')
    final_table = []
    for m in (8, 16, 32):
        row = {'budget': m, 'measurement_count_reduction_percent': 100 * (1 - m / 64)}
        for k in ('cnn', 'transformer', 'jct'):
            last = next(r for r in primary_rows if int(r['budget']) == m and r['model'] == k and int(r['epoch']) == 10)
            row[k + '_validation_accuracy'] = float(last['validation_accuracy'])
        row['strongest_measured_validation_accuracy'] = float(next(r for r in baseline if int(r['budget']) == m)['strongest_measured_accuracy'])
        final_table.append(row)
    report = {'record_type': 'ACTUAL_V3_RESULT_ARCHIVE_VERIFICATION_NO_RETRAINING', 'status': 'PASS',
        'copied_drive_result_files': len(copied['files']), 'copied_bytes': copied['total_bytes'],
        'input_arrays_retained_by_reference': len(external['files']), 'experiments': experiments,
        'primary_plan': PRIMARY_PLAN, 'primary_epoch_records': 90, 'checkpoints': len(checkpoints),
        'exported_file_hashes_verified': export_files,
        'executed_notebook_sha256': notebook_record['sha256'],
        'scientific_notebook_source_sections_preserved': True,
        'checkpoint_tensor_checks': 'PASS' if args.check_checkpoints else 'NOT_REQUESTED',
        'checkpoint_checks': checkpoint_checks, 'final_epoch_validation_results': final_table,
        'inference_on_actual_data_executed_locally': False, 'new_training': False, 'held_out_test_evaluated': False,
        'scope': 'One seed42,10 epochs,validation only; no multi-seed SD/CI or robust-superiority claim'}
    target = ARCHIVE / ('checkpoint_verification.json' if args.check_checkpoints else 'archive_verification.json')
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k not in ('checkpoint_checks', 'final_epoch_validation_results')}, indent=2))


if __name__ == '__main__':
    main()
