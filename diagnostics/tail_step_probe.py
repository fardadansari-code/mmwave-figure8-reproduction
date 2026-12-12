"""Bounded counterfactual SGD probes on frozen V1 copies; not full retraining.

Epoch-30 weights are used in every probe. Earlier-epoch sample orders are
reconstructed, but historical epoch-19/26 weights are NOT reconstructed.
Only training minibatches and a fixed validation subset enter this diagnostic.
"""
import argparse
import ast
import copy
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batchnorm_audit as audit

ROOT = Path(__file__).resolve().parents[1]


def training_definitions(source):
    namespace = audit.load_frozen_v1_definitions(source)
    cells = {c['id']: c for c in json.loads(source)['cells'] if 'id' in c}
    selected = {
        's6-core': {'t6_make_optimizer', 't6_make_loss', 't6_train_epoch'},
        's6-utilities': {'t6_epoch_order_seed'},
    }
    for cid, names in selected.items():
        body = ast.parse(''.join(cells[cid]['source'])).body[0].body[0].body
        nodes = [n for n in body if isinstance(n, ast.FunctionDef) and n.name in names]
        assert {n.name for n in nodes} == names
        exec(compile(ast.Module(body=nodes, type_ignores=[]), cid, 'exec'), namespace)
    return namespace


def tail_order(n, seed, batch_size=32):
    # DataLoader consumes a base_seed before RandomSampler's randperm. Use the
    # same torch implementation instead of assuming a direct randperm matches.
    loader = DataLoader(torch.arange(n), batch_size=batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed),
                        num_workers=0, drop_last=False)
    previous = last = None
    for batch in loader:
        previous, last = last, batch
    assert len(last) == n % batch_size == 2 and len(previous) == batch_size
    return {'tail_2': last.numpy(), 'preceding_32': previous.numpy()}


def evaluate(namespace, model, loader, criterion):
    return namespace['t6_evaluate'](model, loader, criterion, torch.device('cpu'), [1, 3, 5])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--validation-samples', type=int, default=16384)
    args = parser.parse_args()
    if not 1 <= args.validation_samples <= 97655:
        raise ValueError('Use a nonempty fixed validation subset')
    torch.set_num_threads(2)
    source = (ROOT / 'reproduce_figure8.ipynb').read_bytes()
    namespace = training_definitions(source)
    assert audit._selected_cache_matches(args.data_dir, audit.V1_SELECTED_FILES)
    with np.load(args.data_dir / 'split_indices.npz', allow_pickle=False) as z:
        splits = {k: z[k].copy() for k in ('train', 'validation', 'test')}
        assert str(z['dataset_id'].item()) == audit.V1_DATASET_ID
    assert len(np.unique(np.concatenate(list(splits.values())))) == 488278
    x = np.load(args.data_dir / 'inputs.npy', mmap_mode='r')
    y = np.load(args.data_dir / 'labels.npy', mmap_mode='r')
    vidx = splits['validation'][:args.validation_samples]
    validation = TensorDataset(torch.from_numpy(x[vidx].copy()), torch.from_numpy(y[vidx].copy()))
    vloader = DataLoader(validation, batch_size=1024, shuffle=False, num_workers=0,
                         generator=torch.Generator().manual_seed(20261212))
    relative = Path('stage6/figure8_v1') / audit.V1_PROTOCOL / 'full/c919a9cd261f'
    results = ROOT / 'drive_artifacts/results' / relative
    checkpoints = ROOT / 'drive_artifacts/models' / relative
    protocol = json.loads((results / 'locked_protocol_and_plan.json').read_text())['protocol']
    criterion = namespace['t6_make_loss'](protocol)
    with (results / 'all_epoch_metrics.csv').open(newline='') as f:
        history = list(csv.DictReader(f))
    orders = {}
    for epoch in (19, 26, 30):
        order_seed = namespace['t6_epoch_order_seed'](protocol, 42, epoch)
        assert {int(r['batch_order_seed']) for r in history if int(r['epoch']) == epoch} == {order_seed}
        orders[epoch] = (order_seed, tail_order(len(splits['train']), order_seed))
    before = {}
    rows = []
    for name in ('cnn', 'transformer', 'jct'):
        for seed in (42, 45):
            path = checkpoints / name / f'seed_{seed}/last.pt'
            before[str(path)] = audit._sha(path)
            saved = torch.load(path, map_location='cpu', weights_only=True)
            assert saved['epoch'] == 30 and saved['metadata']['model'] == name and saved['metadata']['seed'] == seed
            model = namespace['build_figure8_models'](namespace['S5CFG'], seed=seed)[name]
            model.load_state_dict(saved['model_state'], strict=True)
            model.eval()
            baseline = evaluate(namespace, model, vloader, criterion)
            buffers = {k: v.clone() for k, v in model.named_buffers()}
            for epoch, (order_seed, batches) in orders.items():
                for kind, positions in batches.items():
                    train_ids = splits['train'][positions]
                    tx = torch.from_numpy(x[train_ids].copy())
                    ty = torch.from_numpy(y[train_ids].copy())
                    train_loader = DataLoader(TensorDataset(tx, ty), batch_size=len(tx), shuffle=False,
                                              generator=torch.Generator().manual_seed(0))
                    bn_only = copy.deepcopy(model)
                    bn_only.train()
                    with torch.no_grad():
                        bn_only(tx)
                    bn_metrics = evaluate(namespace, bn_only, vloader, criterion)
                    assert audit._parameter_hash(bn_only) == audit._parameter_hash(model)
                    updated = copy.deepcopy(model)
                    opt = namespace['t6_make_optimizer'](updated, protocol)
                    train_metrics = namespace['t6_train_epoch'](updated, train_loader, opt, criterion,
                                                               torch.device('cpu'), protocol, max_batches=1)
                    gradients = {k: float(p.grad.double().norm()) for k, p in updated.named_parameters()}
                    gradient_norm = sum(v * v for v in gradients.values()) ** .5
                    weight_change = sum(float((p.detach() - dict(model.named_parameters())[k].detach()).double().square().sum())
                                        for k, p in updated.named_parameters()) ** .5
                    combined_metrics = evaluate(namespace, updated, vloader, criterion)
                    # Reuse exactly the same updated parameters, restoring all
                    # buffers to isolate a parameter-only counterfactual.
                    for k, b in updated.named_buffers():
                        b.copy_(buffers[k])
                    weights_metrics = evaluate(namespace, updated, vloader, criterion)
                    result = {
                        'model': name, 'initialization_seed': seed, 'checkpoint_epoch': 30,
                        'sample_order_epoch': epoch, 'batch_order_seed': order_seed, 'batch_kind': kind,
                        'batch_size': len(tx), 'training_example_indices': train_ids.tolist(),
                        'training_labels': ty.tolist(), 'baseline_validation': baseline,
                        'bn_only_validation': bn_metrics, 'parameters_only_validation': weights_metrics,
                        'combined_validation': combined_metrics,
                        'bn_only_delta_pp': 100 * (bn_metrics['accuracy'] - baseline['accuracy']),
                        'parameters_only_delta_pp': 100 * (weights_metrics['accuracy'] - baseline['accuracy']),
                        'combined_delta_pp': 100 * (combined_metrics['accuracy'] - baseline['accuracy']),
                        'training_batch_loss': train_metrics['loss'], 'gradient_l2_norm': gradient_norm,
                        'parameter_step_l2_norm': weight_change,
                        'largest_gradient_modules': sorted(gradients.items(), key=lambda item: -item[1])[:5],
                    }
                    assert abs(weight_change - .001 * gradient_norm) < 1e-5 * max(1, gradient_norm)
                    rows.append(result)
                    print(f'{name} seed={seed} order={epoch} {kind}: gradient={gradient_norm:.3f}, '
                          f'BN={result["bn_only_delta_pp"]:+.3f} pp, '
                          f'weights={result["parameters_only_delta_pp"]:+.3f} pp, '
                          f'combined={result["combined_delta_pp"]:+.3f} pp', flush=True)
    assert all(audit._sha(Path(p)) == h for p, h in before.items())
    assert audit._selected_cache_matches(args.data_dir, audit.V1_SELECTED_FILES)
    report = {
        'record_type': 'BOUNDED_COUNTERFACTUAL_SGD_ON_TEMPORARY_MODEL_COPIES',
        'torch': str(torch.__version__), 'numpy': np.__version__, 'device': 'cpu',
        'dataset_id': audit.V1_DATASET_ID, 'protocol_id': audit.V1_PROTOCOL,
        'source_notebook_sha256': audit._sha(ROOT / 'reproduce_figure8.ipynb'),
        'checkpoint_sha256_before_and_after': before,
        'validation_samples': len(validation), 'validation_selection': 'First fixed saved validation indices',
        'optimizer_steps_on_temporary_copies': len(rows), 'full_epochs_trained': 0,
        'test_examples_or_metrics_accessed': False, 'source_files_unchanged': True,
        'original_scientific_settings_modified': False, 'rows': rows,
        'limits': [
            'All probes start from frozen epoch-30 weights, NOT historical epoch-19/26 states.',
            'The original sample order and one minibatch are reconstructed; preceding optimization is not replayed.',
            'This is a sensitivity diagnostic, not a new experiment, production fix or reproduction.',
            'A small effect cannot rule out earlier-state gradient spikes or cumulative instability.',
            'Only copied parameters/buffers are modified; no source checkpoints are written.',
        ],
    }
    target = ROOT / 'diagnostics/reports/v2_tail_step_probe.json'
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('Saved:', target, flush=True)


if __name__ == '__main__':
    main()
