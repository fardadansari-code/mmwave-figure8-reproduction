"""Compare original 32+2 and candidate 17+17 tail blocks on temporary copies.

This evaluates a candidate implementation choice; it DOES NOT adopt that choice
in the notebook, or start new full experiments. Both arms see the same 34 training
examples in the same order with two SGD updates, original lr/loss/optimizer.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batchnorm_audit as audit
import tail_step_probe as probe

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    namespace = probe.training_definitions((ROOT / 'reproduce_figure8.ipynb').read_bytes())
    assert audit._selected_cache_matches(args.data_dir, audit.V1_SELECTED_FILES)
    with np.load(args.data_dir / 'split_indices.npz', allow_pickle=False) as z:
        train, validation = z['train'].copy(), z['validation'][:16384].copy()
    x = np.load(args.data_dir / 'inputs.npy', mmap_mode='r')
    y = np.load(args.data_dir / 'labels.npy', mmap_mode='r')
    vloader = DataLoader(TensorDataset(torch.from_numpy(x[validation].copy()),
                                      torch.from_numpy(y[validation].copy())), batch_size=1024,
                         generator=torch.Generator().manual_seed(20261212))
    relative = Path('stage6/figure8_v1') / audit.V1_PROTOCOL / 'full/c919a9cd261f'
    protocol = json.loads((ROOT / 'drive_artifacts/results' / relative /
                           'locked_protocol_and_plan.json').read_text())['protocol']
    criterion = namespace['t6_make_loss'](protocol)
    source_hashes, rows = {}, []
    for name in ('cnn', 'transformer', 'jct'):
        for seed in (42, 45):
            checkpoint = ROOT / 'drive_artifacts/models' / relative / name / f'seed_{seed}/last.pt'
            source_hashes[str(checkpoint)] = audit._sha(checkpoint)
            saved = torch.load(checkpoint, map_location='cpu', weights_only=True)
            model = namespace['build_figure8_models'](namespace['S5CFG'], seed=seed)[name]
            model.load_state_dict(saved['model_state'], strict=True)
            baseline = probe.evaluate(namespace, model, vloader, criterion)
            for epoch in (19, 26):
                order_seed = namespace['t6_epoch_order_seed'](protocol, seed, epoch)
                batches = probe.tail_order(len(train), order_seed)
                relative_ids = np.concatenate([batches['preceding_32'], batches['tail_2']])
                indices = train[relative_ids]
                assert len(np.unique(indices)) == len(indices) == 34
                data = TensorDataset(torch.from_numpy(x[indices].copy()), torch.from_numpy(y[indices].copy()))
                arms = {}
                for label, batch_size in [('original_32_plus_2', 32), ('candidate_17_plus_17', 17)]:
                    clone = copy.deepcopy(model)
                    opt = namespace['t6_make_optimizer'](clone, protocol)
                    loader = DataLoader(data, batch_size=batch_size, shuffle=False, drop_last=False,
                                        generator=torch.Generator().manual_seed(0))
                    train_metrics = namespace['t6_train_epoch'](clone, loader, opt, criterion,
                                                               torch.device('cpu'), protocol)
                    metrics = probe.evaluate(namespace, clone, vloader, criterion)
                    assert train_metrics['samples'] == 34
                    arms[label] = {'batch_sizes': [len(b[1]) for b in loader],
                                   'validation': metrics, 'train': train_metrics,
                                   'delta_from_baseline_pp': 100 * (metrics['accuracy'] - baseline['accuracy'])}
                row = {'model': name, 'seed': seed, 'sample_order_epoch': epoch,
                       'checkpoint_epoch': 30, 'batch_order_seed': order_seed,
                       'baseline_validation': baseline, 'arms': arms}
                rows.append(row)
                print(f'{name} seed={seed} order={epoch}: '
                      f'32+2 {arms["original_32_plus_2"]["delta_from_baseline_pp"]:+.3f} pp; '
                      f'17+17 {arms["candidate_17_plus_17"]["delta_from_baseline_pp"]:+.3f} pp', flush=True)
    assert all(audit._sha(Path(p)) == h for p, h in source_hashes.items())
    assert audit._selected_cache_matches(args.data_dir, audit.V1_SELECTED_FILES)
    report = {'record_type': 'BOUNDED_CANDIDATE_TAIL_BATCH_COMPARISON_NOT_ADOPTED',
              'torch': str(torch.__version__), 'numpy': np.__version__, 'device': 'cpu',
              'dataset_id': audit.V1_DATASET_ID, 'protocol_id': audit.V1_PROTOCOL,
              'checkpoint_sha256_before_and_after': source_hashes,
              'validation_samples': 16384, 'optimizer_steps_on_temporary_copies': 4 * len(rows),
              'full_epochs_trained': 0, 'test_examples_or_metrics_accessed': False,
              'production_scientific_parameters_changed': False, 'source_files_unchanged': True,
              'rows': rows,
              'limits': ['All arms start from epoch-30 weights, not historical pre-tail weights.',
                         'Same ordered training examples, two SGD updates per arm; no samples discarded.',
                         'Candidate changes the final two minibatch sizes and therefore needs approval before adoption.',
                         'Short sensitivity probes do not establish full-training stability or paper reproduction.']}
    target = ROOT / 'diagnostics/reports/v2_tail_batch_candidate_probe.json'
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print('Saved:', target, flush=True)


if __name__ == '__main__':
    main()
