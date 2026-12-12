"""Local V2 checks: original real-data smoke plus explicit artificial resume tests.

No research pilot/full epochs or test examples are executed. Real-data smoke
models are disposable. All writes are confined to temporary test directories.
"""
import argparse
import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from v2 import pilot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--frozen-notebook', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory(prefix='v2_pilot_local_') as directory:
        work = Path(directory)
        drive = work / 'drive'
        manifest = 'results/stage6/figure8_v1/' + pilot.frozen.V1_PROTOCOL + '/full/c919a9cd261f/experiment_manifest.json'
        for relative in list(pilot.EVIDENCE) + [manifest]:
            dest = drive / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / 'drive_artifacts' / relative, dest)
        cfg = pilot.default_config()
        cfg.update(drive_root=str(drive), cache_root=str(work / 'cache'),
                   prepared_run_dir=str(args.data_dir.resolve()),
                   frozen_notebook_path=str(args.frozen_notebook.resolve()), require_cuda=False)
        context = pilot.prepare_pilot(cfg)
        report = pilot.verify_pilot(context)
        assert report['real_data_smoke_optimizer_steps'] == 6
        for armed in (False, True):
            try:
                pilot.run_pilot(context, allow_training=armed)
            except RuntimeError:
                pass
            else:
                raise AssertionError('A CPU context must never start the research pilot')
        assert context['protocol_id'] != pilot.frozen.V1_PROTOCOL
        for k, v in context['protocol'].items():
            if k not in ('engine', 'batching', 'evaluation_scope', 'v2_implementation_sha256'):
                baseline = json.loads((drive / next(p for p in pilot.EVIDENCE if p.endswith('locked_protocol_and_plan.json'))).read_text())['protocol']
                assert v == baseline[k]
        # Test the exact adapted fit/checkpoint path on artificial data only.
        ns = context['namespace']
        ns['seed_everything'](2026)
        x = torch.linspace(0, 1, 98 * 16).reshape(98, 1, 16)
        y = torch.arange(98, dtype=torch.int64) % 64
        fixture = dict(context)
        fixture['datasets'] = {'train': TensorDataset(x, y), 'validation': TensorDataset(x[:16], y[:16])}
        ns['DATASETS'] = fixture['datasets']
        ns['make_stage3_loaders'] = lambda seed: pilot.make_loaders(fixture, seed)
        training = copy.deepcopy(context['training_config'])
        training['pilot']['epochs'] = 2
        preflight = {'protocol_id': 'ARTIFICIAL_RESUME_FIXTURE_ONLY', 'dataset': {'split_seed': 42, 'split_signature': 'ARTIFICIAL'}}
        resume_checks = []
        for model_name in ('cnn', 'transformer', 'jct'):
            a = work / model_name / 'continuous'
            b = work / model_name / 'interrupted'
            summary, history, diagnostics = ns['t6_fit_one'](model_name, 42, training, preflight, 'pilot',
                a / 'results', a / 'models', 'ARTIFICIAL_FIXTURE')
            assert not diagnostics and summary['final_test'] is None
            assert all(json.loads(row['train_tail_batch_sizes_json']) == [17, 17] for row in history)
            original_save = ns['t6_save_checkpoint']

            class SimulatedInterruption(Exception):
                pass

            def stop_after_canonical_epoch(path, payload):
                original_save(path, payload)
                if Path(path).name == 'last.pt' and payload['epoch'] == 1:
                    raise SimulatedInterruption()

            ns['t6_save_checkpoint'] = stop_after_canonical_epoch
            try:
                ns['t6_fit_one'](model_name, 42, training, preflight, 'pilot',
                    b / 'results', b / 'models', 'ARTIFICIAL_FIXTURE')
            except SimulatedInterruption:
                pass
            else:
                raise AssertionError('Interrupted fixture did not stop')
            finally:
                ns['t6_save_checkpoint'] = original_save
            resumed_summary, resumed_history, _ = ns['t6_fit_one'](model_name, 42, training, preflight, 'pilot',
                b / 'results', b / 'models', 'ARTIFICIAL_FIXTURE')
            continuous = torch.load(a / 'models/last.pt', map_location='cpu', weights_only=True)
            resumed = torch.load(b / 'models/last.pt', map_location='cpu', weights_only=True)
            assert ns['t6_state_hash'](continuous['model_state']) == ns['t6_state_hash'](resumed['model_state'])
            assert continuous['optimizer_state'] == resumed['optimizer_state']
            for l, r in zip(history, resumed_history):
                for key in ('train_loss', 'validation_loss', 'train_accuracy', 'validation_accuracy',
                            'max_gradient_l2_norm', 'train_samples', 'validation_samples', *pilot.EXTRA_FIELDS[1:]):
                    assert l[key] == r[key]
            assert resumed_summary['test_status'].startswith('NOT_RUN')
            resume_checks.append(model_name)
        result = {'status': 'PASS_LOCAL_V2_PILOT_COMPONENTS', 'device': 'cpu',
                  'torch': str(torch.__version__), 'real_data_smoke': report,
                  'scientific_protocol_unchanged_except_batching_with_distinct_engine_scope_and_code_provenance': 'PASS',
                  'unarmed_and_cpu_research_training_guards': 'PASS',
                  'artificial_two_epoch_interruption_and_resume_exact_next_updates': resume_checks,
                  'artificial_epoch_metrics_monitor_and_tail_fields': 'PASS',
                  'real_pilot_training_epochs': 0, 'test_examples_or_metrics_accessed': False,
                  'pending': ['Actual Colab GPU current-runtime checks and smoke',
                              'Actual 30-epoch single-seed V2 pilot', 'GPU session interruption/resume in Colab']}
        target = ROOT / 'v2/local_verification.json'
        target.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        print('Local V2 checks PASS:', target)


if __name__ == '__main__':
    main()
