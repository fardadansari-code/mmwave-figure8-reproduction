"""Artificial impulse fixtures inspect positional sensitivity, never accuracy."""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import batchnorm_audit as audit

ROOT = Path(__file__).resolve().parents[1]


def main():
    torch.set_num_threads(2)
    namespace = audit.load_frozen_v1_definitions((ROOT / 'reproduce_figure8.ipynb').read_bytes())
    # Artificial unit impulses, not physical beam measurements or dataset samples.
    positions = [4, 6, 8, 10]
    inputs = torch.zeros(len(positions), 1, 16)
    for i, p in enumerate(positions):
        inputs[i, 0, p] = 1
    relative = Path('stage6/figure8_v1') / audit.V1_PROTOCOL / 'full/c919a9cd261f'
    rows = []
    for name in ('cnn', 'transformer', 'jct'):
        for seed in range(42, 47):
            path = ROOT / 'drive_artifacts/models' / relative / name / f'seed_{seed}/last.pt'
            before = audit._sha(path)
            saved = torch.load(path, map_location='cpu', weights_only=True)
            model = namespace['build_figure8_models'](namespace['S5CFG'], seed=seed)[name]
            model.load_state_dict(saved['model_state'], strict=True)
            model.eval()
            with torch.inference_mode():
                logits, details = model(inputs, return_details=True)
                gap = details['head_gap']
                # Sorting each channel across locations compares token multisets,
                # without claiming an arbitrary permutation of real input is valid.
                tokens = details['stem_pool'].sort(dim=-1).values
            assert torch.isfinite(logits).all()
            rows.append({'model': name, 'seed': seed, 'checkpoint_sha256': before,
                         'stem_token_multiset_max_difference': float((tokens - tokens[:1]).abs().max()),
                         'classifier_feature_max_difference': float((gap - gap[:1]).abs().max()),
                         'logit_max_difference': float((logits - logits[:1]).abs().max()),
                         'predicted_classes_on_artificial_impulses': logits.argmax(dim=1).tolist()})
            assert audit._sha(path) == before
    report = {'record_type': 'ARTIFICIAL_POSITIONAL_SENSITIVITY_FIXTURE_ONLY',
              'torch': str(torch.__version__), 'device': 'cpu',
              'impulse_positions_zero_based': positions, 'fixture_shape': [4, 1, 16],
              'original_scientific_parameters_changed': False, 'optimizer_steps': 0,
              'test_data_used': False, 'actual_beam_samples_or_accuracy': False,
              'rows': rows,
              'limits': ['Artificial impulse inputs have no assigned DeepMIMO labels.',
                         'This exposes symmetry on a controlled family, not a measured error ceiling on real channels.',
                         'Table I uses GAP; replacing it or adding positional encoding would be an architectural assumption, not a confirmed paper correction.']}
    target = ROOT / 'diagnostics/reports/v2_position_sensitivity_fixture.json'
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'fixture_models_checked': len(rows),
                      'max_logit_difference': max(r['logit_max_difference'] for r in rows)}, indent=2))


if __name__ == '__main__':
    main()
