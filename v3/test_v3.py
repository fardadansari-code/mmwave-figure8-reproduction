"""Local verification only. No real-data V3 experiment is launched."""
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from v3 import core as v


def main():
    torch.set_num_threads(2)
    v.SOURCE_SHA256 = hashlib.sha256((ROOT / 'v3/core.py').read_bytes()).hexdigest()
    cfg = v.default_config()
    cfg['execution']['mode'] = 'unit_test'
    cfg['runtime']['require_cuda'] = False
    cfg['paths']['mount_drive'] = False
    cfg['paths']['local_root'] = str(ROOT.parent / 'tmp/v3_unit_runtime')
    device, env = v.setup_environment(cfg)
    capture = io.StringIO()
    with contextlib.redirect_stdout(capture):
        report = v.run_unit_tests(cfg, device)
    # Original V1 comparison uses only frozen definitions and artificial inputs.
    raw = subprocess.run(['git', 'show', 'v1.0.0:reproduce_figure8.ipynb'], cwd=ROOT,
                          check=True, capture_output=True).stdout
    spec = importlib.util.spec_from_file_location('frozen_v1', ROOT / 'diagnostics/batchnorm_audit.py')
    old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    namespace = old.load_frozen_v1_definitions(raw)
    previous = namespace['build_figure8_models'](namespace['S5CFG'], seed=42)
    current = v.build_models(16, cfg, 42)
    x = torch.linspace(0, 1, 3 * 16).reshape(3, 1, 16)
    equivalence = []
    for name in previous:
        current[name].load_state_dict(previous[name].state_dict(), strict=True)
        previous[name].eval(); current[name].eval()
        with torch.no_grad():
            torch.testing.assert_close(previous[name](x), current[name](x), rtol=0, atol=0)
        equivalence.append(name)
    # Cross-check declared MACs using actual Conv/Linear output shapes plus the
    # two explicit attention matrix multiplications. These are fixtures only.
    mac_checks = []
    for budget in cfg['measurement']['budgets']:
        for kind, model in v.build_models(budget, cfg, 42).items():
            count = [0]
            handles = []
            def hook(module, _inputs, output):
                if isinstance(module, torch.nn.Conv1d):
                    count[0] += output.numel() * module.in_channels * module.kernel_size[0]
                else:
                    count[0] += output.numel() * module.in_features
            for module in model.modules():
                if isinstance(module, (torch.nn.Conv1d, torch.nn.Linear)):
                    handles.append(module.register_forward_hook(hook))
            model.eval()
            with torch.no_grad():
                model(torch.zeros(1, 1, budget))
            for handle in handles:
                handle.remove()
            if kind != 'cnn':
                count[0] += 2 * (budget // 2)**2 * cfg['model']['width']
            assert count[0] == v.model_cost(kind, budget, cfg)['matrix_macs_per_sample']
            mac_checks.append({'budget': budget, 'model': kind, 'matrix_macs': count[0]})
    # The prior 16-feature cache is intentionally not a valid V3 source.
    bad_cfg = v.default_config()
    bad_cfg['paths']['prepared_source_dir'] = str(ROOT.parent / 'tmp/v2_local_data/prepared')
    try:
        v.restore_power_source(bad_cfg)
    except ValueError:
        pooled_rejected = True
    else:
        raise AssertionError('Pooled V1 inputs were accepted as64 physical powers')
    for armed in (False, True):
        bad_cfg = v.default_config(); bad_cfg['execution'].update(mode='full', allow_training=armed)
        try:
            status = v.run_experiments(bad_cfg, {}, torch.device('cpu'))
            assert not armed and status['status'] == 'NOT_RUN_DISABLED'
        except RuntimeError:
            assert armed
    # Render a labeled mathematical statistics fixture to temporary filenames,
    # never a real-study manifest/figure, and check plotted/exported quantities.
    mpl_cache = ROOT.parent / 'tmp/v3_matplotlib_cache'
    mpl_cache.mkdir(parents=True, exist_ok=True)
    os.environ['MPLCONFIGDIR'] = str(mpl_cache)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    with tempfile.TemporaryDirectory(prefix='v3_artificial_plot_fixture_') as directory:
        rows = [{'budget': m, 'model': 'cnn', **v.seed_summary([.1, .2, .3])} for m in (8, 16, 32)]
        fig, ax = plt.subplots()
        line = v.plot_summary_panel(ax, rows, 'cnn', label='ARTIFICIAL_MATH_FIXTURE_ONLY')
        assert line.get_xdata().tolist() == [8, 16, 32]
        assert all(abs(float(value) - 20) < 1e-12 for value in line.get_ydata())
        destination = Path(directory)
        fig.savefig(destination / 'ARTIFICIAL_UNIT_FIXTURE.png', dpi=100)
        fig.savefig(destination / 'ARTIFICIAL_UNIT_FIXTURE.pdf')
        plt.close(fig)
        assert (destination / 'ARTIFICIAL_UNIT_FIXTURE.png').stat().st_size > 1000
        assert (destination / 'ARTIFICIAL_UNIT_FIXTURE.pdf').read_bytes().startswith(b'%PDF')
        v.atomic_csv(destination / 'ARTIFICIAL_UNIT_STATISTICS.csv', rows, list(rows[0]))
    report['mathematical_fixture_plot_CSV_PNG_PDF_and_plotted_units'] = 'PASS_TEMPORARY_ARTIFICIAL_FILENAMES_ONLY'
    report.update(environment=env, source_sha256=v.SOURCE_SHA256,
                  same_M16_architecture_as_frozen_V1_on_artificial_inputs=equivalence,
                  actual_hook_matrix_MAC_checks=mac_checks,
                  pooled_cache_substitution_rejected=pooled_rejected,
                  unarmed_and_CPU_research_launch_guards='PASS',
                  pending=['Original64-beam power archive restoration and actual label/row verification',
                           'Actual V3 zero-measurement counts and statistics', 'Colab GPU checks',
                           'Real-data V3 smoke/pilot/full study and held-out evaluation'])
    (ROOT / 'v3/local_verification.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'status': report['status'], 'model_budget_cases': len(report['models']),
                      'frozen_V1_M16_equivalence': equivalence, 'MAC_checks': len(mac_checks),
                      'actual_V3_training': 'NOT_RUN'}, indent=2))


if __name__ == '__main__':
    main()
