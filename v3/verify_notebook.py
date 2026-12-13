"""Execute the complete notebook in explicit CPU artificial-unit mode only."""
import ast
import contextlib
import hashlib
import io
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    import torch
    torch.set_num_threads(2)
    core = (ROOT / 'core.py').read_text(encoding='utf-8')
    digest = hashlib.sha256((ROOT / 'core.py').read_bytes()).hexdigest()
    notebook = json.loads((ROOT / 'beam_training_overhead_v3.ipynb').read_text(encoding='utf-8'))
    assert notebook['nbformat'] == 4 and notebook['nbformat_minor'] == 5
    assert notebook['metadata']['v3_source_sha256'] == digest
    ids = [c['id'] for c in notebook['cells']]
    assert len(ids) == len(set(ids)) and all(re.fullmatch(r'[A-Za-z0-9_-]{1,64}', i) for i in ids)
    lookup = {c['id']: c for c in notebook['cells']}
    parts = re.split(r'^# %% (\w+)\s*\n', core, flags=re.M)
    for name, source in zip(parts[1::2], parts[2::2]):
        cid = 'v3-environment-definitions' if name == 'environment' else 'v3-' + name + '-definitions'
        assert ''.join(lookup[cid]['source']).strip() == source.strip(), cid
    assert digest in ''.join(lookup['v3-config']['source'])
    config = json.loads((ROOT / 'experiment_config.json').read_text())
    assert config['execution']['mode'] == 'verify' and not config['execution']['allow_training'] and not config['execution']['allow_final_test']
    namespace = {'__name__': 'V3_ARTIFICIAL_NOTEBOOK_UNIT_EXECUTION', 'V3_CONFIG_OVERRIDES': {
        'execution': {'mode': 'unit_test'}, 'runtime': {'require_cuda': False},
        'paths': {'mount_drive': False, 'local_root': str(ROOT.parents[1] / 'tmp/v3_notebook_unit_runtime')}}}
    executed = []
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        for cell in notebook['cells']:
            if cell['cell_type'] != 'code':
                continue
            assert cell['execution_count'] is None and not cell['outputs']
            code = ''.join(cell['source'])
            ast.parse(code)
            exec(compile(code, cell['id'], 'exec'), namespace)
            executed.append(cell['id'])
    assert namespace['DATA'] is None
    assert namespace['UNIT_REPORT']['status'] == 'PASS_ARTIFICIAL_V3_UNIT_TESTS_ONLY'
    assert namespace['V3_EXPERIMENT']['status'] == 'NOT_RUN_DISABLED' and namespace['V3_TEST_RESULTS'] is None
    assert namespace['RESULT_ROOT'] is None
    report = {'status': 'PASS_ALL_NOTEBOOK_CODE_CELLS_IN_ARTIFICIAL_CPU_UNIT_MODE',
              'core_sha256': digest, 'notebook_sha256': hashlib.sha256((ROOT / 'beam_training_overhead_v3.ipynb').read_bytes()).hexdigest(),
              'code_cells_executed': executed, 'code_cells': len(executed), 'outputs_embedded_in_delivered_notebook': False,
              'self_contained_code_sections_match_core': True, 'default_training_and_test_disabled': True,
              'network_or_drive_data_required_for_this_test': False, 'actual_DeepMIMO_data_used': False,
              'research_training_or_test_evaluation': False,
              'pending': ['Real64-power restoration/audit', 'Colab GPU execution', 'Real-data V3 experiments and exports']}
    (ROOT / 'notebook_verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': report['status'], 'code_cells_executed': len(executed),
                      'actual_research_training': False, 'original_power_validation': 'PENDING'}, indent=2))


if __name__ == '__main__':
    main()
