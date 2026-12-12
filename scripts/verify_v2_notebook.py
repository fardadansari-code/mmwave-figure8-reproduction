"""Verify preserved V1 cells/artifacts and the appended V2 runtime statically."""
import ast
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = subprocess.run(['git', 'show', 'v1.0.0:reproduce_figure8.ipynb'],
                            cwd=ROOT, capture_output=True, check=True).stdout
    assert hashlib.sha256(source).hexdigest() == '451bc338950e7bd90ecc05db5ade84d7f8bc8b614fee31e6fed70ea24480954b'
    before = json.loads(source)
    current = json.loads((ROOT / 'reproduce_figure8.ipynb').read_bytes())
    assert (ROOT / 'v2/reproduce_figure8.ipynb').read_bytes() == (ROOT / 'reproduce_figure8.ipynb').read_bytes(), 'V2 folder notebook differs from canonical prepared notebook'
    by_id = {c['id']: c for c in current['cells']}
    assert len(by_id) == len(current['cells'])
    for cell in before['cells']:
        assert by_id[cell['id']] == cell, 'Original cell source/outputs/metadata changed: ' + cell['id']
    original_ids = {c['id'] for c in before['cells']}
    assert [c for c in current['cells'] if c['id'] in original_ids] == before['cells']
    extra = [c for c in current['cells'] if c['id'] not in original_ids]
    assert len(extra) == 9
    code_cells = [c for c in extra if c['cell_type'] == 'code']
    assert {c['id'] for c in code_cells} == {'v2-pilot-setup', 'v2-pilot-verify', 'v2-pilot-train', 'v2-pilot-compare'}
    for cell in code_cells:
        assert not cell['outputs'] and cell['execution_count'] is None
        ast.parse(''.join(cell['source']))
    train_source = ''.join(by_id['v2-pilot-train']['source'])
    assert 'START_V2_PILOT = False' in train_source
    manifest = json.loads((ROOT / 'v2/runtime_manifest.json').read_bytes())
    for path, expected in manifest['files'].items():
        assert sha(ROOT / path) == expected, 'Pinned runtime changed: ' + path
    setup = ''.join(by_id['v2-pilot-setup']['source'])
    assert sha(ROOT / 'v2/runtime_manifest.json') in setup
    assert 'be23df0567268fcb39098d53b5587f198bdfdef0' in setup
    for p in (ROOT / 'v2').glob('*.py'):
        ast.parse(p.read_text())
    # V2 documentation/disclosure and appended notebook are intentional changes.
    allowed = {'README.md', 'COLAB_EXECUTION_GUIDE.md', 'implementation_assumptions.md',
               'ai_assisted_decisions.json', 'reproduce_figure8.ipynb'}
    snapshot = json.loads((ROOT / 'provenance/repository_files_v1.json').read_text())
    preserved = []
    for entry in snapshot['files']:
        if entry['path'] in allowed:
            continue
        path = ROOT / entry['path']
        assert path.stat().st_size == entry['bytes'] and sha(path) == entry['sha256'], entry['path']
        preserved.append(entry['path'])
    # The promoted sampler class must match the approved, tested candidate.
    candidate = ast.parse((ROOT / 'diagnostics/candidate_tail_sampler.py').read_text())
    adopted = ast.parse((ROOT / 'v2/sampler.py').read_text())
    cls_a = next(n for n in candidate.body if isinstance(n, ast.ClassDef))
    cls_b = next(n for n in adopted.body if isinstance(n, ast.ClassDef))
    assert ast.dump(cls_a, include_attributes=False) == ast.dump(cls_b, include_attributes=False)
    report = {'status': 'PASS_V2_STATIC_NOTEBOOK_AND_PRESERVATION_CHECKS',
              'original_cells_preserved_exactly_including_outputs': len(before['cells']),
              'new_markdown_cells': len(extra) - len(code_cells), 'new_code_cells': len(code_cells),
              'new_cells_executed': False, 'launch_default': False,
              'v2_folder_distribution_notebook_byte_identity': 'PASS',
              'unchanged_v1_manifest_files_checked': len(preserved),
              'pinned_runtime_file_hashes': 'PASS', 'approved_sampler_ast_identity': 'PASS',
              'notebook_sha256': sha(ROOT / 'reproduce_figure8.ipynb'),
              'pending': ['V2 Colab GPU checks', 'Actual V2 single-seed pilot', 'Actual pilot comparison exports']}
    (ROOT / 'v2/notebook_verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
