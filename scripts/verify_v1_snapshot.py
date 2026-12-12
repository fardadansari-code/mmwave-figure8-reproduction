"""Verify the frozen repository bytes and actual saved results without PyTorch."""
import ast
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        while block := f.read(8 * 1024**2):
            h.update(block)
    return h.hexdigest()


def safe_file(root, relative):
    path = Path(relative)
    if path.is_absolute() or '..' in path.parts:
        raise ValueError('Unsafe manifest-relative path')
    # All manifests come from the frozen snapshot; reject symlink escapes as well.
    target = (root / path).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError('Manifest path escaped repository')
    return target


def main():
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / 'provenance/repository_files_v1.json').read_text(encoding='utf-8'))
    for entry in manifest['files']:
        path = safe_file(root, entry['path'])
        if not path.is_file() or path.stat().st_size != entry['bytes'] or sha256(path) != entry['sha256']:
            raise ValueError('Snapshot file missing or modified: ' + entry['path'])
    print('PASS frozen-file hashes:', len(manifest['files']))
    baseline = json.loads((root / 'provenance/v1_baseline.json').read_text(encoding='utf-8'))
    results = safe_file(root, baseline['full_results_repository_path'])
    figures = safe_file(root, baseline['figures_repository_path'])
    experiment = json.loads((results / 'experiment_manifest.json').read_text(encoding='utf-8'))
    if experiment['status'] != 'COMPLETE' or experiment['execution_mode'] != 'full':
        raise ValueError('Full experiment completion evidence missing')
    if len(experiment['runs']) != 15 or any(r['status'] != 'COMPLETE' or r['epochs_completed'] != 30 for r in experiment['runs']):
        raise ValueError('Expected 15 complete 30-epoch runs')
    with (results / 'all_epoch_metrics.csv').open(newline='', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    keys = [(r['model'], int(r['seed']), int(r['epoch'])) for r in rows]
    expected = {(m, s, e) for m in ['cnn', 'transformer', 'jct']
                for s in range(42, 47) for e in range(1, 31)}
    if len(keys) != 450 or len(set(keys)) != 450 or set(keys) != expected:
        raise ValueError('Incomplete/duplicate full-epoch coverage')
    for row in rows:
        for name in ['train_loss', 'validation_loss', 'train_accuracy', 'validation_accuracy']:
            if not math.isfinite(float(row[name])):
                raise ValueError('Nonfinite saved metric')
        for name in ['train_accuracy', 'validation_accuracy']:
            if not 0 <= float(row[name]) <= 1:
                raise ValueError('Accuracy must use fraction units')
    print('PASS 15 complete runs / 450 unique epochs')
    metadata = json.loads((figures / 'figure8_experiment_metadata.json').read_text(encoding='utf-8'))
    for name, expected_hash in metadata['source_file_sha256'].items():
        if sha256(safe_file(results, name)) != expected_hash:
            raise ValueError('Stage 6 source fingerprint mismatch: ' + name)
    exported = json.loads((figures / 'figure8_export_manifest.json').read_text(encoding='utf-8'))
    for name, expected_hash in exported['exported_file_sha256'].items():
        if sha256(safe_file(figures, name)) != expected_hash:
            raise ValueError('Stage 7 export fingerprint mismatch: ' + name)
    print('PASS saved Stage 6 source and Stage 7 export hashes')
    with (figures / 'figure8_comparison.csv').open(newline='', encoding='utf-8') as f:
        comparisons = list(csv.DictReader(f))
    for result in comparisons:
        values = [float(r['validation_accuracy']) for r in rows
                  if r['model'] == result['model'] and int(r['epoch']) == 30]
        if len(values) != 5 or abs(statistics.mean(values) - float(result['reproduced_mean_accuracy'])) > 1e-14:
            raise ValueError('Epoch-30 validation mean differs from saved comparison')
        if abs(statistics.stdev(values) - float(result['reproduced_sample_std'])) > 1e-14:
            raise ValueError('Epoch-30 sample standard deviation differs from saved comparison')
    print('PASS comparison means and sample standard deviations')
    notebook_path = root / 'reproduce_figure8.ipynb'
    evidence = json.loads((root / 'provenance/v1_preservation_verification.json').read_text(encoding='utf-8'))
    if sha256(notebook_path) != evidence['notebook_sha256']:
        raise ValueError('Executed notebook changed after snapshot')
    notebook = json.loads(notebook_path.read_text(encoding='utf-8'))
    for cell in notebook['cells']:
        if cell['cell_type'] == 'code':
            source = '\n'.join('pass # IPython magic excluded from Python-only compilation'
                               if line.lstrip().startswith(('%', '!')) else line
                               for line in ''.join(cell['source']).splitlines())
            compile(source, cell.get('id', 'cell'), 'exec', flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
    print('PASS executed notebook byte identity and static Python compilation')
    print('V1 snapshot verification PASS. External archive bytes require a separate mounted-Drive check.')
    print('No notebook cells, model loading, dataset generation or training executed.')


if __name__ == '__main__':
    main()
