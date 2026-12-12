"""Fresh-kernel restoration tests; archive members are tiny labeled fixtures only."""
import copy
import hashlib
import importlib.util
import json
import tempfile
import zipfile
from pathlib import Path
from unittest import mock
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


def main():
    spec = importlib.util.spec_from_file_location('audit', ROOT / 'diagnostics/batchnorm_audit.py')
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    source = (ROOT / 'reproduce_figure8.ipynb').read_bytes()
    definitions = helper.load_frozen_v1_definitions(source)
    required = {'build_figure8_models', 'Branch1PowerDataset', 't6_evaluate',
                't6_split_signature', 'S5CFG', 'S5_FACTORY_KWARGS'}
    assert required <= definitions.keys()
    for prohibited in ('t6_train_epoch', 't6_fit_one', 'run_stage6_experiments',
                       'acquire_scenario', 'explicit_channel_parameters'):
        assert prohibited not in definitions
    assert definitions['S5CFG'] == json.loads((ROOT / 'architecture_config.json').read_text(encoding='utf-8'))
    family = definitions['build_figure8_models'](definitions['S5CFG'], seed=2026)
    with torch.inference_mode():
        for model in family.values():
            model.eval()
            assert model(torch.zeros(3, 1, 16)).shape == (3, 64)
    try:
        helper.load_frozen_v1_definitions(source + b' ')
    except ValueError:
        pass
    else:
        raise AssertionError('Changed frozen source accepted')
    with tempfile.TemporaryDirectory() as directory:
        directory = Path(directory)
        # These are archive-I/O mathematical fixtures, never original dataset data.
        files = {'inputs.npy': b'FIXTURE_INPUT_BYTES', 'labels.npy': b'FIXTURE_LABEL_BYTES',
                 'split_indices.npz': b'FIXTURE_SPLIT_BYTES'}
        expected = {name: {'bytes': len(value), 'sha256': hashlib.sha256(value).hexdigest()}
                    for name, value in files.items()}
        archive = directory / 'fixture.zip'
        with zipfile.ZipFile(archive, 'w') as out:
            for name, content in files.items():
                out.writestr(name, content)
            out.writestr('raw_h_MUST_NOT_BE_EXTRACTED.npy', b'not selected')
        digest_before = helper._sha(archive)
        destination = directory / 'cache'
        report = helper.restore_selected_archive_members(archive, destination, expected)
        assert report['method'] == 'SELECTED_ORIGINAL_ZIP_MEMBERS_RESTORED'
        assert sorted(p.name for p in destination.iterdir()) == sorted(files)
        for name, content in files.items():
            assert (destination / name).read_bytes() == content
        repeated = helper.restore_selected_archive_members(archive, destination, expected)
        assert repeated['method'] == 'VERIFIED_EXISTING_SELECTED_CACHE'
        assert helper._sha(archive) == digest_before
        (destination / 'inputs.npy').write_bytes(b'changed fixture cache')
        try:
            helper.restore_selected_archive_members(archive, destination, expected)
        except FileExistsError:
            pass
        else:
            raise AssertionError('Changed destination overwritten')
        wrong = copy.deepcopy(expected)
        wrong['inputs.npy']['sha256'] = '0' * 64
        try:
            helper.restore_selected_archive_members(archive, directory / 'wrong_hash', wrong)
        except ValueError:
            pass
        else:
            raise AssertionError('Wrong member hash accepted')
        try:
            helper.restore_selected_archive_members(archive, directory / 'traversal',
                                                     {'../escape': expected['inputs.npy']})
        except ValueError:
            pass
        else:
            raise AssertionError('Unsafe member name accepted')
        # Exercise fresh-namespace wiring against the actual archived V1 manifest.
        # Mock only selection of the mathematical cache fixture; do not evaluate it.
        with mock.patch.object(helper, '_selected_cache_matches', return_value=True):
            context = helper.prepare_v1_diagnostic_context(
                {}, drive_root=ROOT / 'drive_artifacts', cache_root=directory / 'context',
                frozen_notebook_path=ROOT / 'reproduce_figure8.ipynb')
        assert context['STAGE6_EXPERIMENT']['execution_mode'] == 'full'
        assert context['STAGE6_EXPERIMENT']['experiment_id'] == 'figure8_v1_8c1051061b4d_c919a9cd261f'
        assert required <= context.keys()
        assert context['V2_BOOTSTRAP_PROVENANCE']['notebook_cells_executed'] is False
        assert context['V2_BOOTSTRAP_PROVENANCE']['training_entry_points_loaded'] is False
    flags = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    try:
        with helper._fp32_diagnostic_math():
            assert not torch.backends.cuda.matmul.allow_tf32 and not torch.backends.cudnn.allow_tf32
            raise RuntimeError('intentional fixture exception')
    except RuntimeError:
        pass
    assert flags == (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    output = {'record_type': 'LOCAL_FRESH_KERNEL_BOOTSTRAP_COMPONENT_CHECKS',
              'status': 'PASS', 'torch': str(torch.__version__), 'numpy': np.__version__,
              'checks': {
                  'frozen_source_hash_and_required_definitions': 'PASS',
                  'no_notebook_execution_or_training_entry_points': 'PASS',
                  'restored_original_architecture_config_and_fixture_forwards': 'PASS',
                  'changed_source_rejected': 'PASS',
                  'selected_zip_members_only_size_crc_sha_and_reuse': 'PASS',
                  'changed_cache_wrong_hash_and_path_traversal_rejected': 'PASS',
                  'fresh_empty_namespace_context_wiring': 'PASS',
                  'fp32_flags_restored_after_exception': 'PASS'},
              'scope': 'Actual frozen V1 definitions/manifest; tiny archive fixtures for extraction; cache selector mocked only for wiring test.',
              'not_executed': ['Original prepared archive extraction from mounted Colab Drive',
                               'Original-data validation or recalibration', 'Training']}
    destination = ROOT / 'diagnostics/reports/v2_fresh_context_local_checks.json'
    destination.write_text(json.dumps(output, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(output, indent=2))


if __name__ == '__main__':
    main()
