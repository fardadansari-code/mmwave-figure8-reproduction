"""Index-only fixtures; no DeepMIMO data, labels or optimizer steps."""
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import BatchSampler, DataLoader, RandomSampler, SequentialSampler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from candidate_tail_sampler import RebalancedTailBatchSampler

ROOT = Path(__file__).resolve().parents[1]


def main():
    cases = []
    for n in (0, 1, 2, 16, 31, 32, 33, 34, 47, 48, 63, 64, 65, 98, 341794):
        indices = torch.arange(n)
        original = list(BatchSampler(SequentialSampler(indices), batch_size=32, drop_last=False))
        candidate = list(RebalancedTailBatchSampler(SequentialSampler(indices), batch_size=32))
        assert [i for b in candidate for i in b] == list(range(n))
        assert len(original) == len(candidate) == len(RebalancedTailBatchSampler(SequentialSampler(indices), 32))
        if n == 341794:
            assert [len(b) for b in candidate[-2:]] == [17, 17]
        if n % 32 == 0 or n % 32 >= 16 or n < 32:
            assert original == candidate
        cases.append({'n': n, 'original_tail_sizes': [len(b) for b in original[-2:]],
                      'candidate_tail_sizes': [len(b) for b in candidate[-2:]],
                      'same_order_coverage_and_step_count': True})
    shuffle_cases = []
    for n in (34, 98, 341794):
        for seed in (0, 42):
            indices = torch.arange(n)
            generator = torch.Generator().manual_seed(seed)
            original = list(DataLoader(indices, batch_size=32, shuffle=True, generator=generator))
            generator = torch.Generator().manual_seed(seed)
            candidate = list(DataLoader(indices, batch_sampler=RebalancedTailBatchSampler(
                RandomSampler(indices, generator=generator), 32), generator=generator))
            assert torch.equal(torch.cat(original), torch.cat(candidate))
            assert len(original) == len(candidate)
            shuffle_cases.append({'n': n, 'seed': seed, 'identical_shuffled_order': True})
    for invalid in (None, True, 0, 1, -1, 3.5):
        try:
            RebalancedTailBatchSampler([], invalid)
        except ValueError:
            pass
        else:
            raise AssertionError('Invalid batch size accepted')
    report = {'record_type': 'ARTIFICIAL_INDEX_SAMPLER_UNIT_TESTS_ONLY', 'status': 'PASS',
              'torch': str(torch.__version__), 'sequential_cases': cases, 'shuffle_cases': shuffle_cases,
              'invalid_configuration_rejected': True, 'deepmimo_examples_used': False,
              'optimizer_steps': 0, 'approved_notebook_changed': False}
    (ROOT / 'diagnostics/reports/v2_candidate_sampler_unit_tests.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'status': 'PASS', 'index_cases': len(cases), 'shuffle_cases': len(shuffle_cases)}, indent=2))


if __name__ == '__main__':
    main()
