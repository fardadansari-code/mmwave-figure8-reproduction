"""Approved V2 tail policy. All ordered examples and update count are retained."""
from torch.utils.data import BatchSampler


class RebalancedTailBatchSampler:
    def __init__(self, sampler, batch_size):
        if type(batch_size) is not int or batch_size < 2:
            raise ValueError('batch_size must be an integer >= 2')
        self.original = BatchSampler(sampler, batch_size=batch_size, drop_last=False)
        self.batch_size = batch_size

    def __len__(self):
        return len(self.original)

    def __iter__(self):
        pending = None
        for batch in self.original:
            if pending is None:
                pending = batch
            elif len(batch) < self.batch_size / 2:
                combined = pending + batch
                midpoint = len(combined) // 2
                yield combined[:midpoint]
                yield combined[midpoint:]
                pending = None
            else:
                yield pending
                pending = batch
        if pending is not None:
            yield pending
