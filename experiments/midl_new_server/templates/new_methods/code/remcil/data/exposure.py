"""Deterministic sample-count exposure changes with the ORIGINAL update/total budget."""
import torch
from .batch import MixedStageBatch, collate_source_batch
from .synthetic import epoch_batch_sizes, source_order_seed


def exposure_counts(spec, stage, pool_sizes, batch_sizes, drop_last=False):
    names = spec.source_names
    if len(names) != 2:
        raise ValueError('exposure schedule currently requires exactly two sources')
    sizes = {g:epoch_batch_sizes(pool_sizes[g],batch_sizes[g],drop_last) for g in names}
    nsteps = len(sizes[spec.source_sampling.anchor_source])
    fractions = dict(dict(spec.source_sampling.exposure_by_stage)[stage])
    total_so_far, allocated = 0, 0
    result=[]
    for k in range(nsteps):
        total = sum(sizes[g][k % len(sizes[g])] for g in names)
        total_so_far += total
        target = int(total_so_far * fractions[names[0]] + 0.5)
        first = target - allocated; allocated = target
        if not 0 < first < total:
            raise ValueError('exposure schedule produced an empty source; unsupported by mixed batch contract')
        result.append({names[0]:first,names[1]:total-first})
    return result


def scheduled_indices(size, counts, seed):
    """Shuffle within current pool, cycle without dropping its short tail.

    At a cycle boundary defer same-batch duplicate IDs to the end of the new
    permutation. This deterministic guard matters only for a boundary overlap.
    """
    if size < max(counts):
        raise ValueError('current pool smaller than one requested source batch')
    generator = torch.Generator().manual_seed(seed)
    pending = []
    result=[]
    for count in counts:
        chosen=[]
        while len(chosen)<count:
            if not pending:
                order = torch.randperm(size,generator=generator).tolist()
                pending = [i for i in order if i not in chosen]+[i for i in order if i in chosen]
            take = min(count-len(chosen),len(pending))
            chosen.extend(pending[:take]);pending=pending[take:]
        if len(set(chosen))!=len(chosen):
            raise ValueError('duplicate object within scheduled batch')
        result.append(chosen)
    return result


class ExposureLoader:
    def __init__(self,spec,datasets,stage,batch_sizes,seed,drop_last=False):
        self.spec,self.datasets=spec,datasets
        self.counts=exposure_counts(spec,stage,{g:len(d) for g,d in datasets.items()},batch_sizes,drop_last)
        self.indices={g:scheduled_indices(len(datasets[g]),[c[g] for c in self.counts],source_order_seed(seed,i,len(datasets)))
                      for i,g in enumerate(spec.source_names)}

    def __len__(self):
        return len(self.counts)

    def __iter__(self):
        for step in range(len(self)):
            yield MixedStageBatch.from_mapping(self.spec,{g:collate_source_batch([self.datasets[g][i] for i in self.indices[g][step]])
                                                          for g in self.spec.source_names})
