"""Joint access to the union of ORIGINAL, stage-encoded supervision records."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path
import torch
from torch.utils.data import Dataset
from remcil.data.labels import encode_sample_labels
from remcil.data.batch import MixedStageBatch, collate_source_batch
from remcil.data.synthetic import epoch_order_seed, source_order_seed, epoch_batch_sizes, samples_drawn


def bits(values):
    return ''.join('1' if x else '0' for x in values)


def merge_supervision(old_target, old_mask, target, mask):
    """Only OR genuinely exposed masks; conflicting exposed labels are invalid."""
    overlap=old_mask & mask
    if torch.any(old_target[overlap] != target[overlap]):
        raise ValueError('conflicting supervised labels for the same training object')
    merged_mask=old_mask | mask
    return torch.where(mask,target,old_target).masked_fill(~merged_mask,0),merged_mask


class JointSourceDataset(Dataset):
    def __init__(self, spec, source, stage_datasets):
        self.spec,self.source=spec,source
        self.entries=[];self.records=[];index={};pixel_owners={};patient_stages={}
        self.duplicates_merged=0
        for ds in stage_datasets:
            if ds.split!='train' or ds.scope!='supervision':
                raise ValueError('joint union accepts original training supervision only')
            for i,row in enumerate(ds.rows):
                if row.stage_id!=ds.stage.name:
                    raise ValueError('original manifest stage mismatch')
                encoded=encode_sample_labels(spec,ds.stage,ds.source,row.observations)
                ds._check_mask_agreement(row,encoded.valid_label_mask)
                mask=encoded.valid_label_mask.clone()
                target=encoded.target.masked_fill(~mask,0)
                if not mask.any():raise ValueError('included sample has no supervised labels')
                key=row.sample_key
                binding=(row.patient_id,row.raw_path,row.processed_path,row.processed_checksum,row.reconstruction_id)
                if row.raw_path in pixel_owners and pixel_owners[row.raw_path]!=key:
                    raise ValueError('one image bound to multiple training objects')
                pixel_owners[row.raw_path]=key
                # The existing releases promise no patient across training stages.
                previous=patient_stages.setdefault(row.patient_id,ds.stage.name)
                if previous!=ds.stage.name:raise ValueError('patient crosses original training stages')
                if key in index:
                    j=index[key];entry=self.entries[j]
                    if entry['binding']!=binding:raise ValueError('duplicate object has inconsistent pixels/patient')
                    target,mask=merge_supervision(entry['target'],entry['mask'],target,mask)
                    entry.update(target=target,mask=mask)
                    self.records[j].update(target=bits(target),mask=bits(mask))
                    self.duplicates_merged+=1
                    continue
                index[key]=len(self.entries)
                self.entries.append({'dataset':ds,'index':i,'target':target,'mask':mask,'binding':binding})
                self.records.append({'source':source,'sample_id':key,'patient_id':row.patient_id,
                    'original_stage':ds.stage.name,'raw_path':row.raw_path,'processed_path':row.processed_path,
                    'processed_checksum':row.processed_checksum,'reconstruction_id':row.reconstruction_id,
                    'target':bits(target),'mask':bits(mask)})
        if not self.entries:raise ValueError('empty joint source')

    def __len__(self):return len(self.entries)

    def __getitem__(self,i):
        entry=self.entries[i]
        result=entry['dataset'][entry['index']]
        result.update(target=entry['target'].clone(),valid_label_mask=entry['mask'].clone())
        return result

    def encoded_bytes(self):
        return ''.join(json.dumps(r,sort_keys=True,separators=(',',':'))+'\n' for r in self.records).encode()

    @property
    def manifest_sha256(self):return hashlib.sha256(self.encoded_bytes()).hexdigest()

    def support(self):
        targets=torch.stack([e['target'] for e in self.entries]);masks=torch.stack([e['mask'] for e in self.entries])
        return {'samples':len(self),'patients':len({r['patient_id'] for r in self.records}),
            'duplicates_merged':self.duplicates_merged,'manifest_sha256':self.manifest_sha256,
            'classes':[{'class_id':i,'class_name':name,'positive':int(((targets[:,i]==1)&masks[:,i]).sum()),
                'negative':int(((targets[:,i]==0)&masks[:,i]).sum()),'not_supervised':int((~masks[:,i]).sum())}
                for i,name in enumerate(self.spec.global_classes)]}


def joint_datasets(plan):
    provider=plan.build_provider()
    if provider.name!='manifest' or provider.limit_rows is not None or provider.test_cohort!='silver':
        raise ValueError('joint formal data must be complete original manifests and silver evaluation')
    stages=[provider.train_datasets(stage) for stage in plan.spec.stage_names]
    datasets={s:JointSourceDataset(plan.spec,s,[d[s] for d in stages]) for s in plan.spec.source_names}
    return provider,datasets


def batch_indices(size,batch_size,steps,seed):
    """Deterministic full shuffled passes, retaining short source tails."""
    gen=torch.Generator().manual_seed(seed);batches=[]
    while len(batches)<steps:
        order=torch.randperm(size,generator=gen).tolist()
        batches.extend(order[i:i+batch_size] for i in range(0,size,batch_size))
    return batches[:steps]


class JointStream:
    """Index-addressable CT-anchor stream; resume skips no image reads/updates.

    Every union epoch draws independent per-source shuffled passes from the
    frozen seed. A source's short last batch is retained before the next pass.
    Absolute update position fully specifies both permutations and offsets.
    """
    def __init__(self,spec,datasets,batch_size,seed):
        self.spec,self.datasets,self.batch_size,self.seed=spec,datasets,batch_size,seed
        self.steps_per_epoch=math.ceil(len(datasets[spec.source_sampling.anchor_source])/batch_size[spec.source_sampling.anchor_source])
        self._epoch=None;self._indices=None

    def indices(self,epoch):
        if self._epoch!=epoch:
            self._indices={s:batch_indices(len(self.datasets[s]),self.batch_size[s],self.steps_per_epoch,
                source_order_seed(epoch_order_seed(self.seed,epoch),i,len(self.spec.source_names)))
                for i,s in enumerate(self.spec.source_names)}
            self._epoch=epoch
        return self._indices

    def segment(self,start,end):
        if start<0 or end<start:raise ValueError('invalid update range')
        for step in range(start,end):
            epoch,offset=divmod(step,self.steps_per_epoch)
            indices=self.indices(epoch)
            batches={s:collate_source_batch([self.datasets[s][i] for i in indices[s][offset]]) for s in self.spec.source_names}
            yield MixedStageBatch.from_mapping(self.spec,batches)

    def exposure(self,start,end):
        totals={s:0 for s in self.spec.source_names}
        source_sizes={s:epoch_batch_sizes(len(self.datasets[s]),self.batch_size[s],False) for s in self.spec.source_names}
        for step in range(start,end):
            offset=step%self.steps_per_epoch
            for s in self.spec.source_names:
                sizes=source_sizes[s]
                totals[s]+=sizes[offset%len(sizes)]
        return totals
