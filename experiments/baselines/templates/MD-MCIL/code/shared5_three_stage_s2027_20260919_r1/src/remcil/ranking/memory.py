"""Fixed finite image memory. Only selected current samples are opened at capture.

Stored deterministic preprocessed native images remain original-image replay,
not generated examples or features. Replay opens only this finite object store.
"""
import hashlib
import os
from pathlib import Path
from collections import OrderedDict
import torch
from remcil.compensation.statistics import metadata,stable_key
from remcil.compensation.visibility import first_open


def quota(spec,capacity):
    k=len(first_open(spec))
    q=min(16,capacity//(2*k))
    if q<2:
        raise ValueError(f'RB capacity infeasible: {capacity} images, {k} legal cells, nominal {q} per polarity')
    return q


def select_current(datasets,spec,stage,capacity,seed):
    q=quota(spec,capacity);result={}
    for g,ds in datasets.items():
        rows=[metadata(ds,i) for i in range(len(ds))]
        if len({r[0] for r in rows})!=len(rows):
            raise ValueError('duplicate current training sample IDs')
        for c in spec.supervised_class_indices(stage,g):
            chosen={};support={}
            for y in (1,0):
                pool=[i for i,(_,_,target,mask) in enumerate(rows) if bool(mask[c]) and int(target[c])==y]
                support[str(y)]=len(pool)
                pool.sort(key=lambda i:stable_key(seed,'rb-memory',stage,g,c,y,rows[i][0]))
                unique=[];extra=[];patients=set()
                for i in pool:
                    if rows[i][1] in patients:extra.append(i)
                    else:unique.append(i);patients.add(rows[i][1])
                chosen[str(y)]=(unique+extra)[:q]
            result[c,g]={'indices':chosen,'support':support,'quota':q,
                         'sample_ids':{y:[rows[i][0] for i in ix] for y,ix in chosen.items()}}
    return result


def capture_file_metadata(dataset, index):
    """Account for a sample already read successfully by the unchanged loader.

    A bound, checksum-verified processed cache is the formal pixel dependency.
    Raw files are provenance only in that path; their unavailable size is unknown,
    never zero or the size of a different representation. No raw image is opened.
    Required cache failures and non-ENOENT filesystem errors are not suppressed.
    """
    if not hasattr(dataset, 'rows'):
        return {}  # Synthetic CPU fixtures have no source files.
    row = dataset.rows[index]
    cache_root = getattr(dataset.loader, 'cache_root', None)
    processed = None
    if cache_root is not None:
        if (not row.processed_path or not row.processed_checksum
                or not getattr(dataset.loader, 'verify_processed_checksum', False)
                or getattr(dataset.loader, 'allow_missing', False)):
            raise ValueError('RB capture requires bound verified cache without placeholders')
        processed = Path(cache_root) / row.processed_path
        processed_bytes = processed.stat().st_size
    else:
        processed_bytes = None
    raw = dataset.root / row.raw_path
    try:
        raw_bytes = raw.stat().st_size
        raw_missing = False
    except FileNotFoundError:
        if processed is None:
            raise  # No verified cache can justify a missing actual input.
        raw_bytes, raw_missing = None, True
    return {'raw_path': row.raw_path, 'raw_file_bytes': raw_bytes,
            'raw_file_missing': raw_missing,
            'raw_file_status': 'missing' if raw_missing else 'present',
            'raw_file_role': 'provenance_only' if processed is not None else 'capture_input',
            'processed_path': row.processed_path,
            'processed_checksum': row.processed_checksum,
            'processed_resolved_path': str(processed) if processed is not None else None,
            'processed_file_bytes': processed_bytes,
            'processed_checksum_verified_by_loader': processed is not None,
            'capture_input_kind': 'processed_cache' if processed is not None else 'raw',
            'replay_dependency': 'finite_memory_object'}


class ObjectStore:
    def __init__(self,root,max_cached=32):
        self.root=Path(root);self.max_cached=max_cached;self.cache=OrderedDict()
    def put(self,source,sample,raw_metadata=None,*,tensor_rank):
        if sample['split']!='train' or sample['source']!=source:
            raise ValueError('RB memory can only capture current train samples')
        x=sample['x'].detach().cpu().contiguous()
        if tensor_rank not in (4,5) or x.ndim != tensor_rank-1:
            raise ValueError('RB requires native dimensional image/volume')
        key=hashlib.sha256((source+':'+str(sample['sample_id'])).encode()).hexdigest()
        digest=hashlib.sha256(x.numpy().tobytes()).hexdigest()
        path=self.root/(key+'.pt');path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            old=torch.load(path,map_location='cpu',weights_only=True)
            if not torch.equal(old,x):raise ValueError('memory object changed across resumed capture')
        else:
            temp=path.with_suffix('.tmp')
            torch.save(x,temp);os.replace(temp,path)
        mask=sample['valid_label_mask'].detach().cpu().bool()
        return {'key':key,'source':source,'sample_id':str(sample['sample_id']),
                'patient_id':str(sample['patient_id']),'split':'train','source_stage':sample['source_stage'],
                'target':sample['target'].detach().cpu()*mask,'valid_mask':mask,
                'tensor_sha256':digest,'tensor_bytes':x.numel()*x.element_size(),'file_bytes':path.stat().st_size,
                'shape':list(x.shape),'dtype':str(x.dtype),'raw_metadata':raw_metadata or {}}
    def get(self,record):
        key=record['key']
        if key in self.cache:
            x=self.cache.pop(key);self.cache[key]=x;return x
        x=torch.load(self.root/(key+'.pt'),map_location='cpu',weights_only=True)
        if list(x.shape)!=record['shape'] or hashlib.sha256(x.numpy().tobytes()).hexdigest()!=record['tensor_sha256']:
            raise ValueError('buffer image digest/shape mismatch')
        self.cache[key]=x
        while len(self.cache)>self.max_cached:self.cache.popitem(last=False)
        return x
