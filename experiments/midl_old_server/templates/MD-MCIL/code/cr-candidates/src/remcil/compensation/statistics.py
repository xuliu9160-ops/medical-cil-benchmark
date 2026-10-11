"""Current-stage-only streaming population moments and label-blind probes."""
from contextlib import contextmanager
import hashlib
import json
import time
from functools import wraps
import torch
from remcil.data.batch import collate_source_batch
from remcil.data.labels import encode_sample_labels
from remcil.training.rng import capture_rng_state, restore_rng_state
from .math import sym


def preserve_rng(function):
    @wraps(function)
    def wrapped(*args, **kwargs):
        state = capture_rng_state()
        try:
            return function(*args, **kwargs)
        finally:
            restore_rng_state(state)
    return wrapped


@contextmanager
def fixed_eval(model):
    modes = [(m,m.training) for m in model.modules()]
    rng = capture_rng_state()
    model.eval()
    try:
        yield
    finally:
        for m, mode in modes:
            m.training = mode
        restore_rng_state(rng)


def metadata(dataset, i):
    if hasattr(dataset,'rows'):
        row = dataset.rows[i]
        encoded = encode_sample_labels(dataset.spec,dataset.stage,dataset.source,row.observations)
        return str(row.sample_key), str(row.patient_id), encoded.target, encoded.valid_label_mask
    sample = dataset[i]
    return str(sample['sample_id']), str(sample['patient_id']), sample['target'], sample['valid_label_mask']


def stable_key(seed, *values):
    return hashlib.sha256((':'.join(map(str,(seed,)+values))).encode()).hexdigest()


def probe_indices(dataset, source, stage, count=64, seed=2027):
    # Metadata only, never inspect labels for probe selection.
    if hasattr(dataset,'rows'):
        pairs = [(i,str(r.sample_key),str(r.patient_id)) for i,r in enumerate(dataset.rows)]
    else:
        pairs = [(i,str(dataset[i]['sample_id']),str(dataset[i]['patient_id'])) for i in range(len(dataset))]
    pairs.sort(key=lambda p: stable_key(seed,'probe',source,stage,p[1]))
    chosen, patients = [], set()
    for i, sid, patient in pairs:
        if patient not in patients:
            chosen.append(i); patients.add(patient)
            if len(chosen) == count:
                return chosen
    present = set(chosen)
    return (chosen + [i for i,_,_ in pairs if i not in present])[:count]


class PopulationMoments:
    """Chan batch merge in float64; denominator N, not N-1."""
    def __init__(self):
        self.n = 0
        self.mean = None
        self.m2 = None

    def update(self, values):
        if len(values) == 0:
            return
        x = values.detach().double()
        n = len(x); mean = x.mean(0); centred = x - mean
        m2 = centred.T @ centred
        if self.n == 0:
            self.n, self.mean, self.m2 = n, mean, m2
        else:
            delta = mean-self.mean
            total = self.n+n
            self.m2 = self.m2+m2+torch.outer(delta,delta)*(self.n*n/total)
            self.mean = self.mean+delta*(n/total)
            self.n = total

    def covariance(self):
        if self.n == 0:
            raise ValueError('empty population')
        return sym(self.m2/self.n)


def extract_statistics(model, datasets, spec, stage, *, coordinate, batch_sizes, cap=None, seed=2027):
    start = time.monotonic()
    device = next(model.parameters()).device
    cells, selection, reads = {}, {}, {}
    with fixed_eval(model), torch.no_grad():
        for source,dataset in datasets.items():
            columns = spec.supervised_class_indices(stage,source)
            metadata_rows = [metadata(dataset,i) for i in range(len(dataset))]
            ids = [v[0] for v in metadata_rows]
            if len(ids) != len(set(ids)):
                raise ValueError('statistics require unique current-stage objects')
            selections, populations = {}, {}
            for c in columns:
                for label in (0,1):
                    pool = [i for i,(_,_,y,m) in enumerate(metadata_rows) if bool(m[c]) and int(y[c])==label]
                    if cap is not None:
                        pool = sorted(pool,key=lambda i:stable_key(seed,'statistics',stage,source,c,label,ids[i]))[:cap]
                    selections[c,label] = set(pool)
                    populations[c,label] = PopulationMoments()
            union = sorted(set().union(*selections.values())) if selections else []
            reads[source] = len(union)
            for begin in range(0,len(union),batch_sizes[source]):
                indices = union[begin:begin+batch_sizes[source]]
                batch = collate_source_batch([dataset[i] for i in indices])
                features = model.forward_features(batch.x.to(device)).detach().double()
                for key, chosen in selections.items():
                    positions = [j for j,i in enumerate(indices) if i in chosen]
                    if positions:
                        populations[key].update(features[positions])
            for c in columns:
                pos,neg = populations[c,1], populations[c,0]
                key = c,source
                record = {'valid': bool(pos.n and neg.n), 'positive':pos.n,'negative':neg.n,
                          'coordinate':coordinate, 'first_supervised_stage':stage}
                selected = {str(label):[ids[i] for i in sorted(selections[c,label])] for label in (0,1)}
                record['selection_sha256'] = hashlib.sha256(json.dumps(selected,sort_keys=True).encode()).hexdigest()
                if record['valid']:
                    delta = pos.mean-neg.mean
                    record.update(delta=delta.cpu(),K=sym(pos.covariance()+neg.covariance()+torch.outer(delta,delta)).cpu())
                else:
                    record['skip_reason'] = 'missing_positive_or_negative'
                cells[key]=record
                selection[f'{c}:{source}']=selected
    return cells, {'stage':stage,'coordinate':coordinate,'cap_per_polarity':cap,
                   'selected_ids':selection,'source_reads':reads,'wall_seconds':time.monotonic()-start,
                   'population_covariance_denominator':'N','unique_objects_only':True}


def transport(cells, transforms, expected_coordinate, new_coordinate):
    """Pure function: reject coordinate mismatch, hence no repeated transport."""
    result, diagnostics = {}, []
    for (c,g),cell in cells.items():
        if cell['coordinate'] != expected_coordinate:
            raise ValueError('history coordinate mismatch / repeated transport')
        updated = dict(cell,coordinate=new_coordinate)
        if cell['valid']:
            A = transforms[g].detach().cpu().double()
            updated['delta'] = A @ cell['delta']
            updated['K'] = sym(A @ cell['K'] @ A.T)
            diagnostics.append({'class_id':c,'source':g,'trace_before':float(cell['K'].trace()),
                                'trace_after':float(updated['K'].trace()),
                                'delta_norm_before':float(cell['delta'].norm()),
                                'delta_norm_after':float(updated['delta'].norm())})
        result[c,g] = updated
    return result,diagnostics
