"""Exact full-cell FP64 ranking budgets; no sampled-negative approximation."""
import torch
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

VARIANTS = ('pair', 'instance', 'profile')
MARGINS = (0., 1.)


def _margin_gap(positive, negative, scale, margin):
    """FP64 (positive - negative - margin * scale) / scale.

    Subtract in raw-logit coordinates, before division. TwoDiff roundoff
    compensation also preserves boundaries when the first subtraction rounds
    onto the margin. The same arithmetic defines correct sets, budgets, slack
    and current hinges; there is no epsilon band that merges distinct gaps.
    Roundoff corrections are constants for autodiff: the analytic derivatives
    remain +1/scale and -1/scale, including in the scalar VJP path.
    """
    gap = positive - negative
    threshold = margin * scale
    shifted = gap - threshold
    with torch.no_grad():
        virtual_negative = positive - gap
        gap_error = (positive - (gap + virtual_negative)) + (virtual_negative - negative)
        virtual_threshold = gap - shifted
        shift_error = (gap - (shifted + virtual_threshold)) + (virtual_threshold - threshold)
        correction = gap_error + shift_error
    return (shifted + correction) / scale


def reference(positive, negative):
    p = torch.as_tensor(positive, dtype=torch.float64).detach().cpu().flatten()
    n = torch.as_tensor(negative, dtype=torch.float64).detach().cpu().flatten()
    if not torch.isfinite(p).all() or not torch.isfinite(n).all():
        raise ValueError('non-finite reference scores')
    result = {'positive': p, 'negative': n, 'p': len(p), 'n': len(n), 'valid': False,
              'boundary_arithmetic': 'compensated_raw_gap_fp64_v1'}
    if not len(p) or not len(n):
        return {**result, 'reason': 'missing_positive_or_negative'}
    gap = p[:, None] - n[None, :]
    if not torch.isfinite(gap).all():
        raise ValueError('unrepresentable reference gap')
    good = gap[gap > 0]
    if not len(good):
        return {**result, 'reason': 'no_protectable_relation', 'cross_ties': int((gap == 0).sum())}
    median = float(torch.quantile(good, .5))
    a = max(median, 1e-6)
    slack = torch.stack([_margin_gap(p[:, None], n[None, :], a, r) for r in MARGINS])
    if not torch.isfinite(slack).all():
        raise ValueError('unrepresentable normalized reference gap')
    delta = min(.05, .1 * float(slack[slack > 0].min()))
    if not delta > 0 or not np.isfinite(delta):
        raise ValueError('unrepresentable positive ranking slack')
    correct = slack > 0
    budget = (~correct).sum(2)
    order = torch.argsort(p, descending=True, stable=True)
    return {**result, 'valid': True, 'a': a, 'delta': delta,
            'scale_floor': median < 1e-6, 'tiny_delta': delta < 1e-10,
            'cross_ties': int((gap == 0).sum()), 'margin_ties': [int((x == 0).sum()) for x in slack],
            'correct': correct, 'budget': budget, 'positive_order': order,
            'budget_profile': budget[:, order], 'reason': None}


def violations(scores, ref, variant):
    if variant not in VARIANTS:
        raise ValueError('unknown RB variant')
    z = scores.double()
    if z.ndim != 1 or len(z) != ref['p'] + ref['n']:
        raise ValueError('ranking loss requires the complete fixed P/N cell')
    if not torch.isfinite(z).all():
        raise ValueError('non-finite current ranking logits')
    p, n = ref['p'], ref['n']
    if not ref['valid']:
        return z[:p].unsqueeze(0).expand(2, p) * 0
    sp, sn = z[:p], z[p:]
    budgets = ref['budget_profile' if variant == 'profile' else 'budget'].to(z.device)
    if variant == 'profile':
        sp = torch.sort(sp, descending=True, stable=True).values
    negatives = torch.sort(sn, descending=True, stable=True).values
    rows = []
    for layer, margin in enumerate(MARGINS):
        if variant == 'pair':
            correct = ref['correct'][layer].to(z.device)
            slack = _margin_gap(sp[:, None], sn[None, :], ref['a'], margin)
            weakest = slack.masked_fill(~correct, torch.inf).min(1).values
            loss = torch.relu(ref['delta'] - weakest)
            rows.append(torch.where(correct.any(1), loss, torch.zeros_like(loss)))
        else:
            b = budgets[layer]
            boundary = negatives[b.clamp(max=n-1)]
            loss = torch.relu(ref['delta'] - _margin_gap(sp, boundary, ref['a'], margin))
            rows.append(torch.where(b < n, loss, torch.zeros_like(loss)))
    return torch.stack(rows)


def ranking_loss(scores, ref, variant):
    parts = violations(scores, ref, variant)
    return parts.sum() / max(1, 2 * ref['p'])


def metrics(scores, p):
    x = np.asarray(torch.as_tensor(scores).detach().cpu(), dtype=np.float64)
    n = len(x)-p
    if not p or not n:
        return {'AP': None, 'AUROC': None, 'cross_ties': 0}
    y = np.r_[np.ones(p), np.zeros(n)]
    B = (x[p:][None, :] >= np.sort(x[:p])[::-1][:, None]).sum(1)
    k = np.arange(1, p+1)
    return {'AP': float(average_precision_score(y, x)), 'AUROC': float(roc_auc_score(y, x)),
            'cross_ties': int((x[:p, None] == x[None, p:]).sum()),
            'negative_first_AP': float(np.mean(k/(k+B))),
            'negative_first_AUROC': float(1-B.sum()/(p*n))}


def cell_diagnostics(scores, ref):
    now = metrics(scores, ref['p'])
    anchor = metrics(torch.cat([ref['positive'], ref['negative']]), ref['p'])
    result = {'p': ref['p'], 'n': ref['n'], 'valid': ref['valid'], 'reason': ref['reason'],
              'current': now, 'anchor': anchor,
              'delta_AP': None if now['AP'] is None else now['AP']-anchor['AP'],
              'delta_AUROC': None if now['AUROC'] is None else now['AUROC']-anchor['AUROC']}
    if not ref['valid']:
        return result
    z = scores.detach().double().cpu()/ref['a'];p=ref['p'];n=ref['n']
    invneg = torch.argsort(torch.argsort(ref['negative'], descending=True, stable=True))
    invpos = torch.argsort(ref['positive_order'])
    negorder = torch.argsort(z[p:], descending=True, stable=True)
    posorder = torch.argsort(z[:p], descending=True, stable=True)
    def inversions(order, ranks):
        reordered=ranks[order]
        return int(torch.triu(reordered[:,None]>reordered[None,:],diagonal=1).sum())
    result.update(a=ref['a'], delta=ref['delta'], tiny_delta=ref['tiny_delta'], scale_floor=ref['scale_floor'],
                  budget=ref['budget'].tolist(), budget_profile=ref['budget_profile'].tolist(),
                  nonzero_nonfull_budget_fraction=float(((ref['budget']>0)&(ref['budget']<n)).double().mean()),
                  protectable_pair_fraction=float(ref['correct'].double().mean()),
                  positive_identity_inversions=inversions(posorder,invpos),
                  negative_identity_inversions=inversions(negorder,invneg),
                  reference_cross_ties=ref['cross_ties'], reference_margin_ties=ref['margin_ties'])
    for variant in VARIANTS:
        v=violations(scores,ref,variant).detach().cpu()
        result[variant]={'loss':float(v.mean()),'violation_fraction_by_layer':(v>0).double().mean(1).tolist(),
                         'zero_constraint_violation':bool((v==0).all())}
    anchor_scaled=torch.cat([ref['positive'],ref['negative']])/ref['a']
    result['margin_rank_metrics']={}
    for r in MARGINS:
        shifted=torch.cat([z[:p]-r/2,z[p:]+r/2])
        reference_shifted=torch.cat([anchor_scaled[:p]-r/2,anchor_scaled[p:]+r/2])
        result['margin_rank_metrics'][str(r)]={'current':metrics(shifted,p),'anchor':metrics(reference_shifted,p)}
    result['swaps_without_profile_budget_violation']=bool(
        (result['positive_identity_inversions'] or result['negative_identity_inversions']) and result['profile']['zero_constraint_violation'])
    return result


def structural_degeneracy(ref):
    """Exact equality of constraint objects; partial degeneracy remains admissible.

    Pair and Instance coincide for a positive when C is empty or all N. Profile
    also coincides when all positive budgets at each layer agree. Otherwise the
    variants may differ away from the feasible reference (tested separately).
    """
    if not ref['valid']:
        return True
    b=ref['budget'];n=ref['n']
    return bool(((b==0)|(b==n)).all() and (b==b[:,:1]).all())
