"""Full-matrix CR objectives and exact inner minimizers.

Features are [n,d] at the public boundary. Solves use float64; no explicit
matrix inverse, diagonal covariance substitution, or learned projection.
"""
from itertools import product
import numpy as np
import torch


def sym(x):
    return (x + x.mT) * 0.5


def affine_fit(teacher, student):
    """Identity-centred ridge, via the n-by-n Woodbury system; differentiable H."""
    if teacher.shape != student.shape or teacher.ndim != 2 or len(teacher) < 2:
        raise ValueError("affine fit needs >=2 paired [n,d] probe features")
    u, h = teacher.detach().double(), student.double()
    n, d = u.shape
    mu, mh = u.mean(0), h.mean(0)
    U, H = (u - mu).T / n**0.5, (h - mh).T / n**0.5
    rho = (0.01 * U.square().sum() / min(d, n-1) + 1e-8).detach()
    gram = U.T @ U + rho * torch.eye(n, dtype=u.dtype, device=u.device)
    # U.T (U U.T + rho I)^-1 = (U.T U + rho I)^-1 U.T
    right = torch.linalg.solve(gram, U.T).detach()
    A = torch.eye(d, dtype=u.dtype, device=u.device) + (H - U) @ right
    b = mh - A @ mu
    with torch.no_grad():
        eig = torch.linalg.eigvalsh(sym(U.T @ U)).clamp_min(0)
        diag = {"n": n, "d": d, "rho": float(rho),
                "fit_relative_residual": float(torch.linalg.norm(H - A @ U) / (torch.linalg.norm(H) + 1e-12)),
                "ridge_condition": float((eig[-1] + rho) / rho),
                "observed_rank": int((eig > max(float(eig[-1])*1e-8, 1e-12)).sum()),
                "translation_norm": float(torch.linalg.norm(b)),
                "unobserved_identity_prior": True}
    return A, b, diag


def stage_scales(weights, cells, eta=0.1):
    """Cells keyed by (global class ID, source); retain original history weights."""
    energies = {key: max(0.0, float(weights[key[0]].double() @ cell['K'].double() @ weights[key[0]].double()))
                for key, cell in cells.items() if cell['valid']}
    positive = [e for e in energies.values() if e > 0]
    median = float(np.median(positive)) if positive else 0.0
    floors = {key: max(e, 0.01*median, 1e-8) for key, e in energies.items()}
    return floors, eta / (weights.double().square().sum(1) + 1e-8), {
        'positive_energy_median': median, 'all_energies_degenerate': not positive,
        'energies': {f'{c}:{g}': e for (c,g),e in energies.items()},
        'floored_cells': [f'{c}:{g}' for (c,g),e in energies.items() if floors[c,g] > e]}


def box_quadratic(S, p, lower=0.5, upper=2.0):
    """Exact <=2-dimensional convex box QP; enumerate all faces, including singular ones.

    Objective alpha.T S alpha - 2 p.T alpha. A singular face whose minimum
    norm solution lies outside the box has an equivalent optimum on a lower
    dimensional face, which is also enumerated. No alternating approximation.
    """
    device, dtype = S.device, S.dtype
    s = sym(S).detach().cpu().double().numpy()
    v = p.detach().cpu().double().numpy()
    n = len(v)
    if not 1 <= n <= 2:
        raise ValueError('CR-Scale supports one or two historical sources')
    scale = max(float(np.linalg.norm(s, 2)), float(np.linalg.norm(v)), 1e-12)
    tolerance = 2e-8 * scale
    if np.linalg.eigvalsh(s)[0] < -tolerance:
        raise RuntimeError('reduced CR-Scale objective is not convex within numerical tolerance')
    choices = []
    for face in product((-1,0,1), repeat=n):
        a = np.array([lower if j == -1 else upper if j == 1 else 0.0 for j in face])
        free = np.where(np.array(face) == 0)[0]
        bound = np.where(np.array(face) != 0)[0]
        if len(free):
            rhs = v[free] - s[np.ix_(free,bound)] @ a[bound]
            a[free] = np.linalg.lstsq(s[np.ix_(free,free)], rhs, rcond=1e-12)[0]
            if np.linalg.norm(s[np.ix_(free,free)] @ a[free] - rhs) > tolerance:
                continue
        if (a < lower-1e-8).any() or (a > upper+1e-8).any():
            continue
        a = np.clip(a, lower, upper)
        grad = s @ a - v
        if any((j == -1 and grad[i] < -tolerance) or
               (j == 1 and grad[i] > tolerance) or
               (j == 0 and abs(grad[i]) > tolerance) for i,j in enumerate(face)):
            continue
        choices.append((float(a @ s @ a - 2*v @ a), tuple(a), face,
                        float(max([abs(grad[i]) if j==0 else max(0., -grad[i]) if j==-1 else max(0.,grad[i]) for i,j in enumerate(face)]))))
    if not choices:
        raise RuntimeError('CR-Scale has no feasible KKT-verified active set')
    value, alpha, face, kkt = min(choices)
    return torch.tensor(alpha, device=device, dtype=dtype), {'active_set': face, 'kkt_residual': kkt, 'reduced_objective': value}


def solve_cell(w0, transforms, matrices, coefficients, zeta, variant):
    """One actual shared classifier vector, jointly across its historical sources.

    Return detached exact optimizers and a residual-form differentiable energy.
    The envelope gradient flows ONLY through transforms, never through w*/alpha*.
    """
    w0 = w0.detach().double()
    d = w0.numel()
    if not matrices:
        return w0, w0.new_zeros(()), {}, w0.new_empty(0)
    A = [a.double() for a in transforms]
    Q = [q.detach().double() for q in matrices]
    coeff = [float(x) for x in coefficients]
    zeta = float(zeta)
    with torch.no_grad():
        M = zeta * torch.eye(d, dtype=w0.dtype, device=w0.device)
        B = []
        for a,q,k in zip(A,Q,coeff):
            M = M + k * (a @ q @ a.T)
            B.append(k * (a @ q @ w0))
        M = sym(M)
        B = torch.stack(B, 1)
        v = zeta * w0
        factor = torch.linalg.cholesky(M)
        solved = torch.cholesky_solve(torch.cat((B,v[:,None]),1), factor)
        MB, Mv = solved[:,:-1], solved[:,-1]
        diagnostics = {}
        if variant == 'scale':
            D = torch.diag(torch.stack([k * (w0 @ q @ w0) for q,k in zip(Q,coeff)]))
            alpha, diagnostics = box_quadratic(sym(D - B.T @ MB), B.T @ Mv)
        else:
            alpha = torch.ones(len(Q), dtype=w0.dtype, device=w0.device)
        w = (MB @ alpha + Mv).detach()
        rhs = B @ alpha + v
        residual = float(torch.linalg.norm(M @ w - rhs)/(torch.linalg.norm(rhs)+1e-12))
        if not torch.isfinite(w).all() or residual > 1e-7:
            raise RuntimeError(f'CR inner solve failed residual check: {residual}')
        diagnostics.update(solve_relative_residual=residual, alpha=alpha.tolist(),
                           weight_displacement=float(torch.linalg.norm(w-w0)))
    energy = zeta * (w-w0).square().sum()
    for a,q,k,scale in zip(A,Q,coeff,alpha):
        diff = a.T @ w - scale * w0
        term = k * (diff @ q @ diff)
        # A small negative Q roundoff is tolerated but not silently repaired.
        if float(term.detach()) < -1e-7:
            raise RuntimeError('negative quadratic energy beyond rounding tolerance')
        energy = energy + term
    if not torch.isfinite(energy):
        raise RuntimeError('non-finite CR objective')
    return w, energy, diagnostics, alpha.detach()


def compensate(weights, cells, transforms, historical_sources, scales, zeta, variant):
    """Mean over ALL old global classes; absent cells retain their missing mass."""
    old = len(weights)
    if old == 0:
        return weights.detach(), weights.new_zeros(()), []
    solutions, energies, details = [], [], []
    for c in range(old):
        historical = historical_sources[c]
        usable = [g for g in historical if (c,g) in cells and cells[c,g]['valid']]
        matrices, A, coeff = [], [], []
        for g in usable:
            cell = cells[c,g]
            q = torch.outer(cell['delta'],cell['delta']) if variant == 'mean' else cell['K']
            matrices.append(q.to(weights.device))
            A.append(transforms[g])
            coeff.append(1.0 / len(historical) / scales[c,g])
        w, energy, diag, _ = solve_cell(weights[c], A, matrices, coeff, zeta[c], variant)
        solutions.append(w)
        energies.append(energy)
        details.append({'class_id': c, 'historical_sources': list(historical),
                        'covered_sources': usable, 'missing_sources': sorted(set(historical)-set(usable)),
                        'energy': float(energy.detach()), **diag})
    return torch.stack(solutions).to(weights.dtype), torch.stack(energies).sum()/old, details
