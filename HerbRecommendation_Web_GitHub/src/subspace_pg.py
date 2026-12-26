"""Variable-metric proximal gradient with exact refits on each active subspace."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve
from scipy.sparse import csr_matrix

from symptom_model import regression_features, symptom_matrix


def hard_threshold_step(d, gradient, step, penalty):
    v = d - step * gradient
    return np.where(np.abs(v) > np.sqrt(2 * penalty * step), v, 0.0)


def solve_offsets(hessian, linear, curvature, penalty, max_steps=100):
    """Minimize .5 <D, H D> - <R, D> + penalty * nnz(D).

    The diagonal of the unprofiled D block majorizes the Schur complement.
    Use signed hard thresholding, then minimize exactly for each active set.
    """
    d = np.zeros_like(linear)
    step = 0.99 / curvature[:, None]
    history = [0.0]
    for iteration in range(max_steps + 1):
        gradient = csr_matrix(d.T).dot(hessian).T - linear
        prox = hard_threshold_step(d, gradient, step, penalty)
        residual = float(np.abs(prox - d).max())
        if residual <= 1e-9:
            return d, dict(
                steps=iteration,
                nonzero=int(np.count_nonzero(d)),
                positions=d.size,
                pg_residual=residual,
                objective_change=history,
            )
        if iteration == max_steps:
            break
        # An unchanged support has already been refitted in the previous iteration.
        changed = np.flatnonzero(np.any((prox != 0) != (d != 0), axis=0))
        for j in changed:
            active = np.flatnonzero(prox[:, j])
            d[:, j] = 0
            if len(active):
                d[active, j] = solve(
                    hessian[np.ix_(active, active)], linear[active, j], assume_a="pos"
                )
        # Exact refit gives H_TT d_T = R_T. Constants independent of D cancel.
        value = penalty * np.count_nonzero(d) - 0.5 * np.sum(linear * d)
        if not np.isfinite(value) or value > history[-1] + 1e-9:
            raise ArithmeticError("Restricted refit increased the objective")
        history.append(float(value))
    raise ArithmeticError(
        f"PG fixed-point residual {residual} after {max_steps} iterations"
    )


def path(kt, kq, z, weights, width, penalties, shrink=12.0, ridge=6.0):
    """Profile out the regression and reuse its Cholesky factor across lambda."""
    design, query = regression_features(
        symptom_matrix(kt, width), symptom_matrix(kq, width), kt, kq
    )
    x = csr_matrix(np.column_stack([design, np.ones(len(kt))]))
    q = csr_matrix(np.column_stack([query, np.ones(len(kq))]))
    labels = 2 * z / (5 + z.sum(1, keepdims=True))
    groups = list(dict.fromkeys(tuple(sorted(k)) for k in kt))
    ix = {k: i for i, k in enumerate(groups)}
    group = np.array([ix[tuple(sorted(k))] for k in kt])
    lookup = [ix.get(tuple(sorted(k)), len(groups)) for k in kq]
    grouped = csr_matrix(
        (weights, (group, np.arange(len(kt)))), shape=(len(groups), len(kt))
    )
    xtw = x.multiply(weights[:, None]).T.tocsr()
    system = (xtw @ x).toarray() + np.diag(np.r_[np.full(design.shape[1], ridge), 0.0])
    factor = cho_factor(system)
    beta0 = cho_solve(factor, xtw @ labels)
    g = grouped @ x
    influence = cho_solve(factor, g.T.toarray())
    curvature = np.bincount(group, weights=weights) + shrink
    hessian = np.diag(curvature) - g @ influence
    linear = grouped @ labels - g @ beta0
    for penalty in penalties:
        if penalty == 0:
            # Analytic dense ablation: eliminate the offsets instead of the slope.
            scaled = g.multiply((1 / curvature)[:, None]).tocsr()
            system_dense = system - (g.T @ scaled).toarray()
            rhs_dense = xtw @ labels - scaled.T @ (grouped @ labels)
            beta = solve(system_dense, rhs_dense, assume_a="pos")
            d = (grouped @ labels - g @ beta) / curvature[:, None]
            correction = np.vstack([d, np.zeros((1, d.shape[1]))])[lookup]
            yield penalty, q @ beta + correction, dict(
                nonzero=int(np.count_nonzero(d)), positions=d.size
            )
            continue
        d, diagnostics = solve_offsets(hessian, linear, curvature, penalty)
        beta = beta0 - (csr_matrix(d.T) @ influence.T).T
        correction = np.vstack([d, np.zeros((1, d.shape[1]))])[lookup]
        yield penalty, q @ beta + correction, diagnostics
