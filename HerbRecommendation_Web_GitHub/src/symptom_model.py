"""Inductive herb ranking from symptom features and training prescriptions."""

from collections import Counter
from pathlib import Path


import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve

ROOT = Path(__file__).resolve().parents[1]


def unit(a):
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-10)


def symptom_matrix(keys, width):
    x = np.zeros((len(keys), width))
    for i, k in enumerate(keys):
        x[i, list(k)] = 1
    return x


def weighted_ridge(x, target, weight, penalty):
    mean = np.average(x, axis=0, weights=weight)
    prior = np.average(target, axis=0, weights=weight)
    z = x - mean
    zw = z.T * weight
    slope = solve(
        zw @ z + penalty * np.eye(z.shape[1]), zw @ (target - prior), assume_a="pos"
    )
    return slope, prior - mean @ slope


def bayes(x, q, t, w, alpha):
    # Smoothed per-herb likelihood ratios for symptoms, relative to global counts.
    total = w @ t
    cooccurrence = (x.T * w) @ t
    prob_x = (w @ x + 0.1) / (w.sum() + 0.2)
    conditional = (cooccurrence + alpha * prob_x[:, None]) / (total + alpha)
    log_ratio = np.log(conditional / prob_x[:, None])
    prior = (total + 1e-6) / w.sum()
    logits = q @ log_ratio / np.sqrt(q.sum(1, keepdims=True)) + np.log(prior)
    logits -= logits.max(1, keepdims=True)
    prob = np.exp(logits)
    return prob / prob.sum(1, keepdims=True)


def regression_features(x, q, kt, kq):
    xn = x / x.sum(1, keepdims=True)
    qn = q / q.sum(1, keepdims=True)
    first = np.array([k[0] for k in kt])
    fq = np.array([k[0] for k in kq])
    hot = np.eye(x.shape[1])

    # Separate symptom mean and first listed symptom. Count terms distinguish complex cases.
    def features(ind, avg, first):
        size = ind.sum(1, keepdims=True)
        return np.concatenate(
            [
                avg,
                unit(ind) * 0.5,
                0.45 * hot[first],
                avg * (size > 1) * 0.7,
                np.log(size),
                (size == 1),
            ],
            axis=1,
        )

    design = features(x, xn, first)
    query_design = features(q, qn, fq)
    return design, query_design


def fit_scores(kt, kq, z, names, dedup=0.5, diagnostics=None, *, offset_penalty=None):
    x = symptom_matrix(kt, len(names))
    q = symptom_matrix(kq, len(names))
    t = z * (2 / (5 + z.sum(1, keepdims=True)))
    # Repeated identical symptom/prescription pairs receive a sublinear total weight.
    pairs = [(tuple(sorted(k)), tuple(np.flatnonzero(row))) for k, row in zip(kt, z)]
    counts = Counter(pairs)
    w = np.array([counts[p] ** (-dedup) for p in pairs])
    design, query_design = regression_features(x, q, kt, kq)
    slope, b = weighted_ridge(design, t, w, 6)
    raw_train = design @ slope + b
    raw = query_design @ slope + b
    # Learn sparse offsets for repeated symptom sets with an exact L0 penalty.
    groups = {}
    for k, r, v in zip(kt, t - raw_train, w):
        k = tuple(sorted(k))
        if k not in groups:
            groups[k] = [0, np.zeros(t.shape[1])]
        groups[k][0] += v
        groups[k][1] += v * r

    def correct(shrink, penalty=0.0005):
        adjustments = {}
        for k, (n, r) in groups.items():
            keep = r * r > 2 * penalty * (n + shrink)
            adjustments[k] = np.where(keep, r / (n + shrink), 0)
        return raw + np.array(
            [adjustments.get(tuple(sorted(k)), np.zeros(t.shape[1])) for k in kq]
        )

    corr = correct(12)
    if offset_penalty is not None:
        corr, active_offsets, steps = fit_sparse_offsets(
            design, query_design, kt, kq, t, w, slope, b, offset_penalty, diagnostics
        )
    if diagnostics is not None:
        diagnostics.update(positions=len(groups) * t.shape[1], groups=len(groups))
        if offset_penalty is not None:
            diagnostics.update(nonzero=active_offsets, iterations=steps)
        else:
            diagnostics["nonzero"] = int(
                sum(
                    np.count_nonzero(r * r > 2 * 0.0005 * (n + 12))
                    for n, r in groups.values()
                )
            )
    # A supervised symptom similarity graph from regularized symptom/herb counts.
    cooccurrence = (x.T * w) @ t
    freq = x.T @ w
    prior = np.average(t, axis=0, weights=w)
    p = (cooccurrence + 20 * prior) / (freq[:, None] + 20)
    assoc = unit((p - prior) / np.sqrt(prior + 0.001))
    sem = unit(names - names.mean(0))
    sim = 0.8 * (assoc @ assoc.T) + 0.2 * (sem @ sem.T)
    np.fill_diagonal(sim, -np.inf)
    near = np.argsort(-sim, axis=1, kind="stable")[:, :8]
    top = np.take_along_axis(sim, near, axis=1)
    weight = np.exp(8 * (top - top.max(1, keepdims=True)))
    neighbors = (p[near] * (weight / weight.sum(1, keepdims=True))[:, :, None]).sum(1)
    rel = (freq / (freq + 35))[:, None]
    smooth = (q / q.sum(1, keepdims=True)) @ (rel * p + (1 - rel) * neighbors)
    nb = bayes(x, q, t, w, 15)
    # The F1 contribution mass depends on prescription length. Match score units per case.
    nb *= np.clip(corr.sum(1, keepdims=True), 0.4, 1.8)
    return dict(ridge=raw, sparse=corr, dense=correct(12, 0), graph=smooth, bayes=nb)


def fit_sparse_offsets(
    design,
    query_design,
    train_keys,
    query_keys,
    target,
    weight,
    ridge_slope,
    intercept,
    penalty,
    diagnostics=None,
):
    """Block proximal gradient with restricted simultaneous refits of slope and offsets."""
    keys = list(dict.fromkeys(tuple(sorted(k)) for k in train_keys))
    lookup = {k: i for i, k in enumerate(keys)}
    group = np.array([lookup[tuple(sorted(k))] for k in train_keys])
    n = np.bincount(group, weights=weight)
    x = np.column_stack([design, np.ones(len(design))])
    xw = x.T * weight
    system = xw @ x + np.diag(np.r_[np.full(design.shape[1], 6.0), 0.0])
    factor = cho_factor(system)
    rhs = xw @ target
    group_x = np.zeros((len(keys), x.shape[1]))
    group_y = np.zeros((len(keys), target.shape[1]))
    np.add.at(group_x, group, xw.T)
    np.add.at(group_y, group, weight[:, None] * target)

    curvature = n[:, None] + 12
    step = 0.99 / curvature
    cutoff = np.sqrt(2 * step * penalty)
    beta = np.vstack([ridge_slope, intercept])
    offsets = np.zeros_like(group_y)
    for iteration in range(16):
        previous = offsets
        residual = group_y - group_x @ beta
        proposal = offsets - step * (curvature * offsets - residual)
        active = np.abs(proposal) > cutoff
        # With support fixed, alternate exact conditional minimizers of the
        # restricted quadratic. Inactive group/drug coefficients stay zero.
        for _ in range(2):
            offsets = np.where(active, residual / curvature, 0)
            beta = cho_solve(factor, rhs - group_x.T @ offsets)
            residual = group_y - group_x @ beta
        if np.allclose(offsets, previous, atol=1e-7, rtol=0):
            break
    if diagnostics is not None:
        proposal = offsets - step * (curvature * offsets - residual)
        prox = np.where(np.abs(proposal) > cutoff, proposal, 0)
        diagnostics["pg_residual"] = float(np.abs(prox - offsets).max())
    query_groups = [lookup.get(tuple(sorted(k)), len(keys)) for k in query_keys]
    corrections = np.vstack([offsets, np.zeros((1, target.shape[1]))])
    return (
        query_design @ beta[:-1] + beta[-1] + corrections[query_groups],
        int(np.count_nonzero(offsets)),
        iteration + 1,
    )
