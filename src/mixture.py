"""Latent prescription topics and local frequency correction using training labels only."""

import numpy as np
from scipy.special import softmax
from collections import Counter
from symptom_model import symptom_matrix, unit, weighted_ridge
from scipy.sparse import csr_matrix


def alternatives(k, qk, z, names, include_robust=True):
    x = symptom_matrix(k, len(names))
    q = symptom_matrix(qk, len(names))
    mass = z.sum(1, keepdims=True)
    t = 2 * z / (5 + mass)
    pairs = [(tuple(sorted(kk)), tuple(np.flatnonzero(row))) for kk, row in zip(k, z)]
    counts = Counter(pairs)
    w = np.array([counts[p] ** -0.5 for p in pairs])
    prior = w @ t / w.sum()
    # Penalize only locally overrepresented herb observations. Block IDs never enter query features.
    out = {}
    if include_robust:
        estimates = []
        for width in [64, 256]:
            for offset in [0, width // 2]:
                block = (np.arange(len(k)) + offset) // width
                freq = np.zeros((block[-1] + 1, z.shape[1]))
                np.add.at(freq, block, z * w[:, None])
                sizes = np.bincount(block, weights=w)
                ratios = (freq + 30 * (w @ z / w.sum())) / (
                    (sizes[:, None] + 30) * (w @ z / w.sum() + 1e-8)
                )
                estimates.append(ratios[block].astype(np.float32))
        excess = np.maximum(np.mean(estimates, axis=0), 1)
        del estimates
        xn = x / x.sum(1, keepdims=True)
        qn = q / q.sum(1, keepdims=True)
        xf = np.column_stack(
            [
                xn,
                0.45 * np.eye(x.shape[1])[[v[0] for v in k]],
                0.7 * xn * (x.sum(1, keepdims=True) > 1),
            ]
        )
        qf = np.column_stack(
            [
                qn,
                0.45 * np.eye(x.shape[1])[[v[0] for v in qk]],
                0.7 * qn * (q.sum(1, keepdims=True) > 1),
            ]
        )
        for power in [0.4, 0.85]:
            target = t / excess**power
            slope, b = weighted_ridge(xf, target, w, 5)
            score = qf @ slope + b
            out["robust" + str(power)] = score / np.maximum(
                score.sum(1, keepdims=True), 0.05
            )
    # EM clusters use both symptom and herb likelihoods in fitting. At prediction only symptom likelihoods remain.
    xs = csr_matrix(x)
    zs = csr_matrix(z)
    symprior = w @ x + 0.1
    symprior /= symprior.sum()
    hp = w @ z + 0.01
    hp /= hp.sum()
    for topics in [48, 128]:
        rng = np.random.default_rng(2600 + topics)
        init = rng.choice(len(x), size=topics, replace=False)
        herbs = z[init] + 3 * hp
        herbs /= herbs.sum(1, keepdims=True)
        syms = x[init] + 4 * symprior
        syms /= syms.sum(1, keepdims=True)
        mix = np.ones(topics) / topics
        for it in range(22):
            logits = (
                xs @ np.log(syms.T)
                + zs @ np.log(herbs.T) / np.maximum(mass**0.35, 1)
                + np.log(mix)
            )
            posterior = softmax(logits, axis=1) * w[:, None]
            ct = posterior.sum(0)
            mix = (ct + 1) / (ct.sum() + topics)
            herbs = (zs.T @ posterior).T + 8 * hp
            herbs /= herbs.sum(1, keepdims=True)
            syms = (xs.T @ posterior).T + 12 * symprior
            syms /= syms.sum(1, keepdims=True)
        herbs = (posterior.T @ t + 6 * prior) / (ct[:, None] + 6)
        posterior_q = softmax(
            q @ np.log(syms.T) / np.sqrt(q.sum(1, keepdims=True)) + np.log(mix), axis=1
        )
        score = posterior_q @ herbs
        out["topic" + str(topics)] = score / score.sum(1, keepdims=True)
    return out
