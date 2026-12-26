"""Smoothed one-versus-rest log-odds for individual symptoms and symptom pairs."""

from collections import Counter
from itertools import combinations

import numpy as np
from scipy.special import expit
from scipy.sparse import csr_matrix


def herb_logistic(kt, kq, z, w, n_symptoms):
    # Equal symptom patterns have identical designs. Pool their weighted labels first.
    unique = list(dict.fromkeys(kt))
    lookup = {key: i for i, key in enumerate(unique)}
    group = np.fromiter((lookup[key] for key in kt), int)
    mass = 2 / (5 + z.sum(1))
    w = w * mass / np.average(mass, weights=w)
    counts = np.bincount(group, weights=w)
    positives = np.zeros((len(unique), z.shape[1]))
    np.add.at(positives, group, z * w[:, None])
    freq = Counter(pair for k in kt for pair in combinations(sorted(k), 2))
    pairs = {
        pair: i for i, pair in enumerate(sorted(k for k, v in freq.items() if v >= 6))
    }
    p = 3 * n_symptoms + len(pairs) + 2

    def design(patterns):
        row, col, val = [], [], []
        for i, k in enumerate(patterns):
            m = len(k)
            idx, coeff = list(k), [1 / np.sqrt(m)] * m
            idx.append(n_symptoms + k[0])
            coeff.append(0.6)
            if m > 1:
                idx.extend(2 * n_symptoms + v for v in k)
                coeff.extend([0.65 / np.sqrt(m)] * m)
                for pair in combinations(sorted(k), 2):
                    if pair in pairs:
                        idx.append(3 * n_symptoms + pairs[pair])
                        coeff.append(0.9 / np.sqrt(m - 1))
            idx.extend([p - 2, p - 1])
            coeff.extend([np.log(m), 1.0])
            row.extend([i] * len(idx))
            col.extend(idx)
            val.extend(coeff)
        return csr_matrix((val, (row, col)), shape=(len(patterns), p))

    x = design(unique)
    xq = design(kq)
    prior = (positives.sum(0) + 0.3) / (counts.sum() + 0.6)
    offset = np.log(prior / (1 - prior))
    # Vectorized, diagonally preconditioned gradient descent with Armijo backtracking.
    # The curvature estimate and ridge act per herb, so rare herbs also receive shrinkage.
    ridge = 4 * np.sqrt(prior * (1 - prior)) + 0.08
    curvature = (x.power(2).T @ counts)[:, None] * (prior * (1 - prior)) + ridge
    weights = np.zeros((p, z.shape[1]))
    eta = np.broadcast_to(offset, positives.shape).copy()

    def objective(logits, theta):
        return (
            counts @ np.logaddexp(0, logits).sum(1)
            - np.sum(positives * logits)
            + 0.5 * np.sum(theta**2 * ridge)
        )

    current = objective(eta, weights)
    step = 0.5
    for _ in range(65):
        g = x.T @ (counts[:, None] * expit(eta) - positives) + ridge * weights
        direction = -g / curvature
        move = x @ direction
        decrease = (g * direction).sum()
        for _trial in range(32):
            theta = weights + step * direction
            logits = eta + step * move
            loss = objective(logits, theta)
            if loss <= current + 1e-4 * step * decrease:
                break
            step *= 0.5
        else:
            break
        weights, eta, current = theta, logits, loss
        step = min(step * 1.35, 2.0)
    return expit(xq @ weights + offset)
