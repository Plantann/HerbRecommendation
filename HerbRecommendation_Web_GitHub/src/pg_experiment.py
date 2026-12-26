"""Compare SE + sparse regression with support refits and out-of-fold alternatives."""

import numpy as np

from logistic import herb_logistic
from experiment import normalize, sample_weights
from experiment import conditional, retrieval
from mixture import alternatives
from neural import network
from symptom_model import fit_scores


def splits(records):
    """在固定表上按行排除验证病例及其处方重复项，保留文件行序。"""
    eligible = np.array([r[0] == "competition" for r in records])
    lab = np.flatnonzero(eligible)
    groups = lab // 128
    permutation = np.random.default_rng(14122026).permutation(np.unique(groups))
    for i, blocks in enumerate(np.array_split(permutation, 5)):
        va = lab[np.isin(groups, blocks)]
        held = {records[j][3] for j in va}
        keep = np.fromiter(
            (eligible[j] or r[3] not in held for j, r in enumerate(records)), dtype=bool
        )
        keep[va] = False
        yield f"cv_{i}", np.flatnonzero(keep), va, int(
            np.count_nonzero(keep & ~eligible)
        )


def component_scores(kt, kq, z, names, *, compare=True):
    w = sample_weights(kt, z)
    prior = (z.sum(0) + 1) / (len(z) + 2)
    first = np.array([k[0] for k in kt])
    factors = np.ones((len(names), z.shape[1]))
    for g in np.unique(first):
        ix = first == g
        rate = (w[ix] @ z[ix] + 32 * prior) / (w[ix].sum() + 32)
        factors[g] = np.sqrt(np.clip(rate / prior, 0.25, 4))
    result = {"local": retrieval(kt, kq, z, names, factors[first])}
    result["length"] = (
        conditional(kt, kq, z, names, 2302) + conditional(kt, kq, z, names, 2303)
    ) / 2
    result["logit"] = normalize(herb_logistic(kt, kq, z, w, len(names)))
    se = network(
        kt,
        kq,
        z,
        names,
        epochs=(10, 15, 23) if compare else (15,),
        se_reduction=4,
    )
    result.update({k: normalize(v) for k, v in se.items()})
    topics = alternatives(kt, kq, z, names, include_robust=False)
    result["topic"] = (topics["topic48"] + topics["topic128"]) / 2
    info = {}
    linear = fit_scores(
        kt,
        kq,
        z,
        names,
        diagnostics=info,
        offset_penalty=0.00025 if compare else None,
    )
    result.update({k: normalize(linear[k]) for k in ["bayes", "graph", "sparse"]})
    if compare:
        result["legacy_nonzero"] = info["nonzero"]
        result["legacy_residual"] = info["pg_residual"]
    return result


def combine(c, linear, net):
    mix = 0.5 * net + 0.3 * linear + 0.1 * c["bayes"] + 0.1 * c["graph"]
    base = 0.85 * mix + 0.15 * c["topic"]
    return (
        0.75 * (0.45 * base + 0.25 * c["local"] + 0.30 * c["length"])
        + 0.25 * c["logit"]
    )


def query_rows(queries):
    """仅对相同查询计算一次预测，再按原次序还原。"""
    unique = list(dict.fromkeys(queries))
    index = {k: i for i, k in enumerate(unique)}
    return unique, np.array([index[k] for k in queries])
