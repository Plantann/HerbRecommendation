"""Retrieval, conditional prediction and evaluation."""

from collections import Counter
from symptom_model import symptom_matrix
import numpy as np
from scipy.sparse import csr_matrix
import torch
from torch import nn
from torch.nn import functional as F


def normalize(s):
    return s / np.maximum(s.sum(axis=1, keepdims=True), 0.05)


def sample_weights(keys, z):
    pairs = [(tuple(sorted(k)), tuple(np.flatnonzero(row))) for k, row in zip(keys, z)]
    counts = Counter(pairs)
    return np.array([1 / np.sqrt(counts[p]) for p in pairs])


def retrieval(kt, kq, z, names, drug_weights=None):
    """Average case labels using a high-order symptom kernel, backed off to a prior."""
    ordered = list(dict.fromkeys(kt))
    ix = {k: i for i, k in enumerate(ordered)}
    mapping = np.array([ix[k] for k in kt])
    target = z * (2 / (5 + z.sum(1, keepdims=True)))
    if drug_weights is not None:
        mass = target.sum(1, keepdims=True)
        target = target * drug_weights
        target *= mass / target.sum(1, keepdims=True)
    w = sample_weights(kt, z)
    totals = np.bincount(mapping, weights=w)
    labels = np.zeros((len(ix), z.shape[1]))
    np.add.at(labels, mapping, w[:, None] * target)
    freq = np.array((symptom_matrix(kt, len(names)) > 0).sum(0))
    idf = np.sqrt(1 + np.log((len(kt) + 1) / (freq + 1)))
    x = symptom_matrix(ordered, len(names)) * idf
    q = symptom_matrix(kq, len(names)) * idf
    unit = lambda v: v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-12)
    named = unit(names - names.mean(0))
    xi = csr_matrix(unit(x))
    qi = csr_matrix(unit(q))
    ex = unit(x @ named)
    eq = unit(q @ named)
    first = np.array([k[0] for k in ordered])
    prior = (w @ target) / w.sum()
    pieces = []
    for start in range(0, len(kq), 192):
        stop = min(start + 192, len(kq))
        sim = (qi[start:stop] @ xi.T).toarray()
        sem = np.maximum(eq[start:stop] @ ex.T, 0)
        same = np.array([k[0] for k in kq[start:stop]])[:, None] == first
        kernel = (0.78 * sim + 0.22 * sem) ** 4 * (0.8 + 0.2 * same)
        # Gamma kernel emphasizes near duplicates, keeping partial symptom matches.
        scores = (kernel @ labels + 6 * prior) / (kernel @ totals + 6)[:, None]
        pieces.append(normalize(scores))
    return np.vstack(pieces)


def conditional(kt, kq, z, names, seed):
    """Train a mixture of conditional herb distributions supervised by observed length."""
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)

    def encode(sets):
        return (
            torch.from_numpy(symptom_matrix(sets, len(names))).float(),
            torch.tensor([k[0] for k in sets]),
        )

    x, first = encode(kt)
    q, qfirst = encode(kq)
    y = torch.from_numpy(z).float()
    n = y.sum(1)
    group = torch.bucketize(n, torch.tensor([2.0, 5.0, 9.0]))
    w = torch.from_numpy(sample_weights(kt, z)).float()
    target = y / n[:, None]
    benefit = 2 * n / (5 + n)
    grouped = F.one_hot(group, 4).float()
    weighted = grouped * w[:, None]
    base = weighted.T @ (target * benefit[:, None]) + 0.02
    marginal = base.sum(0)
    base += 10 * marginal / marginal.sum()
    # Within-bin expected total F1 mass. The herb expert estimates each bin's share per drug.
    expected = (weighted.T @ benefit) / weighted.sum(0).clamp(min=1)

    class ConditionalModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.ids = nn.Parameter(0.05 * torch.randn(len(names), 64))
            self.register_buffer(
                "names", F.normalize(torch.from_numpy(names - names.mean(0)).float())
            )
            self.semantic = nn.Linear(names.shape[1], 64, bias=False)
            self.project = nn.Sequential(
                nn.Linear(129, 96),
                nn.LayerNorm(96),
                nn.SiLU(),
                nn.Dropout(0.22),
                nn.Linear(96, 64),
            )
            self.gate = nn.Linear(64, 4)
            self.drug = nn.Parameter(0.07 * torch.randn(z.shape[1], 64))
            self.mod = nn.Parameter(torch.zeros(4, 64))
            self.intercept = nn.Parameter((base / base.sum(1, keepdims=True)).log())

        def forward(self, xx, ff):
            emb = self.ids + self.semantic(self.names)
            size = xx.sum(1, keepdims=True)
            h = self.project(torch.cat((xx @ emb / size, emb[ff], size.log()), 1))
            logits = (
                h[:, None, :] * (1 + self.mod[None, :, :])
            ) @ self.drug.T + self.intercept
            return self.gate(h), logits

    model = ConditionalModel()
    optim = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.02)
    checkpoints = {}
    for ep in range(1, 21):
        model.train()
        for b in torch.randperm(len(kt)).split(384):
            gate, herbs = model(x[b], first[b])
            cond = herbs[torch.arange(len(b)), group[b]].log_softmax(1)
            mixlog = torch.logsumexp(
                gate.log_softmax(1)[:, :, None]
                + herbs.log_softmax(2)
                + expected.log()[None, :, None],
                dim=1,
            )
            loss = -benefit[b] * (target[b] * (0.7 * cond + 0.3 * mixlog)).sum(1)
            loss += 0.4 * F.cross_entropy(gate, group[b], reduction="none")
            loss = (w[b] * loss).sum() / w[b].sum()
            optim.zero_grad()
            loss.backward()
            optim.step()
        if ep in (10, 20):
            model.eval()
            pred = []
            with torch.no_grad():
                for qq, ff in zip(q.split(384), qfirst.split(384)):
                    gate, herbs = model(qq, ff)
                    scores = (
                        (gate.softmax(1) * expected)[:, :, None] * herbs.softmax(2)
                    ).sum(1)
                    pred.append(scores.numpy().astype(float))
            checkpoints[ep] = normalize(np.vstack(pred))
    return (checkpoints[10] + checkpoints[20]) / 2


def top(s):
    if not np.all(np.isfinite(s)):
        raise ArithmeticError("Nonfinite scores")
    return np.argsort(-s, axis=1, kind="stable")[:, :5]


def metric(pred, y):
    return 2 * np.take_along_axis(y, pred, 1).sum(1) / (5 + y.sum(1))
