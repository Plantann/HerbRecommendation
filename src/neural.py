"""Train a shared low-rank herb decoder using symptom queries and masked prescriptions."""

from collections import Counter
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from symptom_model import symptom_matrix


def network(
    kt,
    kq,
    y,
    names,
    epochs=(6, 15, 30),
    return_hidden=False,
    *,
    se_reduction=None,
):
    torch.set_num_threads(3)
    torch.manual_seed(2301)
    torch.use_deterministic_algorithms(True)

    def encode(kk):
        x = symptom_matrix(kk, len(names))
        return torch.from_numpy(x).float(), torch.LongTensor([k[0] for k in kk])

    x, first = encode(kt)
    q, qfirst = encode(kq)
    z = torch.from_numpy(y).float()
    t = 2 * z / (5 + z.sum(1, keepdim=True))
    pairs = [(tuple(sorted(k)), tuple(np.flatnonzero(row))) for k, row in zip(kt, y)]
    freq = Counter(pairs)
    w = torch.tensor([freq[p] ** -0.5 for p in pairs])
    prior = (w[:, None] * t).sum(0) + 0.01

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.sym = nn.Parameter(torch.randn(len(names), 64) * 0.05)
            self.sem = nn.Linear(names.shape[1], 64, bias=False)
            self.register_buffer(
                "names", F.normalize(torch.tensor(names - names.mean(0)).float())
            )
            self.query = nn.Sequential(
                nn.Linear(129, 96),
                nn.LayerNorm(96),
                nn.SiLU(),
                nn.Dropout(0.18),
                nn.Linear(96, 64),
            )
            self.herbs = nn.Parameter(torch.randn(z.shape[1], 64) * 0.07)
            self.context = nn.Embedding(z.shape[1], 64)
            self.bias = nn.Parameter((prior / prior.sum()).log())
            if se_reduction is not None:
                # Keep the shared weights and training random stream matched to the control.
                with torch.random.fork_rng(devices=[]):
                    width = 64 // se_reduction
                    self.excitation = nn.Sequential(
                        nn.Linear(64, width), nn.ReLU(), nn.Linear(width, 64)
                    )
                    nn.init.zeros_(self.excitation[-1].weight)
                    nn.init.zeros_(self.excitation[-1].bias)
            else:
                self.excitation = None

        def encode_query(self, x, first):
            emb = self.sym + self.sem(self.names)
            size = x.sum(1, keepdim=True)
            avg = (x / size) @ emb
            first_emb = emb[first]
            if self.excitation is not None:
                gate = 2 * self.excitation(avg).sigmoid()
                avg = avg * gate
                first_emb = first_emb * gate
            return self.query(torch.cat([avg, first_emb, size.log()], 1))

        def forward(self, x, first):
            return self.encode_query(x, first) @ self.herbs.T + self.bias

    model = Net()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.02)
    snapshots = {}
    for ep in range(1, max(epochs) + 1):
        model.train()
        for idx in torch.randperm(len(x)).split(384):
            logits = model(x[idx], first[idx])
            main = -(t[idx] * logits.log_softmax(1)).sum(1)
            known = z[idx] * (torch.rand_like(z[idx]) < 0.4)
            count = known.sum(1, keepdim=True)
            doc = known @ model.context.weight / count.clamp(min=1).sqrt()
            reconstruction = (doc @ model.herbs.T + model.bias).log_softmax(1)
            aux = -(t[idx] * (1 - known) * reconstruction).sum(1) * (count[:, 0] > 0)
            loss = ((main + 0.35 * aux) * w[idx]).sum() / w[idx].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        if ep in epochs:
            model.eval()
            with torch.no_grad():
                snapshots[f"net{ep}"] = (
                    model(q, qfirst).softmax(1).numpy().astype(float)
                )
    if return_hidden:
        with torch.no_grad():
            snapshots["train_hidden"] = (
                model.encode_query(x, first).numpy().astype(float)
            )
            snapshots["query_hidden"] = (
                model.encode_query(q, qfirst).numpy().astype(float)
            )
            snapshots["train_prob"] = model(x, first).softmax(1).numpy().astype(float)
    return snapshots
