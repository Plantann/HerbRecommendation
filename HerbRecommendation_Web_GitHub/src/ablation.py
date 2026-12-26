"""独立五折对比、消融与误差分组评估脚本（不修改任何主流程与归档结果）。

运行方式：
    OPENBLAS_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3 python src/ablation.py

输出：
    output/ablation.json
"""

import hashlib
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import read_training_table, vocabulary
from experiment import metric, normalize, sample_weights, top
from neural import network
from pg_experiment import combine, component_scores, query_rows, splits
from subspace_pg import path
from symptom_model import ROOT, fit_scores, symptom_matrix
from train import SINGLE_RULE, WEAK_PENALTY, fit


def _eval_score(score, inverse, y_va):
    pred = top(score)[inverse]
    return metric(pred, y_va)


def _apply_single_rule(score, c, kq):
    out = score.copy()
    single = np.array([len(k) == 1 for k in kq])
    a = SINGLE_RULE[1]
    out[single] = (1 - a) * out[single] + a * (
        c["length"][single] + c["topic"][single]
    ) / 2
    return out


def network_variant(
    kt,
    kq,
    y,
    names,
    *,
    se_reduction=4,
    aux_weight=0.35,
    use_f1_target=True,
    use_dedup=True,
    epoch=15,
):
    """与 src/neural.py 完全同构的对照变体，用于消融 SE 门控、掩码重建、F1 目标与重复降权。"""
    torch.set_num_threads(3)
    torch.manual_seed(2301)
    torch.use_deterministic_algorithms(True)

    def encode(kk):
        x = symptom_matrix(kk, len(names))
        return torch.from_numpy(x).float(), torch.LongTensor([k[0] for k in kk])

    x, first = encode(kt)
    q, qfirst = encode(kq)
    z = torch.from_numpy(y).float()
    if use_f1_target:
        t = 2 * z / (5 + z.sum(1, keepdim=True))
    else:
        t = z / z.sum(1, keepdim=True)
    if use_dedup:
        pairs = [(tuple(sorted(k)), tuple(np.flatnonzero(row))) for k, row in zip(kt, y)]
        freq = Counter(pairs)
        w = torch.tensor([freq[p] ** -0.5 for p in pairs])
    else:
        w = torch.ones(len(kt), dtype=torch.float32)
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
                with torch.random.fork_rng(devices=[]):
                    width = 64 // se_reduction
                    self.excitation = nn.Sequential(
                        nn.Linear(64, width), nn.ReLU(), nn.Linear(width, 64)
                    )
                    nn.init.zeros_(self.excitation[-1].weight)
                    nn.init.zeros_(self.excitation[-1].bias)
            else:
                self.excitation = None

        def encode_query(self, x_in, f_in):
            emb = self.sym + self.sem(self.names)
            size = x_in.sum(1, keepdim=True)
            avg = (x_in / size) @ emb
            first_emb = emb[f_in]
            if self.excitation is not None:
                gate = 2 * self.excitation(avg).sigmoid()
                avg = avg * gate
                first_emb = first_emb * gate
            return self.query(torch.cat([avg, first_emb, size.log()], 1))

        def forward(self, x_in, f_in):
            return self.encode_query(x_in, f_in) @ self.herbs.T + self.bias

    model = Net()
    opt = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.02)
    for _ep in range(1, epoch + 1):
        model.train()
        for idx in torch.randperm(len(x)).split(384):
            logits = model(x[idx], first[idx])
            main = -(t[idx] * logits.log_softmax(1)).sum(1)
            known = z[idx] * (torch.rand_like(z[idx]) < 0.4)
            count = known.sum(1, keepdim=True)
            doc = known @ model.context.weight / count.clamp(min=1).sqrt()
            reconstruction = (doc @ model.herbs.T + model.bias).log_softmax(1)
            aux = -(t[idx] * (1 - known) * reconstruction).sum(1) * (count[:, 0] > 0)
            loss = ((main + aux_weight * aux) * w[idx]).sum() / w[idx].sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        return normalize(model(q, qfirst).softmax(1).numpy().astype(float))


def combine_ablation(c, linear, net, drop=None):
    """在保持其余权重相对比例不变的前提下，做单范式留一消融。"""
    mix_terms = [("net", 0.5, net), ("linear", 0.3, linear), ("bayes", 0.1, c["bayes"]), ("graph", 0.1, c["graph"])]
    if drop in {"net", "linear", "bayes", "graph"}:
        mix_terms = [t for t in mix_terms if t[0] != drop]
    elif drop == "bayes_graph":
        mix_terms = [t for t in mix_terms if t[0] not in {"bayes", "graph"}]
    mix_w = sum(w for _, w, _ in mix_terms)
    mix = sum((w / mix_w) * s for _, w, s in mix_terms)

    if drop == "topic":
        base = mix
    else:
        base = 0.85 * mix + 0.15 * c["topic"]

    mid_terms = [("base", 0.45, base), ("local", 0.25, c["local"]), ("length", 0.30, c["length"])]
    if drop in {"local", "length"}:
        mid_terms = [t for t in mid_terms if t[0] != drop]
    mid_w = sum(w for _, w, _ in mid_terms)
    mid = sum((w / mid_w) * s for _, w, s in mid_terms)

    if drop == "logit":
        return mid
    return 0.75 * mid + 0.25 * c["logit"]


def main():
    t0 = time.time()
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    d = ROOT / "data"
    ref_eval = json.loads((ROOT / "reference/evaluation.json").read_text())

    herbs = vocabulary(d / "items.csv", "item_id", "herb_name")
    symptoms = vocabulary(d / "symptoms.csv", "symptom_id", "symptom_name")
    records = read_training_table(d, symptoms, herbs)
    keys = [r[2] for r in records]
    y = np.zeros((len(keys), len(herbs)), dtype=np.float64)
    for i, (_, _, _, rx) in enumerate(records):
        y[i, list(rx)] = 1
    with np.load(ROOT / "features/symptom_bge.npz") as f:
        names = f["vectors"].astype(float)

    train_sha = hashlib.sha256((d / "train.csv").read_bytes()).hexdigest()
    comp_mask = np.array([r[0] == "competition" for r in records])

    # 收集所有实验配置的逐样本 F1@5（总长度 27,012）
    all_scores = {}
    fold_full = {}
    subgroup_masks = {"single": [], "multi": [], "seen_combo": [], "unseen_combo": []}
    pg_stats = {"l0_nonzero": [], "l0_steps": [], "l0_residual": [], "dense_nonzero": [], "positions": []}

    def record_metric(name, vals):
        all_scores.setdefault(name, []).extend(vals.tolist())

    for tag, train_idx, va_idx, ext_count in splits(records):
        t_fold = time.time()
        kt = [keys[i] for i in train_idx]
        zt = y[train_idx]
        va_queries = [keys[i] for i in va_idx]
        y_va = y[va_idx]
        kq, inverse = query_rows(va_queries)

        # 子组标签：单症 vs 多症；已知症状组合 vs 冷启动未知症状组合
        seen_set = {tuple(sorted(k)) for k in kt}
        subgroup_masks["single"].extend([len(k) == 1 for k in va_queries])
        subgroup_masks["multi"].extend([len(k) > 1 for k in va_queries])
        subgroup_masks["seen_combo"].extend([tuple(sorted(k)) in seen_set for k in va_queries])
        subgroup_masks["unseen_combo"].extend([tuple(sorted(k)) not in seen_set for k in va_queries])

        # 1. 主流程完整特征组件（与 src/train.py 完全一致）
        c = component_scores(kt, kq, zt, names, compare=False)
        w = sample_weights(kt, zt)
        pg_gen = path(kt, kq, zt, w, len(names), [WEAK_PENALTY, 0.0])
        _, linear_l0_raw, diag_l0 = next(pg_gen)
        _, linear_dense_raw, diag_dense = next(pg_gen)
        linear_l0 = normalize(linear_l0_raw)
        linear_dense = normalize(linear_dense_raw)

        pg_stats["l0_nonzero"].append(diag_l0["nonzero"])
        pg_stats["l0_steps"].append(diag_l0["steps"])
        pg_stats["l0_residual"].append(diag_l0["pg_residual"])
        pg_stats["dense_nonzero"].append(diag_dense["nonzero"])
        pg_stats["positions"].append(diag_l0["positions"])

        # 纯岭回归与简单频率基线
        ridge_scores = normalize(fit_scores(kt, kq, zt, names, offset_penalty=None)["ridge"])
        pop_rank = np.tile(zt.sum(0), (len(kq), 1))

        # 2. 完整模型（逐位核对）
        score_base_ens = combine(c, linear_l0, c["net15"])
        score_full = _apply_single_rule(score_base_ens, c, kq)
        full_vals = _eval_score(score_full, inverse, y_va)
        fold_full[tag] = float(np.mean(full_vals))
        record_metric("full_model", full_vals)
        record_metric("ablation_no_single_rule", _eval_score(score_base_ens, inverse, y_va))

        # 3. 各单模型与基础基线表现
        record_metric("baseline_popularity", _eval_score(pop_rank, inverse, y_va))
        record_metric("baseline_ridge", _eval_score(ridge_scores, inverse, y_va))
        record_metric("single_bayes", _eval_score(c["bayes"], inverse, y_va))
        record_metric("single_graph", _eval_score(c["graph"], inverse, y_va))
        record_metric("single_topic", _eval_score(c["topic"], inverse, y_va))
        record_metric("single_local_retrieval", _eval_score(c["local"], inverse, y_va))
        record_metric("single_length_moe", _eval_score(c["length"], inverse, y_va))
        record_metric("single_pair_logit", _eval_score(c["logit"], inverse, y_va))
        record_metric("single_l0_subspace_pg", _eval_score(linear_l0, inverse, y_va))
        record_metric("single_dense_offset", _eval_score(linear_dense, inverse, y_va))
        record_metric("single_se_net", _eval_score(c["net15"], inverse, y_va))

        # 4. 神经子模块与线性子模块精细消融
        net_no_se = normalize(network(kt, kq, zt, names, epochs=(15,), se_reduction=None)["net15"])
        net_no_aux = network_variant(kt, kq, zt, names, se_reduction=4, aux_weight=0.0)
        net_no_f1 = network_variant(kt, kq, zt, names, se_reduction=4, aux_weight=0.35, use_f1_target=False)
        net_no_dedup = network_variant(kt, kq, zt, names, se_reduction=4, aux_weight=0.35, use_dedup=False)

        record_metric("single_net_no_se", _eval_score(net_no_se, inverse, y_va))
        record_metric("single_net_no_aux", _eval_score(net_no_aux, inverse, y_va))
        record_metric("single_net_no_f1_target", _eval_score(net_no_f1, inverse, y_va))
        record_metric("single_net_no_dedup", _eval_score(net_no_dedup, inverse, y_va))

        # 替换到完整集成中的退化变体
        record_metric(
            "ablation_l0_to_dense",
            _eval_score(_apply_single_rule(combine(c, linear_dense, c["net15"]), c, kq), inverse, y_va),
        )
        record_metric(
            "ablation_l0_to_ridge",
            _eval_score(_apply_single_rule(combine(c, ridge_scores, c["net15"]), c, kq), inverse, y_va),
        )
        record_metric(
            "ablation_no_se_gate",
            _eval_score(_apply_single_rule(combine(c, linear_l0, net_no_se), c, kq), inverse, y_va),
        )
        record_metric(
            "ablation_no_masked_aux",
            _eval_score(_apply_single_rule(combine(c, linear_l0, net_no_aux), c, kq), inverse, y_va),
        )

        # 5. 单范式留一消融（Leave-One-Family-Out）
        for drop_key in ["linear", "net", "length", "logit", "local", "topic", "bayes_graph"]:
            s_drop = combine_ablation(c, linear_l0, c["net15"], drop=drop_key)
            if drop_key not in {"length", "topic"}:
                s_drop = _apply_single_rule(s_drop, c, kq)
            else:
                # 缺失 length 或 topic 时仅保留另一半做单症路由
                single = np.array([len(k) == 1 for k in kq])
                a = SINGLE_RULE[1]
                other = c["topic"] if drop_key == "length" else c["length"]
                s_drop = s_drop.copy()
                s_drop[single] = (1 - a) * s_drop[single] + a * other[single]
            record_metric(f"ablation_drop_{drop_key}", _eval_score(s_drop, inverse, y_va))

        # 6. 去除外部方剂增广（仅用原始竞赛训练集）
        orig_train_idx = train_idx[comp_mask[train_idx]]
        pred_no_aug, _ = fit(
            [keys[i] for i in orig_train_idx],
            y[orig_train_idx],
            names,
            va_queries,
        )
        record_metric("ablation_no_augmentation", metric(pred_no_aug, y_va))

        # 7. 线性子空间去除重复降权（w = 1）
        _, linear_no_dedup_raw, _ = next(
            path(kt, kq, zt, np.ones(len(kt)), len(names), [WEAK_PENALTY])
        )
        record_metric(
            "single_l0_no_dedup",
            _eval_score(normalize(linear_no_dedup_raw), inverse, y_va),
        )

        print(
            f"[{tag}] full={fold_full[tag]:.6f} (ref={ref_eval['folds'][tag]['f1']:.6f}) "
            f"no_aug={np.mean(all_scores['ablation_no_augmentation'][-len(va_idx):]):.6f} "
            f"elapsed={time.time() - t_fold:.1f}s",
            flush=True,
        )

    # 汇总结果与严格一致性断言
    summary = {k: float(np.mean(v)) for k, v in all_scores.items()}
    ref_f1 = ref_eval["f1"]
    exact_match = (
        abs(summary["full_model"] - ref_f1) < 1e-12
        and all(abs(fold_full[k] - ref_eval["folds"][k]["f1"]) < 1e-12 for k in fold_full)
    )

    # 子组分析（单症 vs 多症；已知组合 vs 未知冷启动组合）
    subgroups = {}
    for gname, mask_list in subgroup_masks.items():
        mask = np.array(mask_list, dtype=bool)
        subgroups[gname] = {
            "count": int(mask.sum()),
            "ratio": float(mask.mean()),
            "scores": {
                m: float(np.mean(np.array(all_scores[m])[mask]))
                for m in [
                    "full_model",
                    "ablation_no_single_rule",
                    "ablation_no_augmentation",
                    "single_se_net",
                    "single_l0_subspace_pg",
                    "single_length_moe",
                    "single_pair_logit",
                    "single_local_retrieval",
                    "single_topic",
                    "baseline_ridge",
                ]
            },
        }

    report = {
        "train_sha256": train_sha,
        "reference_f1": ref_f1,
        "reproduced_full_f1": summary["full_model"],
        "exact_match_with_reference": exact_match,
        "fold_full_f1": fold_full,
        "metrics_5fold_f1": summary,
        "deltas_vs_full": {k: float(v - summary["full_model"]) for k, v in summary.items()},
        "subgroups": subgroups,
        "pg_cv_stats": {
            "mean_l0_nonzero": float(np.mean(pg_stats["l0_nonzero"])),
            "mean_positions": float(np.mean(pg_stats["positions"])),
            "mean_l0_density": float(np.mean(pg_stats["l0_nonzero"]) / np.mean(pg_stats["positions"])),
            "mean_dense_nonzero": float(np.mean(pg_stats["dense_nonzero"])),
            "mean_l0_steps": float(np.mean(pg_stats["l0_steps"])),
            "max_l0_residual": float(np.max(pg_stats["l0_residual"])),
        },
        "elapsed_seconds": float(time.time() - t0),
    }

    (out / "ablation.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(report["metrics_5fold_f1"], indent=2), flush=True)
    print("exact_match_with_reference:", exact_match, flush=True)
    if not exact_match:
        raise SystemExit("ERROR: Full model CV F1 does not match reference/evaluation.json!")


if __name__ == "__main__":
    main()
