"""从固定训练表拟合模型，独立读取测试查询。"""

import json
import argparse
import hashlib
import numpy as np
from data import read_training_table, read_csv, vocabulary, integer, id_list, write_submission
from symptom_model import ROOT
from experiment import normalize, sample_weights, top, metric
from subspace_pg import path
from pg_experiment import combine, component_scores, query_rows, splits

SINGLE_RULE = ("length_topic", 0.4)
WEAK_PENALTY = 0.000025


def pred_invalid(predictions, rows, width):
    return (
        predictions.shape != (rows, 5)
        or predictions.min() < 0
        or predictions.max() >= width
        or np.any(np.diff(np.sort(predictions, axis=1), axis=1) == 0)
    )


def fit(kt, z, names, queries):
    kq, inverse = query_rows(queries)
    c = component_scores(kt, kq, z, names, compare=False)
    _, linear, pg = next(
        path(kt, kq, z, sample_weights(kt, z), len(names), [WEAK_PENALTY])
    )
    score = combine(c, normalize(linear), c["net15"])
    single = np.array([len(k) == 1 for k in kq])
    a = SINGLE_RULE[1]
    score[single] = (1 - a) * score[single] + a * (
        c["length"][single] + c["topic"][single]
    ) / 2
    pred = top(score)[inverse]
    assert not pred_invalid(pred, len(queries), z.shape[1])
    return pred, pg


def main(validate=False):
    out = ROOT / "output"
    out.mkdir(exist_ok=True)
    d = ROOT / "data"
    herbs = vocabulary(d / "items.csv", "item_id", "herb_name")
    symptoms = vocabulary(d / "symptoms.csv", "symptom_id", "symptom_name")
    records = read_training_table(d, symptoms, herbs)
    queries = sorted(
        (integer(r["user_id"]), tuple(id_list(r["symptom_ids"], len(symptoms))))
        for r in read_csv(d / "test.csv", ["user_id", "symptom_ids"])
    )
    ids = [u for u, _ in queries]
    if len(ids) != len(set(ids)) or set(map(str, ids)).intersection(
        r[1] for r in records
    ):
        raise ValueError("测试编号重复或与训练集重叠")
    keys = [r[2] for r in records]
    y = np.zeros((len(keys), len(herbs)), dtype=np.float64)
    for i, (_, _, _, rx) in enumerate(records):
        y[i, list(rx)] = 1
    with np.load(ROOT / "features/symptom_bge.npz") as f:
        names = f["vectors"].astype(float)
    report = dict(
        original=sum(r[0] == "competition" for r in records),
        total=len(records),
        folds={},
        train_sha256=hashlib.sha256((d / "train.csv").read_bytes()).hexdigest(),
    )
    print(report, flush=True)
    pred, report["pg"] = fit(keys, y, names, [sx for _, sx in queries])
    write_submission(out / "submission.csv", dict(zip(ids, pred.tolist())))
    print("full", report["pg"], flush=True)
    if not validate:
        (out / "training.json").write_text(json.dumps(report, indent=2))
        return
    scores = []
    for tag, train, va, count in splits(records):
        pred, _ = fit([keys[i] for i in train], y[train], names, [keys[i] for i in va])
        scores.extend(metric(pred, y[va]))
        report["folds"][tag] = dict(
            external=count, n=len(va), f1=float(np.mean(scores[-len(va) :]))
        )
        print(tag, report["folds"][tag], flush=True)
    assert len(scores) == report["original"]
    report["f1"] = float(np.mean(scores))
    (out / "evaluation.json").write_text(json.dumps(report, indent=2))
    print(report["f1"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--validate", action="store_true", help="Also run five-fold validation."
    )
    args = parser.parse_args()
    main(args.validate)
