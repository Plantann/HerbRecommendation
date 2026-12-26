"""对独立的原始训练记录和已增广训练表进行描述性统计。只读训练输入。"""

import csv
import hashlib
import json
from collections import Counter, defaultdict
from math import sqrt
from pathlib import Path
from statistics import median

from overview import overview
from data import load_data, read_training_table

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "analysis"


def load_tables():
    features, labels, test, herbs, symptoms = load_data(DATA)
    original = {str(i): (tuple(features[i]), tuple(sorted(labels[i]))) for i in labels}
    rows = read_training_table(DATA, symptoms, herbs)
    embedded = {uid: (s, h) for source, uid, s, h in rows if source == "competition"}
    if embedded != original:
        raise ValueError("增广表中的原始病例与竞赛训练数据不一致")
    test_ids = set(map(str, test))
    if any(uid in test_ids for _, uid, _, _ in rows):
        raise ValueError("训练集出现测试编号")
    # 只在统计组合时忽略排列。训练时仍使用文件中的原始症状顺序。
    before = [(tuple(sorted(s)), h) for s, h in original.values()]
    after = [(tuple(sorted(s)), h) for _, _, s, h in rows]
    return before, after, symptoms, herbs


def frequencies(counts):
    values = sorted(counts.values(), reverse=True)
    total = sum(values)
    return dict(
        observed=len(values),
        occurrences=total,
        maximum=values[0],
        median=median(values),
        one=values.count(1),
        at_most_5=sum(v <= 5 for v in values),
        at_most_10=sum(v <= 10 for v in values),
        top10_share=sum(values[:10]) / total,
    )


def profile(rows, ns, nh):
    counts = dict(
        symptoms=Counter(),
        herbs=Counter(),
        combinations=Counter(),
        links=Counter(),
        prescriptions=Counter(),
    )
    lengths = dict(symptoms=Counter(), herbs=Counter())
    pairs = Counter(rows)
    for sx, rx in rows:
        counts["symptoms"].update(sx)
        counts["herbs"].update(rx)
        counts["combinations"][sx] += 1
        counts["prescriptions"][rx] += 1
        counts["links"].update((s, h) for s in sx for h in rx)
        lengths["symptoms"][len(sx)] += 1
        lengths["herbs"][len(rx)] += 1
    stats = {k: frequencies(v) for k, v in counts.items()}
    stats.update(
        n=len(rows),
        distinct_pairs=len(pairs),
        duplicate_rows=len(rows) - len(pairs),
        link_sparsity=1 - len(counts["links"]) / (ns * nh),
        label_sparsity=1 - sum(counts["herbs"].values()) / (len(rows) * nh),
        mean_symptoms=sum(counts["symptoms"].values()) / len(rows),
        mean_herbs=sum(counts["herbs"].values()) / len(rows),
    )
    # 分离“重复样本降权”这一个因素，统计重复组在总样本权重中的占比。
    stats["repeated_group_share"] = sum(v for v in pairs.values() if v > 1) / len(rows)
    stats["reweighted_group_share"] = sum(
        sqrt(v) for v in pairs.values() if v > 1
    ) / sum(map(sqrt, pairs.values()))
    return stats, counts, lengths


def csv_table(filename, header, rows):
    with (OUT / filename).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def by_combination(rows):
    result = defaultdict(set)
    for sx, rx in rows:
        result[sx].add(rx)
    return result


def main():
    OUT.mkdir(exist_ok=True)
    orig, augmented, sym, herb = load_tables()
    a, x, l0 = profile(orig, len(sym), len(herb))
    b, y, l1 = profile(augmented, len(sym), len(herb))
    report = dict(
        original=a,
        augmented=b,
        vocabulary=dict(symptoms=len(sym), herbs=len(herb)),
        train_sha256=hashlib.sha256(
            (DATA / "train.csv").read_bytes()
        ).hexdigest(),
    )
    for key, names in [("symptoms", sym), ("herbs", herb)]:
        csv_table(
            key + ".csv",
            [
                "编号",
                "名称",
                "原始频次",
                "增广后频次",
                "新增频次",
                "原始病例占比",
                "增广后病例占比",
            ],
            (
                (
                    i,
                    name,
                    x[key][i],
                    y[key][i],
                    y[key][i] - x[key][i],
                    x[key][i] / len(orig),
                    y[key][i] / len(augmented),
                )
                for i, name in enumerate(names)
            ),
        )
    csv_table(
        "lengths.csv",
        ["字段", "长度", "原始病例数", "增广后病例数"],
        (
            (key, k, l0[key][k], l1[key][k])
            for key in l0
            for k in sorted(l0[key].keys() | l1[key].keys())
        ),
    )
    # 固定原始训练集定义的低频集合，避免增广后分母变化。
    report["coverage"] = {}
    for key in ("symptoms", "herbs", "combinations", "links"):
        report["coverage"][key] = {}
        for limit in (1, 5, 10):
            cohort = [k for k, v in x[key].items() if v <= limit]
            report["coverage"][key][str(limit)] = dict(
                size=len(cohort),
                increased=sum(y[key][k] > x[key][k] for k in cohort),
                above_limit=sum(y[key][k] > limit for k in cohort),
            )
    first, last = by_combination(orig), by_combination(augmented)
    single = [k for k, v in x["combinations"].items() if v == 1]
    report["singletons"] = dict(
        total=len(single),
        increased=sum(y["combinations"][k] > 1 for k in single),
        different=sum(bool(last[k] - first[k]) for k in single),
    )
    # 只计算两张表的汇总差异，不构造新增病例列表。
    old = set(orig)
    report["added_rows"] = dict(
        total=b["n"] - a["n"],
        new_pairs=b["distinct_pairs"] - a["distinct_pairs"],
        known_pairs=sum(pair in old for pair in augmented) - a["n"],
    )
    csv_table(
        "combinations.csv",
        [
            "症状编号",
            "原始频次",
            "增广后频次",
            "原始处方种类",
            "增广后处方种类",
            "新增处方种类",
        ],
        (
            (
                json.dumps(k),
                x["combinations"][k],
                y["combinations"][k],
                len(first[k]),
                len(last[k]),
                len(last[k] - first[k]),
            )
            for k in sorted(last)
        ),
    )
    csv_table(
        "links.csv",
        ["症状编号", "药品编号", "原始共现次数", "增广后共现次数"],
        ((s, h, x["links"][s, h], y["links"][s, h]) for s, h in sorted(y["links"])),
    )
    (OUT / "summary.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    (OUT / "index.html").write_text(overview(report, x, y), encoding="utf-8")
    print(OUT / "index.html")


if __name__ == "__main__":
    main()
