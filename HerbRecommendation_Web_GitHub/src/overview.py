"""生成离线 HTML 统计摘要。"""

from itertools import accumulate


def curve(counts):
    """按频次从高到低累加，横轴为排名，纵轴为累计占比。"""
    total = sum(counts.values())
    return " ".join(
        f"{54+650*i/len(counts):.2f},{233-210*c/total:.2f}"
        for i, c in enumerate(accumulate([0] + sorted(counts.values(), reverse=True)))
    )


def figure(a, b):
    grid = ""
    for i in range(5):
        x, y = 54 + 650 * i / 4, 233 - 210 * i / 4
        grid += f'<path d="M54 {y}H704 M{x} 23V233" stroke="#dee8ed"/><text x="46" y="{y+5}" text-anchor="end">{25*i}%</text><text x="{x}" y="256" text-anchor="middle">{25*i}%</text>'
    return f"""<svg viewBox="0 0 744 266" role="img" aria-label="药品累计频率曲线">
    {grid}<path d="M54 233L704 23" stroke="#91a4b6" stroke-dasharray="4 4"/>
    <polyline fill="none" points="{curve(a)}" stroke="#15648f" stroke-width="5"/>
    <polyline fill="none" points="{curve(b)}" stroke="#ce621b" stroke-width="2.8" stroke-dasharray="7 4"/>
    </svg>"""


def overview(report, x, y):
    a, b = report["original"], report["augmented"]
    extra = report["added_rows"]
    single = report["singletons"]
    rows = []

    def row(name, val, fmt=","):
        rows.append(
            f"<tr><td>{name}</td><td>{format(val(a),fmt)}</td><td>{format(val(b),fmt)}</td></tr>"
        )

    row("训练病例数", lambda d: d["n"])
    row("不同症状组合数", lambda d: d["combinations"]["observed"])
    row(
        "仅出现一次的症状组合占比",
        lambda d: d["combinations"]["one"] / d["combinations"]["observed"],
        ".2%",
    )
    row("不同症状与处方配对数", lambda d: d["distinct_pairs"])
    row("平均每例症状数", lambda d: d["mean_symptoms"], ".2f")
    row("平均每例药品数", lambda d: d["mean_herbs"], ".2f")
    row("实际出现的药品数", lambda d: d["herbs"]["observed"])
    row("前十种药品的频次占比", lambda d: d["herbs"]["top10_share"], ".2%")
    row("不同症状与单味药品共现数", lambda d: d["links"]["observed"])
    row("症状与药品共现矩阵零元素占比", lambda d: d["link_sparsity"], ".2%")
    row("病例与药品标签矩阵零元素占比", lambda d: d["label_sparsity"], ".2%")
    low = ""
    for key, label in [
        ("symptoms", "症状"),
        ("herbs", "药品"),
        ("combinations", "症状组合"),
        ("links", "症状与单味药品共现"),
    ]:
        c = report["coverage"][key]["5"]
        low += f"<tr><td>{label}</td><td>{c['size']:,}</td><td>{c['increased']:,}</td><td>{c['above_limit']:,}</td></tr>"
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>中药处方推荐 训练集分析</title><style>
    body{{font:16px/1.75 system-ui,sans-serif;color:#183247;margin:auto;padding:4vw;max-width:860px}}
    h1,h2{{line-height:1.4;letter-spacing:.02em}}h2{{font-size:21px;margin-top:36px;border-top:1px solid #cbdce4;padding-top:18px}}
    table{{font-size:clamp(12px,2.3vw,16px);width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
    td,th{{padding:7px 1vw;border-bottom:1px solid #dce5e8;text-align:right}}td:first-child,th:first-child{{text-align:left}}
    th{{background:#eef5f7}}small,svg{{color:#536879;fill:#536879}}svg{{width:100%;font-size:14px}}
    header{{color:#146a70;letter-spacing:.15em;font-weight:600}}aside{{background:#edf6f3;padding:15px 20px;border-left:4px solid #157a77}}
    a{{color:#15648f}}@media print{{section,table,svg{{break-inside:avoid}}h2{{break-after:avoid}}}}
    </style><header>中药处方推荐　 /　训练数据分析</header>
    <h1>增广前后的样本覆盖与分布</h1>
    <aside>增广后，原先仅出现一次的 {single['total']:,} 个症状组合中，有 {single['increased']:,} 个获得补充。其中 {single['different']:,} 个出现了不同的处方，另有 {single['increased']-single['different']:,} 个只重复了原处方。高频药品仍占较大比重。</aside>
    <h2>01　训练样本与稀疏性</h2>
    <table><tr><th>指标</th><th>原始训练集</th><th>增广训练集</th></tr>{''.join(rows)}</table>
    <p>以相同的症状集合和药品集合界定一种配对。新增 {extra['total']:,} 条记录中，{extra['known_pairs']:,} 条与原始配对相同，共引入 {extra['new_pairs']:,} 种新配对。组合统计忽略排列，模型输入保留原顺序。</p>
    <small>共现矩阵以全部 {report['vocabulary']['symptoms']} 种症状和 {report['vocabulary']['herbs']} 种药品为分母。标签矩阵以病例数乘药品词表大小为分母。计数不含测试病例。</small>
    <section><h2>02　药品使用集中度</h2>
    <p>按各自训练集内出现过的药品降序排列，横轴表示药品种类累计占比，纵轴表示使用频次累计占比。两条曲线接近重合。</p>
    <b style="color:#15648f">━ 原始训练集</b>　<b style="color:#b95210">┅ 增广训练集</b>　<small>灰色对角线表示均匀分布</small>
    {figure(x['herbs'],y['herbs'])}
    <p>前十种药品的使用占比由 {a['herbs']['top10_share']:.2%} 变为 {b['herbs']['top10_share']:.2%}。增广扩大了组合覆盖，药品频次仍呈长尾分布。</p></section>
    <h2>03　低频样本覆盖</h2>
    <p>以原始训练集中出现 1 至 5 次的对象为固定观察组。“频次增加”包含“超过 5 次”的对象。</p>
    <table><tr><th>观察对象</th><th>原有数量</th><th>频次增加</th><th>超过 5 次</th></tr>{low}</table>
    <h2>04　重复样本的影响</h2>
    <p>同一配对重复 n 次时，每条样本的权重为 1/√n，组内总权重为 √n。增广集中，出现至少两次的配对占全部记录的 {b['repeated_group_share']:.2%}。单独应用此规则后，它们占总权重的 {b['reweighted_group_share']:.2%}。该比例仅描述样本权重，无法单独说明预测精度的变化。</p>
    <small>数据来源为竞赛训练集与含外部方剂记录的固定增广表。全部原始训练病例已按编号、症状顺序及药品集合核对。</small>
    <p><a href="summary.json">完整指标</a>　<a href="symptoms.csv">症状</a>　<a href="herbs.csv">药品</a>　<a href="combinations.csv">组合</a>　<a href="links.csv">共现</a>　<a href="lengths.csv">长度</a></p></html>"""
