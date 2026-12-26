# 基于稀疏残差学习与条件双线性交互的中药处方推荐

本项目根据病例症状从 805 味候选中药中选出 5 味，以病例平均 F1@5 评价推荐结果。训练入口为 `src/train.py`。完整模型的五折 F1@5 为 **0.238542**。可直接查阅 [近端梯度求解器](src/subspace_pg.py)、[消融实验结果](reference/ablation.json) 和 [复现校验记录](reference/verification.json)。

## 复现实验

仓库已包含训练、测试和数据分析所需的 6 个 CSV 文件，以及预计算的症状向量。安装依赖后即可运行。预测文件由训练程序在本地生成。

```text
data/
  train.csv
  test.csv
  train_interactions.csv
  user_features.csv
  symptoms.csv
  items.csv
features/
  symptom_bge.npz
```

参考环境为 Python 3.8.20、NumPy 1.23.5、SciPy 1.10.1 和 PyTorch 2.4.1。使用 CPU 训练。在项目根目录按顺序执行以下命令。

```bash
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=3 VECLIB_MAXIMUM_THREADS=3
python src/analyze.py
python src/train.py --validate
```

- `python src/analyze.py` 核对原始病例并生成数据分析页 `analysis/index.html` 和统计明细。
- `python src/train.py --validate` 先用全部训练数据生成 `output/submission.csv`，随后独立完成五折交叉验证，写入 `output/evaluation.json`。仅需预测时可运行 `python src/train.py`，此时不会生成五折指标。
- `python src/ablation.py` 可单独重跑单模型、子组与消融实验，生成 `output/ablation.json`，供与 `reference/ablation.json` 对照。

## 数据与预处理

`data/train.csv` 是固定训练输入，含 27,012 条课程训练病例和 10,252 条来自方剂库 `tcm_prescription_generation` 的补充记录，共 37,264 条。补充记录由固定随机样本经症状匹配、药名映射与去重获得。抽样规模、种子与各阶段计数见 [归档记录](reference/evaluation.json) 的 `sample` 字段。复现从固定表开始，无需另行下载或重新抽样。

- `source` 标记来源，`case_id` 为病例编号，`symptom_ids` 和 `item_ids` 为症状与药品编号列表。保留文件行序、症状顺序及 CSV 原始换行符。首列症状单独参与建模。重复配对的单例权重为配对频次的负二分之一次幂。
- `data/train_interactions.csv` 和 `data/user_features.csv` 用于核对原始病例。`data/items.csv` 和 `data/symptoms.csv` 定义词表。`data/test.csv` 单独提供测试查询。症状名称的固定向量来自 `features/symptom_bge.npz`。
- 五折验证仅对课程训练病例计分。将原始索引按每 128 例分块，使用种子 14122026 划分。每折排除验证例和与验证处方药品集合完全相同的补充记录。最终结果按验证病例数加权。

## 代码与报告对应关系

| 报告章节 | 实现 | 内容 |
|---|---|---|
| 3.1 | `src/data.py`、`src/analyze.py`、`src/overview.py` | 数据校验、覆盖统计与增广前后对比 |
| 3.2–3.3 | `src/experiment.py`、`src/neural.py` | 收益目标、重复降权、检索、条件对角双线性长度专家和 SE 掩码重建 |
| 3.3 | `src/logistic.py`、`src/mixture.py`、`src/symptom_model.py` | 症状对、主题、症状图与贝叶斯分支 |
| 3.3 | `src/pg_experiment.py`、`src/train.py` | 分折、归一化融合、单症状路由及 Top-5 排序 |
| 3.4 | `src/subspace_pg.py` | Schur 补消元、逐行近端梯度、硬阈值与活跃子空间求解 |
| 4 | `src/ablation.py` | 对比与消融实验 |

主模型使用 `src/train.py` 中的正则强度 0.000025，岭系数为 6，偏移收缩系数为 12。硬阈值处取零。完整融合中的稀疏得分来自 `src/subspace_pg.py` 的 `path`。

## 复现基准

| 指标 | 参考值 |
|---|---:|
| 测试病例数 | 6,753 |
| 五折 F1@5 | 0.23854209190525627 |
| 未见组合 F1@5 | 0.241180 |
| 全量训练的近端迭代次数 | 5 |
| 非零偏移数 | 104,356 / 3,521,875 |

最终提交文件的 SHA-256 为 `3a2d49925417e087fb5e5d2f99a74a81b5207ec4a9538777db935d0f62ef0d23`。该摘要覆盖表头、病例顺序、每例药品顺序及文件编码。不同数值库、硬件和换行符设置可能影响严格一致性校验。线上成绩以课程平台为准。
