# Citation + Movie + DBLP Profile Dataset Strategy

## 1. 当前选择与论文任务类型

当前 profile dataset 来源限定为 RoCR Section 4.1.1 使用的三个 evaluation
datasets：

1. Citation Identification；
2. Movie Tagging；
3. DBLP-Citation-network V14。

需要严格区分论文中的任务类型：Citation 和 Movie 属于 classification；
DBLP 与 News 在论文中属于 text generation。DBLP 仍可作为具有显式目标文本
（例如标题）的 profile 候选，但不能把它描述成有限类别 classification，
也不能在看到真实数据前认定其字段映射。

当前阶段不下载数据、不生成 profile、不构造 triplet、不生成 embedding，也
不训练模型。三个来源的真实文件放入 `data/raw/` 并通过只读检查后，才确定
字段映射。

## 2. 为什么选择论文 evaluation datasets

这三个来源都直接出现在 RoCR 的 evaluation 设置中，比未被论文明确列入该
设置的外部 benchmark 更容易建立可解释的复现链路。

选择它们的实验目的分别是：

- Citation：检查二分类式显式标签 profile；
- Movie：检查多分类 Movie Tagging profile；
- DBLP：检查生成式目标文本能否作为显式 label，并观察其高基数 label
  空间与 classification domain 的区别。

该选择同时覆盖两个 classification domain 和一个 generation-oriented
domain。后续分析必须始终分 domain 报告，不能把三者当成同质分类任务。

## 3. 为什么当前不选择 Rating 和 News

### Product Rating

Rating 虽然属于论文所述 classification-oriented tasks，但当前组合已经由
Citation 和 Movie 覆盖分类能力。暂缓 Rating 可以减少第一轮真实数据接入中
关于评分尺度、序数标签、review/profile 关联和 domain imbalance 的额外
变量。它不是被判定为不适用，只是推迟到核心链路通过人工检查之后。

### News Headline Generation

News 与 DBLP 都属于生成式标题任务。当前仅保留 DBLP，避免第一轮同时引入
两个生成 domain，使 title/abstract 映射、长尾目标文本和重复标题问题难以
定位。若 DBLP 的 profile/query 关系无法从真实数据中确认，不得自动用 News
替换；必须重新进行来源决策。

## 4. Domain-aware profile schema

输出 `data/profile/raw_profile.json` 必须是 JSON 数组，每条记录严格为：

```json
{
  "id": "citation_00000001",
  "domain": "citation",
  "content": "confirmed profile content",
  "label": "confirmed explicit label"
}
```

`domain` 只允许：

```text
citation
movie
dblp
```

字段约束：

| 字段 | 约束 |
|---|---|
| `id` | 按 domain 独立重编号，并以 domain 作为前缀 |
| `domain` | 三个固定值之一 |
| `content` | 人工确认的非空 profile 文本 |
| `label` | 人工确认的非空显式类别或目标文本 |

输入文件按路径排序，文件内保持原始顺序。三个 domain 在输出中采用确定性
round-robin 交织，不进行下采样、复制或 label 改写。

## 5. 字段映射原则

`src/05_prepare_classification_profile.py` 不设置任何数据集字段默认值。运行时
必须对三个 domain 分别明确提供：

```text
--citation-content-field
--citation-label-field
--movie-content-field
--movie-label-field
--dblp-content-field
--dblp-label-field
```

点号字段路径只能来自：

1. 原始数据说明；
2. `src/07_inspect_raw_sources.py` 输出的真实字段与样本；
3. 人工确认的 profile/query 对应关系。

不得按常见字段名猜测，不得把 evaluation query 的答案自动复制进 profile，
也不得为了统一三个任务而改写 label 语义。

## 6. Same-domain negative sampling

当前阶段不进行 negative sampling，但后续 CDE 必须遵守：

```text
negative.domain == anchor.domain
negative.label in label_pool[anchor.domain]
negative.label != anchor.label
```

label pool 必须按 domain 分开：

```text
label_pool["citation"]
label_pool["movie"]
label_pool["dblp"]
```

禁止建立供 CDE 使用的全局 label pool。例如：

- Citation anchor 不能采样 Movie tag；
- Movie anchor 不能采样 Citation label；
- DBLP anchor 不能采样 Citation/Movie label；
- 相同字面值出现在不同 domain 时，仍属于不同 namespace。

DBLP 的 label 若是标题，可能接近逐样本唯一。虽然形式上可从同 domain 选择
其他标题作为 negative，但其采样策略和有效性必须在真实 label 分布检查后
单独确认，不能照搬有限类别任务。

## 7. Raw source inspection

预期目录：

```text
data/raw/citation/
data/raw/movie/
data/raw/dblp/
```

真实文件到位后首先运行：

```bash
.venv/bin/python src/07_inspect_raw_sources.py
```

脚本只读扫描 JSON/JSONL，分别打印三个 domain 的文件信息和 5 条原始样本，
并生成：

```text
logs/raw_dataset_inspection.json
```

人工必须逐 domain 确认：

- 哪个结构是 profile/history，哪个是 query；
- `content` 的准确字段路径；
- `label` 的准确字段路径与语义；
- ID、用户/论文关联键及官方 split；
- 空值、重复值、label 基数和可能的数据泄漏。

确认之前，不允许运行 profile 构造。

## 8. Mixed profile inspection

字段映射经人工批准、profile 构造完成后，运行：

```bash
.venv/bin/python src/06_inspect_mixed_profile.py
```

必须输出：

- total samples；
- domain count 和 domain distribution；
- domain-namespaced label count；
- label number per domain；
- label frequency per domain；
- content length statistics；
- Citation、Movie、DBLP 各 5 条样本；
- label pool isolation 状态。

## 9. 当前停止点

当前等待真实 Citation、Movie 和 DBLP 数据放入对应 `data/raw/` 目录。完成
raw inspection 和人工字段确认之前，不下载其他数据，不生成 profile，不
构造 CDE/CDI，不生成 embedding，不训练模型。
