# RoCR Reproduction

当前阶段只建立 **profile data 接口与检查流程**。项目不会自动下载数据，
也尚未实现 CDE、CDI、embedding、训练或 MIPS。

## 当前数据策略

当前 active strategy 已收敛为 domain-aware 的 Citation + Movie + DBLP
profile。Citation 和 Movie 是 classification tasks；DBLP 在论文中属于 text
generation task，因此必须单独检查其目标文本 label 的语义与分布。论文中的
其他 evaluation datasets 仍作为研究背景，但本轮不接入。

详细决策、domain label 隔离规则及 mixed profile 接口见：
[Citation + Movie + DBLP Profile Dataset Strategy](docs/profile_dataset_strategy.md)。

## 论文依据

RoCR 论文 Section 3.3 将 profile data 区分为两种情况：

- 显式标签数据：每条数据包含文本内容 `content` 及其对应标签 `label`；
- 隐式标签数据：仅包含用户相关陈述，没有显式标签。

本阶段的实验目标仅限于建立和检查 profile dataset：显式样本采用
`(content, label)`，隐式样本采用 `(content)`。
论文 Section 4.1.1 使用五个 evaluation datasets，并说明每个数据集都包含
query data 和 profile data；这里先将它们登记为候选 profile 来源，不把
evaluation query 自动混入 profile。

论文原文：
[Robust Implementation of Retrieval-Augmented Generation on Edge-based Computing-in-Memory Architectures](https://arxiv.org/abs/2405.04700)

## 论文中的候选数据来源（非当前全部接入范围）

| domain | 论文中的数据集/任务 | 当前状态 |
|---|---|---|
| `movie` | Movie Tagging | 未下载，字段映射待核对 |
| `citation` | Citation Identification | 未下载，字段映射待核对 |
| `product` | Product Rating | 未下载，字段映射待核对 |
| `news` | News Headline Generation | 未下载，字段映射待核对 |
| `dblp` | DBLP-Citation-network V14 | 未下载，字段映射待核对 |

原始数据后续统一放入 `data/raw/`。任何下载都必须在确认具体来源、版本、
许可和 profile/query 划分后另行执行。

## 统一字段定义

`data/profile/raw_profile.json` 的根节点是 JSON 数组。显式样本采用：

```json
{
  "id": "数据域内可追溯的样本标识",
  "domain": "movie | citation | product | news | dblp",
  "content": "作为 profile document 的文本内容",
  "label": "与 content 对应的显式标签或目标文本"
}
```

- `id`：字符串；与 `domain` 组合后应唯一，并能回溯到原始样本。
- `domain`：五个受支持的数据域之一。
- `content`：非空字符串；暂不在本阶段做深度规范化。
- `label`：非空字符串；分类任务可为类别/评分，生成任务可为目标标题。

隐式样本使用相同的 `id`、`domain`、`content` 字段，但完全不包含 `label`
键。`label: null` 或 `label: ""` 仍被视为“label 字段存在”，会被划入
explicit，随后由检查脚本报告为空；划分脚本不会推断或修复其含义。

## 转换规则与审计边界

目前不能在看到真实数据 schema 之前猜测各数据集的字段名或 profile/query
划分。因此 `src/00_prepare_profile.py` 要求调用者为每个 domain 显式提供：

1. 本地 JSON 或 JSONL 文件；
2. 原始 `id` 字段路径；
3. 原始 `content` 字段路径；
4. 若源数据有显式标签，提供原始 `label` 字段路径；隐式数据则省略。

字段路径支持点号形式（例如 `profile.movie_id`）。脚本只做字段投影、去除
字符串首尾空白、schema 校验、JSON 写出和统计，不执行 label 推断，不构造
CDE/CDI，也不会发起网络请求。

示例接口（仅展示用法，不代表任何候选数据集的真实字段）：

```bash
python src/00_prepare_profile.py \
  --source movie=data/raw/example.jsonl \
  --id-field movie=sample_id \
  --content-field movie=text \
  --label-field movie=target
```

默认输出 `data/profile/raw_profile.json`，并打印：

- total samples
- domain distribution
- label number
- label frequency
- 至少 5 条 sample preview

## 当前严格流程

```text
data/raw/ 中的原始 dataset
              ↓
07_inspect_raw_sources.py（Citation + Movie + DBLP 只读联合检查）
              ↓ 人工确认 content / label 映射
05_prepare_classification_profile.py
              ↓
data/profile/raw_profile.json
              ↓
03_split_explicit_implicit.py
              ↓
explicit_profile.json + implicit_profile.json
              ↓
04_check_processed_profile.py
              ↓
logs/profile_check_report.json
              ↓
人工确认后，才允许进入 CDE/CDI 阶段
```

### 1. Raw dataset inspection

Citation、Movie 与 DBLP 文件放入各自目录后：

```bash
data/raw/citation/
data/raw/movie/
data/raw/dblp/
```

运行联合只读检查：

```bash
python src/07_inspect_raw_sources.py
```

脚本递归识别 `.json` 和 `.jsonl`，逐文件输出路径、大小、样本数、JSON
根节点类型、顶层字段及样本字段类型，并分别展示 Citation、Movie 与 DBLP
各 5 条未经转换的原始样本。机器可读报告写入：

```text
logs/raw_dataset_inspection.json
```

若任一目录不存在 JSON/JSONL，检查会失败且不会写出新的成功报告。人工必须
根据原始样本确认 `content`、`label` 和 profile/query 语义；确认之前禁止
修改 `05_prepare_classification_profile.py` 的字段映射或运行 profile 构造。

通用的单文件检查器 `02_inspect_raw_dataset.py` 仍保留用于辅助查看，但当前
Citation + Movie + DBLP 正式检查入口是 `07_inspect_raw_sources.py`。

### 1.1 Raw profile candidate analysis

完成文件级检查后运行：

```bash
.venv/bin/python src/08_analyze_raw_profile_candidates.py
```

该脚本只读统计 Citation、Movie 和 DBLP 的文件结构、样本数、原始字段与
类型，并使用固定随机 seed 为每个数据集保留 5 条完整原始样本。结果写入：

```text
logs/raw_profile_candidate_analysis.json
```

`candidate_content_fields` 与 `candidate_label_fields` 仅按字段名称关键词匹配，
不代表字段语义已经确认，也不会自动配置 profile 构造脚本。报告的
`semantic_decision` 必须保持 `not_made`，直到人工判断数据是否适合作为
RoCR training profile data。

**raw dataset analysis completed, profile mapping pending**

现有 raw analysis 完成后，运行以下脚本生成仅供人工确认的字段候选报告：

```bash
.venv/bin/python src/09_profile_mapping_design.py
```

输出为 `logs/profile_mapping_candidate.json`。该报告整理 Citation 的
query/profile/output 不确定点、Movie 的多标签问题，以及 DBLP 的字段证据和
风险，但所有 `mapping_decision` 均保持 `null`。脚本不会读取 raw dataset，
不会生成 profile data，也不会自动设置 `05_prepare_classification_profile.py`
的字段映射。

### 2. 构建 raw profile

确认真实字段后，使用上一节所述的显式字段映射运行
`00_prepare_profile.py`。脚本不会自动猜测字段或 label 含义。

### 3. 按字段存在性划分

```bash
python src/03_split_explicit_implicit.py
```

划分规则只有一条：

- 存在 `label` 键 → `data/profile/explicit_profile.json`
- 不存在 `label` 键 → `data/profile/implicit_profile.json`

脚本输出 explicit/implicit 数量、唯一 label 数量、domain 数量，以及两类
各 10 条样本。它不解释、补全或改写 label。

### 4. 检查处理结果

```bash
python src/04_check_processed_profile.py
```

检查内容包括字段完整性、空 content、explicit 中的空 label、重复 content、
label 频率及 content 字符长度统计。完整机器可读报告写到
`logs/profile_check_report.json`。

重复 content 会作为人工复核项报告，不会被自动删除。必需字段缺失或字段
为空会令检查状态变成 `failed`，且脚本返回非零退出码。

## 阶段边界

当前不生成 CDE/CDI triplet，不生成 embedding，不训练模型，也不执行
MIPS。只有 `profile_check_report.json` 通过并完成人工确认后，才进入下一
阶段。
