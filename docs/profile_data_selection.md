# Profile Data 选型与接入说明

## 1. 当前阶段与边界

当前阶段的唯一目标是确定可追溯、可解释的 profile dataset 来源，并在人工
确认原始字段后，将其接入统一 profile schema。

本阶段：

- 不下载数据；
- 不自动猜测 `content` 或 `label`；
- 不构造 CDE/CDI triplet；
- 不生成 embedding；
- 不实现或运行模型训练；
- 不执行 MIPS evaluation。

数据来源、版本、原始字段语义以及 profile/query 划分完成人工确认之前，
不得进入后续阶段。

## 2. RoCR 论文中的 profile data

论文：
[Robust Implementation of Retrieval-Augmented Generation on Edge-based Computing-in-Memory Architectures](https://arxiv.org/abs/2405.04700)

RoCR 将 profile data 描述为用户与 LLM 交互过程中形成、包含用户偏好信息的
文档集合。RAG 检索器把每个 profile document 转换成 document embedding；
收到用户 query 后，再通过 MIPS 找到与 query 相关的 profile document。

Section 3.3 说明 profile data 存在两种情况：

1. 文本内容带有显式标签，标签表示用户对该内容的偏好响应；
2. 只有包含用户相关信息的文本陈述，没有显式偏好标签。

因此，候选 evaluation dataset 不能因为“有文本和答案”就直接视为 profile
data。还必须确认：

- 哪一部分是 profile/history，哪一部分是 query；
- profile 是否与对应 query 或用户正确关联；
- 字段是否真的表达论文所需的用户历史或偏好信息；
- evaluation target 是否可以合法地作为 profile label，而不是造成测试泄漏。

## 3. Explicit 与 Implicit profile

### 3.1 Explicit profile

论文 Section 3.3.1 中，每条显式 profile 包含：

```text
(content, label)
```

- `content`：profile document 的文本内容；
- `label`：与该文本对应的显式标签或偏好响应。

只有在原始数据文档或 schema 能明确证明某字段是对应标签时，才映射为
`label`。不得根据字段名、取值形式或任务类型自行推断。

### 3.2 Implicit profile

论文 Section 3.3.2 中，每条隐式 profile 只包含：

```text
(content)
```

它是一段含有用户相关信息的陈述，但不存在显式偏好标签。统一 JSON 记录中
应完全省略 `label` 键，而不是写成 `null` 或空字符串。

### 3.3 当前划分规则

`src/03_split_explicit_implicit.py` 只按字段存在性划分：

- 存在 `label` 键：explicit；
- 不存在 `label` 键：implicit。

该脚本不解释 label、不修复空值，也不会依据文本内容推断类别。若
`label` 存在但为 `null`、空字符串或类型错误，它仍先进入 explicit，再由
`src/04_check_processed_profile.py` 报告异常，交给人工处理。

## 4. 当前统一数据格式

`data/profile/raw_profile.json` 必须是 JSON 数组。

### 4.1 Explicit record

```json
{
  "id": "source-traceable-id",
  "domain": "movie",
  "content": "profile document text",
  "label": "explicit label"
}
```

### 4.2 Implicit record

```json
{
  "id": "source-traceable-id",
  "domain": "news",
  "content": "profile document text"
}
```

### 4.3 字段约束

| 字段 | 约束 | 说明 |
|---|---|---|
| `id` | 非空字符串 | 与 `domain` 组合后唯一，并可回溯原始记录 |
| `domain` | 固定枚举 | `movie`、`citation`、`product`、`news`、`dblp` |
| `content` | 非空字符串 | 保留 profile document 的语义，不在接入阶段改写 |
| `label` | explicit 必需；implicit 不存在 | 只接受来源中语义已经确认的显式标签 |

接入阶段只允许做明确的字段投影和最小字符串边界清理。文本归一化、异常
删除等操作必须在后续独立阶段实施，并保存变更统计。

## 5. Candidate dataset 字段检查

论文 Section 4.1.1 使用以下五个 evaluation datasets。下表列出下载后必须
检查的字段类型，不代表已经确定了真实字段名或最终映射。

| domain | Candidate dataset | 下载后必须检查的字段 |
|---|---|---|
| `movie` | Movie Tagging | movie/sample ID、用户或 profile/history ID、movie description/text、tag/label、query/profile 标记、数据 split |
| `citation` | Citation Identification | paper ID、paper title、详细内容/abstract、候选 references、正确 reference 标记、用户或 profile/history 关联字段、query/profile 标记 |
| `product` | Product Rating | review/sample ID、user ID、product ID、review/content、rating/label、profile/history 容器、query/profile 标记、数据 split |
| `news` | News Headline Generation | article ID、abstract/body/content、headline/title、profile/history 关联字段、query/profile 标记、数据 split |
| `dblp` | DBLP-Citation-network V14 | paper ID、title、abstract/content、citation edges/引用关系、作者或 profile 关联字段、query/profile 标记、数据 split |

对每个候选数据集，还必须回答：

1. 数据文件中 profile/history 位于哪个层级？
2. 一条 profile document 的稳定 ID 是什么？
3. `content` 是单个字段，还是由多个已定义字段拼接？
4. 是否有文档明确指定的 `label`？其语义和取值范围是什么？
5. label 是 profile 自身属性，还是只属于 evaluation query？
6. query 与 profile 如何关联：user ID、history ID、paper ID，还是其他键？
7. 官方 train/dev/test split 如何保存，是否存在跨 split 泄漏？
8. 缺失值、空文本、重复记录和一对多标签如何表示？
9. 文本编码、语言、长度和数据规模分别是什么？
10. 数据版本、下载地址、许可和引用信息是什么？

## 6. 数据来源确认门槛

某个 candidate dataset 只有同时满足以下条件，才能进入
`data/raw/`：

- 来源页面、版本、许可和校验信息已记录；
- 官方数据说明或代码能够证明 profile/query 的语义；
- `id`、`content` 以及可选 `label` 的原始字段路径已人工确认；
- label 不依赖猜测，也不会把 evaluation query 的答案泄漏到 profile；
- profile 与用户/query 的关联规则可以复述并复查；
- 预期输出能够满足统一 schema；
- 人工同意使用该来源。

如果候选数据只提供普通 task examples，却无法恢复论文所说的 profile/history
结构，则不能为了跑通流程而自行合成 profile。应先查找论文引用的数据版本、
作者代码或向作者确认。

## 7. 确认来源后的执行顺序

```text
人工确认数据来源、版本和许可
            ↓
下载到 data/raw/（需要单独指令）
            ↓
02_inspect_raw_dataset.py（只读）
            ↓
人工确认原始 content / label / profile-query 字段
            ↓
00_prepare_profile.py
            ↓
raw_profile.json
            ↓
03_split_explicit_implicit.py
            ↓
explicit_profile.json + implicit_profile.json
            ↓
04_check_processed_profile.py
            ↓
profile_check_report.json
            ↓
人工确认
```

当前停在第一步：等待人工确定 profile dataset 来源。
