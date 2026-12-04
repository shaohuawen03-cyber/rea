# DualAMP：一个能区分"读组成"与"读排列"的抗菌肽评测协议

## 中文摘要

抗菌肽（AMP）的计算预测器普遍报告 0.90 以上的 AUROC，但这些数字大多建立在随机背景
负例之上。当负例换成与正例氨基酸组成相同、仅残基顺序不同的重排序列时，性能显著下降，
说明相当一部分预测能力来自对氨基酸组成的识别，而非对活性相关序列模式的识别。
本论文不试图提出一个更强的预测器，而是提出一套能区分这两种能力的评测协议，并用它
系统性地检验现有实践中被忽视的三个问题。

第一，**负例构造对结论的影响大于模型结构**。固定同一批模型权重、只替换负例池，
AUROC 从 0.9588–0.9677（弱背景负例）降至 0.7648–0.8212（组成匹配负例），
差值 0.1465–0.1940。这一差额即是"模型原本依赖组成捷径"的量化度量。

第二，**单一假阳性率口径会掩盖真实的假阳性率**。常用做法是在混合负例池上取 99 分位
作为 1% 假阳性率的阈值，但弱背景负例的分数分布显著偏低，会占据该分位数。用真实负例池
规模校准的模拟显示：由混合池得出的阈值施加于组成匹配负例时，实际假阳性率约为 1.70%，
而非所声称的 1%。v7 的三口径实测从另一侧支持这一点——同一批权重在混合口径下灵敏度
为 0.4072，在仅以组成匹配负例为分母的口径下为 0.3746，两者都声称 1% 假阳性率。
本文因此提出并强制实施三口径（mixed / matched_only / weak_only）并列报告规范。

第三，**负例长度构成一个普遍存在的混淆变量**。以已发表模型 amPEPpy 为例，其官方负例
中位长度为 159 个残基，而本文测试序列全部不超过 50 个残基；其打分与序列长度的
Spearman 相关系数在本文正例上达 0.463，说明模型主要在识别"长序列为非抗菌肽"。
仅将负例切分为与正例相同的长度分布、算法一行不改，AUROC 即变化 0.28–0.40。
这一结论同样适用于本文自身的模型，因此本文对每个性能数字都附以负例构造与长度分布的
完整说明。

在外部队列验证上，本文构建了与训练池**物种层面完全不相交**的独立负例池
（117,172 个 UniProt 蛋白经物种排除 94,435 个，最终取 6,000 条片段，覆盖 298 个物种，
与训练负例字面重叠为 0），在该池上主模型外部 AUROC 为 0.9907（95% CI [0.9893, 0.9922]）。

在上述框架下，本文进一步追问：1% 假阳性率下约 0.40 的灵敏度，究竟是可修的方法问题，
还是能力边界？为此执行了四组预注册对照实验，逐项排除并**如实报告未通过的项**：
换 checkpoint 选优指标无效（Δ = −0.0054）；把冻结表征从 35M 换成 650M（18 倍参数）
只换来 `matched_only` 灵敏度 +0.0073（0.3746 → 0.3819），门限 0.55 仍未通过；
取层从末层换到第 24 层反而更低（配对差 +0.0321，95% CI 不跨零）。
因此本文明确声明：**在冻结表征与当前负例难度下，该边界不随头部容量、选优规则、
表征规模、取层或残基级融合方式而移动**。第五项由 v9 实验检验，并配有等宽拼接对照臂：
注意力相对等宽拼接的增量是 **−0.0002（95% CI [−0.0187, +0.0138]，p = 0.911）**，
即该机制在本任务上是冗余的。**第六项由 v10 检验**：把最根本的前提也换掉——在 35M
主干的 q_proj/v_proj 上挂 rank-8 LoRA（可训参数占比 0.55%，预训练权重冻结），
严格口径为 **0.3669**，与同表征但主干冻结的 C1 配对差 **−0.0077（95% CI
[−0.0251, +0.0047]，p = 0.226，8,845 条共有肽段）**，跨零。至此**主干是否被冻住
也不再解释这个边界**，排除链闭合为六环。仍未检验的是**全量微调**
（LoRA 的低秩约束本身可能限制适应能力）——这是本文结论射程的明确终点，
本文不对其后果作任何断言。

本文的主要贡献不在于绝对性能，而在于提供了一套可复核的评测框架，使"模型是否真的在读
序列"成为一个可度量、可比较的问题。

**关键词**：抗菌肽；负例构造；捷径学习；评测协议；假阳性率；预训练语言模型

---

## Abstract

Computational predictors of antimicrobial peptides (AMPs) routinely report AUROC above
0.90, but most of these numbers rest on randomly drawn background negatives. Replace the
negatives with sequences of identical amino-acid composition and different residue order,
and performance drops sharply — evidence that a substantial part of the apparent skill is
composition recognition rather than detection of activity-associated sequence patterns.
This thesis does not propose a stronger predictor. It proposes an evaluation protocol that
can separate the two, and uses it to examine three issues that current practice leaves
unexamined.

First, **how the negatives are built matters more than the architecture**. Holding the
model weights fixed and swapping only the negative pool moves AUROC from 0.9588–0.9677
(weak background) to 0.7648–0.8212 (composition-matched), a difference of 0.1465–0.1940.
That difference is a direct measurement of the composition shortcut.

Second, **a single false-positive-rate denominator conceals the real false-positive rate**.
The common practice of taking the 99th percentile of a mixed negative pool as the 1% FPR
threshold is undermined by the weak-background layer, whose scores are low enough to occupy
that percentile. A simulation calibrated to the real pool sizes puts the mixture's threshold
at about 1.70% FPR on the composition-matched negatives while it is labelled 1%, and the v7
measurement corroborates this from the other side: the same weights score 0.4072 under the
mixed denominator but 0.3746 when the denominator is the composition-matched pool alone,
although both are called "1% FPR". The thesis therefore enforces reporting three
denominators (mixed / matched\_only / weak\_only).

Third, **negative length is a widespread confounder**. The published model amPEPpy has
official negatives with a median length of 159 residues, while every sequence here is at
most 50; its score correlates with length at Spearman 0.463 on our positives, indicating it
mostly learns "long means non-AMP". Reslicing only the negatives to the positive length
distribution, with no change to the algorithm, moves AUROC by 0.28–0.40. This applies to
our own models as well, which is why every number is reported with its negative
construction and length distribution.

For external validation, an independent negative pool was constructed to be **species-disjoint**
from the training pool: of 117,172 UniProt proteins, 94,435 were excluded for species
overlap, yielding 6,000 fragments across 298 species with zero literal overlap with the
training negatives. On that pool the main model reaches external AUROC 0.9907
(95% CI [0.9893, 0.9922]).

The protocol then asks what a sensitivity of about 0.40 at 1% FPR actually is: a fixable
methodological problem or a capability boundary. Four pre-registered controls were run, and
the failures are reported as failures — changing the checkpoint-selection statistic does
nothing (Δ = −0.0054); replacing the frozen 35M representation with a 650M one (18× the
parameters) moves the strict-denominator sensitivity by +0.0073 (0.3746 → 0.3819) and still
misses the 0.55 gate; selecting layer 24 instead of the last layer is worse (paired
difference +0.0321, CI excluding zero). The thesis therefore states its range explicitly:
**with these negatives, the boundary does not move with head capacity, selection rule,
representation size, layer, or the residue-level fusion.** The fusion was tested with a
same-width concatenation twin, and the attention mechanism contributes -0.0002
(95% CI [-0.0187, +0.0138], p = 0.911): the interval is narrow enough to rule out the
pre-registered 0.03 effect, so attention is redundant here rather than merely undetected.

The sixth control removes the assumption the previous five shared. With rank-8 LoRA on the
35M backbone's q\_proj and v\_proj — 24 projections, 0.55% of the backbone trainable, the
pre-trained weights still frozen and verified bit-identical after training — the strict
sensitivity is **0.3669** against a gate of 0.55. Paired against the otherwise identical
frozen-backbone arm, the difference is **-0.0077 (95% CI [-0.0251, +0.0047], p = 0.226,
8,845 shared peptides)**: it crosses zero. **A frozen backbone is therefore not what holds
the number down either.** What remains untested is full fine-tuning, and on that the thesis
makes no claim — the low-rank constraint may itself limit adaptation.

The contribution is not absolute performance. It is a re-derivable evaluation framework
that makes "is the model actually reading sequence?" a measurable and comparable question.

**Keywords**: antimicrobial peptides; negative-set design; shortcut learning; evaluation
protocol; false-positive rate; protein language models

---

## 第 1 章 绪论

### 1.1 研究背景

抗生素耐药性已成为全球公共卫生的主要威胁之一。抗菌肽（antimicrobial peptides, AMP）
因其作用机制多样、不易诱导耐药，被视为传统小分子抗生素的重要补充。然而，从天然或
合成肽库中筛选具有抗菌活性的候选分子，湿实验成本高、通量有限。计算方法的价值在于
**作为前置过滤器**：在合成与测试之前，把候选库从数十万条压缩到数十条。

这一应用场景决定了对预测器的要求。在筛选场景中，研究者从一个大候选库中取排名最高的
若干条去合成与测试；此时**假阳性直接转化为失败的湿实验成本**，而假阴性只意味着
"少找到几条"。因此，低假阳性率（false positive rate, FPR）下的灵敏度，
比整体 AUROC 更贴近真实需求。

### 1.2 问题的提出

然而，文献中 AMP 预测器的评估普遍以整体 AUROC 为主指标，而 AUROC 在整个 ROC 曲线上
积分，被曲线中段的易分部分主导。一个在 1% FPR 处几乎无判别力的模型，仍可能因为在中高
FPR 区间表现良好而得到 0.90 以上的 AUROC。

更根本的问题在负例。绝大多数工作使用随机抽取的蛋白片段作为负例。这类负例在氨基酸
组成上与 AMP 差异明显——AMP 通常富含阳离子与疏水残基，而随机胞质片段不然。因此一个
仅学会了"这条序列富含赖氨酸和精氨酸"的模型，就能在随机负例上取得很高的 AUROC，
而它对"这些残基以什么顺序排列才具有活性"一无所知。

BATTLE-AMP 基准（*Briefings in Bioinformatics*, 2026）对 10 个模型家族的 21 个变体
做了系统评测，结论是：当负例替换为与正例组成相同的重排序列（synthetic shuffled）时，
多数分类器的假阳性率超过 78%，且几乎无法区分活性肽与其重排版本。
该文进一步指出，用定量 MIC 数据训练的模型全面优于用二元 AMP/非 AMP 标签训练的模型。

这一结论对本文的定位有决定性影响：**在一个基准本身不可比的领域里，追求"更强的预测器"
既难以验证，也缺乏说服力。** 更有价值的问题是：如何构造一个能暴露上述问题的评测协议。

### 1.3 研究内容

本论文围绕一个核心问题展开：**给定一个 AMP 预测器，如何判断它是在读序列，还是在读组成？**

为此，本文完成以下工作：

1. **构建双层负例数据层。** 弱背景负例（UniProt 细菌胞质片段）与组成匹配负例
   （与正例组成相同的残基重排）分层存放、分层报告，绝不混合进同一个头条数字。
   同时以 edlib 全局比对在 90% 同一性下做单链接聚类，保证同源簇不跨训练/验证/测试折。

2. **提出三口径假阳性率报告规范。** 分别以混合负例池、仅组成匹配负例、仅弱背景负例
   定义假阳性率，三者并列报告。用真实池规模校准的模拟给出：由混合池得出的 1% 阈值，
   在组成匹配负例上实际运行于约 1.70%；v7 的三口径实测（0.4072 / 0.3746 / 0.5566）
   从另一侧确认了该口径差异的量级。

3. **量化负例设计的价值。** 固定模型权重、只替换负例池，测得的 AUROC 差值
   （0.1465–0.1940）即为组成捷径的贡献。

4. **构建物种不相交的独立负例池并完成外部验证。** 排除 94,435 个与训练池物种重叠的
   蛋白，最终取 6,000 条独立片段，外部 AUROC 0.9907。

5. **指出并量化负例长度的混淆效应。** 以已发表模型为例，仅改负例长度分布即导致
   0.28–0.40 的 AUROC 变动，并说明该效应同样适用于本文模型。

6. **用四组预注册对照实验逐项排除"灵敏度低是因为没调好"这一解释，并如实报告
   未通过的门限。** 依次检验 checkpoint 选优规则（v7）、表征规模与取层（v8）、
   残基级融合方式（v9，带等宽度拼接对照臂）、主干可训练性（v10，LoRA）。
   四组全部为负结果：门限 B（0.55）在六条替代路径下均未通过，最好的严格口径
   数字仍是 0.3819。排除链与仍未检验的一项（全量微调）都写在正文里，
   不用"接近达标"这类措辞。

### 1.4 论文贡献的边界

必须明确本文**不主张**什么：

- 不主张本文模型优于任何已发表模型。BATTLE-AMP 已表明，在负例构造、测试集、
  长度分布均不同的条件下，跨论文的模型比较不具有解释力。
- 不主张解决了 AMP 预测问题。1% FPR 下的灵敏度仍显著低于理想水平（第四章），
  本文如实报告并在第五章分析原因。
- 不主张负例构造问题已有定论。本文提供的是一个可复核的度量框架，而非最终答案。

本文主张的是：**上述三个问题在现有实践中普遍存在、可被量化，且量化结果会改变对
已发表性能数字的解读。** 这一贡献独立于本文模型的绝对性能而成立。
