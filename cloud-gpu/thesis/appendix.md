## 附录

### 附录 A　数据层字段与统计口径

数据层的每一层单独落盘为 FASTA，训练/验证/测试按同源簇整体划分。测试集四个文件
（正例、弱背景负例、组成匹配负例、挑战诱饵）的 SHA-256 记录在
`v6_eval_stage2_report.json → test_files_sha256` 与
`gate-h-v6-full-20261130/v6_gate_h_report.json → test_file_sha256` 两处，数值一致。
这四个哈希是"所有报告数字都算在同一批序列上"的唯一凭据。

口径约定：

- **正例**：细菌来源的 AMP 记录（DRAMP 台账 `sources` 列全部为 bacterial-only，
  14,577 行中无一例来自非细菌路径）。
- **弱背景负例**：UniProt 细菌胞质片段，非实验验证的失活肽。
- **组成匹配负例**：每条正例的残基重排，同一性上限 0.75（超过则重建），
  与父本正例同折（`split_routing.matched_followed_parent = 8,145`）。
- **挑战诱饵**：与测试正例配对的组成重排序列，父本在训练折的 8,270 条转为训练负例，
  其余 6,302 条计分（训练折 0 条是设计使然）。

### 附录 B　数据层 QA 自检项

`v6_dataset.qa` 中的每一项都必须在建模前为真，否则作业中止。测试集正例 ≥200、
可训练正例 ≥8,000、可训练正例占比 ≥0.60、诱饵簇与正例簇不合并、跨折同源对为 0、
挑战诱饵计分 ≥500。v6 全部通过（`trainable_positive_share = 0.6966`，
`homology_cross_split_pairs = 0`，实测比对 4,940 对，最大同一性为 null 即无一对达标）。

### 附录 C　评测实现的三个边界情况与单元测试

`dualamp_lite.headmetrics` 实现"预算内可达的最高阈值"这一语义，有三个容易写错的边界：
预算小于一个假阳性时不能返回 NaN；负例分数并列可使预算不可达，须报告实际达成的
假阳性率而非假定的 `floor(target × n_neg)`；两个分数之间的切点是合法阈值，
暴力对照实现必须包含中点。

八条测试固定在 `tests/test_headmetrics.py`（8 passed）。三口径口径语义另有三条，
在 `cloud-gpu/jobs/tests/test_v7_eval.py`（3 passed），其中
`test_mixed_threshold_understates_fpr_on_hard_negatives` 是第 3.5.2 节与第 4.5 节
所引模拟断言的可执行形式。

### 附录 D　本章数字的可追溯索引

| 表 | 数据源 |
|---|---|
| 4.1 数据层构成 | `dualamp-v6-r5-20261130-f55/v6_report.json → v6_dataset` |
| 4.2 测试集性能 | 同上 `→ heldout.models`；区间来自 `v6-eval-s3b-20261130-f17/v6_eval_stage2_report.json → models` |
| 4.3 负例池消融 | `v6-eval-s3b-20261130-f17/v6_eval_stage2_report.json → ablation_negative_pool` |
| 4.4 外部验证 | 同上 `→ gate_C_independent` |
| 4.5 三口径 | `v7-train-ab5-20261201-f73/arm_A_v7_arm_A_report.json → models.M3.sensitivity`（f63/f65/f70/f73 四份报告数值完全一致，任取其一均可复核） |
| 4.6 已发表模型对照 | `gate-h-v6-full-20261130/v6_gate_h_report.json`；amPEPpy 见 `V6_RESULTS_2026-11-30.md` §11 |
| 4.7 长度分层 | `v6_report.json → heldout.models.*.auroc_short_le8 / auroc_long_ge21` |
| 4.8 两臂对照 | `v7-train-ab5-20261201-f73/arm_{A,B}_v7_arm_{A,B}_report.json`（两臂 `status = OK`）；早停计数在同目录 `arm_{A,B}_work_logs_train.log`，每臂 45 条 `early stop` 记录 |
| 4.9 配对检验 | `results/v7_arm_paired_stats.json`（生成器 `scripts/arm_paired_stats.py`） |
| 4.10 校准 | `v6_eval_stage2_report.json → models.*.brier / ece / bins` |
| 4.11 一致性 | 同上 `→ consistency` |
| 4.12 表征规模（v8） | `v8-e1-20261202-o2/arm_E1_v8_arm_E1_report.json`、`v8-e2-20261202-eo2/arm_E2_v8_arm_E2_report.json`；35M 同口径基线取 4.5 行的 f73 报告 |
| 4.12 取层配对检验 | `results/v8_e1_vs_e2.json`（生成器 `scripts/v8_arm_compare.py`，2000 次配对 bootstrap，输入为两臂的 `v8_scores_*.csv.gz`） |
| 4.13 残基级融合（v9 M6） | `v9-m6-20261203-out/v9_report.json → arms.M6.result.models.M6`；判定器 `scripts/v9_verdict.py`，协议 `jobs/v9_fusion_protocol.md` |
| 4.13 注意力转储 | 同目录 `arm_M6_v9_attention_M6.npz`（形状 `[24,35,50]`）；汇总量在报告的 `attention_dump` 段 |
| 4.13 配对检验（M6 vs v8 E1/M3） | `results/v9_m6_vs_e1_m3.json`（生成器 `scripts/v8_arm_compare.py` 的 `paired_bootstrap`，2000 次，逐肽对齐） |
| 4.13 等宽对照（M6_CONCAT） | 待 `v9-m6concat-20261203-r3`；**该臂完成前，4.13 不主张注意力优于等宽拼接** |
| 图 4.6 | 由 `scripts/build_thesis_figures.py::fig_v8_scale` 从上述两份报告生成，无手写数值 |

**复核入口。** `scripts/audit_thesis_numbers.py` 把正文引用的每个数字与产生它的报告
JSON 绑在一起（书目路径 + 所属口径 + 允许引用它的章节），任一报告移位或正文漂移即失败。
当前 **24 条全部通过**；`tests/test_thesis_audit.py` 另有 5 条测试保证审计本身可证伪。
这不是装饰：0.4018 曾被当作 `matched_only` 基线引用于四处，正是这类错误的目标。

### 附录 E　复现路径

```
# 数据层 + 训练（Kaggle T4，约 3 小时/臂）
python cloud-gpu/jobs/v7_train.py                 # 驱动，读 v7_protocol.json
python cloud-gpu/jobs/v7_arm_run.py               # 单臂：build → features → train → 三口径评测

# 论文图表与文档
python cloud-gpu/scripts/build_thesis_figures.py --out cloud-gpu/figures
python cloud-gpu/scripts/arm_paired_stats.py
python cloud-gpu/scripts/build_thesis_docx.py --out <...>.docx
```

`fig6`（选优轨迹）需要 per-epoch history，v7 未持久化，故缺失；若要补齐，
须在 `v7_arm_run.py` 的 `meta_train_summary.json` 里保留 `history` 字段后重跑一次训练。
本文选择不为此再耗一次 GPU 额度，因为该图只影响叙述的直观性，不影响任何结论。
