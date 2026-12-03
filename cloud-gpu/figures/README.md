# 论文图（`build_thesis_figures.py` 生成）

| 文件 | 论点 | 数据源 |
|---|---|---|
| `fig1_roc_head.pdf` | 1% FPR 处三模型只差 0.07，且全部远低于 70% 门限 | `v6-eval-s2j-20261130-f7` 的 operating_points |
| `fig2_ablation.pdf` | 只换负例池，AUROC 掉 0.146–0.194 | `v6-eval-s3b-20261130-f17` 的 ablation_negative_pool |
| `fig3_calibration.pdf` | M3 的 Brier / ECE | `v6-eval-stage2-report.json` → models.M3 |
| `fig4_length.pdf` | ≤8 aa 分层 AUROC 低于 0.85 门限 | `v6_report.json` → heldout.models.*.auroc_short_le8 |
| `fig5_negpool.pdf` | 独立负例池的排除漏斗 | gate C 的 independent_negatives_summary |
| `fig6_selection.pdf` | v7：两种选优指标挑中不同 epoch 的次数 | v7 arm B 报告；**逐 epoch 历史未持久化，该图跳过**（第 4.8 节已说明） |
| `fig7_v8_scale.pdf` | v8：18 倍参数在三个口径上各买到多少，三个模型各有 35M 与两个 650M 柱并列 | `v8-e1-20261202-o2`、`v8-e2-20261202-eo2` 的 `arm_*_report.json`；35M 柱取 v7 arm A（f73）的 `models.*.sensitivity` 与 `auroc` |
| `fig8_v9_fusion.pdf` | v9：三种融合设计（普通头 / 等宽拼接 / 注意力）在严格口径上落在同一个数上；右栏为三个配对差的 95% CI，全部跨零 | `v9-m6-20261203-out`、`v9-m6concat-20261203-r3-out`、`v8-c1b-20261203-out2` 的报告，配对来自 `results/v9_final_paired.json` |

**每个数字都从 JSON 读，脚本里没有手写数值。** 数据源缺失时图会跳过并在 stdout 说明，
不会画一张空图冒充结果（fig3 若 per-bin 可靠性表未持久化，会在图内标注这一点）。

```
python cloud-gpu/scripts/build_thesis_figures.py --out cloud-gpu/figures
```
