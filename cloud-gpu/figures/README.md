# 论文图（`build_thesis_figures.py` 生成）

| 文件 | 论点 | 数据源 |
|---|---|---|
| `fig1_roc_head.pdf` | 1% FPR 处三模型只差 0.07，且全部远低于 70% 门限 | `v6-eval-s2j-20261130-f7` 的 operating_points |
| `fig2_ablation.pdf` | 只换负例池，AUROC 掉 0.146–0.194 | `v6-eval-s3b-20261130-f17` 的 ablation_negative_pool |
| `fig3_calibration.pdf` | M3 的 Brier / ECE | `v6-eval-stage2-report.json` → models.M3 |
| `fig4_length.pdf` | ≤8 aa 分层 AUROC 低于 0.85 门限 | `v6_report.json` → heldout.models.*.auroc_short_le8 |
| `fig5_negpool.pdf` | 独立负例池的排除漏斗 | gate C 的 independent_negatives_summary |
| `fig6_selection.pdf` | v7：两种选优指标挑中不同 epoch 的次数 | v7 arm B 报告（待 v7 出数） |

**每个数字都从 JSON 读，脚本里没有手写数值。** 数据源缺失时图会跳过并在 stdout 说明，
不会画一张空图冒充结果（fig3 若 per-bin 可靠性表未持久化，会在图内标注这一点）。

```
python cloud-gpu/scripts/build_thesis_figures.py --out cloud-gpu/figures
```
