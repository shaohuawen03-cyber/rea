# 交付索引（v7.1，2026-12-02）

论文的科学内容已完整。本文件是"东西都在哪"的索引，不是结果汇总——
结果见 `THESIS_VERDICT_2026-12-02.md`，方法见各章。

## 论文

| 项 | 位置 |
|---|---|
| DOCX（Google Docs 版） | https://docs.google.com/document/d/10Nr4HcsN88tlXrAaVBHe6UImDahXKbtgpi4YutVVWqw/edit |
| DOCX 源文件 | `cloud-gpu/DualAMP_硕士论文_2026-12-02.docx`（283 KB，含 5 图 18 表） |
| 生成脚本 | `cloud-gpu/scripts/build_thesis_docx.py` |
| 正文 | `cloud-gpu/thesis/ch1_intro.md` … `ch6_conclusion.md`、`refs.md`、`appendix.md` |
| Git tag | `v7.1-thesis-draft`（commit `5cc3661`，标签为首次成稿；后续提交均在本分支上） |

DOCX 由 Markdown 逐段渲染生成，正文是唯一可复核的源文件；改内容改 Markdown，
然后 `python cloud-gpu/scripts/build_thesis_docx.py --out ...` 重出。

## 结果与判定

| 项 | 位置 |
|---|---|
| 硕士门限总判定（8/10 通过） | `cloud-gpu/THESIS_VERDICT_2026-12-02.md` |
| v7 两臂结果与负结果归因 | `cloud-gpu/V7_RESULTS_2026-12-02.md` |
| v7 原始落地物 | `cloud-gpu/results/v7-train-ab5-20261201-f65/` |
| 两臂配对检验 | `cloud-gpu/results/v7_arm_paired_stats.json`（生成器 `scripts/arm_paired_stats.py`） |
| v6 主结果 | `cloud-gpu/results/dualamp-v6-r5-20261130-f55/v6_report.json` |
| 校准 / 消融 / gate C | `cloud-gpu/results/v6-eval-s3b-20261130-f17/v6_eval_stage2_report.json` |
| gate H（macrel） | `cloud-gpu/results/gate-h-v6-full-20261130/v6_gate_h_report.json` |
| 图（5/6） | `cloud-gpu/figures/`；fig6 因 per-epoch history 未持久化而缺 |

## 权重与发布

| 项 | 位置 |
|---|---|
| 权重（9 个 .pt + scaler） | https://github.com/shaohuawen03-cyber/rea/releases/tag/v6.1-r5-20261130 |
| 结果文档 release | https://github.com/shaohuawen03-cyber/rea/releases/tag/v6.2-results-20261201 |
| 上一版 DOCX（v6 报告，保留不动） | https://docs.google.com/document/d/1i0gUDafCrHdyqxOOGMqnV-_fpnyGrtKzWEEqNWNWusE/edit |

## 本轮修掉的三处错误

写作过程中对着 JSON 复核，发现三处此前的表述不成立，已全部改正并记录：

1. **参数量写成了文件字节数。** M2 = 494,401 参数（checkpoint 1,988,851 B），
   M3 = 505,031（2,033,511 B）。"2.03M 参数"实际是 2,033,511 **字节**。
   影响 5 个文件，含门限判定文档。
2. **1.70% 是模拟值，不是实测值。** v6/v7 都没有持久化逐序列得分。
   正文已改为"模拟"并补上不依赖假设的实测佐证（三口径 0.4072 vs 0.3746）。
3. **"换负例的影响是换模型的五倍以上"过度。** 实际 4.9–6.5 倍，已改为"约 5 倍"。

## 仍需人工的一件事

**第 4.9 节写明了臂间测试集差异缺少逐序列配对检验**，原因是 v7 只存了聚合指标。
替代证据是 15 个 (seed, fold) 单元的配对检验与 Wilson 区间。若答辩时被追问，
这一缺口是已知的、写在正文里的，不是遗漏。
