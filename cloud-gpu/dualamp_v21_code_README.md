# DualAMP v2.1 训练代码包

对应 GitHub Release：**`dualamp-v2.1-weights-15-files-20261228`**（2026-12-28 重新发布版）
（https://github.com/shaohuawen03-cyber/rea/releases/tag/dualamp-v2.1-weights-15-files-20261228 ，15 个权重 = M1/M2/M3 × seeds 1–5）
原始版：`dualamp-v2.1-weights-15-files-20261126`（内容逐字节一致，保留不删）

## 口径与出处（与 release 页面一致）

- 阳性集：`positive_core_v2_1_dramp`（DRAMP 3.0 回填后的冻结阳性集，14,577 阳性 + 14,572 组成诱饵）
- 阳性 FASTA SHA256：`9ca0d4076f6d61c16ad31b920afc9029ae463d3df3510049c9b6ac4366a8e40c`
- 训练 commit：`36c8bd3bdd78338a6bfc20278326863e8108887c`
- 上游框架 leanrea commit：`f610dc00b1aec3ab948a5b77574af0e644259a13`
- 编码器：fair-esm `esm2_t12_35M_UR50D` layer 12（480-d）
- 模型：M1（123,393 参数）/ M2（494,401）/ M3（505,031，消融臂）；5 fold，60 ep 上限早停
- 测试 AUROC（internal_test，n=2033，n_pos=352）：M1 0.9832 / M2 0.9889 / M3 0.9893
- 档位：**V2_1_EXPLORATORY**（组成挑战未通过，不可入论文；阈值内嵌于每个 .pt）

## 文件清单

| 文件 | 作用 |
| --- | --- |
| `dualamp_v2_1_train.py` | **主训练脚本**。驱动 leanrea V4 管线，三源清单（细菌 AMP 阳性 + UniProt 弱阴性 + scrambled 组成诱饵），训练 M1/M2/M3 × 5 seeds，输出聚合指标与训练报告 |
| `dualamp_v2_1_build_positives.py` | 从 DRAMP 3.0 记录构建 v2.1 严格阳性集（CPU only），产出阳性 FASTA + 清单（即上面 SHA256 的来源） |
| `dualamp_v2_1_extract_model.py` | 从训练完成的权重 kernel 输出中抽取 model-only 包，并产出 15 个 `.pt` 与 SHA256 清单（release 资产即由此生成） |
| `dualamp_v2_1_publish.py` | 由训练报告生成发布候选：聚合指标 CSV（去序列化）、校准表、固定特异性工作点，并做档位判定（VALIDATED / EXPLORATORY / NOT_RELEASABLE） |
| `dualamp_v2_1_upload_bundle.py` | 用可续传 session 把私有权重包上传到 Drive（私有，仅 owner） |
| `dualamp_v2_1_probe.py` / `probe2/3/4.py` | 训练前环境探针（GPU/内存/依赖/数据就绪检查），按顺序排查用 |
| `backfill_release_scaler.py` | 给已发布权重回填/更新特征标准化 scaler |
| `extract_scaler.py` | 从训练输出中提取 scaler 工件 |
| `v21_inputs.json` | 训练运行输入（清单路径、种子、超参等），经 `inline_json` 注入 Kaggle kernel |
| `V2_1_RUNBOOK_2026-11-24.md` | 运行与发布手册：怎么排队、怎么出发布包、踩过的坑（含 r3 包丢失原因与搬运约束） |
| `V2_1_RESULT_2026-11-25.md` | v2.1 交付运行结果与结论 |

## 复跑要点

- 训练走 Kaggle GPU 队列：向 `cloud-gpu/jobs/queue.json` 追加一条 `mode: run` 的 job
  （`script_path: cloud-gpu/jobs/dualamp_v2_1_train.py`，`extra_pip` 见 runbook 第 2 节），不要手改内核。
- 私有数据（序列、权重、scaler、划分）**不入仓库**；kernel 输出只带聚合指标。
- 复现前先跑 probe 确认环境，再按 runbook 的顺序执行 build → train → extract → publish。

（本包由仓库 `cloud-gpu/jobs/` 与 `cloud-gpu/` 文档原样拷贝，未做改动。）
