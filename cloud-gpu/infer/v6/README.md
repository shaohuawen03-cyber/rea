# DualAMP v6 — 推理包

把发布在 GitHub Release 上的 `.pt` 权重变成可复现的打分。**不依赖 leanrea**。

这是之前缺的那一半：release 里只有 9 个 `.pt`（每个 2 MB，仅模型头），没有 ESM-2 主干，也没有加载代码。拿到 `.pt` 的人无法推理。本目录补上架构、特征、编码器、CLI 和自检。

---

## 1. 三分钟跑通

```bash
pip install -r requirements.txt

# 取权重（9 个 .pt + scaler + SHA256）
python fetch_assets.py --out v6_weights

# 自检：不需要网络、不需要权重、不需要 GPU
python selftest.py

# 打分
python predict.py \
  --fasta candidates.fasta.gz \
  --weights v6_weights/model \
  --scaler v6_weights/features/biophys_scaler.joblib \
  --out-dir scores/ --device cuda --batch-size 256
```

`fetch_assets.py` 在部分环境会失败（见第 6 节）。若已手动拿到权重，跳过它。

---

## 2. 权重里有什么、缺什么

| | 内容 | 大小 |
|---|---|---|
| **有** | M1/M2/M3 × seed 1–3 的模型头 `state_dict` | M1 496,487 B / M2 1,988,851 B / M3 2,033,511 B |
| **有** | 训练时的判定阈值 `threshold`（存在 checkpoint 字典里） | — |
| **有** | `biophys_scaler.joblib`，35 维特征的 StandardScaler | 1,439 B |
| **缺** | ESM-2 t12 35M 主干（约 140 MB） | 推理时由 `fair-esm` 下载 |
| **缺** | 加载代码 | **本目录提供** |

`selftest.py` 会重建三个 checkpoint 并比对大小：496,157 / 1,987,794 / 2,032,320 字节，与发布版差 **0.05–0.07%**（残差是训练时多存的 `fold`、`val_auroc` 等键）。如果架构里任何一层宽度错了，这个差会是 MB 级。这是本包与发布权重兼容的**主证据**。

---

## 3. 三个模型分别是什么

输入统一为：ESM-2 t12 第 12 层残基状态（480 维，去掉 CLS/EOS）+ 掩码 + 35 维理化特征。

| | 结构 | 参数量 |
|---|---|---|
| **M1** | ESM 掩码均值池化 → MLP(256) | 123,393 |
| **M2** | ESM 残基状态 → 多尺度 1D-CNN(k=3,5,7) → MLP | 494,401 |
| **M3** | M2 的 CNN 分支(128) ⊕ 理化编码器(64) → 拼接 → MLP | 505,031 |

**M3 是本项目的主模型**，也是唯一用理化特征的。M1/M2 训练时没有理化分支——`build_model` 里对它们强制 `n_physio=0`，传 35 会让 `state_dict` 对不上。

---

## 4. 输出的列

```csv
seq_id,length,M1_s1,M1_s2,M1_s3,M2_s1,...,M3_mean,votes_ge_0.5
```

- `M*_s{1,2,3}`：各种子概率
- `M*_mean`：种子平均（这就是你应该用的分数）
- `votes_ge_0.5`：三个架构里有多少个的种子均值 ≥ 0.5

`--compact` 只写 `M*_mean` 和三票计数，体积小 8 倍，差异分析用这个就够。

分片写 `part-00000.csv.gz`、`part-00001.csv.gz`…… 每片写完才改名，**所以存在的分片一定是完成的分片**。重跑同一条命令会跳过它们。1266 万条在一个会被抢占的 GPU 上要跑十余小时，没有断点续跑就等于永远跑不完。

---

## 5. 阈值：一个必须说清楚的问题

`.pt` 里的 `threshold` 是**训练时**选的。M3 的 external 评估阈值是 **0.9224**——这个值不是绝对的，它是在训练分布上定的。

**换到 AD 肠菌队列，分数分布会平移。**把 0.9224 当成校准过的阈值直接用，是一个安静的、严重的错误。

`--threshold-mode` 强制你显式选择：

| 模式 | 行为 |
|---|---|
| `checkpoint`（默认） | 用文件里的阈值，同时报告 `frac_above_threshold` |
| `raw` | 不判定，只输出概率 |
| `quantile` | 按你的数据定分位点，同时报告保留比例 |

**论文里必须写清楚用了哪个模式。** 对差异分析，建议 `raw`：组间比较用的是分数本身，不需要绝对阈值，也就绕过了这个问题。

---

## 6. 已知问题

**`fetch_assets.py` 在 Arena 沙箱里会失败**，报 `EOF` 或 `SSLZeroReturnError`。原因是 release 资产放在 Azure blob，沙箱只有 `github.com` / `api.github.com` 出网权限，CDN 不通。这不是脚本的问题。

两个绕法：

1. 在 GitHub runner 上跑（`.github/workflows/weights-release.yml` 已有现成模式）
2. 手动从 Release 页面下载，用 `SHA256SUMS.txt` 校验

**注意**：`gh release download` 下来的是**扁平目录**（所有 `.pt` 和 scaler 同一层），不是 release notes 说的 `model/` + `features/` 结构。`predict.py` 两种都能处理（`--weights` 直接指向含 `*.pt` 的目录即可）。

**Mock 后端**：`--backend mock` 用随机投影代替 ESM，只为测管道。不加 `--allow-mock` 时 CLI 会拒绝运行——因为这种分数看起来完全正常，而实际上没有任何意义。

---

## 7. 性能

本包实测（CPU，单核，长度按本项目分布：中位 11 aa、P90 27、P99 46）：

| 部分 | 吞吐 | 1266 万条耗时 |
|---|---|---|
| 35 维理化特征 | 15,381 条/s | 14 min（单核）/ 2 min（8 核） |
| M3 头（batch 256, L=50） | 1,382 条/s | — |
| **ESM-2 t12 前向** | **瓶颈** | 规划估计约 10–11 GPU-h |

ESM 前向的吞吐**没有在沙箱实测**（无法下载 140 MB 权重）。`v6_predict_three_vote.py` 先跑 2 万条 pilot 实测，投影超过预算就停，不会盲跑十小时。

长度分桶把同批序列按长度排序后再编码，避免 5-mer 和 50-mer 同批导致 90% 算力花在 padding 上。`selftest.py` 断言排序前后分数**完全相同**（掩码保证）。

---

## 8. 文件说明

| 文件 | 作用 |
|---|---|
| `predict.py` | CLI：流式读 FASTA、分片输出、断点续跑 |
| `selftest.py` | 25 项自检，无需网络/权重/GPU |
| `fetch_assets.py` | 下载并校验 release 资产 |
| `dualamp_v6/biophys.py` | 35 维理化特征（与 leanrea 逐位相同） |
| `dualamp_v6/models.py` | M1/M2/M3 架构 |
| `dualamp_v6/encoders.py` | ESM-2 编码器（fair-esm / HF / mock） |
| `dualamp_v6/checkpoint.py` | 加载、严格校验、SHA256 |
| `dualamp_v6/runner.py` | 批量打分、长度分桶、投票汇总 |
| `dualamp_v6/api.py` | FASTA 解析、输入过滤、Bundle |

---

## 9. 为什么特征代码是抄的而不是重写的

35 维特征是 `biophys_scaler.joblib` 拟合时用的那份。任何一处常数、一项表、或者列顺序不同，M3 的输入就整体偏移，而模型仍然会返回一个数——只是错的。**保真优先于优雅**，所以原样 vendor，并用钉死的参考向量锁住：

`selftest.py` 里 `PINNED_VEC` 是 20 种氨基酸各出现一次的那条肽的 35 维向量，由 leanrea 原实现生成，已验证与本报**逐位相同**（`max|d| = 0`）。

---

## 10. 出处与许可

架构与特征实现来自 [hukeying85-ux/leanrea](https://github.com/hukeying85-ux/leanrea) 的 `dualamp-lite`，见 `THIRD_PARTY_NOTICES.md`；上游许可原文：`licenses/leanrea-MIT.txt`（MIT, Copyright (c) 2026 AICodeKing）。
