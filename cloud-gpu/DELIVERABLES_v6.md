# v6 交付物（2026-11-30）

## 下载链接

| 交付物 | 链接 |
|---|---|
| **模型权重**（9 个 `.pt` + **scaler** + SHA256SUMS + 清单） | https://github.com/shaohuawen03-cyber/rea/releases/tag/v6.1-r5-20261130 |
| **结果报告 DOCX v3**（Google Drive，公开可读，14 章） | https://docs.google.com/document/d/1i0gUDafCrHdyqxOOGMqnV-_fpnyGrtKzWEEqNWNWusE/edit |
| 结果报告 DOCX v2（上一版，保留） | https://docs.google.com/document/d/16u4MPYwlAso0RaJZ_P_WeG_oANYSzUpZ/edit |
| **结果版本 v6.2**（release，指向本 tag 的文档） | https://github.com/shaohuawen03-cyber/rea/releases/tag/v6.2-results-20261201 |
| 结果报告 Markdown | `cloud-gpu/V6_RESULTS_2026-11-30.md` |
| 论文差距清单 | `cloud-gpu/THESIS_GAP_2026-11-30.md` |
| 运行日志 | `cloud-gpu/results/V6_RUN_LOG_2026-11-30.md` |

> **`v6.0` 已删除。** 那个 release 缺 `biophys_scaler.joblib`，权重无法使用——
> 35 维生物物理特征没有 scaler 的 mean/scale 就没有意义。原因是
> `weights-release.yml` 的 individual 模式只遍历 `model/*.pt`，而 `pack_release_assets.py`
> 把 scaler 放在 `features/` 下，于是被静默丢弃，但 release 说明里却写着"包含 scaler"。
> 已修复（上传前检查存在性），并用 `v6.1` 重发验证。

## 权重清单（v6.1）

```
M1_seed{1,2,3}.pt    496,487 ×3
M2_seed{1,2,3}.pt  1,988,851 ×3
M3_seed{1,2,3}.pt  2,033,511 ×3
biophys_scaler.joblib    1,439
SHA256SUMS.txt           export_manifest.json
```

共 13.6 MB。每个 `.pt` 的 sha256 记录在 `v6_report.json` 的 `published_weights` 里。

## 核心数字

| 模型 | 测试 AUROC | 1% FPR 灵敏度 | 诱饵接受率 | Brier | ECE |
|---|---|---|---|---|---|
| M1 | 0.8735 | 0.3222 | 2.53% | 0.1355 | 0.0712 |
| M2 | 0.8993 | 0.3927 | 1.56% | 0.1235 | 0.0735 |
| M3 | **0.9033** | 0.4018 | 1.85% | **0.1235** | 0.0777 |
| 组成基线（逻辑回归） | 0.7152 | — | — | — | — |

**门限：6 项通过（A、C、D、F、G、H）、2 项未通过（B、E）。**

C 通过靠的是换负例池（物种不相交的 UniProt 片段 6,000 条），不是换判据：
M3 外部 AUROC 0.9907 [0.9893, 0.9922]。同批权重只换负例池的消融：
M3 在弱背景负例上 0.9677、组成匹配负例上 0.8212，差 0.1465。
详见 `V6_RESULTS_2026-11-30.md` §10。」。

### 一致性验证

在从 release 重建的工作目录上重算测试 AUROC：

| 模型 | 重算 | 已发布 | 差异 |
|---|---|---|---|
| M1 | 0.873505 | 0.8735046 | 0.0 |
| M2 | 0.899316 | 0.8993161 | 0.0 |
| M3 | 0.903263 | 0.9032631 | 0.0 |

逐位相同 → 报告的每个数字都描述的就是这批发布的权重。

## 版本管理

| 版本 | 内容 | 链接 |
|---|---|---|
| `v6.1-r5-20261130` | 权重 9×`.pt` + scaler + SHA256SUMS + 清单（**未变**） | https://github.com/shaohuawen03-cyber/rea/releases/tag/v6.1-r5-20261130 |
| `v6.2-results-20261201` | 结果文档：独立负例池 gate C、消融、amPEPpy 基线 | https://github.com/shaohuawen03-cyber/rea/releases/tag/v6.2-results-20261201 |
| Drive DOCX v3 | 14 章，含 §9–§11 新增内容 | https://docs.google.com/document/d/1i0gUDafCrHdyqxOOGMqnV-_fpnyGrtKzWEEqNWNWusE/edit |

已发布的 tag 不覆盖、不删除。权重与结果分开出版本，因为重跑评测不会改动任何一个 checkpoint。

### 已知的发布通道限制

`v6.2-results-20261201` 的 release 目前**只有 release notes，没有附件资产**：
沙盒到 `uploads.github.com` 是 EOF（与本轮之前的记录一致），而
`.github/workflows/results-release.yml` 是本次新加的文件，GitHub 没有为它建立
`workflow_dispatch` 入口（`gh workflow list` 里看不到它，派发返回 404），所以
Actions runner 那条路暂时也走不通。文档内容本身可由 tag 直接取：
`https://github.com/shaohuawen03-cyber/rea/blob/v6.2-results-20261201/cloud-gpu/`
（DOCX 与 Markdown 都已在该 tag 上，sha256 与本地一致）。
要把 DOCX 变成 release 资产，需要在 GitHub UI 里手动上传一次，或等该 workflow 被索引后在 UI 里 Run workflow。
