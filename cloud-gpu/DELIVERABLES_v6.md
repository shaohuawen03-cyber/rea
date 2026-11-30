# v6 交付物（2026-11-30）

## 下载链接

| 交付物 | 链接 |
|---|---|
| **模型权重**（9 个 `.pt` + scaler + SHA256SUMS + 清单） | https://github.com/shaohuawen03-cyber/rea/releases/tag/v6.0-r5-20261130 |
| **结果报告 DOCX**（Google Drive，公开可读） | https://docs.google.com/document/d/1oTGsUmssVHMp1j8dEwkEPrnpUTYFLOp2/edit?usp=drivesdk&ouid=105839574869331792910&rtpof=true&sd=true |
| 结果报告 Markdown | `cloud-gpu/V6_RESULTS_2026-11-30.md` |
| 运行日志 | `cloud-gpu/results/V6_RUN_LOG_2026-11-30.md` |

## 权重清单（release 内）

```
M1_seed1.pt  496,487    M1_seed2.pt  496,487    M1_seed3.pt  496,487
M2_seed1.pt  1,988,851  M2_seed2.pt  1,988,851  M2_seed3.pt  1,988,851
M3_seed1.pt  2,033,511  M3_seed2.pt  2,033,511  M3_seed3.pt  2,033,511
features/biophys_scaler.joblib   SHA256SUMS.txt   export_manifest.json
```

共 13.6 MB。每个 `.pt` 的 sha256 记录在 `v6_report.json` 的 `published_weights` 里，
字节数与 release 上的实际资产逐一对上。

## 核心数字

| 模型 | 测试 AUROC | 1% FPR 灵敏度 | 诱饵接受率 |
|---|---|---|---|
| M1 | 0.8735 | 0.3222 | 2.53% |
| M2 | 0.8993 | 0.3927 | 1.56% |
| M3 | 0.9033 | 0.4018 | 1.85% |
| 组成基线（逻辑回归） | 0.7152 | — | — |

门限：**5 项通过**（A、D、F、G、H）、**2 项未通过**（B 1% FPR 灵敏度、E 短肽）、
**1 项未跑**（C 外部跨源）。
