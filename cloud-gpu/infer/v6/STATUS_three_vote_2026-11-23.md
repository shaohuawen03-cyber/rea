# 三票 FASTA → Kaggle：当前状态（2026-11-23）

## 已经完成的

数据**已取回并逐项验证**，走的是公开仓库里 `three-vote-r203-handoff` tag 上的三个分块，
经 Git Blobs API 取回后拼接：

| 项 | 服务器报告 | 实测 | |
|---|---|---|---|
| 字节 | 168,291,387 | 168,291,387 | ✅ |
| SHA-256 | `27cc7bb6…6b1e1d` | 完全相同 | ✅ |
| 条数 / 唯一 | 12,665,622 | 12,665,622 / 12,665,622 | ✅ |
| 长度 | 5 / 13 / 30 / 48 / 50 | 5 / 13 / 30 / 48 / 50 | ✅ |
| 三层 | 6,009,092 / 5,431,376 / 1,225,154 | 逐条相同 | ✅ |
| 行数 | — | 25,331,244 = 2 × 条数 | ✅ |
| 空/非标准/重复/终止符/小写/折行 | — | 全部 0 | ✅ |

**没有重新导出，没有重新跑 R203。** 数据本身已经确认无误。

## 完成了：Kaggle dataset 已创建

```
RESULT: created wsh1hky/amp-three-vote
```

- **dataset 引用：`wsh1hky/amp-three-vote`**
- 内容：`three_vote.fasta.gz`，168,291,387 B，SHA-256 `27cc7bb6…6b1e1d`，12,665,622 条
- 上传路径：Actions runner → `kaggle datasets create`（本机与 Kaggle 直连始终是 000）
- 许可：`other`（未替用户改）
- 可复核日志：`cloud-gpu/results/fasta-ingest-run923.log`

### 过程中的几处纠正

| 现象 | 真实原因 |
|---|---|
| `KAGGLE_API_TOKEN` 报 absent | token 实际存在名为 `hu` 的 secret 里，且**两个 secret 存的都是 token**，没有用户名 |
| `Invalid Owner Id`（上传完 160 MB 后失败） | `hu` 不是账号名。真实 owner 是 `wsh1hky`，从 token 发布过的 kernel ref 反查得到 |
| `cannot resolve the Kaggle username` | KGAT token 认证不回报用户名；dataset id 却需要 `<owner>/<slug>` |
| 日志读不到 | Actions 日志在 `*.blob.core.windows.net`，本机不可达；改为把日志提交进仓库 |

脚本现在按**形状**识别凭据（`KGAT_` 前缀 = token，其余非空 = 用户名），并在没有 owner 时
从 `datasets list -m` / `kernels list -m` 的 ref 里学出来，不再依赖猜名字。

### 安全提醒（未处理，需你做）

secret 里那个 token **在对话里明文出现过**，等于已暴露。当前它可以正常使用，但建议：

1. 在 Kaggle 作废它并重新生成；
2. 新的填成**一个**名字为 `KAGGLE_API_TOKEN` 的 secret；
3. 删掉名为 `hu` 的那个 secret（它的名字和内容都不对）。

### 下一步

```json
{"id":"v6v-three-vote","accelerator":"NvidiaTeslaT4",
 "script_path":"cloud-gpu/jobs/v6_predict_three_vote.py",
 "extra_pip":["fair-esm"],"dataset_sources":["wsh1hky/amp-three-vote"],
 "serve_minutes":720,"wait":true}
```

