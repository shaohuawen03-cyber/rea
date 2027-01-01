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

## 已经打通的部分（2026-11-23 晚）

- **数据已搬进本仓库**：`cloud-gpu/data/three-vote-r203/part001..003`，168,291,387 B，
  拼接后 SHA-256 与服务器导出完全一致。不再依赖任何外部仓库。
- **ingest 已在 Actions 上跑通到 Kaggle 门口**：runner 从本仓库自己的 `GITHUB_TOKEN` 读取分块
  （同仓库，公开或私有都能读），拼接 → 校验字节与哈希 → preflight 复核三层计数，全部通过：

  ```
  bytes  168291387   (expect 168291387)
  sha256 27cc7bb6723ee0e2a132fd4ca51e7eb7e2ab802f9e1d7bb6023d26de536b1e1d
  records 12,665,622  unique 12,665,622
  buckets <13 6,009,092 | 13-30 5,431,376 | >30 1,225,154
  RESULT: dry-run - data verified, nothing published
  ```

## 唯一还缺的：一个 Kaggle 凭据

`RESULT: dry-run` 这一行的意思是脚本走到了"没有凭据"的分支。本仓库当前确实没有 Kaggle 凭据：

- `cloud-gpu/secrets/` 里只有 `.gitkeep`，没有可解密的信封；
- relay 的加密私钥只存在 Actions 缓存 `~/.gpu-relay/key.pem` 里，而那份缓存是在
  `arena/c02e1a50-rea` 分支上创建的，**跨分支取不到**；
- repo secrets 里没有 `KAGGLE_USERNAME`/`KAGGLE_KEY`/`KAGGLE_API_TOKEN`。

补上之后**不需要改任何代码**，直接 dispatch 即可：

```
Settings → Secrets and variables → Actions → New repository secret
  KAGGLE_USERNAME = <你的 Kaggle 用户名>
  KAGGLE_KEY      = <kaggle.json 里的 key>
```

（Kaggle → Account → Create New API Token 下载的 `kaggle.json` 里就是这两个值。
不要贴在对话里，填进 Secrets 就行。）

然后：

```bash
gh workflow run gpu-relay.yml --ref arena/85a1409e-rea -f only_id=fasta-ingest
```

日志会写进 `cloud-gpu/results/fasta-ingest-run<N>.log`，里面会有一行
`RESULT: created <用户名>/amp-three-vote` 或 `RESULT: versioned ...`。

## 历史上的三条弯路（都已封闭，不必再试）

1. Release 资产：`uploads.github.com` 从沙箱返回 000，release 建得了但传不上去。
2. 依赖 0amp 公开：它已经转回私有，`GITHUB_TOKEN` 又只作用于本仓库——这是第二次失败。
   现在不再需要它，随便保持私有。
3. 新建 workflow 直接 dispatch：`workflow_dispatch` 只认默认分支上已存在的文件，404。

