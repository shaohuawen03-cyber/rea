# 三票 FASTA → Kaggle：c02e1a50 分支上的状态

与 `STATUS_three_vote_2026-11-23.md`（85a1409e 分支）对应的本分支记录。

## 本分支已完成（fasta-ingest run 1，日志 `cloud-gpu/results/fasta-ingest-c02-run1.log`）

- ingest 以独立 workflow `.github/workflows/fasta-ingest.yml` 移植到 **arena/c02e1a50-rea**：
  另一个分支上的 `fasta_ingest` job 因 Actions 缓存按分支隔离，永远取不到本分支的凭据 vault，
  所以改在这里运行。
- **数据不搬进本分支历史**：分块仍在 `arena/85a1409e-rea` 的 `cloud-gpu/data/three-vote-r203/`，
  workflow 用 `SRC_REF=arena/85a1409e-rea` 跨分支经 Blobs API 读取（同仓库 GITHUB_TOKEN，
  公开私有都行）。实测 tree API 对带斜杠的分支 ref 正常（HTTP 200）。
- 端到端验证全部通过：三块合计 168,291,387 B；sha256
  `27cc7bb6723ee0e2a132fd4ca51e7eb7e2ab802f9e1d7bb6023d26de536b1e1d` 一致；gzip 完好；
  preflight 12,665,622 条 / 唯一 12,665,622；三层 6,009,092 / 5,431,376 / 1,225,154；
  空、非标准字符、重复头、终止符、小写、折行全部 0。

## 唯一缺口（两个分支上确认都是同一个）

`RESULT: dry-run - data verified, nothing published`——runner 上没有任何 Kaggle 凭据：

- 本分支的 `~/.gpu-relay` vault 缓存已被 GitHub 回收（最后一次中继运行距今约 19 天，
  超出 7 天不访问即清理的策略；Actions caches API 当前全仓库只剩 85a1409e 上一个空 vault）；
- repo secrets 没有 `KAGGLE_USERNAME` / `KAGGLE_KEY` / `KAGGLE_API_TOKEN`；
- `cloud-gpu/secrets/` 只有 `.gitkeep`，没有信封；沙箱环境变量里也没有 token。

**后果**：不只是本次 dataset 发布，Kaggle GPU 中继目前也派不动（此前"随时可派活"的判断
建立在尚未过期的 vault 上，现已失效，需重新置备凭据）。

## 下一步（只需要仓库管理员做一次）

Settings → Secrets and variables → Actions → New repository secret：

```
KAGGLE_USERNAME = <Kaggle 用户名>
KAGGLE_KEY      = <kaggle.json 里的 key>   （或只设 KAGGLE_API_TOKEN = KGAT_... 裸 token）
```

明文不要贴进对话或仓库。加完后把 `cloud-gpu/infer/v6/INGEST_REQUEST.txt` 改一行再 push，
`fasta-ingest` 会自动重跑；有凭据时脚本直接走 publish，预期输出
`RESULT: created <用户名>/amp-three-vote`（本次干跑全程约 1 分钟，不占 GPU 配额）。
同一组 secrets 也会让 `gpu-relay.yml` 恢复 Kaggle GPU 派发能力。
