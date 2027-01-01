# R203 三票 FASTA：独立验证记录

验证时间：2026-11-23（本地沙箱，独立于服务器的第二条路径）

## 为什么要有这份记录

服务器给出的 12,665,622 条、168,291,387 B、三层分层计数，此前只有一个来源。
论文里所有"三票全集"的表述都挂在这些数字上，所以它们值得第二条路径复核一次。
本文件记录一次从 **GitHub 公开仓库** 取回、按字节校验、并逐条重算统计的完整过程。

## 取回路径

源仓库 `shaohuawen03-cyber/0amp` 在 tag `three-vote-r203-handoff` 上以三块存放：

| 分块 | 字节 |
|---|---:|
| `.cache/three-vote-handoff/three_vote.fasta.gz.part001` | 67,108,864 |
| `.cache/three-vote-handoff/three_vote.fasta.gz.part002` | 67,108,864 |
| `.cache/three-vote-handoff/three_vote.fasta.gz.part003` | 34,073,659 |
| **合计** | **168,291,387** |

三块通过 Git Blobs API（`api.github.com`，`Accept: application/vnd.github.raw`）取回后按序拼接。
走这条路径而不是 Release 资产，是因为 `objects.githubusercontent.com` 与
`uploads.github.com` 在本地沙箱均不可达（HTTP 000），而 `api.github.com` 可达（200）。

## 校验结果

| 项 | 服务器报告 | 本地实测 | 一致 |
|---|---|---|---|
| 字节数 | 168,291,387 | 168,291,387 | ✅ |
| SHA-256 | `27cc7bb6723ee0e2a132fd4ca51e7eb7e2ab802f9e1d7bb6023d26de536b1e1d` | 同左 | ✅ |
| gzip 完整性 | — | `gzip -t` 通过 | ✅ |
| 记录数 | 12,665,622 | 12,665,622 | ✅ |
| 唯一序列数 | 12,665,622 | 12,665,622（去重后不变） | ✅ |
| 行数 | — | 25,331,244 = 2 × 12,665,622 | ✅ 每条恰好两行，无折行 |
| 长度 min / median / P90 / P99 / max | 5 / 13 / 30 / 48 / 50 | 5 / 13 / 30 / 48 / 50 | ✅ |
| 平均长度 | — | 15.93 | — |
| `<13 aa` | 6,009,092 | 6,009,092 | ✅ |
| `13–30 aa` | 5,431,376 | 5,431,376 | ✅ |
| `>30 aa` | 1,225,154 | 1,225,154 | ✅ |
| 空序列 | — | 0 | ✅ |
| 非标准氨基酸 | — | 0（无 X/B/Z/U） | ✅ |
| 重复 header | — | 0 | ✅ |
| 含终止符 `*` | — | 0 | ✅ |
| 小写残基 | — | 0 | ✅ |
| 折行序列 | — | 0 | ✅ |

三层合计 6,009,092 + 5,431,376 + 1,225,154 = 12,665,622，与总数**精确闭合**。

结论：**服务器报告的每一个数字都被独立复现**。文件可用，无需重新导出。

## 这次验证没有证明什么

- **没有聚类**，所以 1,225,154 条在 95%/95% 下剩多少代表序列**仍然未知**，不得推断。
- 没有验证三票规则本身（Attention/LSTM/BERT 各自的阈值与投票逻辑），只验证了产物。
- 长度分层是**描述性事实**，不构成"哪些肽可被质谱检出"的判据（见方案总纲第九部分）。

## 复现命令

```bash
# 三个 blob sha 由 tree API 解析后逐个取回，raw 媒体类型不经 base64
gh api -H "Accept: application/vnd.github.raw" \
  /repos/shaohuawen03-cyber/0amp/git/blobs/<sha> > part00N
cat part001 part002 part003 > three_vote.fasta.gz
sha256sum three_vote.fasta.gz          # 27cc7bb6…6b1e1d
gzip -t three_vote.fasta.gz
zcat three_vote.fasta.gz | wc -l       # 25,331,244
python3 cloud-gpu/infer/v6/preflight_fasta.py three_vote.fasta.gz \
  --expect-sha256 27cc7bb6…6b1e1d --json
```

> 源仓库是临时公开的，验证完成后会转回私有。转私有后上述命令需要带 token；
> 数据本身已由 `.github/workflows/fasta-ingest.yml` 落到 Kaggle dataset，不再依赖该仓库。
