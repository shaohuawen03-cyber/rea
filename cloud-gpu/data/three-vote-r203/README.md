# 三票 FASTA（R203）—— 分块存放

这是 12,665,622 条三票 sORF 候选序列的 gzip 文件，按三个分块存放，
顺序拼接后即为原始文件：

| 分块 | 字节 |
|---|---:|
| `part001` | 67,108,864 |
| `part002` | 67,108,864 |
| `part003` | 34,073,659 |
| **合计** | **168,291,387** |

```bash
cat part001 part002 part003 | sha256sum
# 27cc7bb6723ee0e2a132fd4ca51e7eb7e2ab802f9e1d7bb6023d26de536b1e1d
```

## 为什么分成三块

GitHub 单文件硬上限 100 MiB，原始文件 160 MiB 推不上去。分成三块各 ≤ 64 MiB 就能进去。

## 为什么放进仓库而不是 release 附件

因为只有 git push 这条路通。这台机器（以及同类的受限环境）对
`uploads.github.com`、`objects.githubusercontent.com`、`www.kaggle.com` 的访问全部返回
000，而 `github.com` / `api.github.com` 正常。上传 release 资产必须走 `uploads.github.com`，
所以做不了；git push 走 `github.com`，所以能做。

**代价**：168 MB 会永久留在 git 历史里，即使以后删除这些文件也不会缩小仓库体积。
这是明知的选择，不是疏忽。

## 消费者

`cloud-gpu/infer/v6/ingest_from_github.sh` 与 `gpu-relay.yml` 里的 `fasta_ingest` job
读这里的分块，用仓库自己的 `GITHUB_TOKEN`（同仓库，永久可读，无需公开），
拼接后校验 SHA-256，再 `kaggle datasets create`。

这样就不再依赖任何外部仓库，也不再要求本仓库公开。

## 已经核过的事实

拼接后 168,291,387 字节，SHA-256 与服务器导出一致；解压后 25,331,244 行 = 2 × 12,665,622，
每条两行无折行；去重后仍是 12,665,622；长度 min 5 / 中位 13 / P90 30 / P99 48 / max 50；
三层 <13 aa 6,009,092、13–30 aa 5,431,376、>30 aa 1,225,154，闭合到总数。
详见证证据文件 `cloud-gpu/infer/v6/VERIFICATION_R203_2026-11-23.md`。

## 一个前提

**未聚类。** 所以 >30 aa 那 1,225,154 条在 95%/95% 下剩多少代表序列仍然未知，不得推断。
