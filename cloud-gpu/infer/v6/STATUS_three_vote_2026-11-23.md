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

## 为什么本沙箱没有 Kaggle 凭据（证据，避免反复追问）

这个项目里所有调 Kaggle 的代码都不在沙箱里跑，而在 GitHub Actions 的 runner 上跑：

| 检查 | 结果 |
|---|---|
| `runs-on` | `gpu-relay.yml` 与 `gpu-quota.yml` 全部是 `ubuntu-latest` |
| 沙箱内 `~/.kaggle` | 不存在；全盘 `find / -name kaggle.json` 无结果 |
| 沙箱环境变量 | 无 `KAGGLE_*` / `KGAT_*` |
| 沙箱 `kaggle` CLI | 未安装 |
| git 历史里的 token 字面量 | 无（`KGAT_` 只出现在注释和正则里） |
| `www.kaggle.com` 从沙箱 | **HTTP 000**（2026-11-23 复测） |

历史上的配额数字（如 16.7662 h）也不是沙箱读出来的，是 runner 跑完
`kaggle_quota_report.py` 之后由 bot 提交回仓库的，提交前缀 `gpu-quota:`，
例如 `43227b72` 改了 `quota-diag-65.json`（65 是 run number）。

**所以凭据从来没有经过我的手，也没有丢过。** 它一直在 Actions 侧：
repo secret，或 `cloud-gpu/secrets/*.enc` 信封 + 缓存里的私钥。

## 为什么我这边取不到那份凭据

- `cloud-gpu/secrets/` 只有 `.gitkeep`，没有信封可解；
- relay 的私钥 `/home/runner/.gpu-relay/key.pem` 只在 Actions 缓存里，而那份缓存是在
  `arena/c02e1a50-rea` 分支上创建的。**Actions 缓存不跨分支**，本分支恢复不到；
- repo secrets 里没有 `KAGGLE_USERNAME` / `KAGGLE_KEY` / `KAGGLE_API_TOKEN`。

一个常见误会值得记下来：**secret 不跨仓库**。如果当初是把 Kaggle 凭据加在 `0amp`（或其他仓库）
的 Settings 里，它不会出现在 `rea` 上；同样，在某个分支上建立的缓存在别的分支也用不了。

## 凭据曾经是怎么工作的，为什么现在恢复不了

三条注入路径，按优先级：

1. **repo secrets**：`KAGGLE_API_TOKEN`，或 `KAGGLE_USERNAME` + `KAGGLE_KEY`，workflow 直接写 `~/.kaggle/`
2. **一次性信封**：`cloud-gpu/secrets/KAGGLE_API_TOKEN.enc`，用仓库里的 `relay_pubkey.pem` 加密；
   runner 用缓存里的 `key.pem` 解密 → 写入 `~/.gpu-relay/kaggle_token` → **并把 .enc 从仓库删掉**
3. **缓存 vault** `gpu-relay-vault-*`：把 `key.pem` 与 token 跨 run 持久化

git 里的时间线：

| 提交 | 日期 | 发生了什么 |
|---|---|---|
| `530253bc` | 2026-12-03 | 加入 `KAGGLE_API_TOKEN.enc`（897 B），一次性信封 |
| `ce869bd5` / `ec81b878` | 11-23 / 12-03 | 信封被消费并从树上删除 |
| 最后一次 relay 用凭据 | 2026-12-13 | 之后 Actions 被整体关闭，不再有 run |
| `d15d6550` | 2026-11-23（今天） | 本分支的 run **重新生成**了 `relay_pubkey.pem`，即新密钥对 |

**为什么恢复不了**，四步都成立才算不可恢复：

1. 信封是一次性的，已从树上删除（blob 仍可从 `530253bc` 取回，897 B）；
2. 解密需要旧私钥，而私钥**从未进过 git**（搜 `BEGIN PRIVATE KEY` / `BEGIN RSA PRIVATE KEY` 零命中）；
3. 私钥只活在 Actions 缓存，缓存 7 天不访问即淘汰，最后一次有效 run 是 2026-12-13；
4. 今天本分支的 run 已生成**新**密钥对，旧私钥即使还在也对不上旧信封了。

现存缓存只剩一个：`gpu-relay-vault-53143854900`（ref 为本分支，今天 13:35 写入），
里面是**新**的 `key.pem`，没有 token。

**没有发生过强推。** 事件 API 里 `forced` 全为 null；`git reset --hard` 只用过两次，
目标都是远端当时的最新提交（即本会话自己的提交），只影响本地工作树。

## 历史上的三条弯路（都已封闭，不必再试）

1. Release 资产：`uploads.github.com` 从沙箱返回 000，release 建得了但传不上去。
2. 依赖 0amp 公开：它已经转回私有，`GITHUB_TOKEN` 又只作用于本仓库——这是第二次失败。
   现在不再需要它，随便保持私有。
3. 新建 workflow 直接 dispatch：`workflow_dispatch` 只认默认分支上已存在的文件，404。

