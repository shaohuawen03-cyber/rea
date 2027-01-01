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

## 卡在哪里

Kaggle 那一跳。三个原因，逐个排除后只剩一个：

1. **沙箱到 kaggle.com 不通**（HTTP 000），到 `uploads.github.com` 也不通。已确认。
2. **新建的 workflow 无法 dispatch**：`workflow_dispatch` 只对默认分支上已存在的文件生效，
   从 feature 分支调用直接 404，文件也不会出现在 actions 注册表里。
3. **推送也不会触发**：App 身份的推送不产生 workflow run（实测：改了 `quota-request.json`
   的那个 commit 在远端确实存在，该 sha 的 run 数是 0）。

最后查到的真正原因：

```
could not create workflow dispatch event:
HTTP 422: Actions has been disabled for this repository.
```

**这个仓库的 Actions 被关掉了。** 最后一次成功运行是 2026-12-13，之后没有任何 run——
不是配置问题，是开关问题。启用需要管理员权限，我这边是 403。

## 两条路，任选其一

### 路线 1（推荐，10 秒）：把 Actions 打开

1. 打开 https://github.com/shaohuawen03-cyber/rea/settings/actions
2. **Actions permissions** 选 `Allow all actions and reusable workflows`
3. Save

然后告诉我一声，我立刻 dispatch：

```bash
gh workflow run gpu-relay.yml --ref arena/85a1409e-rea -f only_id=fasta-ingest
```

这条会依次做：取三个分块 → 拼成 168 MB → 校验字节与 SHA-256 → preflight 复核三层计数
→ `kaggle datasets create`（已有同名则 `version`）。**全程约 5–8 分钟，不占 GPU 配额。**

需要的前提：仓库里要有 Kaggle 凭据（`KAGGLE_USERNAME`+`KAGGLE_KEY` 或 `KAGGLE_API_TOKEN`），
或者 `~/.gpu-relay` 缓存里的凭据。job 会先打印「有没有凭据」，**不会打印凭据本身**；
没有凭据的话它会照样跑完校验然后停在上传前，日志会明确说缺什么。

> 之前 relay 在这条缓存里存过 Kaggle 凭据，但它是在 `arena/c02e1a50-rea` 分支上生成的，
> 跨分支取不到，所以更可能走 repo secrets。若日志显示 `credential: NONE`，
> 在 Settings → Secrets and variables → Actions 里加 `KAGGLE_USERNAME` 与 `KAGGLE_KEY` 即可
> （Kaggle → Account → Create New API Token 下载的 `kaggle.json` 里就是这两个值）。

### 路线 2（不依赖 Actions）：在服务器上直接传

文件本来就在服务器上，`pip install --user kaggle` 之后：

```bash
cd /mnt/hpc/home/25menglei/25wenshaohua/amp_analysis/r203_three_vote_20270101-184251_20549/data
sha256sum three_vote.fasta.gz    # 必须等于 27cc7bb6…6b1e1d
python3 -m pip install --user --upgrade kaggle
mkdir -p ~/amp-three-vote && cp three_vote.fasta.gz ~/amp-three-vote/ && cd ~/amp-three-vote
cat > dataset-metadata.json <<'JSON'
{"title":"AMP three-vote sORF candidates (R203)","id":"<你的用户名>/amp-three-vote","licenses":[{"name":"other"}]}
JSON
kaggle datasets create -p . --dir-mode zip
```

只需要 1 核 2 GB，几分钟，**不需要 GPU、不排队**。许可保持 `other`——这是你的数据，
我不替你选 CC0。

## 拿到之后

回传 `<用户名>/amp-three-vote` 这一个字符串，我入队：

```json
{"id":"v6v-three-vote","accelerator":"NvidiaTeslaT4",
 "script_path":"cloud-gpu/jobs/v6_predict_three_vote.py",
 "extra_pip":["fair-esm"],"dataset_sources":["<用户名>/amp-three-vote"],
 "serve_minutes":720,"wait":true}
```

吞吐实测 15,381 条/s 单核，12.67M 条约 14 分钟单核 / 2 分钟 8 核。

## 顺带：这轮暴露的两个坑，已写进代码

1. **`workflow_dispatch` 的默认分支限制** —— 以后别在 feature 分支上新建 workflow 指望能调。
2. **App 身份的 push 不触发 workflow** —— 这也是为什么"提交了却没跑"。

两条都记在 `gpu-relay.yml` 里 `fasta_ingest` job 上方的注释里，避免下次重踩。
