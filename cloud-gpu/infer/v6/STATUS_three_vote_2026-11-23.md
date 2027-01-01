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

---

## 进展（同日，v6 真正入队之后）

「下一步」那段 JSON 里的 `gh` 假设是错的，实际跑起来又挖出四个问题。逐个留证：

| # | 现象 | 原因 | 处置 |
|---|---|---|---|
| 1 | pilot 未到 Kaggle 就被判 `Kaggle credentials not configured` | 派发器按名字找 `KAGGLE_API_TOKEN`，而 token 存在 `KAGGLE_USERNAME` 和 `hu` 里 | `gpu-relay.yml` 的 vault 步骤改成按 `KGAT_` 前缀认值，命中即 mask |
| 2 | kernel 里 `self-test: exit status 1`，没有别的信息 | 同一镜像里 `/usr/bin/python3` 与 `/usr/local/bin/python3` 不共享 site-packages；子进程输出被丢弃 | 脚本探测能 `import torch,numpy` 的解释器，所有子进程都用它；失败时把子进程输出写进报告 |
| 3 | `No module named 'Bio'` | `biophys.py` 的不稳定指数要 biopython，镜像不带 | 脚本按 `torch/numpy/joblib/esm/Bio` 逐项体检并 `pip install` 缺的；`extra_pip` 也加上 |
| 4 | 同一 kernel 里**第二次**调 `predict.py` 必崩：`Unsupported global: GLOBAL argparse.Namespace` | fair-esm 的权重 pickle 了 `argparse.Namespace`，torch ≥ 2.6 默认 `weights_only=True`；首次是从下载处加载，之后都读 hub 缓存 | `encoders.py` 里 `add_safe_globals([argparse.Namespace])` |

第 4 条的取证最硬：同一份权重、同一个 offset 0，`head` 成功而紧接着的 `head_again` 失败
（`cloud-gpu/results/v6v-calib2-20261123/`）。这直接决定了不能把 pilot 和全量放在同一个 kernel 里跑。

### 量速结论（`v6v-calib3` / `v6v-calib4`，每段 2 万条）

`runner.py` 原来只对每个 256 条的小批内部按长度排序——批要按最长的那条补零，所以
混进一条长肽就让整批陪跑。改成**整体**按长度排序、结果按原下标散回（逐条独立，分数不变）：

| 段 | 修前 warm ms/seq | 修后 warm ms/seq |
|---|---|---|
| head（offset 0） | 3.08 | **1.09**（921 条/秒） |
| band2（47%） | 3.89 | **1.20**（835 条/秒） |
| tail（98%） | 6.33 | **1.59**（628 条/秒） |

同一轮里 `head_again` 只有 108 条/秒、`band3` 74 条/秒，输入完全相同——T4 会话本身不稳定。
所以全量**分片**跑，不赌单次 12 h：每片 4,222,000 条，约两小时，各自独立 commit 产物
（`part-sNN-*.csv.gz`），某片被限速只损失那一片。

`predict.py` 为此新增 `--offset`，作业侧对应 `V6V_SHARD_INDEX` / `V6V_SHARD_SIZE`。

### 当前状态

- pilot、calib1–4 全部 `completed`；**shard 0 正在跑**（records 0..4,222,000）。
- 全量共需 3 片（12,666,000 / 4,222,000），后两片按 shard 0 实测速度再入队，避免盲花额度。
