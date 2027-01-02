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

---

## 全量打分完成（同日）

12,665,622 条三票候选**全部**用 v6 打过一遍，分三片跑完，**每条都保留**：
`non_standard 0 / too_short 0 / too_long 0`。输出行数与输入 FASTA 记录数完全相等，
这本身是一次完整性校验。

| 片 | 记录区间 | 条数 | 耗时 | 速度 |
|---|---|---|---|---|
| s0 | 0 – 4,222,000 | 4,222,000 | 4,034.7 s（1.12 h） | 0.956 ms/seq |
| s1 | 4,222,000 – 8,444,000 | 4,222,000 | 4,130.0 s（1.15 h） | 0.978 ms/seq |
| s2 | 8,444,000 – 12,665,622 | 4,221,622 | 4,261.1 s（1.18 h） | 1.009 ms/seq |

合计 **3.45 GPU-h**（T4 单卡）。加上 pilot 与四次量速，整条链路约 3.8 h，余额还剩约 13 h。

### 结果

| 模型 | 过阈值条数 | 占比 | 分数中位数 | 阈值 |
|---|---|---|---|---|
| M1 | 446,637 | 3.53% | 0.5898 | 0.7835 |
| M2 | 391,964 | 3.09% | 0.3008 | 0.9103 |
| M3 | 408,386 | 3.22% | 0.2692 | 0.9224 |

投票分布（三个模型各自 ≥0.5 记一票）：

| 票数 | 条数 | 占比 |
|---|---|---|
| 0 | 2,981,446 | 23.54% |
| 1 | 5,242,192 | 41.39% |
| 2 | 1,805,108 | 14.25% |
| 3 | **2,636,876** | **20.82%** |

**三票全过（各自 checkpoint 阈值，0.50%）**：**63,027 条**。
这个数远高于独立假设下的 0.0035%，说明三个模型高度相关——它们共用 ESM-2 表征与同一组
理化特征，这本来就是设计使然，不是异常。

长度（打分集）：min 5 / median 13 / P99 48 / max 50。

### 交付物

| 文件 | 内容 | 大小 |
|---|---|---|
| `cloud-gpu/results/v6v_summary_full.json` | 上面的全部分布、分位数、清单 | 小 |
| `cloud-gpu/results/v6v_unanimous.csv.gz` | 三票 ≥0.5 的 2,636,876 条（id/length/三模型均值/票数） | 34 MB |
| `cloud-gpu/results/v6v_strict.csv.gz` | 三模型同时过阈值的 63,027 条 | 790 KB |
| `cloud-gpu/results/wsh1hky-gpu-job-v6v-s{0,1,2}-*/part-s*.csv.gz` | 66 个原始分片（含 9 个种子列） | 486 MB |

复算命令：

```bash
python3 cloud-gpu/scripts/v6v_summarize.py --results cloud-gpu/results \
  --out cloud-gpu/results/v6v_summary_full.json \
  --keep-out cloud-gpu/results/v6v_unanimous.csv.gz --keep-votes 3 \
  --strict-out cloud-gpu/results/v6v_strict.csv.gz
```

### 又踩到两次同一个坑：静默丢弃大文件

分片跑完时报告写着 `parts: 22`，仓库里却只有 1 个 —— 两处 2 MiB 上限在吞文件：

| 位置 | 常量 | 后果 |
|---|---|---|
| `gpu-relay.yml` 收集步骤 | `max_bytes = 2 MB` | 2.7 MB 的分片全部丢弃 |
| `gpu_ctl.py` `_copy_small_outputs` | `MAX_GIT_FILE_BYTES = 2 MiB` | **真正的闸门**：工作流只看得到它已复制的文件 |

改法：工作流上限 8 MB / 单轮预算 400 MB；`gpu_ctl` 的闸门改成按作业可调
（`max_output_bytes` 或 env `GPU_RELAY_MAX_OUTPUT_BYTES`），默认仍是 2 MiB。
丢弃时打印文件名与大小，分片报告也带每个 part 的 name/bytes/sha256 清单。

三片的分片**没有重跑**：`only_id=collect-kernel -f kernel_ref=<owner/slug>` 从 Kaggle 把
已完成的 kernel 输出拉回来，走同一条发布路径，**不消耗 GPU**，三次都成功。

### 需要你知道的一点

打分集里有长度低到 **5 aa** 的序列（`<13 aa` 共 600.9 万，占 47%）。ESM-2 对这么短的肽给出
的表征极少，这类序列的分数**不能**和 20 aa 以上的放在同一个天平上比较；要对外报数，建议按
长度分层给出，或者单独标注。这不是本次打分的问题，是输入集本身的构成，但会直接影响解读。

### 长度分层：分数随长度单调下降

按长度切四档，把 66 个分片全部重读一遍：

| 长度 | 条数 | 占比 | M3 均值 | M3 ≥ 0.9224 | 三票 ≥0.5 |
|---|---|---|---|---|---|
| ≤9 | 3,541,759 | 28.0% | **0.431** | 3.94% | **32.76%** |
| 10–12 | 2,467,333 | 19.5% | 0.327 | 2.88% | 20.29% |
| 13–30 | 5,431,376 | 42.9% | 0.296 | 3.33% | 17.02% |
| >30 | 1,225,154 | 9.7% | **0.124** | 1.38% | **4.18%** |

M3 均值随长度**单调下降**，>30 aa 一档只有 0.124。

但看严选集（63,027 条）的长度构成，结论要分开说：

| 长度 | 严选集条数 | 占严选集 | 占输入 |
|---|---|---|---|
| ≤9 | 14,091 | 22.4% | 28.0% |
| 10–12 | 9,833 | 15.6% | 19.5% |
| 13–30 | 33,906 | **53.8%** | 42.9% |
| >30 | 5,197 | 8.2% | 9.7% |

两点要分清：

1. **「短序列占优」主要是 0.5 这条线造成的**。≤9 aa 的均值 0.431 正好骑在 0.5 附近，所以它
   容易拿到第三票；换成各自 checkpoint 阈值（0.78/0.91/0.92）之后，严选集里 13–30 aa 反而
   **超额代表**（53.8% vs 输入的 42.9%），≤9 aa 被压到 22.4%。对外报数用严选集，不要用
   「三票 ≥0.5」这个口径。
2. **>30 aa 一档确实被系统性打低**（M3 均值 0.124，严选集里仅 0.42% 入选）。这是本次打分
   暴露出的一个待解释现象，**不是**「长肽没有活性」的证据，也**不能**反过来推「短肽更好」——
   长度与分数在这里纠缠在一起，机理未验证。写进论文时按长度分层报告，别把四档混成一个
   AUC 或一个阳性率；如需合并，需先做长度匹配的对照。

分层数据：`cloud-gpu/results/v6v_by_length.json`

---

## 四模型共识：这条路可行，但要说准它是什么

**思路**：马跃三模型都通过的肽 → 再用本模型筛 → 得到「四模型都通过」的肽。

**可行性**：已经做完了。输入集（12,665,622 条）本身就是马跃三模型 >0.5 的交集，本模型三模型
再各自过 checkpoint 阈值，得到的就是那张表：**63,027 条**。

但要接受三件事，否则这个数会被当成它撑不起的结论。

### 一、四个模型同意，不等于四份独立证据

在本模型内部按独立假设复算：

| 组合 | 实际同时通过 | 独立预期 | 富集 |
|---|---|---|---|
| M1 & M2 | 95,650 | 13,822 | 6.9× |
| M1 & M3 | 89,178 | 14,401 | 6.2× |
| M2 & M3 | 201,886 | 12,638 | 16.0× |
| 三者同时 | **63,027** | 446 | **141×** |

同一套 ESM-2 表征、同一批理化特征、同一类训练标签，模型之间高度相关。所以「再多一个模型也
同意」提供的独立信息远小于直觉。正确说法是：**四模型共识候选**，不是「四模型验证通过的 AMP」。

这并不否定这条路——Ma et al. 2022（Nat Biotechnol 40:921–931）的全票制正是先例：2,349 → 216
条送合成 → **181 条有活性（>83%）**。共识策略的价值要靠**实验**兑现，不是靠模型数目堆出来。

### 二、马跃的原始分数没有随数据集过来

FASTA 头部只有 `>three_vote_XXXXXXX`，不含任何模型分数。所以现在能做到的是
「马跃三票（二值门槛）+ 本模型三模型连续分数排序」，做不到四个模型分数的真正融合排序。
若要后者，需要回去取马跃每个模型的逐条输出。

### 三、交集有长度偏倚，直接送合成会挑到碎片

| 长度 | 共识集条数 | 占共识集 | 占输入 |
|---|---|---|---|
| 1–9 | 14,091 | 22.4% | 28.0% |
| 10–12 | 9,833 | 15.6% | 19.5% |
| 13–30 | 33,906 | 53.8% | 42.9% |
| 31+ | 5,197 | 8.2% | 9.7% |

本模型对长肽系统性打低（>30 aa 仅 1.38% 过 M3 阈值），于是共识集里 31+ 略欠、1–9 仍占 22.4%。
5–9 aa 的片段送合成意义有限，且 ESM-2 对这么短的序列几乎没有可用表征。

### 怎么用才站得住

1. **口径定死**：四个门槛都取 0.5 → 2,636,876 条；各自 checkpoint 阈值 → **63,027 条**。两者
   差 42 倍，不能混着说。对外用后者。
2. **排序不用「与」用「最小分」**：一条 0.99/0.99/0.92 和一条 0.93/0.93/0.93 都被算作"通过"，
   但前者更好。所以按**三者最小值**排序，而不是按通过/不通过二值切。
3. **按长度分档排序**，别做全局 top-N（否则前面全是短片段）。
4. **叫候选，不叫确认**；external AUROC 0.548、弱背景 0.96–0.97 一并披露。

### 交付物

| 文件 | 内容 |
|---|---|
| `cloud-gpu/results/v6v_four_model_consensus.csv.gz` | 63,027 条，含三模型均值、min_score、mean_score、档内排名 |
| `cloud-gpu/results/v6v_four_model_consensus_top2000.csv` | 每档前 2,000 条（共 8,000 条），可直接拿去挑 |
| `cloud-gpu/results/v6v_four_model_consensus.json` | 门槛、各档构成、min_score 分布、口径声明 |

命令：

```bash
python3 cloud-gpu/scripts/v6v_consensus_table.py \
  --strict cloud-gpu/results/v6v_strict.csv.gz \
  --out cloud-gpu/results/v6v_four_model_consensus.csv.gz --top-per-band 2000
```
