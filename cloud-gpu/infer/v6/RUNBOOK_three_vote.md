# 三票结果 → v6 打分：执行手册

**状态：就绪，等输入。** 代码、自检、作业脚本全部完成并验证过；只差 1266 万条候选的 FASTA。

---

## dataset 引用

**`wsh1hky/amp-three-vote`** —— 12,665,622 条，168,291,387 B，SHA-256 `27cc7bb6…6b1e1d`。
直接用作 `dataset_sources`。

## 0. 前置条件核对

| 项 | 状态 | 证据 |
|---|---|---|
| 推理包可以独立运行 | ✅ | `selftest.py` 25/25 通过，不需要 leanrea、不需要网络 |
| 架构与发布权重一致 | ✅ | 重建 checkpoint 与发布版差 **0.05–0.07%**（496,157 / 1,987,794 / 2,032,320 B） |
| 特征与原实现逐位相同 | ✅ | 210 条肽（含 10 条边界用例），`max|d| = 0` |
| 架构 state_dict 与上游一致 | ✅ | M1 4 / M2 27 / M3 33 个张量，顺序与形状全同 |
| 输入过滤、断点续跑、阈值模式 | ✅ | 端到端实测通过 |
| 9 个 .pt + scaler 存在 | ✅ | release `v6.1-r5-20261130`，`gh release view` 可查 |
| **候选 FASTA** | 🟡 **已导出、未上传** | 12,665,622 条唯一序列，168.3 MB，服务器 `/mnt/hpc/.../r203_three_vote_20270101-184251_20549/data/three_vote.fasta.gz`；卡在"服务器 → Kaggle"一段，见 §0.6 |

---

## 0.5 数据现状（2026-12-05 服务器导出，实测）

| 项 | 值 | 来源 |
|---|---|---|
| 记录数 | **12,665,622，全部唯一** | Slurm 127787，`COMPLETED / 0:0`，2 分 54 秒 |
| 压缩体积 | **168.3 MB** | 服务器实测 |
| 非标准氨基酸 / 空记录 / 重复 header | **0 / 0 / 0** | 服务器校验 |
| 长度 | **min 5 / 中位 13 / P90 30 / P99 48 / max 50** | 服务器实测 |
| **长度分层（实数，非估算）** | **<13 aa: 6,009,092（47.4441%）· 13–30: 5,431,376（42.8828%）· >30: 1,225,154（9.6731%）** | R203 实际序列统计，三层闭合到 12,665,622 |
| SHA-256 | `27cc7bb6723ee0e2a132fd4ca51e7eb7e2ab802f9e1d7bb6023d26de536b1e1d` | 服务器导出 |
| 精确字节数 | 168,291,387 | 服务器导出 |
| 服务器路径 | `/mnt/hpc/home/25menglei/25wenshaohua/amp_analysis/r203_three_vote_20270101-184251_20549/data/three_vote.fasta.gz` | R203 回执 |

### 长度分布修正：13/30/48，不是 11/27/46

这是本次交接最重要的一条，直接改变了两个结论。

**为什么不同**：11/27/46 是 **160,215,813 条去重全集**的分布；13/30/48 是**三票一致子集**的分布。
子集长度系统性偏长——因为长肽更容易同时满足三个模型。这是选择效应，不是错误。

**我之前的 preflight 会把你的文件判为不合格**，因为它把 11/27/46 写成了硬失败条件。
已修（`e823` 之后的版本）：

- 长度分位数偏离 → **警告**，不阻断
- 记录数偏离 → **警告**，不阻断
- 只有「空记录」「非标准氨基酸超阈值」才**阻断**
- `--strict` 才会把所有警告升级为错误

理由写进代码注释了：分位数是**描述性事实**，不是缺陷。用描述性事实拒绝一份好数据，本身就是 bug。

---

## 0.6 服务器 → Kaggle：三条路，按可行性排序

沙箱这一端出不了网（`curl` 对任何白名单外主机返回 `000`），所以上传必须从服务器发起。

### 先跑一次诊断：`check_transfer_paths.sh`

在你服务器上（不是这里）：

```bash
cd /path/to/rea/cloud-gpu/infer/v6 && ./check_transfer_paths.sh
```

它回答三个决定性问题，**且不打印任何凭据**（remote URL 会被 sed 打码，token 只进 header）：

1. remote 是 `https://` 还是 `git@`（SSH）——**SSH 意味着 git push 能用但 GitHub API 不通，Release 建不了也填不了**
2. `api.github.com` / `uploads.github.com` 从这台机器通不通——**push 成功不代表这两个通**
3. 现有认证是否真带写权限（读 `permissions.push`，不是从"曾经 push 成功"推断）

输出贴回来即可，里面没有密钥。

> 顺带纠正我自己的一个推断：我之前说"HTTPS remote 就能传 Release"——**这个推断不成立**。
> git push 与 Release API 是两个不同的端点、不同的权限面。必须实测。

### 路径 A：服务器有 pip（推荐，全自动）

```bash
python3 -m pip install --user kaggle
export PATH="$HOME/.local/bin:$PATH"
mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json

cd /path/to/rea/cloud-gpu/infer/v6
./upload_to_kaggle.sh \
  /mnt/hpc/home/25menglei/25wenshaohua/amp_analysis/r203_three_vote_20270101-184251_20549/data/three_vote.fasta.gz \
  amp-three-vote
```

`kaggle.json`：Kaggle → 头像 → Settings → API → Create New API Token（浏览器，30 秒）。
无 root 也可，`--user` 装到 `~/.local`。HPC 登录节点通常不允许 `pip install` 到系统目录，但不拦 `--user`。

脚本先跑 preflight（期望值已改为 13/30/48），再 push。最后打印 `用户名/amp-three-vote`，把它给我。

### 路径 B：服务器没有 pip（零工具，最稳）

```bash
# 服务器上
scp /mnt/hpc/.../three_vote.fasta.gz 你的电脑:/tmp/
# 浏览器里
kaggle.com → Datasets → New Dataset → 拖进去 → 标题 amp-three-vote → Create
```

**服务器上一个包都不用装，任何密钥都不离开你的电脑。** 168 MB 浏览器上传完全在 Kaggle 限制内。
这条路的成本只有一次 scp，比在 HPC 上折腾 pip 源更快。

### 路径 C：已经有能出网的 URL

作业支持 `V6V_URL`（任意 HTTP(S)，可配 `V6V_SHA256` 校验）。你给我链接即可。

### 路径 D：0amp release → Actions → 私有 Kaggle dataset（两个会话协作的正规解）

这条路的形状是对的，但**卡点不在我这边能不能收，而在两处硬约束**。先给实测结论：

| 尝试 | 结果 |
|---|---|
| `gh release create`（api.github.com） | ✅ 成功（已建并删除试探用的 draft） |
| `gh release upload`（uploads.github.com） | ❌ **EOF**，`curl` 直接 `000` |
| 读回 release 资产（objects.githubusercontent.com） | ❌ `000` |

**我能建一个空容器，但字节进不去，也读不出来。** 这跟之前 weights-release 两次失败是同一个根因，不是权限问题。

**第二个约束更硬**：即使端点可用，**服务器也没有 `rea` 的凭据**。往 `rea` 的 release 上传需要 `rea` 的 token；服务器手上只有 `0amp` 的。所以这条路本来就需要一个新的、指向 `rea` 的凭据——而那正是不能放进聊天或仓库的东西。

**可行的形态（凭据放在 Actions secrets，两处都不违反"密钥不落地"）**：

```
服务器（有 0amp 写权限）
   └─ 把 three_vote.fasta.gz 传到 0amp 的 release asset
        └─ rea 的 Actions（.github/workflows/fasta-ingest.yml）
             ├─ 用 ZEROAMP_TOKEN（只读 Contents）下载
             ├─ 校验 size / sha256 / gzip 完整性 / 序列 preflight
             └─ 用已有的 Kaggle 凭据创建私有 dataset
                  └─ 我入队打分作业，dataset_sources 挂载
```

要跑通，需要你做两件事：

1. **在 `rea` → Settings → Secrets and variables → Actions 添加 `ZEROAMP_TOKEN`**
   （fine-grained PAT，只给 `0amp` 的 `Contents: Read`）。**不要**贴到聊天里，也不要提交进仓库。
2. **确认服务器能调 GitHub API**：跑 `check_transfer_paths.sh`，看 protocol、两个端点可达性、`permissions.push`。
   - `https://` + `uploads.github.com` 可达 + `push: true` → 这条路通
   - SSH-only，或 `uploads.github.com` 不通，或 `push: false` → **这条路走不通**，回退到 A/B

工作流已写好并验证 YAML：`.github/workflows/fasta-ingest.yml`。
默认 `dry_run: true`，第一次只下载+校验不建 dataset——**先确认这 168 MB 完整到位，再谈上传**。

### 为什么我还是推荐路径 A/B

路径 D 需要：服务器能调 API + 一个新 secret + 一次 workflow 运行。路径 A 只需要一个 `kaggle.json`，路径 B 只需要一次 `scp`。
**两条都少一个环节，且不涉及第三方仓库中转。** 路径 D 的价值在于"不需要你动笔记本"。

---

### 服务器没有 gh / rclone 不是问题

`gh` 用来发 release 附件，`rclone` 用来同步 Drive。**两条都不需要**：
Kaggle dataset 走 `kaggle` CLI 或浏览器。别为了这两条去装工具。

### 授权：数据集默认标 `other`，不是 CC0

Kaggle 的 `dataset-metadata.json` 要求一个 license 字段。脚本默认填 **`other`**，
不填 CC0——给别人的未发表研究数据指定开放许可，是脚本不该替你做的决定。
要 CC0 就显式传 `DATASET_LICENSE=CC0-1.0`。

### 关于「给 rea 写权限」

那条回执判断有偏差，说明一下：

- **我这边对 `rea` 有写权限**，本轮已推送 3 个提交（`40683c48`、`f24b889e`、`e8385489`）
- 403 是**另一个会话的 GitHub 集成**拿到的，它的作用域不含写，不是仓库设置问题
- **而且即使有写权限也不解决问题**：release 附件需要从**服务器**上传，而服务器没有 gh、也没有 `rea` 的凭据。写权限在这条链上不是瓶颈

所以**不需要去 Arena 重连 GitHub**。瓶颈是服务器到 Kaggle 那一段，而它只需要一个浏览器或一次 `pip install --user`。

---

## 1. 执行路径（在 dataset 就绪之后）

### 路径 A：GPU 作业（推荐，走 relay）

**不要直接提交 queue.json** —— 首次 pilot 之前先确认预算。步骤：

1. 把 FASTA 放进 Kaggle dataset，或上传 Drive 拿到 file id
2. 在 `cloud-gpu/jobs/queue.json` 的 `jobs` 数组末尾加入：

```json
{
  "id": "v6v-pilot-20261205",
  "provider": "kaggle",
  "mode": "run",
  "accelerator": "NvidiaTeslaT4",
  "script_path": "cloud-gpu/jobs/v6_predict_three_vote.py",
  "script_args": [],
  "extra_pip": ["fair-esm"],
  "serve_minutes": 60,
  "wait": true,
  "status": "queued",
  "created_at_utc": "2026-12-05T00:00:00Z",
  "note": "AD 项目 stage 2：三票候选 v6 打分。先跑 2 万条 pilot 测吞吐与分数分布，不进入全量。"
}
```

3. push `queue.json` 触发中继
4. 看 `v6v_report.json` 里的 `pilot.projected_full_hours`

**只有 projected < 12 h 才进入全量。** 作业本身会强制这一条（`V6V_BUDGET_HOURS`）。

pilot 通过后，把同一个作业的 `note` 改成全量描述、`serve_minutes` 提到 720、
`V6V_PILOT_ONLY` 不设，再提交一次。

### 路径 B：手动 Kaggle

```bash
pip install -r requirements.txt gdown
python predict.py --fasta candidates.fasta.gz \
  --weights v6_weights/model --scaler v6_weights/features/biophys_scaler.joblib \
  --out-dir scores/ --device cuda --batch-size 256 --limit 20000 --compact
# 看吞吐，估算全量时间；再决定是否去掉 --limit
```

---

## 2. 预算

| 项 | 估计 | 依据 |
|---|---|---|
| 待打分序列 | 12,665,622 | 三票一致 |
| 单条 ESM-2 t12 前向 | ~1–3 ms（T4） | **未在本数据集实测**，pilot 会给真值 |
| 全量 GPU 时间 | **10–11 h** | 按 3 ms/条；额度 16.77 h |
| 理化特征（CPU） | 14 min 单核 / 2 min 8 核 | 本包实测 15,381 条/s |
| 输出体积 | ~1.3 GB（宽表）/ ~160 MB（`--compact`） | 12.67M × 100 B / 13 B |

**如果 pilot 投影超过 12 h，先聚类再打分。** 但**代表序列数不能预先给**：取决于相似度与
覆盖度阈值，且 smORF 家族内部分歧大，收益远低于直觉——文献在 306 万条 sORF 蛋白上做
95%/95% 聚类只削减 18.6% [Nature Commun 2026]。先定阈值、跑一次 `mmseqs2 easy-cluster`
拿到实测条数，再据此估 ESM 前向时间。**不要沿用"约 130 万"这个估算值。**

---

## 3. 验收标准（写论文前必须逐条看）

| 检查 | 警戒值 | 说明 |
|---|---|---|
| 输入过滤率 | 非标准氨基酸 > 0.1% 需查上游 | 用户报过 0 条，若出现说明 FASTA 混入了别的来源 |
| M3 分数分布 | 若 P50 > 0.9 或 < 0.1 | 双峰塌缩说明域偏移，模型没在"犹豫" |
| 三模型一致性 | M1/M2/M3 的均值两两 Spearman | 若 > 0.95，"四个模型"实质是一个 |
| 与三票的一致性 | v6 通过的序列里三票通过比例 | 用来量化"同源集成漏检了多少" |
| 长度分布 | 中位 **13** / P90 **30** / P99 **48** | 三票子集的实测值。若与 11/27/46 比对会误判——那组是 160M 去重全集的 |

**第一条和第四条是论文的核心结果**，不是质检步骤。

> 注意：pilot 之后要做的第一件事，是把 M3 分数按**长度分层**看（<13 / 13–30 / >30）。
> P90 到了 30 aa，意味着至少 10% 的候选在质谱 21 aa 检出下限之上，
> 这与"中位 11 aa 基本测不到"是两回事。分层是唯一能说清这件事的方法。

---

## 4. 已知限制（写进论文）

1. **域偏移**：模型在 DBAASP/UniProt 上训练，AD 肠菌是不同分布。严格组成匹配负例下
   1% FPR 灵敏度仅 **0.3746**，release 自述"B 项未通过"。
2. **阈值不可迁移**：`.pt` 里的 0.9224 是训练分布上的值。对差异分析建议用 `raw`，
   只比较组间分数，不做绝对判定。
3. **测不到 ≠ 不存在**：预测出编码潜力 ≠ 肽真实表达 ≠ 在 AD 中起作用（Li et al. 2026）。

---

## 5. 输出怎么进论文

```
scores/part-*.csv.gz          → 每条候选的 M1/M2/M3 种子均值
        ↓ join reads 丰度
        ↓ ANCOM-BC2 + LinDA（主分析）
        ↓ 三模型一致性 + 与三票一致性（方法学结果）
```

**不要**把 v6 分数当作差异分析的输入矩阵直接喂给分类器。分数是"这条序列像不像 AMP"，
不是"这条肽在这个样本里有多少"。
