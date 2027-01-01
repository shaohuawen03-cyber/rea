# 三票结果 → v6 打分：执行手册

**状态：就绪，等输入。** 代码、自检、作业脚本全部完成并验证过；只差 1266 万条候选的 FASTA。

---

## 0. 前置条件核对

| 项 | 状态 | 证据 |
|---|---|---|
| 推理包可以独立运行 | ✅ | `selftest.py` 25/25 通过，不需要 leanrea、不需要网络 |
| 架构与发布权重一致 | ✅ | 重建 checkpoint 与发布版差 **0.05–0.07%**（496,157 / 1,987,794 / 2,032,320 B） |
| 特征与原实现逐位相同 | ✅ | 210 条肽（含 10 条边界用例），`max|d| = 0` |
| 架构 state_dict 与上游一致 | ✅ | M1 4 / M2 27 / M3 33 个张量，顺序与形状全同 |
| 输入过滤、断点续跑、阈值模式 | ✅ | 端到端实测通过 |
| 9 个 .pt + scaler 存在 | ✅ | release `v6.1-r5-20261130`，`gh release view` 可查 |
| **候选 FASTA** | ⬜ **缺** | 需要 12,665,622 条三票序列 |

---

## 0.5 数据怎么从你的服务器到 Kaggle（2026-12-05 核实）

### 这条链上每一段的网络可达性，都实测过了

| 一跳 | 能否 | 证据 |
|---|---|---|
| Arena 沙箱 → 你的 CPU 服务器 | ❌ **不通** | `curl` 对 example.com / google.com / 1.1.1.1 全部返回 `000`；DNS 能解析，出网被拦。仅有 5 个主机白名单 |
| Arena 沙箱 → kaggle.com | ❌ **不通** | 同上，`000`。所以不能在沙箱里 `kaggle datasets create` |
| Arena 沙箱 → `0amp` 分支 | ❌ **读不到** | 私有仓库，我的 GitHub App token 只授到 `rea`；clone 403，codeload 404 |
| GitHub Actions runner → Kaggle | ✅ **通** | `gpu-relay.yml` 最近一次成功运行 `2026-12-13`（分支 `arena/c02e1a50-rea`） |
| Kaggle kernel → 外网 | ✅ **通** | 现有作业能 pip 装 fair-esm、`gh release download` |
| Kaggle kernel → 你的服务器 | ❌ 不通 | 同理，你的服务器不在公网 |

**结论：没有任何一条路能让"我"直接拿到你服务器上的文件。** 也不存在"打通服务器"这个动作——沙箱没有到任何内网/公网主机的路由。唯一可行的起点是在**你的服务器上执行一条命令**。

### 最短路径：服务器 → Kaggle dataset（推荐）

在你服务器上：

```bash
pip install kaggle
mkdir -p ~/.kaggle && cp kaggle.json ~/.kaggle/ && chmod 600 ~/.kaggle/kaggle.json
# kaggle.json 从 Kaggle → 头像 → Settings → API → Create New API Token 拿

git clone --depth 1 -b arena/85a1409e-rea https://github.com/shaohuawen03-cyber/rea
cd rea/cloud-gpu/infer/v6
./upload_to_kaggle.sh /你的路径/three_vote.fasta.gz amp-three-vote
```

脚本会**先做 preflight**（`preflight_fasta.py`，零依赖）：数记录数、去重数、长度分位数、非标准氨基酸、空记录、重复 header、换行包裹。**不合格就拒绝上传**——1266 万条跑一天再发现文件错了，代价太高。

preflight 的期望值默认就是你这套数据：12,665,622 条 / 中位 11 / P90 27 / P99 46。

脚本最后会打印一个 `用户名/amp-three-vote`，把它给我。

### 备选：服务器 → Google Drive

如果 Kaggle 凭据不方便，Drive 也行（kernel 用 gdown 拉）。你告诉我 Drive file id，我在作业里换成 `V6V_DRIVE_ID`。

### 关于 `arena/28d8da92-0amp`

我读不到。如果那个分支里有你服务器上的中继/桥接方案，**把那个文件内容贴给我**，或者把仓库临时设为可读或把我加进去，我再判断能不能复用。但要注意：即使有现成的隧道，**沙箱这端仍然出不了网**，所以隧道对我没用——它对 GitHub Actions runner 或对你的服务器才有意义。

### 上传完成后我做什么

```json
{
  "id": "v6v-three-vote-20261205",
  "provider": "kaggle",
  "mode": "run",
  "accelerator": "NvidiaTeslaT4",
  "script_path": "cloud-gpu/jobs/v6_predict_three_vote.py",
  "script_args": [],
  "extra_pip": ["fair-esm"],
  "dataset_sources": ["<用户名>/amp-three-vote"],
  "serve_minutes": 720,
  "wait": true,
  "status": "queued",
  "created_at_utc": "2026-12-05T00:00:00Z",
  "note": "AD stage 2: v6 打分三票 1266 万条。先 2 万条 pilot 测吞吐与分数分布，超预算自动停。"
}
```

`dataset_sources` 由 relay 写进 `kernel-metadata.json`（`gpu_ctl.py` L706 支持），kernel 里就出现在 `/kaggle/input/amp-three-vote/`，而 `v6_predict_three_vote.py` 会递归搜 `/kaggle/input`。**不用再传第二遍。**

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

**如果 pilot 投影超过 12 h，先做 0.9 聚类。** 聚类到约 130 万代表序列可把
ESM 前向降到约 1.1 h，且不损失家族覆盖——这是文献标准做法，不是妥协。

---

## 3. 验收标准（写论文前必须逐条看）

| 检查 | 警戒值 | 说明 |
|---|---|---|
| 输入过滤率 | 非标准氨基酸 > 0.1% 需查上游 | 用户报过 0 条，若出现说明 FASTA 混入了别的来源 |
| M3 分数分布 | 若 P50 > 0.9 或 < 0.1 | 双峰塌缩说明域偏移，模型没在"犹豫" |
| 三模型一致性 | M1/M2/M3 的均值两两 Spearman | 若 > 0.95，"四个模型"实质是一个 |
| 与三票的一致性 | v6 通过的序列里三票通过比例 | 用来量化"同源集成漏检了多少" |
| 长度分布 | 中位 11 / P90 27 | 与用户提供的一致 |

**第一条和第四条是论文的核心结果**，不是质检步骤。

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
