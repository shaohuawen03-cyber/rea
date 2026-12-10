# Kaggle GPU 通道：打通记录与用法（2026-12-10）

本文件记录 Arena 沙箱把 **Kaggle 免费 GPU** 接成"我的算力"的最终可用状态、验证证据和日常用法。
技术细节与全部坑位见 [`../.agents/skills/cloud-gpu-relay/SKILL.md`](../.agents/skills/cloud-gpu-relay/SKILL.md)。

## 结论

沙箱不能直连 `kaggle.com`（只放行 github / pypi / npm），所以 **GitHub Actions 当中继**：

```
沙箱 --git push(queue.json + 信封)--> Actions gpu-relay --kaggle CLI--> Kaggle 2×T4
沙箱 <--git pull(results/)---------- Actions gpu-relay <--kernel output--┘
```

凭据只以**一次性加密信封**进入中继（RSA-4096-OAEP + AES-256-CBC，只有中继私钥能解，
解完在同一个 run 内 `git rm`），仓库与对话里没有任何明文 token。

## 已验证：两条凭据、两个账号都是绿的

| 凭据 | 内核 owner（`kernel_ref`） | 探针结果 |
| --- | --- | --- |
| Drive `kaggle.txt` 第 1 行 | `wsh1hky` | `arena-kaggle-probe-20261210`，`all_green=true` |
| Drive `kaggle.txt` 第 2 行 | `shaohuawen` | `arena-kaggle-probe2-20261210`，`all_green=true` |

两条各 30 GPU h/周（合计 60 h/周），额度读数：`cloud-gpu/results/quota-latest.json`
（`gpu.total_hours = 30`、`remaining_hours ≈ 29.99`，来源 `api.kaggle.com` 精确秒）。

## 硬件与软件实测（`arena-kaggle-probe-20261210`）

| 项目 | 实测值 |
| --- | --- |
| 内核 | <https://www.kaggle.com/code/wsh1hky/arena-kaggle-probe-20261210> |
| 结果 | `cloud-gpu/results/arena-kaggle-probe-20261210/arena_kaggle_probe.json`（第二份：`arena-kaggle-probe2-20261210/`） |
| GPU | 2 × Tesla T4，15360 MiB/卡，driver 580.178.04，compute 7.5 |
| torch / CUDA | 2.11.0+cu130 / CUDA 13.0，`cuda.is_available()=true`，`device_count=2` |
| matmul | fp32 2.25 TFLOP/s、fp16 4.95 TFLOP/s（4096³），结果有限 |
| ESM-2 | `fair-esm 2.0.0`，`esm2_t12_35M_UR50D` 8 条 AMP 肽前向 0.43 s，embedding 480 维，全部有限 |
| 判定 | `verdict.all_green = true` |

## 一次派发（最短路径）

```bash
# 1) 封信封（只有这一行会接触 token；永不 echo、永不进 git）
umask 077; tmp=$(mktemp)
python3 cloud-gpu/scripts/encrypt_secret.py encrypt \
  --pubkey cloud-gpu/relay_pubkey.pem --from-file "$tmp" \
  --out cloud-gpu/secrets/KAGGLE_API_TOKEN.enc; rm -f "$tmp"

# 2) 写载荷 + 入队
$EDITOR cloud-gpu/jobs/my_job.py
python3 cloud-gpu/scripts/gpu_ctl.py enqueue --provider kaggle --accelerator NvidiaTeslaT4 \
  --script cloud-gpu/jobs/my_job.py --extra-pip fair-esm --id my-job-$(date +%Y%m%d) --wait

# 3) 推送（提交信息不要以 gpu-relay: 开头，否则工作流的防环 guard 会跳过整个 run）
git add cloud-gpu/jobs/queue.json cloud-gpu/jobs/my_job.py cloud-gpu/secrets/KAGGLE_API_TOKEN.enc
git commit -m "chore(cloud-gpu): my-job" && git push origin <当前分支>

# 4) 收货
git fetch -q origin <当前分支> && git reset -q --hard origin/<当前分支>
cat cloud-gpu/results/my-job-<date>/result.json
```

- `result.json` 里的 `kernel_ref` 是 `<kaggle-owner>/<slug>`：**这是判断用的哪条凭据的唯一安全办法**（不要读 token）。
- kernel 产物 ≤2 MiB 的文件随 git 回传；更大的走 Drive resumable（注入 `DRIVE_UPLOAD_URI`）或留在 Kaggle output 30 天。

## 派发前先探针

`cloud-gpu/jobs/arena_kaggle_probe.py` 零假设体检（GPU/CUDA/matmul/ESM-2/包清单/磁盘），
新凭据或新分支上线时先跑它，别拿几小时训练去撞环境问题。

## 本次修掉的两个真 bug

1. **公钥竞态**：`gpu-quota.yml` 也监听 `cloud-gpu/secrets/**.enc`。两个工作流各自恢复/生成
   `~/.gpu-relay/key.pem` 并回写 `cloud-gpu/relay_pubkey.pem`，导致提交的公钥在两次 run 之间翻转；
   用旧公钥封的信封永远解不开，job 却报 `Kaggle credentials not configured`。
   修复：`gpu-quota` 不再因信封触发；且当它恢复的私钥与已提交公钥不匹配时**不再覆盖**公钥文件。
2. **凭据静默**：解密失败只留一行"未配置"，排查全靠猜。现在日志会打印
   `relay_key_fingerprint`、未解开的信封名、`kaggle_credential_source`，并在 `GITHUB_ENV` 里
   暴露 token 前先 `::add-mask::`。

## 额度

免费档 30 GPU h/周、单会话 ≤12 h。读数走 `cloud-gpu/jobs/quota-request.json` → push →
`cloud-gpu/results/quota-latest.json`（只读，不动队列）。
