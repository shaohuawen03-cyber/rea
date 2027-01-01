# 转交文本：三票 FASTA → Kaggle dataset

> 直接转发下面 `---` 之间的内容。

---

## 现状（已由我方实测确定，不必复核）

| 项 | 值 |
|---|---|
| 文件 | `/mnt/hpc/home/25menglei/25wenshaohua/amp_analysis/r203_three_vote_20270101-184251_20549/data/three_vote.fasta.gz` |
| 字节数 | **168,291,387** |
| SHA-256 | `27cc7bb6723ee0e2a132fd4ca51e7eb7e2ab802f9e1d7bb6023d26de536b1e1d` |
| 条数 | **12,665,622**（唯一序列） |
| 长度 | min 5 / median 13 / P90 30 / P99 48 / max 50 |
| 分层 | <13 aa 6,009,092｜13–30 aa 5,431,376｜>30 aa 1,225,154 |
| 聚类 | **未做** |

**不要再重新导出 FASTA，也不要重新跑 R203。** 这一跳只差"服务器 → Kaggle"。

## 我这边为什么做不了

我方沙箱只能访问 `api.github.com`（200）和 `github.com`（200）；`uploads.github.com`、
`objects.githubusercontent.com`、`kaggle.com` **全部 000**。实测 `gh release create` 能成功
（201）但 `gh release upload` 直接 EOF，建出来的 release 是空的。所以"我方建 release、你方上传、
我方下载再传 Kaggle"这条路在我方**已确认断路**，不要再按这个方案试。

**文件必须从服务器直接走到 Kaggle（或经一台能开浏览器的机器）。** 这一段只有你能做。

## 请先跑这三条，把输出贴回来（不含任何凭据）

```bash
cd /mnt/hpc/home/25menglei/25wenshaohua/amp_analysis/r203_three_vote_20270101-184251_20549/data
ls -l three_vote.fasta.gz
sha256sum three_vote.fasta.gz
gzip -t three_vote.fasta.gz && echo GZIP_OK
cd - >/dev/null 2>&1; cd ~ 2>/dev/null
git -C /path/to/0amp remote -v 2>/dev/null | sed -E 's#(://)[^@/]*@#\1***@#g'
curl -sS -o /dev/null -m 10 -w 'api=%{http_code}\n' https://api.github.com/
curl -sS -o /dev/null -m 10 -w 'uploads=%{http_code}\n' https://uploads.github.com/
curl -sS -o /dev/null -m 10 -w 'kaggle=%{http_code}\n' https://www.kaggle.com/
python3 -m pip --version 2>&1 | head -1
command -v kaggle || echo "no kaggle cli"
```

三条 `curl` 的输出决定走哪条路。**如果 `uploads=000`，说明服务器同样调不到附件端点，
GitHub Release 这条路在服务器端也是断的，直接走 A 或 B，不要再讨论 D。**

## 路径 A（推荐）：服务器装 kaggle CLI，直接推

上传 168 MB 只需要 **1核 2GB、几分钟**，不需要 GPU、不需要排队。

```bash
python3 -m pip install --user --upgrade kaggle

mkdir -p ~/amp-three-vote && cd ~/amp-three-vote
cp /mnt/hpc/home/25menglei/25wenshaohua/amp_analysis/r203_three_vote_20270101-184251_20549/data/three_vote.fasta.gz .
sha256sum three_vote.fasta.gz   # 必须等于上面那串

cat > dataset-metadata.json <<'JSON'
{
  "title": "AMP three-vote sORF candidates (R203)",
  "id": "<你的 kaggle 用户名>/amp-three-vote",
  "licenses": [{"name": "other"}]
}
JSON

kaggle datasets create -p . --dir-mode zip
```

`licenses` 我填的是 `other`——**不要替用户改成 CC0 或 MIT**，这是他的数据，许可由他定。

凭据：如果 `~/.kaggle/kaggle.json` 不存在，让用户自己去 kaggle.com → Account → Create New API Token
下载后放到 `~/.kaggle/`，`chmod 600`。**不要在对话里贴 token。**

已有同名 dataset 时改用 `kaggle datasets version -p . -m "R203 three-vote 12,665,622" --dir-mode zip`。

**完成后只需回传一个字符串**：`<用户名>/amp-three-vote`。

## 路径 B（备用）：scp 到笔记本，浏览器拖入

服务器出不了网、或 pip 装不上时用这条：

```bash
# 在笔记本上执行
scp 25wenshaohua@<服务器>:/mnt/hpc/.../data/three_vote.fasta.gz ~/Downloads/
```

然后 kaggle.com → Datasets → New Dataset → 拖入文件 → 填 title → **Licence 选 Other** → Create。
上传完成后把 `<用户名>/<dataset-slug>` 回传。

路径 B 的优点：不需要任何服务器出网权限，也不需要装东西。缺点是要人工点几下。

## 验收（我方收到 dataset ref 后会做）

我方会在作业启动时 `urllib` 流式下载 `three_vote.fasta.gz` 并校验 SHA-256（
`cloud-gpu/jobs/v6_predict_three_vote.py` 已支持 `V6V_URL` / `V6V_SHA256`），
再用 `preflight_fasta.py` 核对三层精确条数。哈希对上就直接开跑 v6。

## 三条硬约束，请不要违反

1. **不要把 168 MB 塞进 git 历史。** 单文件超 GitHub 100 MB 上限，push 会被拒，且历史无法瘦身。
2. **不要重新导出或重新去重。** 12,665,622 这个数字和三层计数是我方后续所有校验的锚点，
   换一个文件就等于所有校验失效。
3. **不要为了"减小体积"而采样或截断。** 12.67M 条对 Kaggle 不是负担（gzip 后 168 MB），
   但采样会破坏论文里"三票全集"的表述。

## 我方已就绪、等这一跳的部分

- `cloud-gpu/infer/v6/`：权重加载、ESM-2 前向、三层特征、25/25 自检，全部通过
- `cloud-gpu/jobs/v6_predict_three_vote.py`：支持 URL 直下 + 哈希校验，`--compact` 输出约 160 MB
- 吞吐实测 **15,381 条/s 单核** → 12.67M 条约 14 min 单核、2 min 8 核
- `gpu_ctl.py` 已支持 `dataset_sources` 挂载，Kaggle 侧不用改代码

**所以拿到 dataset ref 之后，从"回传 ref"到"出分数"是几分钟的事，唯一的未知只有这一跳。**

---

（发完这段即可。我方不需要 0amp 的任何写权限，也不会碰 0amp 分支。）
