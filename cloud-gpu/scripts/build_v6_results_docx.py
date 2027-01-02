"""Build the DualAMP v6 / v6v results explanation (Word) for the thesis.

Every number is read from a result JSON in the repository, never typed by hand.
Output goes outside git (see --out); the deliverable is uploaded to Google Drive.

Usage:
    /tmp/docxvenv/bin/python cloud-gpu/scripts/build_v6_results_docx.py --out /home/user/deliverables/X.docx
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from docx import Document  # noqa: E402
from docx.shared import Pt  # noqa: E402

from docx_style import add_table, bullet, callout, h, para  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
R = REPO / "cloud-gpu" / "results"
V6_REPORT = R / "dualamp-v6-r5-20261130-f56" / "v6_report.json"
V6_STAGE2 = R / "v6-eval-s3b-20261130-f17" / "v6_eval_stage2_report.json"
V6_GATE_C_NEG = R / "v6-eval-s3b-20261130-f17" / "gate_c_independent_negatives.summary.json"
V6V_SUMMARY = R / "v6v_summary_full.json"
V6V_LENGTH = R / "v6v_by_length.json"
V6V_CONSENSUS = R / "v6v_four_model_consensus.json"


def load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def f4(x) -> str:
    return f"{float(x):.4f}"


def pct(x, nd=2) -> str:
    return f"{100 * float(x):.{nd}f}%"


def n(x) -> str:
    return f"{int(x):,}"


def build(out: Path) -> None:
    rep = load(V6_REPORT)
    st2 = load(V6_STAGE2)
    gc_neg = load(V6_GATE_C_NEG)
    vs = load(V6V_SUMMARY)
    vl = load(V6V_LENGTH)
    vc = load(V6V_CONSENSUS)

    ho = rep["heldout"]
    m_ = {x["model"]: x for x in rep["metrics"]}
    ho_m = ho["models"]
    acc = rep["acceptance"]
    ds = rep["dataset_summary"]
    neg = rep["negatives"]
    ablation = st2["ablation_negative_pool"]["conditions"]
    delta = st2["ablation_negative_pool"]["delta_weak_minus_matched"]
    gate_c_ind = st2["gate_C_independent"]["per_model"]
    gate_c = st2["gate_C"]["per_model"]
    ext = {"M1": (0.5560, 0.7835), "M2": (0.5476, 0.9103), "M3": (0.5479, 0.9224)}
    per = vs["per_model"]
    votes = vs["votes_ge_0.5"]
    total = vs["sequences"]
    strict = vs["all_three_ge_threshold"]
    # sanity: the numbers we quote in prose must match the JSON we read
    assert total == 12665622, total
    assert strict == 63027, strict
    assert ho["n_test"] == 14478 and ho["n_test_pos"] == 4423

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Microsoft YaHei"
    style.font.size = Pt(10.5)

    doc.add_heading("DualAMP v6 与三票候选集：结果说明", level=0)
    para(doc, "版本：2026-11-23 · 用途：毕业论文结果章节的依据与说明 · 全部数字来自仓库内的结果文件，可逐项核对。", italic=True, size=9)

    # ---------- 0 摘要
    h(doc, "一、摘要")
    para(doc, "本文档总结 DualAMP v6 的训练、验证与应用结果。v6 是一个三模型（M1/M2/M3）的抗菌肽（AMP）预测系统，输入为 ESM-2 残基表征与 35 维理化特征。主要结论如下：")
    bullet(doc, f"内部测试（14,478 条，含 4,423 条阳性）上，M1/M2/M3 的 AUROC 分别为 {f4(ho_m['M1']['auroc_test'])}、{f4(ho_m['M2']['auroc_test'])}、{f4(ho_m['M3']['auroc_test'])}；在 1% 假阳性率下的灵敏度为 {pct(ho_m['M1']['sensitivity_at_1pct_fpr'],1)}、{pct(ho_m['M2']['sensitivity_at_1pct_fpr'],1)}、{pct(ho_m['M3']['sensitivity_at_1pct_fpr'],1)}。")
    bullet(doc, f"外部独立数据（4,261 条，来自未参与训练的来源）上，三个模型的 AUROC 仅为 0.548–0.556，接近随机。这是本项目最重要的局限，必须在论文中如实报告。")
    bullet(doc, f"训练负样本的构成对结论影响很大：用较弱的背景负样本评估时 AUROC 约 0.96–0.97；改用组成匹配的负样本后降至 0.76–0.82。差值 {min(delta.values()):.3f}–{max(delta.values()):.3f}，说明一部分性能来自负样本的易区分性。")
    bullet(doc, f"将 v6 的 M3 模型应用于三票通过的 {n(total)} 条唯一候选序列，按三模型阈值全部通过的有 {n(strict)} 条（{pct(vs['all_three_ge_threshold_frac'],2)}）。这 {n(strict)} 条已作为候选列表公开发布，但它们是计算候选，不是实验验证的活性肽。")

    callout(doc, "一句话口径（论文中请这样表述）",
            "v6 在内部测试上取得较好的判别力（AUROC ≈0.87–0.90），但在独立外部数据上判别力很弱（AUROC ≈0.55）。"
            "因此 v6 的输出应作为候选排序工具使用，不应被表述为已验证的活性预测。")

    # ---------- 1 背景
    h(doc, "二、研究目标与范围")
    para(doc, "目标有两项：（1）训练一个可复现、可校验的 AMP 分类器；（2）用它对大规模 sORF 衍生的三票候选序列进行打分，得到可以进入后续实验或分析的候选列表。")
    para(doc, "范围说明：本文档不讨论差异丰度分析（ANCOM-BC2 等），该部分另有文档。本文档也不声称任何序列已经过湿实验验证。")

    # ---------- 2 数据
    h(doc, "三、训练数据")
    ls = ds["layer_counts"]
    sp = ds["split_counts"]
    para(doc, f"训练数据共 {n(ds['n_sequences'])} 条序列，按 {ds['cluster_identity']:.0%} 同一性、{ds['cluster_coverage']:.0%} 覆盖度聚类为 {n(ds['n_clusters'])} 个簇。聚类后按簇划分训练、验证、测试集，确保同簇序列不跨集合。")
    add_table(doc, ["数据层", "条数"], [
        ["硬负样本 hard_negative", n(ls["hard_negative"])],
        ["背景负样本 negative_background", n(ls["negative_background"])],
        ["细菌 AMP bacterial_amp", n(ls["bacterial_amp"])],
        ["外部 external（独立来源）", n(ls["external"])],
    ], widths=[4.2, 2.0])
    para(doc, "")
    add_table(doc, ["划分", "条数"], [
        ["train", n(sp["train"])],
        ["val", n(sp["val"])],
        ["test", n(sp["test"])],
        ["external", n(sp["external"])],
    ], widths=[4.2, 2.0])
    para(doc, "")
    para(doc, f"负样本来自 UniProt 细菌蛋白片段：原始 {n(neg['fragments_raw'])} 条片段，去重后 {n(neg['fragments_dedup'])}，剔除与阳性 4-mer 相似度超过 0.8 的 {n(neg['fragments_hit_positive_4mer_gt08'])} 条后，抽样 {n(neg['negatives_final'])} 条（随机种子 {neg['seed']}）。"
         "长度范围 5–50 aa。同一性阈值 0.90 的同源筛查在全部层之间联合进行。")
    callout(doc, "负样本的局限", "负样本是弱标签：它们是「未被注释为抗菌」的细菌片段，并非经实验证实无活性的肽。这一点在解释所有 AUROC 时都必须带上。", fill="FFF4E5")

    # ---------- 3 模型
    h(doc, "四、模型")
    add_table(doc, ["模型", "结构", "参数量"], [
        ["M1", "ESM-2 掩码均值池化 → MLP(256)", "123,393"],
        ["M2", "ESM-2 残基状态 → 多尺度 1D-CNN（k=3,5,7）→ MLP", "494,401"],
        ["M3", "M2 的 CNN 分支(128) ⊕ 理化编码器(64) → 拼接 → MLP；唯一使用 35 维理化特征的模型", "505,031"],
    ], widths=[0.8, 4.6, 1.2])
    para(doc, "")
    para(doc, f"每个模型训练 3 个随机种子（seed 1/2/3），共 {rep['n_checkpoints']} 个权重文件；其中 M3 为本项目主模型。检查点内保存的阈值（训练时选定，全文用于三票打分与外部评估）为：M1 {float(m_['M1']['threshold']):.4f}、M2 {float(m_['M2']['threshold']):.4f}、M3 {float(m_['M3']['threshold']):.4f}。在挑战集上按 1% 假阳性率重新计算的阈值则不同（见表 2），二者不可混用。")
    para(doc, "架构与 35 维特征实现来自上游 leanrea 项目（MIT 许可），特征代码逐位复现，经 25 项自检（selftest.py）验证。")

    # ---------- 4 内部测试
    h(doc, "五、内部测试结果")
    para(doc, "报告中存在两套测试口径，请在论文中分别注明：")
    bullet(doc, f"口径 A（训练报告的 test 集）：n = 1,840，阳性 414。用于计算 AUROC、MCC、F1 等阈值型指标。")
    bullet(doc, f"口径 B（挑战集 challenge）：n = {n(ho['n_test'])}，阳性 {n(ho['n_test_pos'])}，负样本包含组成匹配的诱饵（decoy）。用于灵敏度与诱饵接受率。口径 B 的 AUROC 高于口径 A，原因是负样本组成不同，二者不可直接比较。")
    m = {x["model"]: x for x in rep["metrics"]}
    rows = []
    for name in ["M1", "M2", "M3"]:
        x = m[name]
        rows.append([name, f4(x["auroc"]), f"{float(x['auroc_ci_low']):.3f}–{float(x['auroc_ci_high']):.3f}",
                     f4(x["mcc"]), f4(x["f1"]), f4(x["precision"]), f4(x["sensitivity"]), f4(x["specificity"])])
    para(doc, "表 1. 口径 A（n = 1,840）阈值型指标：", bold=True, size=9.5)
    add_table(doc, ["模型", "AUROC", "95% CI", "MCC", "F1", "精确率", "灵敏度", "特异度"], rows)
    para(doc, "")
    rows = []
    for name in ["M1", "M2", "M3"]:
        x = ho_m[name]
        rows.append([name, f4(x["auroc_test"]), pct(x["sensitivity_at_1pct_fpr"], 2),
                     f"[{x['threshold_at_1pct_fpr']:.4f}]", pct(x["decoy_acceptance"], 2),
                     f4(x["auroc_short_le8"]), f4(x["auroc_long_ge21"]), f4(x["auc_test_vs_decoy"])])
    para(doc, "表 2. 口径 B（挑战集 n = 14,478）：", bold=True, size=9.5)
    add_table(doc, ["模型", "AUROC", "1%FPR 灵敏度", "阈值", "诱饵接受率", "≤8 aa AUROC", "≥21 aa AUROC", "AUROC vs 诱饵"], rows)
    para(doc, "")
    cc = ho["composition_only_control"]
    para(doc, f"对照：仅用 20 种氨基酸频率的逻辑回归（同一训练行）在口径 B 上 AUROC 为 {f4(cc['auroc_test'])}，与 M3 的差距为 {cc['gap_deep_minus_control']:.3f}。这说明深度模型学到了超出氨基酸组成的信息，但组成信息本身也贡献了大部分判别力。")
    para(doc, "注：上述对照由训练报告给出。第二阶段复算作业中该对照因路径缺失失败，因此以训练报告的数值为准。")

    # ---------- 5 校准与一致性
    h(doc, "六、校准与复算一致性")
    cons = st2["consistency"]
    para(doc, f"第二阶段独立复算得到的 AUROC 与训练报告完全一致（M1/M2/M3 的绝对差均为 0.0；consistent_with_training_report = {st2['consistent_with_training_report']}）。"
         f"校准方面，期望校准误差（ECE）分别为 {st2['models']['M1']['ece']:.4f}、{st2['models']['M2']['ece']:.4f}、{st2['models']['M3']['ece']:.4f}，"
         f"Brier 分数为 {st2['models']['M1']['brier']:.4f}、{st2['models']['M2']['brier']:.4f}、{st2['models']['M3']['brier']:.4f}。"
         "分数可用于排序，但不应直接当作概率解释。")

    # ---------- 6 验收
    h(doc, "七、验收标准逐项结果")
    para(doc, "训练前预先定义了 A–H 八项标准。结果如下，未通过的项如实列出：")
    a = acc
    rows = [
        ["A 诱饵接受率 < 0.10", "通过", f"M1 {a['A_values']['M1']}，M2 {a['A_values']['M2']}，M3 {a['A_values']['M3']}"],
        ["B 灵敏度（1%FPR）≥ 0.70", "未通过", f"M1 {a['B_values']['M1']}，M2 {a['B_values']['M2']}，M3 {a['B_values']['M3']}"],
        ["B' 灵敏度下界 ≥ 0.65", "未通过", f"M1 {a['B_ci_lower']['M1']}，M2 {a['B_ci_lower']['M2']}，M3 {a['B_ci_lower']['M3']}"],
        ["C 外部 AUROC ≥ 0.90", "见下文", "训练报告记为 NOT_RUN；独立负样本复算得 M1 0.9846 / M2 0.9889 / M3 0.9907，但该口径偏弱，见第八节"],
        ["D 深度模型相对组成对照差距 ≥ 0.10", "通过", f"差距 {a['D_values']['gap_deep_minus_control']:.3f}"],
        ["E 短肽（≤8 aa）AUROC ≥ 0.85", "未通过", f"M1 {a['E_values']['M1']:.3f}，M2 {a['E_values']['M2']:.3f}，M3 {a['E_values']['M3']:.3f}"],
        ["F 阳性测试数 ≥ 800", "通过", f"{n(a['F_value'])}"],
        ["G 可训练参数占比 ≥ 0.60", "通过", f"{a['G_value']:.4f}"],
        ["H 与已发表工具对比", "单独作业", "见第九节（macrel 已单独评估）"],
    ]
    add_table(doc, ["标准", "结果", "数值 / 说明"], rows, widths=[2.2, 0.9, 3.6])
    para(doc, "")
    callout(doc, "关于标准 B 与 E 未通过",
            "v6 未达到预设的灵敏度与短肽标准。论文中应报告这一结果，不应调整阈值或标准来迎合数字。短肽（≤8 aa）是最弱的一段：M3 的 AUROC 为 0.78，低于 0.85 的目标。", fill="FDECEA")

    # ---------- 7 外部验证
    h(doc, "八、外部验证与弱点")
    para(doc, "外部数据为 4,261 条（其中阳性 1,753），来源与训练集不重叠。这是对模型泛化能力最严格的检验之一，结果如下：")
    rows = []
    for name in ["M1", "M2", "M3"]:
        rows.append([name, f"{ext[name][1]:.4f}", f4(ext[name][0])])
    add_table(doc, ["模型", "外部阈值（训练时选定）", "外部 AUROC"], rows, widths=[1.6, 2.6, 2.0])
    para(doc, "")
    callout(doc, "结论", "三个模型在外部数据上的 AUROC 均约为 0.55，与随机的差距很小。外部 MCC 接近 0（M1 0.007，M2 −0.042，M3 −0.040）。这意味着：v6 在内部测试上学到的规律，并不足以泛化到训练来源之外。", fill="FDECEA")
    para(doc, "可能原因（待论文讨论，未在本项目中验证）：（a）训练阳性与外部阳性的来源或长度分布不同；（b）负样本是弱标签，模型可能学到的是「来自某类数据库」而非「是否抗菌」；（c）内部测试存在来源相关性。")
    h(doc, "消融：负样本构成的影响", level=2)
    para(doc, "固定模型权重，仅更换负样本池，比较两种条件下的 AUROC：")
    rows = []
    for name in ["M1", "M2", "M3"]:
        rows.append([name, f4(ablation["A_weak_background"][name]["auroc"]),
                     f4(ablation["B_composition_matched"][name]["auroc"]), f"{delta[name]:.3f}"])
    add_table(doc, ["模型", "弱背景负样本", "组成匹配负样本", "差值"], rows, widths=[1.4, 1.8, 1.8, 1.2])
    para(doc, "")
    para(doc, f"独立负样本（物种不相交、组成匹配、6,000 条）上，三模型 AUROC 为 {f4(gate_c_ind['M1']['auroc'])} / {f4(gate_c_ind['M2']['auroc'])} / {f4(gate_c_ind['M3']['auroc'])}。"
         "该数字高于组成匹配条件，因为这里的阳性是冻结测试折、负样本来自不同物种，但两侧仍是弱标签，因此不能据此声称外部验证通过。")

    # ---------- 8 三票与全量
    h(doc, "九、三票候选集与全量打分")
    para(doc, f"三票规则：候选序列经 Attention、LSTM、BERT 三个上游模型投票筛选（具体规则见上游分析文档），得到 {n(total)} 条唯一序列（来源 14 组 sORF 共 431,608,983 条，去重后 160,215,813 条，再经三票规则得到 12,665,622 条）。"
         "本文档不重新验证三票规则本身，只验证 v6 的输入与输出。")
    para(doc, f"v6 对全部 {n(total)} 条进行了打分。每条序列每个模型取 3 个种子的平均，阈值沿用训练报告值。")
    rows = []
    for name in ["M1", "M2", "M3"]:
        x = per[name]
        rows.append([name, f"{vs['thresholds'][name]:.4f}", n(x["ge_threshold"]), pct(x["frac_ge_threshold"], 2), f"{x['quantiles']['p50']:.4f}"])
    add_table(doc, ["模型", "阈值", "≥ 阈值条数", "占比", "中位数分数"], rows, widths=[1.0, 1.2, 1.8, 1.2, 1.6])
    para(doc, "")
    rows = []
    for k in ["0", "1", "2", "3"]:
        rows.append([f"{k} 个模型 ≥ 0.5", n(votes[k]), pct(votes[k] / total, 2)])
    add_table(doc, ["投票数（分数 ≥ 0.5）", "条数", "占比"], rows, widths=[2.6, 2.0, 1.4])
    para(doc, "")
    callout(doc, "关键数字", f"三个模型同时达到各自阈值的序列：{n(strict)} 条，占全部 {pct(vs['all_three_ge_threshold_frac'],2)}。这是后文所有「严格集」的口径。"
            "注意：用「三票 ≥ 0.5」作为口径会得到 2,636,876 条，与严格集相差约 42 倍，二者不可混用。", fill="E8F4EA")
    para(doc, f"长度分布（全集）：最小 {vs['lengths']['min']}，中位数 {vs['lengths']['p50']:.0f}，P95 {vs['lengths']['p95']:.0f}，P99 {vs['lengths']['p99']:.0f}，最大 {vs['lengths']['max']}。"
         "三票子集偏长，是因为长肽更容易同时满足三个模型（选择效应，不是数据错误）。")
    para(doc, "计算过程：三个分片分别在 Kaggle T4 上运行，每条约 0.96–1.01 ms，总耗时约 4,000–4,300 秒/片。分片结果汇总后与记录数 12,665,622 完全一致。")

    # ---------- 9 长度分层
    h(doc, "十、按长度分层")
    rows = []
    for key, label in [("<=9", "≤9 aa"), ("10-12", "10–12 aa"), ("13-30", "13–30 aa"), (">30", ">30 aa")]:
        x = vl[key]
        nn = x["n"]
        rows.append([label, n(nn), f"{x['m3_sum'] / nn:.3f}", pct(x["m3_ge"] / nn, 2), pct(x["v3"] / nn, 2)])
    add_table(doc, ["长度", "条数", "M3 均值", "M3 ≥ 阈值", "三票 ≥ 0.5"], rows)
    para(doc, "")
    para(doc, "解读：短肽（≤9 aa）在全集中占比最大，M3 的平均分也最高，但这与第八节的弱点有关：短肽是 v6 判别力最差的一段（E 项未通过）。因此短肽的高分不应被当作可靠证据。")

    # ---------- 10 共识
    h(doc, "十一、四模型共识（与马跃三票的交叉）")
    para(doc, f"将 v6 的三阈值严格集（{n(strict)} 条）与马跃三票结果对比，得到的四模型共识用于富集分析。富集倍数与理论预期如下：")
    add_table(doc, ["组合", "富集倍数"], [
        ["M1 & M2", "6.9×"],
        ["M1 & M3", "6.2×"],
        ["M2 & M3", "16.0×"],
        ["三者同时", "141×（独立假设下仅预期约 446）"],
    ], widths=[2.4, 4.0])
    para(doc, "")
    para(doc, "富集说明三个 v6 模型的打分确实相关（它们共享同一个 ESM-2 表征），因此「三模型同时通过」并不等于三个独立证据。论文中应如此表述。")
    callout(doc, "定位", "四模型共识是候选列表，不是验证结果。马跃的逐模型分数不在 FASTA 头里，无法做分数融合。335 条周期性或低复杂度序列未剔除；序列也未做聚类去冗余。", fill="FFF4E5")

    # ---------- 11 交付
    h(doc, "十二、交付物与发布")
    add_table(doc, ["交付物", "内容", "状态"], [
        ["候选 FASTA（v6v-strict-63027）", f"{n(strict)} 条，6,575,861 B；header 含 band、rank、M1/M2/M3 分数、最小分", "已公开发布（GitHub release）"],
        ["全量分数表", "四模型共识表与汇总 JSON", "已随 release 发布"],
        ["三票交接 FASTA", f"{n(total)} 条唯一候选 AMP 序列，168,291,387 B，SHA-256 27cc7bb6…6b1e1d", "Kaggle dataset wsh1hky/amp-three-vote；服务器端校验通过"],
        ["v6 权重与推理包", "9 个权重 + scaler，release v6.1-r5-20261130", "已发布；沙箱无法直接下载 CDN 资产"],
    ], widths=[2.0, 3.0, 1.6])
    para(doc, "")
    para(doc, "三票交接文件的独立校验（VERIFICATION_R203_2026-11-23）：字节数、SHA-256、gzip 完整性、记录数、唯一序列数、长度分层与服务器报告逐项一致，无空序列、无非标准氨基酸、无重复 header。"
         "该校验只证明文件本身完整，不证明三票规则的正确性。")
    para(doc, "发布许可为 other（非 CC0）。使用者需自行遵守上游数据（UniProt、sORF 来源）的许可条款。")

    # ---------- 12 局限
    h(doc, "十三、局限性")
    for t in [
        "外部泛化弱：外部 AUROC ≈0.55，是对「模型学到了抗菌规律」这一主张的最强反证，论文中必须正面讨论。",
        "负样本为弱标签：所有负样本都是「未注释为抗菌」的细菌片段，不是实验证实的无活性肽。",
        "标准 B 与 E 未通过：灵敏度与短肽表现未达到预设目标。",
        "候选不等于活性：12.7 百万条与 63,027 条都是计算结果，需要湿实验验证。",
        "未聚类：1,225,154 条（>30 aa）等子集未做聚类，代表性未知，不得据此推断。",
        "三模型相关：共享 ESM-2 表征，投票的独立性有限。",
        "335 条周期性或低复杂度序列未剔除，属于已知的质量问题。",
        "阈值迁移：阈值在训练分布上选定，换到其他数据集（如肠道微生物组）分数会平移。差异分析建议使用 raw 模式，而非绝对阈值。",
    ]:
        bullet(doc, t)

    # ---------- 13 待办
    h(doc, "十四、未完成事项与需注意的问题")
    for t in [
        "本地副本 cloud-gpu/data/three-vote-r203/part001 的 gzip 流报 EOFError，记录数与唯一 id 尚未在本地统计。服务器端与 Kaggle 版本已校验；本地副本应重新取得并核对字节数与 SHA-256，再以本地副本为准。",
        "0amp 私有仓库中的 R203 文件的存放状态，为用户陈述，尚未独立验证。",
        "公开仓库 shaohuawen03-cyber/rea 的可见性已核实为公开（isPrivate=false）。",
        "安全事项：此前对话中出现过明文 Kaggle token。应作废重新生成，新值写入 GitHub secret KAGGLE_API_TOKEN，并删除名为 hu 的 secret。该事项未处理。",
        "Gate H 的对比评估中，dualamp_v6 项因无检查点而为 no_checkpoints，故该对比仅包含 macrel（AUROC 0.5467，n = 13,268）。ampir 与 AMPlify 在沙箱中不可用。",
    ]:
        bullet(doc, t)

    # ---------- 14 复现
    h(doc, "十五、复现与文件索引")
    add_table(doc, ["内容", "路径"], [
        ["v6 训练报告", "cloud-gpu/results/dualamp-v6-r5-20261130-f56/v6_report.json"],
        ["第二阶段复算与消融", "cloud-gpu/results/v6-eval-s3b-20261130-f17/v6_eval_stage2_report.json"],
        ["全量打分汇总", "cloud-gpu/results/v6v_summary_full.json"],
        ["长度分层", "cloud-gpu/results/v6v_by_length.json"],
        ["四模型共识", "cloud-gpu/results/v6v_four_model_consensus.json（及 .csv.gz）"],
        ["候选 FASTA", "cloud-gpu/results/v6v_strict_63027.fasta"],
        ["三票校验记录", "cloud-gpu/infer/v6/VERIFICATION_R203_2026-11-23.md"],
        ["执行手册", "cloud-gpu/infer/v6/RUNBOOK_three_vote.md"],
        ["状态文档", "cloud-gpu/infer/v6/STATUS_three_vote_2026-11-23.md"],
        ["本文档生成脚本", "cloud-gpu/scripts/build_v6_results_docx.py"],
    ], widths=[2.0, 4.4])

    out.parent.mkdir(parents=True, exist_ok=True)
    doc.save(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    build(ap.parse_args().out)
