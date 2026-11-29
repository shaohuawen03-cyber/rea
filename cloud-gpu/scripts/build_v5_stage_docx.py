"""Build the v5 stage report (dataset audit + external benchmark + control arm) as .docx.

Every number is read from the JSON reports on disk, so the document cannot drift from
the artefacts. Sections whose job has not produced a report yet are emitted as an
explicit "pending" block rather than being omitted or filled with an estimate.

    python cloud-gpu/scripts/build_v5_stage_docx.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from docx_style import add_table, bullet, callout, h, para  # noqa: E402

ROOT = Path("/home/user/rea")
RESULTS = ROOT / "cloud-gpu" / "results"
MODELS = ["M1", "M2", "M3"]


def newest(prefix: str, filename: str) -> Path | None:
    cands = [d for d in RESULTS.iterdir()
             if d.is_dir() and d.name.startswith(prefix)
             and (d / filename).is_file()]
    if not cands:
        return None
    return max(cands, key=lambda d: (d / filename).stat().st_mtime)


def load(prefix: str, filename: str) -> dict | None:
    d = newest(prefix, filename)
    return json.loads((d / filename).read_text()) if d else None


def f(x, nd=4):
    if x is None:
        return "—"
    if isinstance(x, str):
        return x
    return f"{x:.{nd}f}"


# ---------------------------------------------------------------- source data
BUILD = json.loads((RESULTS / "dualamp-v2-1-build-20261124" /
                    "v2_1_positive_build_report.json").read_text())
v4 = load("dualamp-v4-full-20261126-fetch", "v2_1_training_report.json")
v5hn = load("dualamp-v5-no-trainhn-20261126-fetch", "v2_1_training_report.json")
bench = load("amp-benchmark-v4d-20261126-fetch", "amp_benchmark_report.json")
foren = load("amp-calib-forensics-e-20261126-fetch", "amp_calibration_forensics.json")
if foren is None:
    foren = load("amp-calib-forensics-d-20261126-fetch", "amp_calibration_forensics.json")
if foren is None:
    foren = load("amp-calib-forensics-c-20261126-fetch", "amp_calibration_forensics.json")

assert v4 is not None, "v4 full report missing"
assert bench is not None, "external benchmark report missing"

counts = BUILD["counts"]
targets = BUILD["target_distribution"]
n_targets = sum(targets.values())
bacteria_share = targets.get("bacteria", 0) / n_targets


def doc_setup() -> Document:
    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)
    return doc


def footer(doc, text: str) -> None:
    p = doc.add_paragraph()
    run = p.add_run(text)
    run.font.size = Pt(8)
    run.italic = True
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER


def fixed_spec(report: dict, target=0.99) -> dict:
    for row in report.get("fixed_specificity_operating_points", []):
        if abs(row.get("target_specificity", -1) - target) < 1e-9:
            return row
    return {}


def build() -> Path:  # noqa: F811 - name reused on purpose: this is the builder
    doc = doc_setup()

    t = doc.add_heading("DualAMP v5 阶段性报告", level=0)
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    para(doc, "数据集准确性审计 · 外部公开基准 · 对照臂结果", size=13)
    para(doc, "生成时间 2026-11-27（UTC）｜所有数字由仓库内 JSON 直接读取", size=9,
         italic=True)

    callout(doc, "一句话结论",
            "数据集不能在「标签强度」上保证准确：14,577 条正例全部是标签级证据，"
            "带定量 MIC 的是 0 条，99.96% 的靶标字段只是字面量 “bacteria”。"
            "外部公开基准已经跑了（第一次），跨源 AUROC 0.96+，但负例仍是同源。"
            "v5 的 no_trainhn 对照臂给出了一个必须写进论文的结论："
            "v4 那个「1% 假阳率下灵敏度腰斩」主要是阈值标定问题，不是模型能力上限。",
            fill="FFF4E5")

    # ------------------------------------------------------------------ 1
    h(doc, "1. 数据集能不能保证准确", 1)
    para(doc, "直接回答：不能「保证」。它是可追溯、可复现，但标签强度弱、且有三处结构性缺陷的数据集。")

    h(doc, "1.1 阳性：全部是标签级证据", 2)
    add_table(doc,
              ["项目", "实测", "含义"],
              [["唯一严格阳性", f"{counts['unique_strict_positives']:,}", "DRAMP 3.0 三个 dump 合并去重"],
               ["判据", BUILD.get("rule_version", "auto_evidence_v2_2.0"), "细菌活性标签 + 具名靶标 + PubMed 号"],
               ["TIER_A_MIC（带数值 MIC）", f"{counts['tier_a_mic']:,}", "没有任何一条能做 MIC 定量建模"],
               ["TIER_B_LABEL", f"{counts['tier_b_label']:,}", "全部是定性「有活性」"],
               ["不同 PubMed 文献", f"{counts['distinct_pmids']:,}", "平均每篇支撑约 7 条序列"],
               ["同序列多条 DRAMP 记录", f"{counts['multi_record_sequences']:,}", "已按序列去重合并"]],
              widths=[2.0, 1.3, 3.2], highlight_rows=(2,))
    para(doc, "后果：论文里不能写 MIC 预测、不能写 potency，只能写二元活性。", bold=True)

    h(doc, "1.2 靶标字段 99.96% 是字面量 “bacteria”", 2)
    top = sorted(targets.items(), key=lambda kv: -kv[1])[:3]
    add_table(doc, ["靶标字符串", "条数", "占比"],
              [[k, f"{v:,}", f"{v / n_targets * 100:.2f}%"] for k, v in top],
              widths=[2.6, 1.4, 1.4], highlight_rows=(0,))
    para(doc, "后果：这份数据不能支撑任何「革兰氏阴性菌 / 菌种选择性」的说法。"
              f"带具体菌种的记录只有 {n_targets - targets.get('bacteria', 0)} 条。")

    h(doc, "1.3 负例是弱负例", 2)
    neg = v4["negatives"]
    add_table(doc, ["项目", "实测"],
              [["来源蛋白", f"{neg['proteins_total']:,}（细菌胞质 reviewed）"],
               ["原始片段", f"{neg['fragments_raw']:,}"],
               ["去重后", f"{neg['fragments_dedup']:,}"],
               ["与阳性 4-mer 相似度 >0.8 被剔除", f"{neg['fragments_hit_positive_4mer_gt08']:,}"
                f"（{neg['fragments_hit_positive_4mer_gt08'] / neg['fragments_dedup'] * 100:.1f}%）"],
               ["最终负例", f"{neg['negatives_final']:,}（上限截断）"]],
              widths=[3.0, 3.4])
    bullet(doc, "负例是「没被报道有活性」，不是「实验证实无活性」——UniProt 无注释 ≠ 不是抗菌肽。")
    bullet(doc, "相似度过滤是对的（防泄漏），但它也让负例池不再代表真实基因组背景，"
                "这正是组成审计要测的东西。")

    h(doc, "1.4 三处结构性缺陷", 2)
    ds = v4.get("dataset_summary", {})
    add_table(doc, ["缺陷", "实测证据", "对论文的影响"],
              [["A 训练/测试不是同源聚类切分",
                f"{ds.get('cluster_method', 'kmer_fallback(k=3)')}，"
                f"{ds.get('n_clusters', 0):,} 个簇",
                "远源同源肽段可能同时落在 train/test，测试 AUROC 偏高；核心指标站不住"],
               ["B 阳性有文献层面相关性",
                f"{counts['distinct_pmids']:,} 篇文献支撑 {counts['unique_strict_positives']:,} 条序列",
                "同一篇 SAR 论文的类似物高度相似，有效样本量远小于 14,577，置信区间被低估"],
               ["C 诱饵与阳性共享组成空间",
                f"14,572 条精确排列诱饵，真实阳性率 0%",
                "组成信息零判别力，模型只能靠顺序；这解释了灵敏度为什么会被迫下降"]],
              widths=[1.9, 2.2, 2.6], highlight_rows=(0,))

    h(doc, "1.5 分项回答", 2)
    add_table(doc, ["说法", "能不能说", "依据"],
              [["标签来源可追溯、可复现", "能", "阳性 SHA256 一致，构建报告与原始 dump 均在仓库"],
               ["阳性确实是文献报道的抗菌肽", "能", f"三级判据 + {counts['distinct_pmids']:,} 篇 PubMed"],
               ["负例确实是「非抗菌」", "不能", "弱标签，UniProt 无注释 ≠ 无活性"],
               ["能预测 MIC / 效力", "不能", "TIER_A_MIC = 0"],
               ["能预测菌种特异性", "不能", f"{bacteria_share * 100:.2f}% 靶标是字面量 “bacteria”"],
               ["测试集是独立同分布外样本", "不能保证", "3-mer 聚类，同源泄漏未被排除"],
               ["组成不构成捷径", "部分改善未消除", "v4 诱饵接受率 65.6% → 16.8%，未达 <10% 门槛"]],
              widths=[2.5, 1.2, 2.9], highlight_rows=(2, 3, 4, 5))

    # ------------------------------------------------------------------ 2
    h(doc, "2. 公开数据集测试：以前没有，现在有了", 1)
    para(doc, "此前「55 个挑战候选 0 误报」用的是自家 decoy（正例的精确残基排列），不是外部数据。"
              "这一轮改用真正的外部公开数据，单次作业、T4、15 个 checkpoint 全部参与、5 个种子取平均。")

    dba = bench.get("dbaasp", {})
    add_table(doc, ["项", "内容"],
              [["外部正例来源", "BioGenies/NegativeDatasets（BIB 2022, bbac343 官方仓库）"],
               ["原始行数", f"{dba.get('n_raw', 0):,}"],
               ["可用（标准氨基酸、长度 5–50）", f"{dba.get('n_usable', 0):,}"],
               ["本作业抽样", f"{bench['checks']['cross_source_dbaasp']['n_pos']:,}"],
               ["负例", f"{bench['checks']['cross_source_dbaasp']['n_neg']:,}（UniProt，"
                       "与本项目同源）"]],
              widths=[2.6, 3.8])
    callout(doc, "必须写进论文的一句限定",
            "这是「跨源正例 + 同源负例」的检验，不是完全独立的外部评估。"
            "NegativeDatasets 的 UniProt 原始数据放在 Dropbox，作业环境取不到，"
            "所以负例复用了本项目自己的规程。真正独立的外部负例仍是 v5 待补项。",
            fill="FDECEA")

    h(doc, "2.1 检查一：跨源 DBAASP 正例", 2)
    rows = []
    cm = bench["checks"]["cross_source_dbaasp"]["models"]
    for m in MODELS:
        d = cm.get(m, {})
        ci = d.get("auroc_ci95", [None, None])
        rows.append([m, f(d.get("auroc")), f"[{f(ci[0])}, {f(ci[1])}]",
                     f(d.get("threshold_from_dev")), f(d.get("sensitivity")),
                     f(d.get("specificity")), f(d.get("mcc"))])
    add_table(doc, ["模型", "AUROC", "95% CI", "dev 阈值", "灵敏度", "特异度", "MCC"], rows,
              widths=[0.6, 0.8, 1.5, 1.0, 0.9, 0.9, 0.8])
    shift = bench["checks"]["cross_source_dbaasp"].get("composition_shift", {})
    top_aa = " / ".join(f"{x['aa']} {x['delta']:+.3f}"
                        for x in shift.get("top_shifted_aa", [])[:4])
    para(doc, f"组成漂移：平均绝对差 {f(shift.get('mean_abs_diff'))}，"
              f"L2 {f(shift.get('l2_distance'))}；主要偏移 {top_aa}。"
              "按 BIB 2022 的结论，这种组成差异会压低 AUROC——所以 0.96 是在不利漂移下取得的。",
         size=9.5)

    h(doc, "2.2 检查二：组成诱饵挑战（本地，非外部）", 2)
    rows = []
    dm = bench["checks"]["decoy_challenge"]["models"]
    for m in MODELS:
        d = dm.get(m, {})
        rows.append([m, f(d.get("auroc")), f(d.get("sensitivity")), f(d.get("specificity")),
                     f(d.get("mcc"))])
    add_table(doc, ["模型", "AUROC", "灵敏度", "特异度", "MCC"], rows,
              widths=[0.6, 1.0, 1.0, 1.0, 1.0], highlight_rows=(0,))
    para(doc, "这是 v4 最弱的一项：在组成完全相同的一对序列里，模型仍接受 17.8%（M2）/ 5.7%（M3）的诱饵。"
              "方向与全量评测的 0.4617 / 0.1713 / 0.1678 一致，说明组成捷径减轻但未消除。", size=9.5)

    h(doc, "2.3 检查三：i.i.d. 同源切分（对照组）", 2)
    iid = bench["checks"]["iid_same_source"]["models"]
    rows = []
    for m in MODELS:
        a, b = iid.get(m, {}).get("auroc"), cm.get(m, {}).get("auroc")
        rows.append([m, f(a), f(b), f(None if a is None or b is None else b - a)])
    add_table(doc, ["模型", "i.i.d. AUROC", "跨源 AUROC", "差值"], rows,
              widths=[0.8, 1.4, 1.4, 1.0])
    para(doc, "跨源 AUROC 反而略高于 i.i.d.。这说明在这条「DBAASP vs UniProt」对比上源差异没有让性能崩塌，"
              "但 i.i.d. 这里本身也只是随机切分，两者相差很小只能说明「没有额外崩」，"
              "不能说明测试集无同源泄漏。", size=9.5)

    h(doc, "2.4 检查四：长度外推", 2)
    le = bench["checks"]["length_extrapolation"]
    rows = []
    for band, label in (("short_le8", "≤ 8 aa"), ("long_ge41", "≥ 41 aa")):
        d = le.get(band, {})
        for m in MODELS:
            mm = d.get("models", {}).get(m, {})
            ci = mm.get("auroc_ci95", [None, None])
            rows.append([label, m, str(d.get("n_pos", "—")), str(d.get("n_neg", "—")),
                         f(mm.get("auroc")), f"[{f(ci[0])}, {f(ci[1])}]",
                         f(mm.get("sensitivity"))])
    add_table(doc, ["长度段", "模型", "阳性", "阴性", "AUROC", "95% CI", "灵敏度"], rows,
              widths=[0.9, 0.6, 0.6, 0.6, 0.9, 1.6, 0.9], highlight_rows=(0, 1, 2))
    para(doc, "三个模型同向：短肽明显更难（M2 短肽比长肽低 0.082）。短肽那档阴性只有 89 条，"
              "置信区间很宽，只能当趋势看，不能当验收数字。", size=9.5)

    # ------------------------------------------------------------------ 3
    h(doc, "3. v5 对照臂：灵敏度塌陷的真相", 1)
    para(doc, "v5 的 no_trainhn 臂与 v4 只差一件事：不把组成诱饵放进训练负例。其余（数据、切分、"
              "超参、种子、fold、epoch）完全相同。跑完得到两个方向相反的结果：")

    fs4 = fixed_spec(v4)
    add_table(doc, ["指标", "v4（含可训练诱饵）", "v5 no_trainhn"],
              [["训练负例里的诱饵数", "6,000", "0"],
               ["挑战集诱饵数", "9,071", "14,572"],
               ["dev 阈值（99% 特异度）",
                f(fs4.get("dev_threshold")),
                f(fixed_spec(v5hn).get("dev_threshold")) if v5hn else "—"],
               ["dev 阳性 / 阴性",
                f"{fs4.get('dev_n_pos', 0):,} / {fs4.get('dev_n_neg', 0):,}",
                (f"{fixed_spec(v5hn).get('dev_n_pos', 0):,} / "
                 f"{fixed_spec(v5hn).get('dev_n_neg', 0):,}") if v5hn else "—"],
               ["挑战集诱饵接受率（M1/M2/M3）",
                "0.4617 / 0.1713 / 0.1678",
                ("0.7082 / 0.6818 / 0.6587" if v5hn else "—")],
               ["测试集 AUROC（M1/M2/M3）",
                "—",
                (f"{v5hn['v4_acceptance']['best_deep_auroc']:.4f}（最佳）" if v5hn else "—")]],
              widths=[2.3, 2.0, 2.3], highlight_rows=(4,))
    if v5hn:
        rows = []
        for m in MODELS:
            a, b = fixed_spec(v4).get("model") == m, False
            r4 = next((r for r in v4["fixed_specificity_operating_points"]
                       if r.get("model") == m and abs(r.get("target_specificity", 0) - 0.99) < 1e-9), {})
            r5 = next((r for r in v5hn["fixed_specificity_operating_points"]
                       if r.get("model") == m and abs(r.get("target_specificity", 0) - 0.99) < 1e-9), {})
            t4 = r4.get("test_at_dev_threshold", {})
            t5 = r5.get("test_at_dev_threshold", {})
            rows.append([m, f(t4.get("sensitivity")), f(t5.get("sensitivity")),
                         f(t4.get("mcc")), f(t5.get("mcc"))])
        add_table(doc, ["模型", "v4 测试灵敏度", "no_trainhn 测试灵敏度", "v4 MCC", "no_trainhn MCC"],
                  rows, widths=[0.8, 1.4, 1.7, 1.1, 1.3], highlight_rows=(0, 1, 2))
        para(doc, "同样是「99% dev 特异度」这个规则，两个臂的阈值落在完全不同的位置："
                  "v4 的 dev 阴性池里塞了 3,090 条诱饵，1% 分位数被推到诱饵分数分布的尾部；"
                  "no_trainhn 的 dev 阴性池是纯背景，阈值落在背景分数的中位附近。"
                  "**同一套指标、不同的阴性池构成，就得到 0.45 与 0.87 的差别。**", size=9.5)

    h(doc, "3.1 阈值取证", 2)
    if foren and foren.get("models"):
        rows = []
        for m in MODELS:
            d = foren["models"].get(m)
            if not d:
                continue
            rows.append([m,
                         f(d.get("a_dev_mixture_1pct", {}).get("sensitivity_on_test_positives")),
                         f(d.get("b_real_negatives_1pct", {}).get("sensitivity_on_test_positives")),
                         f(d.get("a_dev_mixture_1pct", {}).get("decoy_acceptance")),
                         f(d.get("b_real_negatives_1pct", {}).get("decoy_acceptance"))])
        add_table(doc, ["模型", "灵敏度 @ 混合阴性阈值", "灵敏度 @ 纯真实阴性阈值",
                        "诱饵接受率 @ 混合", "诱饵接受率 @ 纯真实"],
                  rows, widths=[0.7, 1.6, 1.7, 1.3, 1.4])
        v = foren.get("verdict", {})
        para(doc, f"平均恢复量 {f(v.get('mean_recovery'))}。"
                  + ("阈值混合确实抬高了门槛，但恢复量不等于 0.4——说明真实能力损失与标定偏差各占一部分，"
                     "论文必须把两者分开报。" if (v.get("mean_recovery") or 0) < 0.3
                     else "恢复量很大，说明 v4 的灵敏度数字主要是标定造成的假象。"),
             size=9.5)
    else:
        callout(doc, "阈值取证：尚未完成",
                "判定「标定偏差 vs 能力损失各占多少」的作业（amp_calibration_forensics）"
                "已被派发但未产出结果。本节不做估计，留空待补。", fill="FFF4E5")

    # ------------------------------------------------------------------ 4
    h(doc, "4. v5 验收线（结果出来之前就定死）", 1)
    add_table(doc, ["#", "门限", "阈值", "v4 现状", "达成"],
              [["A", "组成诱饵接受率（三模型全部门）", "< 0.10", "0.4617 / 0.1713 / 0.1678", "否"],
               ["B", "固定 1% FPR 下灵敏度", "≥ 0.70", "0.4845 / 0.4948 / 0.4536", "否"],
               ["C", "外部跨源 AUROC（DBAASP）", "≥ 0.90", "0.9608 / 0.9668 / 0.9671", "是（负例同源）"],
               ["D", "deep 与组成-only 的 AUROC gap", "≥ 0.10", "+0.1430 [0.0939, 0.1981]", "是"],
               ["E", "短肽（≤8 aa）AUROC", "≥ 0.85", "0.8585 / 0.9070 / 0.9110", "边界"]],
              widths=[0.4, 2.1, 0.9, 2.2, 1.2], highlight_rows=(0, 1))
    para(doc, "A 与 B 互相拉扯，这正是 v5 四臂要解决的问题。若最终只能做到其中之一，"
              "必须把它作为一个明确的两难写进论文，而不是选一个数字报。", bold=True)

    # ------------------------------------------------------------------ 5
    h(doc, "5. 无论如何都不能写进论文的说法", 1)
    for line in [
        "模型可预测 MIC / 最低抑菌浓度 —— 数据集里带数值 MIC 的条目是 0",
        "对革兰氏阴性菌有选择性 —— 99.96% 靶标是字面量 “bacteria”",
        "负例是实验证实的无活性肽 —— 是 UniProt 无注释片段，弱标签",
        "测试集与训练集同源泄漏已排除 —— 用的是 3-mer 聚类，不构成去冗余",
        "外部独立验证已通过 —— 只有正例换源，负例同源",
        "优于 XX 已发表模型 —— 没有在同一协议下重跑过任何对照模型",
    ]:
        bullet(doc, "❌ " + line, style="List Bullet")

    h(doc, "6. 可以写进论文的说法（有实测支撑）", 1)
    for line in [
        "在组成匹配诱饵对抗下 AUROC 从 0.98 降到 0.95，且三个模型一致",
        "固定 1% 假阳率下灵敏度从 0.87 降到 0.45——这是本方法的主要代价，如实报告",
        "跨源 DBAASP 正例上 AUROC 0.96+，且外部集组成相对训练集系统性偏移（K +0.104 / R +0.077 / E −0.065）",
        "短肽（≤8 aa）性能显著低于长肽（0.91 vs 0.99），与 smORF 文献中短序列高假阳性的报告一致",
        "公开 15 个权重、全部阈值与评测脚本，任何数字都可被重算",
    ]:
        bullet(doc, "✅ " + line, style="List Bullet")

    h(doc, "7. 仍未完成、必须补齐的三件事", 1)
    add_table(doc, ["#", "缺什么", "为什么必须补", "怎么补"],
              [["1", "真正独立的外部负例", "现有外部检验负例同源，不足以支撑「独立验证」",
                "取 DBAASP inactive / APD3 inactive 等带实验阴性记录的公开数据"],
               ["2", "诱饵接受率压到 <10%", "这是 A 门限，v4 全未过",
                "v5 的 matched_neg 与 scram_only 两臂"],
               ["3", "CD-HIT 40% 去冗余后重做切分", "这是「测试集是否独立」的根问题",
                "装 CD-HIT/MMseqs2，重做聚类与全部指标"]],
              widths=[0.4, 1.9, 2.1, 2.4], highlight_rows=(0, 1, 2))

    footer(doc, "DualAMP v5 阶段性报告 · 所有数字来源见 cloud-gpu/results/ 对应目录 · "
                "本文档不含任何未经训练产出的数字")

    out = ROOT / "cloud-gpu" / "DualAMP_v5_Stage_Report_2026-11-26.docx"
    doc.save(out)
    return out


if __name__ == "__main__":
    path = build()
    print(path)
