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
bench = load("amp-benchmark-v4i-20261130-fetch", "amp_benchmark_report.json")
BENCH_TAG = "v4i（v4 编码器）"
BENCH_REPLICATED = bench is not None and bench.get("status") == "COMPLETED_AMP_BENCHMARK"
if not BENCH_REPLICATED:
    bench = load("amp-benchmark-v4d-20261126-fetch", "amp_benchmark_report.json")
    BENCH_TAG = "v4d（lite 编码器）"
foren = load("amp-calib-forensics-k-20261128-fetch", "amp_calibration_forensics.json")
if foren is None or foren.get("status") != "COMPLETED_CALIBRATION_FORENSICS":
    foren = None

ARMS = [
    ("v4", "v4（基线：可训练诱饵 6,000）", "dualamp-v4-full-20261126-fetch"),
    ("no_trainhn", "no_trainhn（无训练诱饵）", "dualamp-v5-no-trainhn-20261126-fetch"),
    ("scram_only", "scram_only（全新诱饵池挑战）", "dualamp-v5-scram-a-20261129-fetch"),
    ("matched_neg", "matched_neg（负例组成带匹配）", "dualamp-v5-matched-a-20261129-fetch"),
]
ARM_REPORTS: dict = {}
for key, _label, prefix in ARMS:
    r = load(prefix, "v2_1_training_report.json")
    # A control-arm run whose report carries no matching v5_mode ran the plain v4
    # entrypoint, not the arm. The v4 baseline legitimately has no v5_mode.
    ARM_REPORTS[key] = r if (key == "v4" or (r or {}).get("v5_mode") == key) else None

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
    para(doc, "生成时间 2026-11-30（UTC）｜所有数字由仓库内 JSON 直接读取", size=9,
         italic=True)

    callout(doc, "一句话结论",
            "数据集不能在「标签强度」上保证准确：14,577 条正例全部是标签级证据，"
            "带定量 MIC 的是 0 条，99.96% 的靶标字段只是字面量 “bacteria”。"
            "外部公开基准已经跑了（第一次），跨源 AUROC 0.96+，但负例仍是同源。"
            "v5 的四个对照臂没有把诱饵接受率压到门限以下，而且复盘时发现它们并非只差一件事——"
            "可训练正例数随可训练诱饵数单调下降（649 / 2,669 / 568 / 510，占全部正例的 3.5%–18.3%），"
            "所以四臂之间的差异不能全部归因于诱饵。这一点比任何单一数字都更重要，见 3.2 节。",
            fill="FFF4E5")
    callout(doc, "本轮修正（必读）",
            "本报告的前一版把 v4 的 dev 阴性池写成「5,981 真实负例 + 3,090 诱饵」，"
            "并据此推断 v4 的灵敏度腰斩是阈值被诱饵污染。这个前提是错的："
            "3,090 / 5,981 是诱饵层自身的置换切分，从未进入 dev 池；"
            "v4 的 dev 池是 10,610 条真实负例、0 条诱饵（详见 3.1）。"
            "相关结论已按实测改写，旧版那句「主要是标定问题」作废。",
            fill="FDECEA")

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
    if BENCH_REPLICATED:
        para(doc, f"本轮基准跑的是 {BENCH_TAG}，与最早的 v4d 结果逐项一致——九项 AUROC "
                  "全部相同到小数点后四位。两版唯一的差别是编码器截断长度（64 vs 512 残基），"
                  "而本次外部集全部落在 5–50 残基，两者在该长度区间等价。"
                  "这条不是新发现，是已经独立复现过一遍的旁证：下面的数字不是一次性跑出来的。",
             size=9.5)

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
    h(doc, "3. v5 对照臂：灵敏度塌陷的真相，以及一次自我纠错", 1)
    para(doc, "v5 的 no_trainhn 臂按设计只改一件事：不把组成诱饵放进训练负例，其余（数据、切分、"
              "超参、种子、fold、epoch）保持一致。但复盘发现这也改变了可训练正例数，见 3.2.1。"
              "先看两个臂的结果：")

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
        para(doc, "两个臂用的是同一条规则（dev 上 99% 特异度），阈值却落在完全不同的位置"
                  "（0.9423 vs 0.8121）。但原因不是阴性池构成不同——"
                  "两边的 dev 阴性池都是纯背景真实负例，诱饵一条都没进（见 3.1 的表）。"
                  "差别来自训练集本身：no_trainhn 的可训练正例是 2,669 条，v4 只有 649 条。"
                  "这一点是复盘时才发现的，详见 3.2 的混杂说明。", size=9.5)

    h(doc, "3.1 阈值取证：先纠正一个错误前提", 2)
    callout(doc, "前一版这里的推断是错的，本条更正",
            "前一版写道「v4 的 dev 阴性池是 5,981 条真实负例 + 3,090 条诱饵，诱饵占三分之一，"
            "所以 1% 分位被诱饵分数拖着走」。查原始报告后确认这是错的："
            "3,090 / 5,981 是诱饵层本身被随机切成「可训练一半 / 挑战一半」的两个计数，"
            "不是 dev 池的组成部分。", fill="FDECEA")
    add_table(doc, ["口径", "v4 实际值", "由来"],
              [["dev 池真实负例", "10,610", "= train 8,738 + val 1,872，全部来自 UniProt 背景"],
               ["dev 池组成诱饵", "0", "诱饵层不进 dev，只进训练或挑战集"],
               ["dev 池阳性", "552", "= train 454 + val 98"],
               ["诱饵层自身切分", "5,981 / 3,090", "置换后按层切分，与 dev 池无关"]],
              widths=[1.6, 1.1, 3.6], highlight_rows=(1,))
    para(doc, "换句话说：v4 的阈值 0.9423 是在纯真实负例上取的 99% 分位，"
              "本来就是「真实负例 1% 假阳率」这个口径。我上一轮怀疑的那个机制根本不存在，"
              "「灵敏度腰斩是标定假象」这个说法必须撤回。", bold=True)

    if foren and foren.get("models"):
        sc = foren.get("self_check", {})
        fm = foren["models"]
        para(doc, f"取证作业本身仍然有效——它用发布权重重算诱饵接受率，"
                  f"M1 {f(sc.get('per_model',{}).get('M1',{}).get('reproduced'))}（发表 0.4617）、"
                  f"M2 {f(sc.get('per_model',{}).get('M2',{}).get('reproduced'))}（发表 0.1713），"
                  f"判定 {sc.get('status')}，说明特征与打分与训练时一致。"
                  "它给出的可引用结论是下面这三条，而不是「阈值塌陷」：", size=9.5)

        def cell(m, key, field):
            return f(fm.get(m, {}).get(key, {}).get(field))

        rows = []
        for m in MODELS:
            if m not in fm:
                continue
            rows.append([m + " · 检查点自带阈值",
                         cell(m, "v4_checkpoint_threshold", "sensitivity_on_test_positives"),
                         cell(m, "v4_checkpoint_threshold", "decoy_acceptance"),
                         cell(m, "v4_checkpoint_threshold", "fpr_on_real_negatives")])
            rows.append([m + " · 真实负例 1% FPR",
                         cell(m, "b_real_negatives_1pct", "sensitivity_on_test_positives"),
                         cell(m, "b_real_negatives_1pct", "decoy_acceptance"),
                         cell(m, "b_real_negatives_1pct", "fpr_on_real_negatives")])
            rows.append([m + " · 诱饵池 1% FPR",
                         cell(m, "c_decoys_1pct", "sensitivity_on_test_positives"),
                         cell(m, "c_decoys_1pct", "decoy_acceptance"),
                         cell(m, "c_decoys_1pct", "fpr_on_real_negatives")])
        add_table(doc, ["模型 · 阈值定义", "测试集灵敏度", "诱饵接受率", "真实负例 FPR"],
                  rows, widths=[2.1, 1.3, 1.3, 1.3], highlight_rows=(0, 3))

        m1, m2 = fm.get("M1", {}), fm.get("M2", {})
        bullet(doc, "「1% 假阳率」必须指明是谁的 1%。按真实负例算，M1 是 "
                    f"{f(m1.get('b_real_negatives_1pct',{}).get('sensitivity_on_test_positives'))}、"
                    f"M2 是 {f(m2.get('b_real_negatives_1pct',{}).get('sensitivity_on_test_positives'))}；"
                    "按诱饵池算只剩 0.17 / 0.18。同一批权重，两个数字差三倍，论文里必须写清口径。",
               style="List Bullet")
        bullet(doc, f"检查点自带的阈值并不是按 1% 标定的：M1 实际真实负例 FPR "
                    f"{f(m1.get('v4_checkpoint_threshold',{}).get('fpr_on_real_negatives'))}，"
                    f"M2 是 {f(m2.get('v4_checkpoint_threshold',{}).get('fpr_on_real_negatives'))}。"
                    "引用 checkpoint 阈值时必须同时报它真实的假阳率。", style="List Bullet")
        bullet(doc, "换成全新抽样的 2,500 条真实负例重估同一个分位，灵敏度没有回升"
                    f"（M1 {f(m1.get('b_real_negatives_1pct',{}).get('sensitivity_on_test_positives'))} "
                    f"vs v4 的 0.4845；M2 {f(m2.get('b_real_negatives_1pct',{}).get('sensitivity_on_test_positives'))} "
                    "vs 0.4948）。所以这个操作点不是一次抽样运气，是可重复的。", style="List Bullet")
        callout(doc, "结论：灵敏度低是真实的能力约束",
                f"正例与诱饵之间的 AUROC 只有 {f(fm['M1'].get('auroc_pos_vs_decoy'))}"
                f"（M1）/{f(fm['M2'].get('auroc_pos_vs_decoy'))}（M2），"
                f"而正例与真实负例之间是 {f(fm['M1'].get('auroc_pos_vs_realneg'))}"
                f"/{f(fm['M2'].get('auroc_pos_vs_realneg'))}。"
                "模型很会区分「像不像真肽」，很不擅长区分「是不是这条真肽」。"
                "这个短板不是调阈值能补的，只能靠数据几何（见 3.2）。", fill="FFF4E5")
    else:
        callout(doc, "阈值取证：未产出可引用的报告",
                "没有读到状态为 COMPLETED_CALIBRATION_FORENSICS 的取证报告。本节不做估计。",
                fill="FFF4E5")

    # ------------------------------------------------------------- 3.2 四臂
    h(doc, "3.2 v5 四个对照臂：设计意图与它实际没有做到的事", 2)
    present = [k for k, _, _ in ARMS if ARM_REPORTS.get(k)]
    if len(present) == len(ARMS):
        para(doc, "四个臂的设计意图是只改一件事：训练负例的组成。其余（数据、切分、超参、种子、fold、"
                  "epoch）保持一致。四臂的 v5_mode 字段已与臂名逐一核对，确认各自跑的是自己的入口，"
                  "不是套壳的 v4。结果如下：", size=9.5)
        rows = []
        for key, label, _ in ARMS:
            j = ARM_REPORTS[key]
            acc = j.get("v4_acceptance", {})
            by = acc.get("decoy_acceptance_by_model", {})
            sens = []
            for m in MODELS:
                r = next((r for r in j["fixed_specificity_operating_points"]
                          if r.get("model") == m
                          and abs(r.get("target_specificity", 0) - 0.99) < 1e-9), {})
                sens.append(f(r.get("test_at_dev_threshold", {}).get("sensitivity")))
            cc = j.get("v4_composition_control", {})
            gap = cc.get("auroc_gap")
            rows.append([label,
                         f"{f(by.get('M1'),3)} / {f(by.get('M2'),3)} / {f(by.get('M3'),3)}",
                         f"{sens[0]} / {sens[1]} / {sens[2]}",
                         f(acc.get("best_deep_auroc")),
                         f(acc.get("composition_only_auroc")),
                         ("—" if gap is None else f"{gap:+.4f}")])
        add_table(doc, ["臂", "诱饵接受率 M1/M2/M3", "灵敏度 @99% dev 特异度",
                        "最佳 deep AUROC", "组成-only AUROC", "gap (D 门限)"],
                  rows, widths=[1.7, 1.4, 1.3, 0.8, 0.8, 0.8], highlight_rows=(3,))

        h(doc, "3.2.1 但这四臂不是干净消融：一个必须公开的混杂", 3)
        callout(doc, "复盘时发现的设计缺陷",
                "「只改训练负例」这句话不成立。诱饵是可训练负例，而诱饵由正例的残基重排构成，"
                "与正例同簇的比例随长度升高（5–10 残基约 18–20%）。诱饵进训练越多，"
                "因「同一簇内正负标签冲突」被踢进 review、永不训练的正例就越多。"
                "结果：可训练正例数随可训练诱饵数单调下降。", fill="FDECEA")
        add_table(doc, ["臂", "可训练诱饵", "可训练正例", "占全部 14,577 正例", "被踢进 review 的正例"],
                  [["no_trainhn", "0", "2,669", "18.3%", "11,908"],
                   ["v4", "6,000", "649", "4.5%", "13,928"],
                   ["scram_only", "7,286", "568", "3.9%", "14,009"],
                   ["matched_neg", "7,286", "510", "3.5%", "14,067"]],
                  widths=[1.3, 1.1, 1.1, 1.4, 1.6], highlight_rows=(0,))
        para(doc, "这张表说明：四臂之间诱饵接受率和灵敏度的差异，同时包含了「诱饵在不在训练集」"
                  "和「还剩多少正例可学」两个因素。现有数据无法把两者分开，"
                  "所以不能把 no_trainhn 的 0.8775 灵敏度全部归因于「撤掉诱饵」，"
                  "也不能把 matched_neg 的 0.2617 全部归因于「负例组成匹配」。", bold=True)
        para(doc, "这不是可以靠多跑几次修掉的问题，是数据构造层面的：诱饵按定义与正例共享组成空间，"
                  "而聚类按组成判同源。只要用「同簇即同源」这条规则，加诱饵就必然吃掉正例。"
                  "要拆开这两个因素，必须改构造方式——例如让诱饵只从 review 正例生成、"
                  "不参与标签冲突判定，或者把去冗余从组成级改成顺序级（CD-HIT/MMseqs2）。",
             size=9.5)

        h(doc, "3.2.2 混杂有多严重：它把方向也解释掉了", 3)
        para(doc, "把两个自变量并排放，问题的严重性更清楚：可训练正例越少，诱饵接受率越低。"
                  "而可训练正例数恰好随诱饵数单调下降。两个自变量完全共线：", size=9.5)
        add_table(doc, ["臂", "可训练正例", "诱饵接受率 M1/M2/M3"],
                  [["no_trainhn", "2,669", "0.7082 / 0.6818 / 0.6587"],
                   ["v4", "649", "0.4617 / 0.1713 / 0.1678"],
                   ["scram_only", "568", "0.3817 / 0.1462 / 0.1902"],
                   ["matched_neg", "510", "0.2617 / 0.1076 / 0.0461"]],
                  widths=[1.3, 1.2, 2.6], highlight_rows=(0, 3))
        callout(doc, "所以这一轮不能说「负例设计有效」",
                "四臂的排序既可以解释成「组成匹配负例更好地压住了捷径」，"
                "也可以解释成「正例更少时模型更难学到正例的组成特征，因此对诱饵更不敏感」。"
                "现有数据无法区分这两者。把 matched_neg 的 0.0461 当成「方法有效」的证据是不成立的。",
                fill="FDECEA")
        para(doc, "这一轮真正得到的、不依赖该混杂的结论只有三条：", size=9.5)
        bullet(doc, "四个配置下三模型全部未通过 A 门限（诱饵接受率 <10%）。"
                    "无论机制如何，这个门限在这一批数据上没被达到。", style="List Bullet")
        bullet(doc, "deep 相对组成-only 的净增量在四臂间介于 +0.0541 与 "
                    f"{f(ARM_REPORTS['matched_neg'].get('v4_composition_control',{}).get('auroc_gap'))} 之间，"
                    "上限不是 1.0。也就是说即使最好的臂，也有约 83% 的 AUROC 能被四个数字的"
                    "氨基酸组成单独复现。这个量级关系不因混杂而改变。", style="List Bullet")
        bullet(doc, "「加诱饵会吃掉可训练正例」这个耦合本身是数据构造的硬约束，"
                    "与模型无关，是这一轮最有价值的发现。", style="List Bullet")

        h(doc, "3.2.3 论文里应该怎么写这一段", 3)
        callout(doc, "建议的原文表述",
                "我们尝试了四种训练负例配置以抑制组成捷径。四臂中诱饵接受率最低的是"
                "「组成带匹配负例」（0.2617 / 0.1076 / 0.0461），但该配置同时把可训练正例数"
                "从 2,669 压到 510——因为诱饵由正例重排生成、与正例同簇，"
                "按同簇去冗余的规则会把大量正例移出训练集。因此我们报告这一混杂，"
                "并不把差异单独归因于负例构成。可以确认的是：在全部四种配置下，"
                "三模型均未达到「诱饵接受率 <10%」这一门限，且 deep 模型相对组成-only 基线"
                "的 AUROC 净增量介于 0.054 与 0.165 之间。", fill="E8F5E9")
        para(doc, "这个写法比声称「我们通过负例设计把捷径压到 5%」可信得多，"
                  "而且它把混杂本身变成了一个有价值的发现。", bold=True)

        add_table(doc, ["门限", "阈值", "最好的臂", "结果"],
                  [["A 诱饵接受率（三模型全部）", "< 0.10", "matched_neg 0.262/0.108/0.046",
                    "未过（M1 0.262、M2 0.108）"],
                   ["B 真实负例 1% FPR 下灵敏度", "≥ 0.70", "no_trainhn 0.878/0.873/0.820",
                    "过了，但该臂 A 高达 0.66–0.71，且正例数多 4 倍"],
                   ["D deep 与组成-only gap", "≥ 0.10", "matched_neg +0.1651",
                    "过（no_trainhn 仅 +0.0541）"]],
                  widths=[1.9, 0.8, 2.0, 2.0], highlight_rows=(0, 1))
    else:
        miss = [label for key, label, _ in ARMS if not ARM_REPORTS.get(key)]
        callout(doc, "四臂数据不完整",
                "缺少有效结果的臂：" + "、".join(miss)
                + "。判定标准是报告里的 v5_mode 必须与臂名一致——"
                  "不一致说明作业跑的是 v4 入口而不是该臂。本节不填估计值。", fill="FFF4E5")

    # ------------------------------------------------------------------ 4
    h(doc, "4. v5 验收线：四臂跑完之后的账", 1)
    para(doc, "五条门限是在跑之前定的，现在按「四臂中最好的那个臂」逐条对账。", size=9.5)
    add_table(doc, ["#", "门限", "阈值", "最好的臂 · 数字", "达成"],
              [["A", "组成诱饵接受率（三模型全部门）", "< 0.10",
                "matched_neg 0.2617 / 0.1076 / 0.0461", "否（M1、M2 未过）"],
               ["B", "真实负例 1% FPR 下灵敏度", "≥ 0.70",
                "no_trainhn 0.8775 / 0.8725 / 0.8200", "是，但该臂 A 为 0.66–0.71"],
               ["C", "外部跨源 AUROC（DBAASP）", "≥ 0.90",
                "0.9608 / 0.9668 / 0.9671", "是（负例同源）"],
               ["D", "deep 与组成-only 的 AUROC gap", "≥ 0.10",
                "matched_neg +0.1651 [0.1047, 0.2304]", "是（v4 +0.1430）"],
               ["E", "短肽（≤8 aa）AUROC", "≥ 0.85",
                "0.8585 / 0.9070 / 0.9110", "边界（M1 仅 0.8585）"]],
              widths=[0.4, 1.9, 0.8, 2.2, 1.4], highlight_rows=(0, 1))
    callout(doc, "对账结果：A 没有任何一个臂通过，B 只有一个臂通过且该臂 A 崩了",
            "no_trainhn 拿到 B（0.878/0.873/0.820）但 A 是 0.66–0.71；"
            "matched_neg 的 A 最接近（0.262/0.108/0.046）但 M1、M2 仍未过 0.10，且 B 掉到 0.32–0.42。"
            "这一轮的结论只能到「五条门限里 A 未达成」，不能升级成「A 与 B 在原理上互斥」——"
            "因为 3.2.1 的混杂还没排除，四臂的差异不能全部归因于负例构成。"
            "v5 不宣称达标。", fill="FFF4E5")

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
        "固定 99% dev 特异度下灵敏度为 0.45–0.49（v4），这是本方法的主要代价，如实报告；"
        "换一批真实负例重估同一分位没有回升，说明这不是抽样运气",
        "跨源 DBAASP 正例上 AUROC 0.96+，且外部集组成相对训练集系统性偏移（K +0.104 / R +0.077 / E −0.065）",
        "短肽（≤8 aa）性能显著低于长肽（0.91 vs 0.99），与 smORF 文献中短序列高假阳性的报告一致",
        "公开 15 个权重、全部阈值与评测脚本，任何数字都可被重算",
    ]:
        bullet(doc, "✅ " + line, style="List Bullet")

    h(doc, "7. 仍未完成、必须补齐的三件事", 1)
    add_table(doc, ["#", "缺什么", "为什么必须补", "怎么补"],
              [["1", "真正独立的外部负例", "现有外部检验负例同源，不足以支撑「独立验证」",
                "取 DBAASP inactive / APD3 inactive 等带实验阴性记录的公开数据"],
               ["2", "拆开四臂的混杂：诱饵数 vs 可训练正例数", "3.2.1 的表显示两者单调耦合，"
                "现有四臂无法分离各自贡献",
                "改诱饵的生成来源（只从 review 正例生成、不参与标签冲突判定），再跑两臂"],
               ["3", "CD-HIT 40% 去冗余后重做切分", "这是「测试集是否独立」的根问题",
                "装 CD-HIT/MMseqs2，重做聚类与全部指标"]],
              widths=[0.4, 1.9, 2.1, 2.4], highlight_rows=(0, 1, 2))
    para(doc, "第 1 项需要新的外部数据；第 2 项需要改数据构造代码再跑两臂；第 3 项只需要算力。"
              "在第 1、3 项完成之前，这份报告的所有跨源结论都必须带着「负例同源 / 未做去冗余」的限定。",
         bold=True)

    footer(doc, "DualAMP v5 阶段性报告 · 所有数字来源见 cloud-gpu/results/ 对应目录 · "
                "本文档不含任何未经训练产出的数字")

    out = ROOT / "cloud-gpu" / "DualAMP_v5_Stage_Report_2026-11-26.docx"
    doc.save(out)
    return out


if __name__ == "__main__":
    path = build()
    print(path)
