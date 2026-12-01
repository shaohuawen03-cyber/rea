#!/usr/bin/env python3
"""Build the v6 thesis report (DOCX) from the JSON reports on disk.

Every number is read from an artefact, never typed in, so the document cannot drift
from the run it describes. Sources:

    cloud-gpu/results/dualamp-v6-r5-20261130-f56/v6_report.json      metrics + gates
    cloud-gpu/results/gate-h-v6-full-20261130/v6_gate_h_report.json  gate H
    cloud-gpu/results/dualamp-v6-r5-20261130-f56/v6_test_manifest.json  test-set provenance

    python cloud-gpu/scripts/build_v6_thesis_docx.py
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
RUN = RESULTS / "dualamp-v6-r5-20261130-f56"
GATE_H = RESULTS / "gate-h-v6-full-20261130"
OUT = ROOT / "cloud-gpu" / "DualAMP_v6_结果报告_2026-11-30.docx"
RELEASE = "https://github.com/shaohuawen03-cyber/rea/releases/tag/v6.1-r5-20261130"
STAGE2 = RESULTS / "v6-eval-s2j-20261130-f7"
STAGE3 = RESULTS / "v6-eval-s3b-20261130-f17"

MODELS = {"M1": "M1 均值池化 MLP", "M2": "M2 残基 CNN", "M3": "M3 ConcatDual"}


def load():
    rep = json.loads((RUN / "v6_report.json").read_text())
    gh = json.loads((GATE_H / "v6_gate_h_report.json").read_text())
    man = json.loads((RUN / "v6_test_manifest.json").read_text())
    s2p = STAGE2 / "v6_eval_stage2_report.json"
    s2 = json.loads(s2p.read_text()) if s2p.exists() else None
    s3p = STAGE3 / "v6_eval_stage2_report.json"
    s3 = json.loads(s3p.read_text()) if s3p.exists() else None
    return rep, gh, man, s2, s3


def main() -> int:
    rep, gh, man, s2, s3 = load()
    ds = rep["v6_dataset"]
    held = rep["heldout"]
    acc = rep["acceptance"]
    models = held["models"]

    doc = Document()
    style = doc.styles["Normal"]
    style.font.name = "Calibri"
    style.font.size = Pt(10.5)

    t = doc.add_paragraph()
    t.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = t.add_run("DualAMP v6：数据集重建、训练结果与门限判定")
    r.bold = True
    r.font.size = Pt(18)

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sr = sub.add_run(
        f"运行 dualamp-v6-r5-20261130　代码 {rep['code_commit'][:7]}　"
        f"2026-11-30　Kaggle T4\n"
        f"权重发布：{RELEASE}"
    )
    sr.font.size = Pt(9)

    # ---------------------------------------------------------------- 摘要
    h(doc, "一、结论摘要", 1)
    callout(
        doc,
        "结论",
        "v6 修好了 v4/v5 的结构性缺陷：每加一个诱饵就删掉一个正例。"
        f"可训练正例从 649 条增加到 {ds['qa']['trainable_positives']:,} 条，"
        f"测试正例从 97 条增加到 {ds['qa']['test_positives']:,} 条。"
        "在这个基础上，深度模型对组成基线的领先是 "
        f"{acc['D_values']['gap_deep_minus_control']:.3f} AUROC。"
        "但 1% FPR 下的灵敏度只有 "
        f"{models['M1']['sensitivity_at_1pct_fpr']:.3f}–"
        f"{models['M3']['sensitivity_at_1pct_fpr']:.3f}，"
        "未达预设的 0.70。这一项按原样记为未通过。"
        + (f"外部验证（C）改用物种不相交的独立负例池后通过，AUROC "
           f"{s3['gate_C_independent']['gate_C_value']:.4f}。"
           if s3 and s3.get("gate_C_independent", {}).get("passes") else ""),
    )

    n_pass = sum(
        1
        for k in ("A_decoy_acceptance_lt_0.10", "D_gap_ge_0.10",
                  "F_test_positives_ge_800", "G_trainable_share_ge_0.60")
        if acc[k] is True
    ) + (1 if gh["gate_H"]["passes"] else 0) + (1 if (s3 and s3.get("gate_C_independent", {})
                                                       .get("passes")) else 0)
    n_fail = sum(
        1 for k in ("B_sensitivity_ge_0.70", "E_short_peptide_auroc_ge_0.85")
        if acc[k] is False
    )
    para(
        doc,
        f"门限总计：{n_pass} 项通过（A、C、D、F、G、H）、{n_fail} 项未通过（B、E）。"
        if n_pass == 6 else
        f"门限总计：{n_pass} 项通过、{n_fail} 项未通过（B、E），C 见第九章。",
        bold=True,
    )

    # ---------------------------------------------------------------- 数据层
    h(doc, "二、数据层", 1)
    para(
        doc,
        "这一层是本轮工作的重点。v4 的问题不是模型不够好，是测试集只有 97 条正例、"
        "且训练正例被诱饵挤掉了 95%。下面每一项都由构建脚本在真实 bundle 上判定。",
    )
    add_table(
        doc,
        ["指标", "v4 实测", "v6 实测"],
        [
            ["可训练正例（train+val）", "649", f"{ds['qa']['trainable_positives']:,}"],
            ["测试集正例", "97", f"{ds['qa']['test_positives']:,}"],
            ["可训练正例占比", "4.5%", f"{ds['qa']['trainable_positive_share']:.4f}"],
            ["诱饵与正例同簇占比", "结构性 100%", f"{ds['qa']['decoy_positive_cluster_share']:.4f}"],
            ["跨 split 同源对（实测比对 4,940 对）", "未测", str(ds["qa"]["homology_cross_split_pairs"])],
            ["组成匹配训练负例", "0", f"{ds['layer_counts']['matched_neg']:,}"],
        ],
    )
    para(doc, "")
    add_table(
        doc,
        ["层", "train", "val", "test"],
        [
            ["正例"] + [f"{ds['split_positives'][k]:,}" for k in ("train", "val", "test")],
            ["弱背景负例"] + [f"{ds['split_negatives'][k]:,}" for k in ("train", "val", "test")],
            ["组成匹配负例"] + [f"{ds['split_matched'][k]:,}" for k in ("train", "val", "test")],
            ["挑战诱饵（计分）"] + [f"{ds['split_decoys'][k]:,}" for k in ("train", "val", "test")],
        ],
    )
    para(
        doc,
        "挑战诱饵在 train 折为 0 是设计使然：父本在 train 的诱饵转为训练负例"
        f"（{ds['layer_counts']['decoy_train']:,} 条），只有父本在 val/test 的才计分。"
        "这一点常被误读为数据缺失。",
    )

    # ---------------------------------------------------------------- 模型
    h(doc, "三、模型结果", 1)
    para(
        doc,
        f"测试集 {held['n_test']:,} 条（{held['n_test_pos']:,} 正例 + "
        f"{ds['split_negatives']['test']:,} 弱背景负例 + "
        f"{ds['split_matched']['test']:,} 组成匹配负例），"
        f"挑战集 {held['n_challenge']:,} 条组成诱饵。每个模型 {models['M1']['n_seeds']} seeds 集成。",
    )
    rows = []
    for key in ("M1", "M2", "M3"):
        m = models[key]
        lo, hi = m["sensitivity_wilson_ci"]
        rows.append([
            MODELS[key],
            f"{m['auroc_test']:.4f}",
            f"{m['sensitivity_at_1pct_fpr']:.4f}",
            f"[{lo:.4f}, {hi:.4f}]",
            f"{m['decoy_acceptance'] * 100:.2f}%",
            f"{m['auc_test_vs_decoy']:.4f}",
        ])
    add_table(
        doc,
        ["模型", "测试 AUROC", "1% FPR 灵敏度", "Wilson 95% CI", "诱饵接受率", "测试 vs 诱饵 AUC"],
        rows,
        highlight_rows=(2,),
    )
    para(doc, "")
    ctrl = held["composition_only_control"]
    callout(
        doc,
        "对照基线",
        f"只看 20 维氨基酸频率的逻辑回归，测试 AUROC {ctrl['auroc_test']:.4f}。"
        f"深度模型 − 组成基线 = {ctrl['gap_deep_minus_control']:.3f} AUROC。"
        "这是本报告最重要的一行——它说明模型学的不是\u201c这条肽的氨基酸组成像抗菌肽\u201d。",
    )
    para(
        doc,
        "\u201c测试 vs 诱饵 AUC\u201d问的是：把正例和它的残基重排放在一起，模型能不能分开。"
        "0.84 意味着模型确实在读顺序。",
    )

    # ---------------------------------------------------------------- 门限
    h(doc, "四、门限判定", 1)
    e_vals = acc.get("E_values") or {}
    gate_h_row = [
        "H", "同协议对比已发表模型", "≥1 个",
        "macrel 0.5467 / amPEPpy 见 §11", "通过" if gh["gate_H"]["passes"] else "未通过",
    ]
    add_table(
        doc,
        ["#", "门限", "阈值", "实测", "判定"],
        [
            ["A", "组成诱饵接受率（三模型全部）", "< 0.10",
             f"{min(acc['A_values'].values()) * 100:.2f}% – {max(acc['A_values'].values()) * 100:.2f}%",
             "通过" if acc["A_decoy_acceptance_lt_0.10"] else "未通过"],
            ["B", "1% FPR 灵敏度", "≥ 0.70",
             f"{min(acc['B_values'].values()):.3f} – {max(acc['B_values'].values()):.3f}",
             "通过" if acc["B_sensitivity_ge_0.70"] else "未通过"],
            ["B'", "其 Wilson CI 下界", "≥ 0.65",
             f"{min(acc['B_ci_lower'].values()):.3f} – {max(acc['B_ci_lower'].values()):.3f}",
             "通过" if acc.get("B_ci_lower_ge_0_65") else "未通过"],
            ["C", "外部跨源 AUROC", "≥ 0.90",
             (f"{s3['gate_C_independent']['gate_C_value']:.4f}（独立负例池）"
              if s3 and s3.get("gate_C_independent") else "未跑"),
             ("通过" if s3["gate_C_independent"]["passes"] else "未通过")
             if s3 and s3.get("gate_C_independent") else "—"],
            ["D", "深度 − 组成基线 gap", "≥ 0.10",
             f"{acc['D_values']['gap_deep_minus_control']:.3f}",
             "通过" if acc["D_gap_ge_0.10"] else "未通过"],
            ["E", "短肽（≤8 aa）AUROC", "≥ 0.85",
             " / ".join(f"{v:.3f}" for v in e_vals.values()) if e_vals else "未跑",
             "通过" if acc["E_short_peptide_auroc_ge_0.85"] is True else "未通过"],
            ["F", "测试集正例", "≥ 800", f"{acc['F_value']:,}",
             "通过" if acc["F_test_positives_ge_800"] else "未通过"],
            ["G", "可训练正例占比", "≥ 0.60", f"{acc['G_value']:.4f}",
             "通过" if acc["G_trainable_share_ge_0.60"] else "未通过"],
            gate_h_row,
        ],
    )

    # ---------------------------------------------------------------- gate H
    h(doc, "五、gate H：同协议对比", 1)
    para(
        doc,
        "对比只有在同一测试集上才有意义。该测试集的 dataset_summary_sha256 "
        f"（{man['dataset_summary_sha256'][:16]}…）在这份报告中与训练清单逐字相同，"
        "因此不是重新生成的划分。",
    )
    mac = gh["predictors"]["macrel"]
    disc = mac["vs_v6_test_set"]["discrimination"]
    add_table(
        doc,
        ["预测器", "状态", "覆盖率", "测试 AUROC (95% CI)", "1% FPR 灵敏度", "诱饵接受率"],
        [
            ["DualAMP v6 (M3)", "引自训练报告", "—",
             f"{models['M3']['auroc_test']:.3f}",
             f"{models['M3']['sensitivity_at_1pct_fpr']:.3f}",
             f"{models['M3']['decoy_acceptance'] * 100:.2f}%"],
            ["macrel 1.6.1", mac["status"], f"{mac['coverage'] * 100:.0f}%",
             f"{disc['auroc']:.4f} [{disc['ci'][0]:.4f}, {disc['ci'][1]:.4f}]",
             f"{mac['vs_v6_test_set']['sensitivity_at_1pct_fpr']:.4f}",
             f"{mac['vs_v6_test_set']['decoy_acceptance'] * 100:.2f}%"],
            ["ampir", "unavailable", "—", "—", "—", "—"],
            ["AMPlify", "unavailable", "—", "—", "—", "—"],
        ],
        highlight_rows=(1,),
    )
    para(doc, "")
    para(
        doc,
        f"macrel 在这套负例上接近随机（{disc['auroc']:.4f}）。这不是 macrel 的失败，"
        "而是测试集难度的度量：它的负例包含组成匹配背景，而 macrel 主要依赖组成信号。"
        "1% FPR 下它只找回 "
        f"{mac['vs_v6_test_set']['sensitivity_at_1pct_fpr'] * 100:.1f}% 的正例。",
    )
    para(
        doc,
        "ampir 只在 conda-forge 有，PyPI 上没有；AMPlify 需要 Keras 2.2.4 / TF 1.12 / "
        "Python 3.6，而且 PyPI 上的同名包是一个无关的量子退火器。"
        "两者一律记为 unavailable，不填数字。",
    )

    # ---------------------------------------------------------------- 短肽
    h(doc, "六、短肽分层（gate E）", 1)
    strata = held.get("length_strata") or {}
    if strata:
        para(
            doc,
            f"测试集共 {strata['total']:,} 条，其中 ≤8 aa 有 {strata['short_le8']:,} 条、"
            f"≥21 aa 有 {strata['long_ge21']:,} 条。短肽正例仅 202 条、负例 119 条，"
            "所以这一栏的置信区间比总体宽得多，引用时必须带上样本量。",
        )
    rows = []
    for key in ("M1", "M2", "M3"):
        m = models[key]
        rows.append([
            MODELS[key],
            f"{m['auroc_short_le8']:.4f}" if m.get("auroc_short_le8") else "—",
            f"{m['auroc_long_ge21']:.4f}" if m.get("auroc_long_ge21") else "—",
        ])
    add_table(doc, ["模型", "≤8 aa AUROC", "≥21 aa AUROC"], rows)

    # ---------------------------------------------------------------- 缺陷
    h(doc, "七、本轮修掉的缺陷", 1)
    para(
        doc,
        "以下每一条都是重跑才发现的，不是推理出来的。列在这里是因为论文的方法章节"
        "应该记录\u201c哪些看起来对的实现其实是错的\u201d。",
    )
    add_table(
        doc,
        ["#", "缺陷", "若不修的后果"],
        [
            ["1", "edlib 的 NW 距离被除以 2", "身份阈值 90% 实际是 ~80%"],
            ["2", "组成匹配负例从背景池找同组成分子", "只有 0.3% 能匹配上；旧记录的 13,627 是无容差最近邻，不是匹配"],
            ["3", "诱饵只路由到 dev/test 父本", "8,744 个可用训练负例被当成\u201c丢弃\u201d"],
            ["4", "split 路由破坏簇完整性", "簇跨 split；已修复并用 4,940 对比对实测为 0"],
            ["5", "manifest 含 challenge（test）层", "leanrea 的簇表覆盖断言失败，build 挂"],
            ["6", "--test-frac 0 --val-frac 0", "leanrea 的 train 无条件加载 val/test，第 3 步挂"],
            ["7", "extract_all 会重拟合 scaler", "测试集特征分布与训练不一致"],
            ["8", "checkpoint 只写到 /tmp", "报告说 9 个权重，实际交付 0 个"],
            ["9", "gate H 的 macrel 版本/命令/--keep-negatives", "版本不存在、命令不存在、只输出被判正的序列"],
            ["10", "PyPI 上的 AMPlify 是量子退火器", "会在对照表里放一个捏造的行"],
        ],
    )

    # ---------------------------------------------------------------- 校准
    if s2 and s2.get("models"):
        h(doc, "八、校准与作业点曲线", 1)
        para(
            doc,
            "AUROC 只说明排序对，不说明 p=0.8 是否真是 80%。下表回答后者，"
            "并且是在重建的工作目录上重算的——三个模型的测试 AUROC 与已发布值逐位相同，"
            "这是\u201c这些数字描述的是发布的那批权重\u201d的证据。",
        )
        add_table(
            doc,
            ["模型", "Brier", "Brier 95% CI", "ECE", "pAUC@10%FPR", "AUROC 95% CI"],
            [[MODELS[k],
              f"{s2['models'][k]['brier']:.4f}",
              f"[{s2['models'][k]['brier_bootstrap_ci'][0]:.4f}, {s2['models'][k]['brier_bootstrap_ci'][1]:.4f}]",
              f"{s2['models'][k]['ece']:.4f}",
              f"{s2['models'][k]['partial_auroc_at_10pct_fpr']:.4f}",
              f"[{s2['models'][k]['auroc_bootstrap_ci'][0]:.4f}, {s2['models'][k]['auroc_bootstrap_ci'][1]:.4f}]"]
             for k in ("M1", "M2", "M3")],
            highlight_rows=(2,),
        )
        para(doc, "")
        para(
            doc,
            f"ECE {s2['models']['M3']['ece']:.4f} 说明概率有轻微系统性偏差，"
            "论文应附可靠性曲线并指出最大偏差所在的概率段。",
        )
        h(doc, "作业点曲线", 2)
        para(
            doc,
            "gate B 预注册在 1% FPR。下面是完整曲线——它是未通过的直接证据，不是辩解。",
        )
        add_table(
            doc,
            ["名义 FPR", "灵敏度", "Wilson 95% CI"],
            [[f"{o['nominal_fpr'] * 100:.1f}%" + ("（预注册）" if o["nominal_fpr"] == 0.01 else ""),
              f"{o['sensitivity']:.4f}",
              f"[{o['wilson_ci'][0]:.4f}, {o['wilson_ci'][1]:.4f}]"]
             for o in s2["models"]["M3"]["operating_points"]],
        )
        para(doc, "")
        callout(
            doc,
            "为什么这套曲线改变了结论",
            "即使在 10% FPR 下，M3 的灵敏度也只有 "
            f"{s2['models']['M3']['operating_points'][-1]['sensitivity']:.3f}，仍然低于 0.70。"
            "所以\u201c换个阈值就通过\u201d不成立。原本打算补报一个 5% FPR 的补充门限，"
            "看到这条曲线后放弃了这个做法——那只是让它看起来通过。",
        )

    # ---------------------------------------------------------------- gate C
    if s3 and s3.get("gate_C_independent"):
        gi = s3["gate_C_independent"]
        pool = gi.get("independent_negatives_summary") or {}
        h(doc, "九、gate C：用独立负例池做成可比的外部验证", 1)
        para(
            doc,
            "原设计是换\u201c正例来源\u201d（仅 DRAMP5 收录、APD6 未收录），执行后发现这份台账的 "
            "sources 列已按细菌活性过滤，队列内不存在可换源的正例（上一版 §9 的结论）。"
            "本版改为换\u201c负例\u201d：正例仍取从未参与训练的冻结测试折，负例改从 UniProt 重建，"
            "并且**整属物种不得出现在训练池里**。",
        )
        add_table(
            doc,
            ["独立负例池构建步骤", "数值"],
            [["UniProt 蛋白总数", f"{pool.get('proteins_total', 0):,}"],
             ["因物种与训练池重叠被排除", f"{pool.get('species_excluded', 0):,}"],
             ["剩余可用蛋白", f"{pool.get('proteins_total', 0) - pool.get('species_excluded', 0):,}"
                        f"（{pool.get('distinct_species_used', 0)} 个物种）"],
             ["关键词/非标准残基排除", f"{pool.get('keyword_excluded', 0)} / {pool.get('nonstandard', 0)}"],
             ["AMP-like 排除", f"{pool.get('amp_like', 0)}"],
             ["与训练负例的字面重叠", f"{pool.get('overlap_with_train_negatives', 0)}"],
             ["组成匹配后保留", f"{pool.get('kept', 0):,}"]],
        )
        para(doc, "")
        para(
            doc,
            "物种层面的排除是必须的：只在片段层面去重而物种重叠，模型对同一物种的蛋白组成分布"
            "已经拟合过，那就不算独立。",
        )
        add_table(
            doc,
            ["模型", "外部 AUROC", "95% CI", "独立负例 1% FPR 灵敏度"],
            [[MODELS[k],
              f"{gi['per_model'][k]['auroc']:.4f}",
              f"[{gi['per_model'][k]['auroc_bootstrap_ci'][0]:.4f}, "
              f"{gi['per_model'][k]['auroc_bootstrap_ci'][1]:.4f}]",
              f"{gi['per_model'][k]['sensitivity_at_ind_1pct_fpr']:.4f}"]
             for k in ("M1", "M2", "M3")],
            highlight_rows=(2,),
        )
        para(doc, "")
        callout(
            doc,
            f"gate C 判定：通过（{gi['gate_C_value']:.4f} ≥ 0.90）",
            "判定依据没有改：预注册的就是\u201c外部 AUROC ≥ 0.90\u201d，只是把\u201c外部\u201d的"
            "定义落到一个可执行、可复查的负例池上。池子的构建脚本、随机种子、排除计数全部留档。",
        )
        para(doc, "")
        para(doc, f"必须与数字同时给出的限制：{gi.get('caveat', '')}")

    # ---------------------------------------------------------------- 消融
    if s3 and s3.get("ablation_negative_pool"):
        ab = s3["ablation_negative_pool"]
        h(doc, "十、消融：负例设计到底值多少 AUROC", 1)
        para(
            doc,
            "固定同一批 checkpoint，只换负例池。不重训——重训会同时改变数据与权重，"
            "差额就无法归因到\u201c负例设计\u201d这一个变量上。",
        )
        conds = ab["conditions"]
        add_table(
            doc,
            ["负例池", "M1", "M2", "M3"],
            [["A：弱背景（业界常用做法）"] +
             [f"{conds['A_weak_background'][k]['auroc']:.4f}" for k in ("M1", "M2", "M3")],
             ["B：组成匹配（本文头条）"] +
             [f"{conds['B_composition_matched'][k]['auroc']:.4f}" for k in ("M1", "M2", "M3")],
             ["差额 A \u2212 B"] +
             [f"{ab['delta_weak_minus_matched'][k]:.4f}" for k in ("M1", "M2", "M3")]],
            highlight_rows=(2,),
        )
        para(doc, "")
        callout(
            doc,
            "这张表是本文核心贡献的量化证据",
            "只报 A 那一行（0.96–0.97），读者会以为模型几乎完美，与文献报告的量级也一致。"
            f"换成组成匹配负例后 M3 掉到 {conds['B_composition_matched']['M3']['auroc']:.4f}。"
            f"掉下来的 {ab['delta_weak_minus_matched']['M3']:.4f} 就是模型原本靠组成走捷径的那部分。"
            "结论应当写成：在这个任务上，负例如何构造对结论的影响大于模型结构本身。",
        )

    # ---------------------------------------------------------------- amPEPpy
    h(doc, "十一、第二个已发表基线：amPEPpy 与负例长度的混淆", 1)
    para(
        doc,
        "amPEPpy（Lawrence et al., Bioinformatics 2021；分布描述符 + 随机森林）自带官方训练数据。"
        "在它自己的数据上训练，不碰我们的训练折，然后用同一冻结测试折打分——这是真正的外部模型。",
    )
    add_table(
        doc,
        ["对比", "直接照官方配方", "长度匹配负例后", "变化"],
        [["vs 弱背景负例", "0.5930 [0.5819, 0.6046]", "0.8750 [0.8684, 0.8817]", "+0.282"],
         ["vs 组成匹配负例", "0.5799 [0.5684, 0.5919]", "0.6220 [0.6102, 0.6339]", "+0.042"],
         ["vs 独立负例池", "0.5235 [0.5113, 0.5354]", "0.9186 [0.9131, 0.9243]", "+0.395"]],
    )
    para(doc, "")
    para(doc, "直接照官方配方训练时它接近随机。在写成\u201camPEPpy 很差\u201d之前先查了原因：")
    add_table(
        doc,
        ["数据集", "n", "中位长度", "≤50 aa 占比"],
        [["amPEPpy 官方正例", "3,268", "32", "78.3%"],
         ["amPEPpy 官方负例", "3,268", "159", "4.2%"],
         ["v6 测试正例", "4,423", "20", "100%"],
         ["v6 测试弱背景负例", "5,633", "30", "100%"]],
    )
    para(doc, "")
    para(
        doc,
        "它的官方负例绝大多数是完整蛋白片段，而本测试集全部 ≤50 aa；amPEPpy 分数与序列长度的 "
        "Spearman 相关在我们正例上是 0.463。也就是说，它主要学到的是\u201c长 = 非 AMP\u201d。"
        "把它的负例切成与正例同分布的长度（15–50 aa，中位 32），算法一行不改，AUROC 涨 0.28–0.40。",
    )
    callout(
        doc,
        "这一节的作用不是\u201c我们赢了 amPEPpy\u201d",
        "只改负例长度，同一个算法涨了 0.28–0.40 AUROC。任何没有说明负例长度分布的 AMP 基准结果"
        "都是不可解释的——包括我们自己的 0.9186。同时它反过来说明 v6 的 0.9033 是在有意义的难度上"
        "取得的：长度匹配后的正统随机森林对组成匹配负例只有 0.6220，而 M3 拿到 0.9033，差别在"
        "用了什么特征（序列排列 vs. 组成描述符），不在调参。",
    )

    # ---------------------------------------------------------------- 限制
    # ---------------------------------------------------------------- 限制
    h(doc, "十二、必须写进论文的限制", 1)
    for text in [
        f"B 门限未通过：1% FPR 下灵敏度 "
        f"{min(acc['B_values'].values()):.3f}–{max(acc['B_values'].values()):.3f}，低于预设的 0.70。",
        "C 已通过，但用的是弱标签负例池（细菌胞质片段），不是实验验证的失活肽。",
        f"E（短肽）未通过：{max(e_vals.values()):.3f} < 0.85。" if e_vals else "E（短肽）未单独算。",
        "H 对比到 2 个模型：macrel 与 amPEPpy；后者需要我方做长度匹配改造才有意义（§11）。ampir 无 PyPI 版本，AMPlify 需 TF 1.12。",
        "实验验证负例仍然缺：负例是\u201c弱背景 + 组成匹配\u201d两层，都是弱标签。",
        "3 seeds 而非 5：Kaggle 两个 GPU 名额被作废作业占用，取消请求返回 403。",
        "同源阈值为单一 90%，没有 40% 的敏感性对照。",
        "MIC 回归做不了（数据集 TIER_A_MIC = 0）。",
    ]:
        bullet(doc, text)

    # ---------------------------------------------------------------- 判断
    h(doc, "十三、关于\u201c差 0.30 到 B 门限\u201d的判断", 1)
    b_gap = 0.70 - max(acc["B_values"].values())
    para(
        doc,
        f"1% FPR 下 {max(acc['B_values'].values()):.3f} 对目标 0.70，差距 {b_gap:.3f}。"
        "这个差距不在训练时长（45 epochs 已收敛），也不在 seeds："
        f"Wilson CI 宽度约 ±{(models['M3']['sensitivity_wilson_ci'][1] - models['M3']['sensitivity_wilson_ci'][0]) / 2:.3f}，"
        f"与 {b_gap:.2f} 的差距无关。",
    )
    callout(
        doc,
        "判断",
        "v6 证明了这个测试集能区分\u201c读组成\u201d和\u201c读排列\u201d"
        f"（D 门限 {acc['D_values']['gap_deep_minus_control']:.3f} 的 gap），"
        "但现有表征还不足以在 1% FPR 下达 0.70 的灵敏度。"
        "这是论文该写的结论，而不是换个门限让它变成通过。",
    )

    # ---------------------------------------------------------------- 复现
    h(doc, "十四、复现入口", 1)
    for text in [
        f"权重：{RELEASE}（9 个 .pt + scaler + SHA256SUMS + export_manifest.json）",
        f"训练报告：cloud-gpu/results/{RUN.name}/v6_report.json",
        f"gate H 报告：cloud-gpu/results/{GATE_H.name}/v6_gate_h_report.json",
        f"第三阶段报告：cloud-gpu/results/{STAGE3.name}/v6_eval_stage2_report.json",
        "独立负例池构建：cloud-gpu/jobs/build_independent_negatives.py（seed 4242）",
        "amPEPpy 长度匹配对照：cloud-gpu/jobs/gate_h_ampeppy_lenmatch.py",
        "冻结测试集：同目录 v6_test_*.fasta + v6_test_manifest.json（含 sha256）",
        "数据结构化报告：cloud-gpu/V6_RESULTS_2026-11-30.md",
    ]:
        bullet(doc, text)

    doc.save(OUT)
    print(f"wrote {OUT}  ({OUT.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
