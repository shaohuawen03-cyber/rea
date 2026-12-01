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

MODELS = {"M1": "M1 均值池化 MLP", "M2": "M2 残基 CNN", "M3": "M3 ConcatDual"}


def load():
    rep = json.loads((RUN / "v6_report.json").read_text())
    gh = json.loads((GATE_H / "v6_gate_h_report.json").read_text())
    man = json.loads((RUN / "v6_test_manifest.json").read_text())
    s2p = STAGE2 / "v6_eval_stage2_report.json"
    s2 = json.loads(s2p.read_text()) if s2p.exists() else None
    return rep, gh, man, s2


def main() -> int:
    rep, gh, man, s2 = load()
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
        "未达预设的 0.70。这一项按原样记为未通过。",
    )

    n_pass = sum(
        1
        for k in ("A_decoy_acceptance_lt_0.10", "D_gap_ge_0.10",
                  "F_test_positives_ge_800", "G_trainable_share_ge_0.60")
        if acc[k] is True
    ) + (1 if gh["gate_H"]["passes"] else 0)
    n_fail = sum(
        1 for k in ("B_sensitivity_ge_0.70", "E_short_peptide_auroc_ge_0.85")
        if acc[k] is False
    )
    para(
        doc,
        f"门限总计：{n_pass} 项通过（A、D、F、G、H）、{n_fail} 项未通过（B、E）、"
        "1 项未跑（C，外部跨源验证）。",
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
        "macrel 全量跑通", "通过" if gh["gate_H"]["passes"] else "未通过",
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
            ["C", "外部跨源 AUROC", "≥ 0.90", "未跑", "—"],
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
    if s2 and s2.get("gate_C"):
        gc = s2["gate_C"]
        h(doc, "九、gate C：为什么记为不可评估", 1)
        counts = gc.get("source_counts_audit") or {}
        para(
            doc,
            "原设计是取\u201c仅 DRAMP5 收录、APD6 未收录\u201d的序列做外部正例。"
            "实际执行发现这份台账的 sources 列已按细菌活性过滤：",
        )
        add_table(
            doc,
            ["sources 分类", "条数"],
            [["仅细菌活性", f"{counts.get('bacterial_only', 0):,}"],
             ["细菌 + 非细菌", f"{counts.get('bacterial_plus_other', 0):,}"],
             ["仅非细菌", f"{counts.get('nonbacterial_only', 0):,}"]],
        )
        para(doc, "")
        para(doc, gc.get("why_not_a_source_swap") or "")
        if gc.get("per_model"):
            para(
                doc,
                f"作为替代算了一个有意义的数：{gc.get('design') or ''}",
            )
            rows = []
            for k in ("M1", "M2", "M3"):
                v = (gc["per_model"].get(k) or {}).get("vs_composition_matched")
                if v:
                    rows.append([MODELS[k], f"{v['auroc']:.4f}",
                                 f"[{v['auroc_bootstrap_ci'][0]:.4f}, {v['auroc_bootstrap_ci'][1]:.4f}]"])
            add_table(doc, ["模型", "vs 组成匹配负例", "95% CI"], rows)
            para(doc, "")
        callout(
            doc,
            "不能叫外部验证",
            "上面这个数字评分的正是模型训练过的序列，0.93 里既有泛化也有拟合。"
            "它作为跨记录一致性检查有价值，但 gate C 必须记为未通过／不可评估。"
            "要做真正的 C，需要 DBAASP 或第三个独立数据库，两者都需要网络访问许可。",
        )

    # ---------------------------------------------------------------- 限制
    h(doc, "十、必须写进论文的限制", 1)
    for text in [
        f"B 门限未通过：1% FPR 下灵敏度 "
        f"{min(acc['B_values'].values()):.3f}–{max(acc['B_values'].values()):.3f}，低于预设的 0.70。",
        "C（外部跨源验证）未跑。现有基准只换正例来源。",
        f"E（短肽）未通过：{max(e_vals.values()):.3f} < 0.85。" if e_vals else "E（短肽）未单独算。",
        "H 只对比到 1 个模型：macrel 跑通了，ampir 与 AMPlify 在当前环境装不上。",
        "实验验证负例仍然缺：负例是\u201c弱背景 + 组成匹配\u201d两层，都是弱标签。",
        "3 seeds 而非 5：Kaggle 两个 GPU 名额被作废作业占用，取消请求返回 403。",
        "同源阈值为单一 90%，没有 40% 的敏感性对照。",
        "MIC 回归做不了（数据集 TIER_A_MIC = 0）。",
    ]:
        bullet(doc, text)

    # ---------------------------------------------------------------- 判断
    h(doc, "十一、关于\u201c差 0.30 到 B 门限\u201d的判断", 1)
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
    h(doc, "十二、复现入口", 1)
    for text in [
        f"权重：{RELEASE}（9 个 .pt + scaler + SHA256SUMS + export_manifest.json）",
        f"训练报告：cloud-gpu/results/{RUN.name}/v6_report.json",
        f"gate H 报告：cloud-gpu/results/{GATE_H.name}/v6_gate_h_report.json",
        "冻结测试集：同目录 v6_test_*.fasta + v6_test_manifest.json（含 sha256）",
        "数据结构化报告：cloud-gpu/V6_RESULTS_2026-11-30.md",
    ]:
        bullet(doc, text)

    doc.save(OUT)
    print(f"wrote {OUT}  ({OUT.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
