"""Generate 4 A1-Poster high-resolution figures (300 DPI PNG + vector PDF) in `figures_poster/`.

Reads ONLY existing verified artifacts (zero re-running of experiments):
  - `data/final/traces.jsonl` (audited `success` [score==1] vs upstream `raw_success` rates)
  - `results_v2_probe/features_v2_audit.json` (smolagents AST recovery + SWE-bench code_other split)
  - `results_v2_probe/semisynthetic_v15_summary.csv` & `semisynthetic_v18.csv` (Joint confounding stress test)
  - `results_v2_final/summary.json` (3-seed main table, LOHO cold transfer, 27 stable rules)
"""
import collections
import csv
import json
import os
import pathlib

os.environ.setdefault("MPLCONFIGDIR", "/tmp/agenttrace-mpl")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "figures_poster"
OUT.mkdir(parents=True, exist_ok=True)

# A1 Poster restrained palette (Deep Navy/Blue, Brick Red, Slate/Gray)
NAVY = "#162B3A"
BLUE = "#1D5B8C"
BLUE_MID = "#4B8BBE"
BLUE_LIGHT = "#D9E8F5"
TEAL = "#0F766E"
RED = "#B83A2D"
RED_LIGHT = "#F8DFDC"
AMBER = "#B97A22"
SLATE = "#5B6B7C"
GRAY = "#94A3B8"
GRAY_LIGHT = "#CBD5E1"
GRID = "#E6ECF0"
HIGHLIGHT_BG = "#F1F6FB"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Hiragino Sans GB", "PingFang HK", "STHeiti", "Arial Unicode MS", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 12.5,
    "axes.titlesize": 15.0,
    "axes.titleweight": "bold",
    "axes.labelsize": 13.5,
    "axes.labelweight": "bold",
    "axes.labelcolor": NAVY,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 1.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#263645",
    "ytick.color": "#263645",
    "xtick.labelsize": 12.0,
    "ytick.labelsize": 12.0,
    "legend.frameon": True,
    "legend.framealpha": 0.96,
    "legend.edgecolor": "#DCE4EC",
    "legend.fontsize": 11.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

BENCH_ORDER = ["appworld", "browsecompplus", "tau2_airline", "swebench", "tau2_telecom", "tau2_retail"]
BENCH_SHORT = {
    "appworld": "AppWorld",
    "browsecompplus": "Browse\nComp+",
    "swebench": "SWE-\nbench",
    "tau2_airline": "Tau2\nAirline",
    "tau2_retail": "Tau2\nRetail",
    "tau2_telecom": "Tau2\nTelecom",
}


def save_fig(fig, stem: str):
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"Saved {stem}.png + .pdf")


def style_grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linestyle="-", linewidth=0.9, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Poster Fig 1: Data Audit & Cross-Harness Representation Alignment
# ---------------------------------------------------------------------------
def make_fig1_audit_alignment():
    by_b = collections.defaultdict(list)
    with (ROOT / "data/final/traces.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            by_b[r["benchmark"]].append(r)

    audit_v2 = json.loads((ROOT / "results_v2_probe/features_v2_audit.json").read_text())

    fig = plt.figure(figsize=(16.8, 7.0))
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.05, 1.0], height_ratios=[1.48, 0.72], wspace=0.25, hspace=0.52)

    # --- Left Panel (a): 6-Benchmark Audited Success Rate ---
    ax1 = fig.add_subplot(gs[:, 0])
    style_grid(ax1, "y")

    xs = np.arange(len(BENCH_ORDER))
    s1_rates = [sum(1 for r in by_b[b] if bool(r["success"])) / len(by_b[b]) * 100.0 for b in BENCH_ORDER]
    raw_rates = [sum(1 for r in by_b[b] if bool(r["raw_success"])) / len(by_b[b]) * 100.0 for b in BENCH_ORDER]
    ns = [len(by_b[b]) for b in BENCH_ORDER]
    swe_idx = BENCH_ORDER.index("swebench")
    swe_diff_n = sum(1 for r in by_b["swebench"] if bool(r["raw_success"]) and not bool(r["success"]))

    bar_colors = [BLUE if b != "swebench" else NAVY for b in BENCH_ORDER]
    ax1.bar(xs, s1_rates, width=0.58, color=bar_colors, edgecolor="none", zorder=3, label="审计后严格成功率 (score == 1)")

    # SWE-bench upstream raw_success ghost bar (92.0% -> 61.1%)
    ax1.bar(
        swe_idx,
        raw_rates[swe_idx] - s1_rates[swe_idx],
        bottom=s1_rates[swe_idx],
        width=0.58,
        color=RED_LIGHT,
        edgecolor=RED,
        linewidth=1.8,
        linestyle="--",
        hatch="///",
        zorder=2,
        label="旧标签误判为成功 (upstream raw_success)",
    )

    for i, r1 in enumerate(s1_rates):
        if i == swe_idx:
            ax1.text(i, r1 - 4.5, f"{r1:.1f}%", ha="center", va="top",
                     fontsize=12.5, fontweight="bold", color="white", zorder=5)
        else:
            ax1.text(i, r1 + 1.8, f"{r1:.1f}%", ha="center", va="bottom",
                     fontsize=12.2, fontweight="bold", color=NAVY, zorder=5)

    ax1.text(swe_idx, raw_rates[swe_idx] + 1.6, f"{raw_rates[swe_idx]:.1f}%", ha="center", va="bottom",
             fontsize=12.5, fontweight="bold", color=RED)

    ax1.annotate(
        f"SWE-bench 结局口径修正\n{raw_rates[swe_idx]:.1f}% → {s1_rates[swe_idx]:.1f}% (-{raw_rates[swe_idx]-s1_rates[swe_idx]:.1f} pp)\n修正 {swe_diff_n} 条伪成功轨迹",
        xy=(swe_idx - 0.12, s1_rates[swe_idx] + 14.0),
        xytext=(1.15, 79.0),
        fontsize=11.6,
        fontweight="bold",
        color=RED,
        ha="center",
        va="center",
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#FFF6F5", edgecolor=RED, linewidth=1.4),
        arrowprops=dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", color=RED, lw=2.0, connectionstyle="arc3,rad=-0.12"),
        zorder=6,
    )

    ax1.set_xticks(xs)
    ax1.set_xticklabels([f"{BENCH_SHORT[b]}\n(n={n:,})" for b, n in zip(BENCH_ORDER, ns)], fontsize=11.0, fontweight="bold")
    ax1.set_ylabel("任务成功率 Success Rate (%)", fontsize=13.5)
    ax1.set_ylim(0, 118)
    ax1.set_title("(a) 6 大基准严格审计成功率（共 10,038 条轨迹）", pad=12, loc="left", color=NAVY)
    ax1.legend(loc="upper left", frameon=True, fontsize=10.6)

    # --- Top-Right Panel (b): smolagents_code AST Recovery Rate ---
    ax2 = fig.add_subplot(gs[0, 1])
    style_grid(ax2, "y")

    rec_map = audit_v2["smolagents_ast"]["recovery_by_benchmark"]
    b_sorted = sorted(BENCH_ORDER, key=lambda b: -rec_map[b]["recovered_nonfinish_rate"])
    rec_vals = [rec_map[b]["recovered_nonfinish_rate"] * 100.0 for b in b_sorted]
    overall_rec = rec_map["OVERALL"]["recovered_nonfinish_rate"] * 100.0

    xr = np.arange(len(b_sorted))
    ax2.bar(xr, rec_vals, width=0.56, color=BLUE, zorder=3)
    ax2.axhline(overall_rec, color=NAVY, linestyle="--", linewidth=1.6, zorder=4)
    ax2.text(len(b_sorted) - 0.52, overall_rec + 2.8, f"总体恢复率 {overall_rec:.1f}% (2,329/2,428)",
             ha="right", va="bottom", fontsize=11.5, fontweight="bold", color=NAVY,
             bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.9))

    ax2.axhline(0.6, color=RED, linestyle=":", linewidth=2.0, zorder=4)
    ax2.text(0.02, 8.5, "旧版 code_text 黑盒工具恢复率 = 0.0%", ha="left", va="bottom",
             fontsize=11.2, fontweight="bold", color=RED,
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#FFF6F5", edgecolor=RED, linewidth=1.0))

    for i, v in enumerate(rec_vals):
        ax2.text(i, v - 11.0, f"{v:.1f}%", ha="center", va="top", fontsize=11.2, fontweight="bold", color="white", zorder=5)

    ax2.set_xticks(xr)
    ax2.set_xticklabels([BENCH_SHORT[b] for b in b_sorted], fontsize=10.8, fontweight="bold")
    ax2.set_ylabel("AST 工具恢复率 (%)", fontsize=12.8)
    ax2.set_ylim(0, 115)
    ax2.set_title("(b) smolagents_code 跨框架 AST 解包恢复率（0% → 95.9%）", pad=10, loc="left", color=NAVY)

    # --- Bottom-Right Panel (c): SWE-bench code_other 3-Way Semantic Split ---
    ax3 = fig.add_subplot(gs[1, 1])
    split_data = audit_v2["swebench_code_other_split"]
    segs = [
        ("code_exec_script (定制脚本执行)", split_data["rates"]["code_exec_script"] * 100, split_data["counts"]["code_exec_script"], BLUE),
        ("code_inspect (只读查看检索)", split_data["rates"]["code_inspect"] * 100, split_data["counts"]["code_inspect"], BLUE_MID),
        ("code_diff (Git 变更审计)", split_data["rates"]["code_diff"] * 100, split_data["counts"]["code_diff"], TEAL),
        ("code_other (其余杂项)", split_data["rates"]["code_other"] * 100, split_data["counts"]["code_other"], GRAY_LIGHT),
    ]
    left = 0.0
    for lbl, pct_v, cnt, col in segs:
        ax3.barh([0], [pct_v], left=left, height=0.52, color=col, edgecolor="white", linewidth=2.0, zorder=3)
        txt_col = "white" if col != GRAY_LIGHT else NAVY
        ax3.text(left + pct_v / 2.0, 0, f"{pct_v:.1f}%\n({cnt:,})", ha="center", va="center",
                 fontsize=11.0, fontweight="bold", color=txt_col, zorder=5)
        left += pct_v

    ax3.set_xlim(0, 100)
    ax3.set_ylim(-0.62, 0.56)
    ax3.set_yticks([])
    ax3.set_xlabel("占原 SWE-bench 23,544 条 code_other 的比例（81.4% 语义解码）", fontsize=12.0)
    ax3.spines["left"].set_visible(False)
    ax3.set_title("(c) SWE-bench code_other 语义三分拆解", pad=8, loc="left", color=NAVY)

    handles = [mpatches.Patch(color=col, label=lbl) for lbl, _, _, col in segs]
    ax3.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.46), ncol=2, frameon=False, fontsize=11.0)

    fig.suptitle("数据审计与跨框架行为表示对齐：消除标签偏差与框架盲区", fontsize=18.5, fontweight="bold", color=NAVY, y=1.01)
    save_fig(fig, "poster_fig1_audit_alignment")


# ---------------------------------------------------------------------------
# Poster Fig 2: Semi-Synthetic Deconfounding & 3-Seed LOHO Cold Transfer
# ---------------------------------------------------------------------------
def make_fig2_deconfounding_ood():
    ss15 = {}
    with (ROOT / "results_v2_probe/semisynthetic_v15_summary.csv").open() as f:
        for r in csv.DictReader(f):
            if r["regime"] == "joint":
                ss15[(r["method"], float(r["strength"]))] = float(r["precision_at4"])

    ss18_acc = collections.defaultdict(list)
    with (ROOT / "results_v2_probe/semisynthetic_v18.csv").open() as f:
        for r in csv.DictReader(f):
            if r["regime"] == "joint":
                ss18_acc[(r["method"], float(r["strength"]))].append(float(r["precision_at4"]))
    ss18 = {k: float(np.mean(v)) for k, v in ss18_acc.items()}

    summary = json.loads((ROOT / "results_v2_final/summary.json").read_text())
    loho = {r["model"]: r for r in summary["part2_loho_summary"]}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.8, 6.8), gridspec_kw={"width_ratios": [1.0, 1.12], "wspace": 0.24})

    # --- Left Panel (a): Semi-Synthetic Joint Confounding ---
    style_grid(ax1, "y")
    strengths = [0.0, 1.5, 3.0]
    x_pos = np.array([0, 1, 2])

    series = [
        ("FE-Ridge / Relaxed FE-Sparse", [ss15[("fe_elasticnet", 0.0)], ss18[("fe_ridge", 1.5)], ss18[("fe_ridge", 3.0)]],
         BLUE, "-", "o", 3.8, 10.5, 0.012),
        ("FE-XGBRanker (base_margin 插件)", [1.0, ss18[("fe_xgb_ranker", 1.5)], ss18[("fe_xgb_ranker", 3.0)]],
         TEAL, "--", "D", 3.0, 8.5, -0.012),
        ("Pooled LogReg (A2)", [ss15[("pooled_logreg", s)] for s in strengths],
         SLATE, "-.", "s", 2.7, 8.5, 0.0),
        ("Old CAB (Top-10)", [ss15[("cab", s)] for s in strengths],
         AMBER, ":", "^", 3.0, 9.5, 0.0),
        ("Native XGBRanker (无去混杂)", [ss15[("xgb_ranker", 0.0)], ss18[("native_xgb_ranker", 1.5)], ss18[("native_xgb_ranker", 3.0)]],
         RED, "-", "X", 3.4, 10.5, 0.0),
    ]

    for lbl, ys, col, ls, mk, lw, ms, y_off in series:
        y_plot = [y + y_off for y in ys]
        ax1.plot(x_pos, y_plot, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=ms,
                 markeredgecolor="white", markeredgewidth=1.0, label=lbl, zorder=5 if col in (BLUE, RED) else 4)

    # Zero-overlap direct labels
    ax1.annotate("FE-Ridge & FE-XGBRanker\n全程 1.000（零伪关联误报）",
                 xy=(2.0, 1.01), xytext=(1.22, 1.135),
                 fontsize=11.6, fontweight="bold", color=BLUE, ha="center",
                 bbox=dict(boxstyle="round,pad=0.32", facecolor=BLUE_LIGHT, edgecolor=BLUE, lw=1.2),
                 arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6))

    ax1.text(1.06, 0.905, "0.900", fontsize=11.5, fontweight="bold", color=SLATE, va="bottom")
    ax1.text(0.86, 0.775, "0.825", fontsize=11.5, fontweight="bold", color=AMBER, ha="right", va="top")
    ax1.text(1.03, 0.115, "Native XGB 仅 0.075", fontsize=11.2, fontweight="bold", color=RED, ha="left", va="bottom")

    ax1.annotate("强混杂下传统方法崩塌\nOld CAB: 0.025\nLogReg / Native XGB: 0.000",
                 xy=(2.0, 0.045), xytext=(1.76, 0.62),
                 fontsize=10.8, fontweight="bold", color=RED, ha="center",
                 bbox=dict(boxstyle="round,pad=0.36", facecolor="#FFF6F5", edgecolor=RED, lw=1.3),
                 arrowprops=dict(arrowstyle="-|>,head_width=0.3,head_length=0.5", color=RED, lw=1.8, connectionstyle="arc3,rad=-0.12"),
                 zorder=7)

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(["无混杂\n(s = 0.0)", "中等联合混杂\n(s = 1.5)", "强联合混杂\n(s = 3.0)"], fontsize=12.0, fontweight="bold")
    ax1.set_ylabel("真行为模式召回精度 Precision@4", fontsize=13.5)
    ax1.set_ylim(-0.06, 1.24)
    ax1.set_xlim(-0.18, 2.38)
    ax1.set_title("(a) 半合成 Joint 混杂压力测试（10 次重复）", pad=12, loc="left", color=NAVY)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=10.5, frameon=True)

    # --- Right Panel (b): 3-Seed LOHO Cold Transfer ---
    style_grid(ax2, "y")
    order_loho = [
        ("A2 LogReg", "A2 LogReg\n(无去混杂)"),
        ("Relaxed FE-Sparse (|S|=30)", "Relaxed FE\n(|S|=30)"),
        ("Native XGBRanker", "Native XGB\n(非线性)"),
        ("FE-XGBRanker", "FE-XGB\n(去混杂插件)"),
        ("FE-Ridge", "FE-Ridge\n(主模型)"),
    ]
    xl = np.arange(len(order_loho))
    w = 0.38

    th_m = [loho[k]["macro_TH_mean"] for k, _ in order_loho]
    th_s = [loho[k]["macro_TH_std"] for k, _ in order_loho]
    thl_m = [loho[k]["macro_TH_len_mean"] for k, _ in order_loho]
    thl_s = [loho[k]["macro_TH_len_std"] for k, _ in order_loho]

    c_th = [GRAY, BLUE_MID, SLATE, BLUE_MID, BLUE]
    c_thl = [GRAY_LIGHT, "#8DB7D8", "#94A3B8", TEAL, "#163B59"]

    ax2.bar(xl - w / 2, th_m, width=w, yerr=th_s, capsize=4.5, color=c_th, edgecolor="white", linewidth=1.2,
            error_kw=dict(ecolor=NAVY, lw=1.4, capthick=1.4), zorder=3)
    ax2.bar(xl + w / 2, thl_m, width=w, yerr=thl_s, capsize=4.5, color=c_thl, edgecolor="white", linewidth=1.2,
            error_kw=dict(ecolor=NAVY, lw=1.4, capthick=1.4), zorder=3)

    ax2.axhline(0.50, color=RED, linestyle="--", linewidth=1.4, alpha=0.75, zorder=2)
    ax2.text(-0.46, 0.504, "随机基线 0.50", fontsize=10.5, color=RED, fontweight="bold")

    for i, (m1, s1, m2, s2) in enumerate(zip(th_m, th_s, thl_m, thl_s)):
        ax2.text(i - w / 2 - 0.02, m1 + s1 + 0.006, f"{m1:.3f}", ha="center", va="bottom",
                 fontsize=10.6, fontweight="bold", color=BLUE if i == 4 else NAVY)
        ax2.text(i + w / 2 + 0.02, m2 + s2 + 0.006, f"{m2:.3f}", ha="center", va="bottom",
                 fontsize=10.6, fontweight="bold", color=TEAL if i == 3 else NAVY)

    # Well-separated top callouts
    ax2.annotate("#1 TH_len (+6.0 pp vs LogReg)",
                 xy=(3 + w / 2, thl_m[3] + thl_s[3] + 0.026), xytext=(1.55, 0.745),
                 fontsize=11.0, fontweight="bold", color=TEAL, ha="center",
                 bbox=dict(boxstyle="round,pad=0.28", facecolor="#E0F2F1", edgecolor=TEAL, lw=1.2),
                 arrowprops=dict(arrowstyle="-|>", color=TEAL, lw=1.6, connectionstyle="arc3,rad=-0.08"))
    ax2.annotate("#1 TH (+5.5 pp)",
                 xy=(4 - w / 2, th_m[4] + th_s[4] + 0.026), xytext=(3.88, 0.745),
                 fontsize=11.0, fontweight="bold", color=BLUE, ha="center",
                 bbox=dict(boxstyle="round,pad=0.28", facecolor=BLUE_LIGHT, edgecolor=BLUE, lw=1.2),
                 arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.6))

    ax2.set_xticks(xl)
    ax2.set_xticklabels([lbl for _, lbl in order_loho], fontsize=11.2, fontweight="bold")
    ax2.set_ylabel("留出框架同上下文一致性 (3-Seed Mean ± Std)", fontsize=13.0)
    ax2.set_ylim(0.46, 0.785)
    ax2.set_title("(b) 3-Seed 跨框架冷迁移 LOHO（4 主框架留出）", pad=12, loc="left", color=NAVY)
    leg_h = [
        mpatches.Patch(color=BLUE, label="Mean TH（同任务+同框架）"),
        mpatches.Patch(color=TEAL, label="Mean TH_len（同任务+同框架+控长）"),
    ]
    ax2.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=10.8, frameon=True)

    fig.suptitle("核心战果：固定效应去混杂攻克强联合混杂并实现跨框架冷迁移领先", fontsize=18.5, fontweight="bold", color=NAVY, y=0.99)
    save_fig(fig, "poster_fig2_deconfounding_ood")


# ---------------------------------------------------------------------------
# Poster Fig 3: 3-Seed Main Comparison & Ladder Ablation
# ---------------------------------------------------------------------------
def make_fig3_ablation_baselines():
    summary = json.loads((ROOT / "results_v2_final/summary.json").read_text())
    m_map = {r["model"]: r for r in summary["part1_main_summary"]}

    spec = [
        ("Old CAB (Top-10)", "Old CAB (Top-10)", "base"),
        ("Length-Only", "Length-Only (仅步长)", "base"),
        ("FE-Ridge (Unordered Multiset <=3)", "FE-Ridge (无序多重集 ≤3)", "base"),
        ("A0 (v1+LogReg)", "A0: v1 特征 + LogReg", "abl"),
        ("A1 (v2对齐+LogReg)", "A1: + v2 对齐 + LogReg", "abl"),
        ("A2 (v2+3原语+LogReg)", "A2: + 3 推进原语 + LogReg", "abl"),
        ("FE-Ridge", "FE-Ridge (v2 主模型) ★", "main"),
        ("Relaxed FE-Sparse (|S|=30)", "Relaxed FE-Sparse (|S|=30) ★", "main"),
        ("Native XGBRanker (v2)", "Native XGBRanker (v2)\n[非去混杂 · 强混杂下 P@4=0]", "xgb"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.0, 7.8), sharey=True, gridspec_kw={"wspace": 0.13})
    ys = np.arange(len(spec))
    h = 0.36

    for ax, (k1, k2, l1, l2, title_str) in [
        (ax1, ("TM", "TH", "TM (同任务+同模型)", "TH (同任务+同框架)", "(a) 同上下文排序一致性 (TM / TH)")),
        (ax2, ("TM_len", "TH_len", "TM_len (同任务+同模型+控长)", "TH_len (同任务+同框架+控长)", "(b) 严格控长排序一致性 (TM_len / TH_len)")),
    ]:
        style_grid(ax, "x")
        ax.axhspan(5.55, 7.45, color=HIGHLIGHT_BG, zorder=0)
        ax.axhline(2.5, color="#CBD5E1", linestyle="--", linewidth=1.1, zorder=1)
        ax.axhline(7.5, color="#CBD5E1", linestyle="--", linewidth=1.1, zorder=1)
        ax.axvline(0.50, color=RED, linestyle=":", linewidth=1.4, alpha=0.75, zorder=2)

        v1 = [m_map[k][f"{k1}_mean"] for k, _, _ in spec]
        s1 = [m_map[k][f"{k1}_std"] for k, _, _ in spec]
        v2 = [m_map[k][f"{k2}_mean"] for k, _, _ in spec]
        s2 = [m_map[k][f"{k2}_std"] for k, _, _ in spec]

        ax.barh(ys - h / 2, v1, height=h, xerr=s1, capsize=3.5, color=BLUE, edgecolor="white", linewidth=0.9,
                error_kw=dict(ecolor=NAVY, lw=1.2, capthick=1.2), zorder=3, label=l1)
        ax.barh(ys + h / 2, v2, height=h, xerr=s2, capsize=3.5, color=RED, alpha=0.88, edgecolor="white", linewidth=0.9,
                error_kw=dict(ecolor=NAVY, lw=1.2, capthick=1.2), zorder=3, label=l2)

        for i in range(len(spec)):
            fw = "bold" if spec[i][2] == "main" else "semibold"
            ax.text(v1[i] + s1[i] + 0.008, i - h / 2, f"{v1[i]:.3f}±{s1[i]:.3f}",
                    va="center", ha="left", fontsize=10.4, fontweight=fw, color=NAVY)
            ax.text(v2[i] + s2[i] + 0.008, i + h / 2, f"{v2[i]:.3f}±{s2[i]:.3f}",
                    va="center", ha="left", fontsize=10.4, fontweight=fw, color="#7A231A")

        ax.set_xlim(0.42, 0.93)
        ax.set_xlabel("配对一致性 Paired Concordance (3-Seed Mean ± Std)", fontsize=12.8)
        ax.set_title(title_str, pad=12, loc="left", color=NAVY)
        ax.legend(loc="upper right", fontsize=10.8)

    ax1.set_yticks(ys)
    ax1.set_yticklabels([lbl for _, lbl, _ in spec], fontsize=11.6, fontweight="bold")
    for tick, (_, _, kind) in zip(ax1.get_yticklabels(), spec):
        if kind == "main":
            tick.set_color(BLUE)
        elif kind == "xgb":
            tick.set_color(SLATE)
    ax1.invert_yaxis()

    fig.suptitle("3-Seed 主表与阶梯消融（Seeds 4101 / 4102 / 4103，任务隔离零泄漏）", fontsize=18.5, fontweight="bold", color=NAVY, y=0.99)
    save_fig(fig, "poster_fig3_ablation_baselines")


# ---------------------------------------------------------------------------
# Poster Fig 4: Diverging Horizontal Bar Chart of Stable Rules
# ---------------------------------------------------------------------------
RULE_GLOSS = {
    "subsequence:search > search > search": "连续重复搜索停滞",
    "subsequence:search > search": "重复搜索循环",
    "prim:repeat_stagnation_rate": "重复参数停滞原语 (v2)",
    "ngram:api_error > api_error > api_error": "连续 3 步 API 报错",
    "subsequence:other_tool > modify": "杂项工具后盲目修改",
    "ngram:text > modify": "纯文本思考后直接修改",
    "ngram:search > search > read": "搜索后及时阅读落地",
    "subsequence:code_test > code_test > code_diff": "测试验证后 Git 审计 (v2)",
    "subsequence:read > other_tool > other_tool": "先读后执行工具链",
    "subsequence:read > search > read": "阅读→检索→再核验",
    "unigram:read": "主动读取/查证文档",
    "ngram:communicate > other_tool": "先沟通澄清再执行",
    "subsequence:search > read > read": "检索后深度连续阅读",
    "subsequence:search > communicate > modify": "检索→沟通→精准修改",
}


def format_rule_label(rule: dict) -> str:
    feat = rule["feature"]
    fam, _, pat = feat.partition(":")
    if fam == "prim":
        short = "prim: repeat_stagnation_rate"
    elif fam == "unigram":
        short = f"uni: {pat}"
    elif fam == "ngram":
        short = f"ng: {pat.replace(' > ', ' → ')}"
    else:
        short = f"sub: {pat.replace(' > ', ' ⋯ ')}"
    gloss = RULE_GLOSS.get(feat, "")
    return f"{short}  [{gloss}]" if gloss else short


def make_fig4_stable_rules():
    summary = json.loads((ROOT / "results_v2_final/summary.json").read_text())
    rules = summary["part4_stable_rules"]["rules"]

    fail_rules = sorted([r for r in rules if r["sign"] > 0], key=lambda r: -r["mean_weight_selected"])
    succ_rules = [r for r in rules if r["sign"] < 0][:8]
    selected = fail_rules + sorted(succ_rules, key=lambda r: r["mean_weight_selected"])

    fig, ax = plt.subplots(figsize=(15.6, 8.4))
    style_grid(ax, "x")

    ys = np.arange(len(selected))
    ws = [r["mean_weight_selected"] for r in selected]
    cols = [RED if w > 0 else BLUE for w in ws]

    ax.barh(ys, ws, height=0.62, color=cols, edgecolor="white", linewidth=1.2, zorder=3)
    ax.axvline(0.0, color=NAVY, linewidth=1.6, zorder=4)

    sep_y = len(fail_rules) - 0.5
    ax.axhline(sep_y, color=GRAY, linestyle="--", linewidth=1.3, zorder=2)

    for i, r in enumerate(selected):
        w = r["mean_weight_selected"]
        seeds_tag = f"{r['n_seeds']}/3"
        is_3 = (r["n_seeds"] == 3)
        if w > 0:
            ax.text(w + 0.008, i, f"{w:+.3f}", va="center", ha="left", fontsize=11.8, fontweight="bold", color=RED)
            ax.text(w + 0.074, i, seeds_tag, va="center", ha="left", fontsize=10.4, fontweight="bold",
                    color="white" if is_3 else NAVY,
                    bbox=dict(boxstyle="round,pad=0.22", facecolor=NAVY if is_3 else "#E2E8F0", edgecolor="none"))
        else:
            ax.text(w - 0.008, i, f"{w:+.3f}", va="center", ha="right", fontsize=11.8, fontweight="bold", color=BLUE)
            ax.text(w - 0.076, i, seeds_tag, va="center", ha="right", fontsize=10.4, fontweight="bold",
                    color="white" if is_3 else NAVY,
                    bbox=dict(boxstyle="round,pad=0.22", facecolor=NAVY if is_3 else "#E2E8F0", edgecolor="none"))

    # Group callout boxes placed in 100% open opposite-side whitespace
    ax.text(0.425, 4.75, "▲ 失败风险特征 (+)\n全部 6 条稳定规则", ha="right", va="center",
            fontsize=12.0, fontweight="bold", color=RED,
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FFF6F5", edgecolor=RED, lw=1.2))
    ax.text(-0.345, 2.4, "▼ 成功促进特征 (-)\nTop 8 核心规则\n（全部 3/3 种子入选）", ha="left", va="center",
            fontsize=12.0, fontweight="bold", color=BLUE,
            bbox=dict(boxstyle="round,pad=0.35", facecolor=BLUE_LIGHT, edgecolor=BLUE, lw=1.2))

    ax.set_yticks(ys)
    ax.set_yticklabels([format_rule_label(r) for r in selected], fontsize=11.6, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlim(-0.36, 0.44)
    ax.set_xlabel("Relaxed FE-Sparse (|S|=30) 去偏均值权重  w  （负值 = 成功促进，正值 = 失败风险）", fontsize=13.2)

    leg_h = [
        mpatches.Patch(color=RED, label="失败风险规则 (+)"),
        mpatches.Patch(color=BLUE, label="成功促进规则 (-)"),
        mpatches.Patch(color=NAVY, label="3/3 种子全入选 (极高稳定)"),
        mpatches.Patch(color="#E2E8F0", label="2/3 种子入选且零冲突"),
    ]
    ax.legend(handles=leg_h, loc="lower right", ncol=2, fontsize=11.0, frameon=True)
    ax.set_title("跨 3 种子零冲突稳定规则图谱（共 27 条，3/3=10 条 · 2/3=17 条 · 0 符号冲突）",
                 pad=14, loc="left", fontsize=16.5, fontweight="bold", color=NAVY)

    save_fig(fig, "poster_fig4_stable_rules")


def main():
    make_fig1_audit_alignment()
    make_fig2_deconfounding_ood()
    make_fig3_ablation_baselines()
    make_fig4_stable_rules()
    print(f"All 4 poster figures saved to {OUT}")


if __name__ == "__main__":
    main()
