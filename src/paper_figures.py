"""Generate 8 publication-grade figures for the AgentTrace research report.

Reads only verified outputs from results_final/, data/final/, and results_phase2/
without modifying any experimental results or core algorithms.
Outputs vector PDF + 300 DPI PNG to figures_paper/.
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
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
RES = ROOT / "results_final"
DATA = ROOT / "data" / "final"
OUT = ROOT / "figures_paper"
OUT.mkdir(parents=True, exist_ok=True)

# Unified publication palette (Nature / VIS editorial style)
NAVY = "#162B3A"
TEAL = "#0F766E"
TEAL_LIGHT = "#D5F0EC"
CORAL = "#C8553D"
CORAL_LIGHT = "#FCE8E3"
BLUE = "#3B6E96"
BLUE_LIGHT = "#E3EEF7"
AMBER = "#C98A2C"
AMBER_LIGHT = "#FDF3E1"
SLATE = "#64748B"
GRAY = "#94A3B8"
GRID = "#E6ECF0"
BG_PANEL = "#F8FAFC"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.8,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.8,
    "axes.labelcolor": NAVY,
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.color": "#334155",
    "ytick.color": "#334155",
    "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.2,
    "legend.frameon": True,
    "legend.framealpha": 0.95,
    "legend.edgecolor": "#E2E8F0",
    "legend.fontsize": 7.8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
})

MODEL_LABELS = {
    "gpt-5.2-2025-12-11": "GPT-5.2",
    "gemini-3-pro-preview": "Gemini 3 Pro",
    "claude-opus-4-5": "Claude Opus 4.5",
    "DeepSeek-V3.2": "DeepSeek-V3.2",
    "Kimi-K2.5": "Kimi-K2.5",
}

BENCH_LABELS = {
    "appworld": "AppWorld",
    "browsecompplus": "BrowseComp+",
    "swebench": "SWE-bench",
    "tau2_airline": "Tau2 Airline",
    "tau2_retail": "Tau2 Retail",
    "tau2_telecom": "Tau2 Telecom",
}

METHOD_LABELS = {
    "cab": "Full CAB",
    "dual_adjusted": "Dual Adjusted",
    "task_only": "Task-Only",
    "support": "Support",
    "global_or": "Global OR",
    "oracle_context_reference": "Oracle (Upper Bound)",
}


def read_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", pad_inches=0.08)
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"Saved {name}.pdf/.png")


def style_grid(ax, axis="y"):
    ax.grid(axis=axis, color=GRID, linestyle="-", linewidth=0.7, zorder=0)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Figure 1: AgentTrace Methodology & System Architecture Overview
# ---------------------------------------------------------------------------
def make_fig01_framework():
    fig, ax = plt.subplots(figsize=(12.8, 5.9))
    ax.set_xlim(0, 12.8)
    ax.set_ylim(0, 5.9)
    ax.axis("off")

    # Header bar
    ax.text(
        0.16, 5.62,
        "AgentTrace: Context-Aware Behavioral Pattern Mining, Boundary Auditing, and Evidence Exploration",
        fontsize=12.0, fontweight="bold", color=NAVY, va="center"
    )
    ax.text(
        0.16, 5.28,
        "End-to-end offline analytical pipeline from raw OpenTelemetry agent traces to audited behavioral findings and verifiable source spans",
        fontsize=8.6, color=SLATE, va="center"
    )

    stages = [
        {
            "x": 0.16, "w": 2.86, "color": BLUE, "bg": BLUE_LIGHT,
            "num": "STAGE 1", "title": "Provenance Audit &\nAction Abstraction",
            "items": [
                "Exgentic Chat-v2 + Full-v2",
                "10,038 verified trajectories;\n637 disjoint original tasks",
                "Outcome fix: score == 1\n(622 semantic mismatches)",
                "Root-model fix: 482 flips\n(GPT-5.2 -> Gemini 3 Pro)",
                "16 deterministic actions +\nParquet & span-ID locators",
            ],
        },
        {
            "x": 3.36, "w": 3.00, "color": TEAL, "bg": TEAL_LIGHT,
            "num": "STAGE 2", "title": "Dual-Axis Context-Aware\nRanking & Abstention (CAB)",
            "items": [
                "Train-only N-gram & PrefixSpan\n(len <= 3, supp >= 5%, no finish)",
                "Two identifiable partial strata:\nTask x Model & Task x Harness",
                "Equal original-task weighting:\ndelta_TM, delta_TH & cluster SE",
                "Uncertainty bound L & context\nconsistency C (>=3 groups, >=0.6)",
                "Abstention gate + Jaccard > 0.9\nredundancy suppression",
            ],
        },
        {
            "x": 6.70, "w": 2.94, "color": CORAL, "bg": CORAL_LIGHT,
            "num": "STAGE 3", "title": "Held-Out & Boundary\nValidation Suite",
            "items": [
                "Common-direction fair ranking\n(3 task-disjoint 75/25 splits)",
                "Same-context pair concordance\n+ 1,000x task bootstrap CIs",
                "Refitted unordered count-set\n& length-bin strong controls",
                "Controlled semi-synthetic test:\nTask vs. Joint confounding",
                "Boundary proof: 100% held-out\nreplication hides 97.5% spurious",
            ],
        },
        {
            "x": 9.98, "w": 2.66, "color": NAVY, "bg": "#EDF2F7",
            "num": "STAGE 4", "title": "Audited Knowledge Base\n& Visual Explorer",
            "items": [
                "303 audited real patterns\n(57.1% weakened / reversed)",
                "13 internally replicated ->\n2 verified behavioral families",
                "4-view AgentTrace Explorer:\nMap / Library / Compare / Spans",
                "Local API + span-ID mapping\nfor exact raw tool feedback",
                "Zero synthetic data leakage\ninto real exploration views",
            ],
        },
    ]

    for st in stages:
        x, w = st["x"], st["w"]
        # Outer card
        card = FancyBboxPatch(
            (x, 1.00), w, 4.02,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            linewidth=1.3, edgecolor=st["color"], facecolor="white", zorder=2
        )
        ax.add_patch(card)
        # Header band
        hdr = FancyBboxPatch(
            (x, 4.18), w, 0.84,
            boxstyle="round,pad=0.02,rounding_size=0.14",
            linewidth=0, facecolor=st["bg"], zorder=3
        )
        ax.add_patch(hdr)
        ax.add_patch(mpatches.Rectangle((x, 4.16), w, 0.16, linewidth=0, facecolor=st["bg"], zorder=3))
        ax.plot([x, x + w], [4.16, 4.16], color=st["color"], lw=0.8, alpha=0.35, zorder=4)

        ax.text(x + 0.14, 4.82, st["num"], fontsize=7.3, fontweight="bold", color=st["color"], va="center", zorder=5)
        ax.text(x + 0.14, 4.44, st["title"], fontsize=8.8, fontweight="bold", color=NAVY, va="center", linespacing=1.18, zorder=5)

        # Bullet items comfortably inside [1.15, 3.96]
        yy = 3.95
        for item in st["items"]:
            nlines = item.count("\n") + 1
            ax.plot(x + 0.16, yy - 0.06, marker="o", markersize=3.2, color=st["color"], zorder=5)
            ax.text(x + 0.28, yy, item, fontsize=7.45, color="#334155", va="top", linespacing=1.28, zorder=5)
            yy -= (0.24 + 0.18 * nlines)

    # Arrows between stages
    for (x1, x2) in [(3.06, 3.32), (6.40, 6.66), (9.68, 9.94)]:
        arr = FancyArrowPatch(
            (x1, 2.95), (x2, 2.95),
            arrowstyle="-|>,head_length=6,head_width=4",
            color=NAVY, linewidth=1.6, zorder=6
        )
        ax.add_patch(arr)

    # Bottom provenance / key principle ribbon
    ribbon = FancyBboxPatch(
        (0.16, 0.12), 12.48, 0.66,
        boxstyle="round,pad=0.02,rounding_size=0.10",
        linewidth=0.9, edgecolor="#CBD5E1", facecolor=BG_PANEL, zorder=2
    )
    ax.add_patch(ribbon)
    ax.text(
        0.34, 0.56, "CORE EPISTEMIC PRINCIPLE:",
        fontsize=7.6, fontweight="bold", color=TEAL, va="center", zorder=3
    )
    ax.text(
        2.78, 0.56,
        "Strict Task x Model x Harness matches are unidentifiable (0 repeated keys) — dual partial stratification eliminates task confounding & single-axis",
        fontsize=7.35, color=NAVY, va="center", zorder=3
    )
    ax.text(
        2.78, 0.30,
        "proxies, while semi-synthetic stress tests and raw OTel span inspection explicitly bound what observational replication can and cannot claim.",
        fontsize=7.30, color=SLATE, va="center", zorder=3
    )

    save(fig, "fig01_framework_overview")


# ---------------------------------------------------------------------------
# Figure 2: Unified Data Audit & Confounding Exposure
# ---------------------------------------------------------------------------
def make_fig02_data_audit():
    traces = [json.loads(ln) for ln in open(DATA / "traces.jsonl")]
    lib = json.loads((RES / "pattern_knowledge.json").read_text())

    fig, axs = plt.subplots(1, 3, figsize=(12.8, 4.1), gridspec_kw={"width_ratios": [1.02, 1.18, 1.15]})
    fig.subplots_adjust(wspace=0.35, top=0.80, bottom=0.18)

    # (a) Outcome semantics fix: SWE-bench & Tau2-Retail
    ax = axs[0]
    style_grid(ax, "y")
    bms = [("swebench", "SWE-bench\n(n=1,959)"), ("tau2_retail", "Tau2 Retail\n(n=1,842)"), ("all", "Full Corpus\n(n=10,038)")]
    raw_rates, cor_rates = [], []
    for k, _ in bms:
        sub = traces if k == "all" else [r for r in traces if r["benchmark"] == k]
        raw_rates.append(np.mean([bool(r["raw_success"]) for r in sub]) * 100)
        cor_rates.append(np.mean([bool(r["success"]) for r in sub]) * 100)

    x = np.arange(len(bms))
    w = 0.35
    b1 = ax.bar(x - w / 2, raw_rates, width=w, color=GRAY, edgecolor="white", label="Upstream raw success", zorder=3)
    b2 = ax.bar(x + w / 2, cor_rates, width=w, color=TEAL, edgecolor="white", label="Audited score == 1", zorder=3)
    for idx_b, bar in enumerate(b1):
        h = bar.get_height()
        dx = -0.05 if idx_b > 0 else 0.0
        ax.text(bar.get_x() + bar.get_width() / 2 + dx, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.1, color=SLATE, fontweight="bold")
    for idx_b, bar in enumerate(b2):
        h = bar.get_height()
        dx = 0.05 if idx_b > 0 else 0.0
        ax.text(bar.get_x() + bar.get_width() / 2 + dx, h + 1.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.1, color=TEAL, fontweight="bold")

    ax.annotate(
        "611 mismatches\n(-31.0 pp)", xy=(0.18, 63.0), xytext=(0.68, 86),
        fontsize=7.1, color=CORAL, fontweight="bold", ha="center",
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0, connectionstyle="arc3,rad=-0.2")
    )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in bms], fontsize=7.8)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Success rate (%)")
    ax.set_title("(a) Outcome semantics audit", loc="left", pad=22)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, fontsize=6.9, frameon=False)

    # (b) Root-model identity correction (Before vs After)
    ax = axs[1]
    style_grid(ax, "x")
    models_order = ["DeepSeek-V3.2", "Kimi-K2.5", "claude-opus-4-5", "gemini-3-pro-preview", "gpt-5.2-2025-12-11"]
    before_c = collections.Counter(r["legacy_model"] for r in traces)
    after_c = collections.Counter(r["model"] for r in traces)
    y = np.arange(len(models_order))
    h = 0.34
    ax.barh(y - h / 2, [before_c[m] for m in models_order], height=h, color="#CBD5E1", label="Legacy metadata", zorder=3)
    ax.barh(y + h / 2, [after_c[m] for m in models_order], height=h, color=BLUE, label="Audited root", zorder=3)

    for i, m in enumerate(models_order):
        diff = after_c[m] - before_c[m]
        if diff != 0:
            col = TEAL if diff > 0 else CORAL
            ax.text(max(before_c[m], after_c[m]) + 45, i, f"{diff:+d} ({after_c[m]:,})", va="center", ha="left", fontsize=7.4, fontweight="bold", color=col)
        else:
            ax.text(after_c[m] + 45, i, f"{after_c[m]:,}", va="center", ha="left", fontsize=7.4, color=SLATE)

    ax.set_yticks(y)
    ax.set_yticklabels([MODEL_LABELS[m] for m in models_order], fontsize=7.9)
    ax.invert_yaxis()
    ax.set_xlim(0, 3100)
    ax.set_xlabel("Sessions (n = 10,038)")
    ax.set_title("(b) 482 model labels corrected", loc="left", pad=22)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, fontsize=6.9, frameon=False)

    # (c) Benchmark heterogeneity + 303-pattern confounding impact
    ax = axs[2]
    style_grid(ax, "x")
    bm_stats = []
    for bm in BENCH_LABELS:
        sub = [r for r in traces if r["benchmark"] == bm]
        bm_stats.append((bm, np.mean([r["success"] for r in sub]) * 100, len(sub)))
    bm_stats.sort(key=lambda z: z[1])

    y2 = np.arange(len(bm_stats))
    vals = [z[1] for z in bm_stats]
    cols = [CORAL if v < 35 else (AMBER if v < 50 else TEAL) for v in vals]
    ax.barh(y2, vals, height=0.58, color=cols, alpha=0.90, zorder=3)
    for i, (bm, sr, n) in enumerate(bm_stats):
        ax.text(sr + 1.5, i, f"{sr:.1f}%  (n={n:,})", va="center", fontsize=7.5, color=NAVY)
    ax.set_yticks(y2)
    ax.set_yticklabels([BENCH_LABELS[z[0]] for z in bm_stats], fontsize=7.9)
    ax.set_xlim(0, 98)
    ax.set_xlabel("Full-task success rate, score == 1 (%)")
    ax.set_title("(c) Benchmark difficulty spread", loc="left", pad=22)

    rev = sum(1 for p in lib if p["global_delta"] * p["tm_delta"] < 0 and p["effective_tasks"] >= 5)
    weak = sum(1 for p in lib if p["global_delta"] * p["tm_delta"] > 0 and abs(p["tm_delta"]) < 0.5 * abs(p["global_delta"]) and p["effective_tasks"] >= 5)
    stab = len(lib) - rev - weak
    fig.text(
        0.5, 0.02,
        f"Confounding audit across all 303 candidate patterns (Task x Model vs. pooled):  "
        f"{stab} stable point (42.9%)  |  {weak} weakened >50% (33.0%)  |  {rev} sign-reversed (24.1%)  —  57.1% distorted by pooled confounding.",
        ha="center", va="bottom", fontsize=7.9, color=NAVY,
        bbox=dict(boxstyle="round,pad=0.38", facecolor=BG_PANEL, edgecolor="#CBD5E1", lw=0.8)
    )

    save(fig, "fig02_data_audit_and_confounding")


# ---------------------------------------------------------------------------
# Figure 3: Early-Risk Baselines, Survivor Bias & Cold Transfer
# ---------------------------------------------------------------------------
def make_fig03_early_and_transfer():
    early = read_csv(RES / "early_metrics.csv")
    transfer = read_csv(RES / "cold_transfer.csv")

    fig, axs = plt.subplots(1, 3, figsize=(12.8, 3.95), gridspec_kw={"width_ratios": [1.15, 0.94, 1.25]})
    fig.subplots_adjust(wspace=0.33)

    # (a) Early prediction AUROC across K
    ax = axs[0]
    style_grid(ax, "y")
    series = [
        ("meta_grams", "Meta + N-grams", TEAL, "o", "-"),
        ("meta", "Metadata only (pre-run)", CORAL, "s", "--"),
        ("grams", "N-grams only", BLUE, "^", "-"),
        ("bag", "Bag of Actions", AMBER, "D", ":"),
        ("prior", "Class prior (chance)", GRAY, "o", ":"),
    ]
    ks = [3, 5, 10, 20]
    for feat, lbl, col, mk, ls in series:
        means, lows, highs = [], [], []
        for k in ks:
            vals = [float(r["auroc"]) for r in early if r["feature"] == feat and r["representation"] == "fine" and r["shuffle"] == "False" and int(r["k"]) == k]
            means.append(np.mean(vals))
            lows.append(min(vals))
            highs.append(max(vals))
        ax.plot(ks, means, marker=mk, linestyle=ls, color=col, lw=1.9, ms=5.0, label=lbl, zorder=4)
        if feat in ("meta_grams", "meta", "grams"):
            ax.fill_between(ks, lows, highs, color=col, alpha=0.11, zorder=2)

    ax.annotate("0.744", (10, 0.744), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.6, fontweight="bold", color=TEAL)
    ax.annotate("0.727", (10, 0.727), textcoords="offset points", xytext=(0, -13), ha="center", fontsize=7.4, color=CORAL)
    ax.set_xticks(ks)
    ax.set_xlim(2, 21.5)
    ax.set_ylim(0.47, 0.80)
    ax.set_xlabel("Observed prefix calls K")
    ax.set_ylabel("Failure AUROC (3-split mean)")
    ax.set_title("(a) Early-risk prediction vs. identity prior", loc="left", pad=8)
    ax.legend(loc="center right", bbox_to_anchor=(0.99, 0.34), fontsize=7.1, ncol=1)

    # (b) Survivor-cohort coverage & failure prevalence shift
    ax = axs[1]
    style_grid(ax, "y")
    cov = [np.mean([float(r["coverage"]) for r in early if r["feature"] == "prior" and int(r["k"]) == k]) * 100 for k in ks]
    prev = [np.mean([float(r["auprc"]) for r in early if r["feature"] == "prior" and int(r["k"]) == k]) * 100 for k in ks]

    l1, = ax.plot(ks, cov, "o-", color=BLUE, lw=2.0, ms=5.5, label="Eligible test cohort (%)", zorder=4)
    l2, = ax.plot(ks, prev, "s--", color=CORAL, lw=1.9, ms=5.2, label="Failure prevalence (%)", zorder=4)
    for k, c_val, p_val in zip(ks, cov, prev):
        cx = -0.3 if k == 3 else (0.4 if k == 5 else 0.0)
        ax.text(k + cx, c_val + 3.4, f"{c_val:.0f}%", ha="center", fontsize=7.3, color=BLUE, fontweight="bold")
        if k == 3:
            ax.text(k - 0.1, p_val + 4.0, f"{p_val:.1f}%", ha="center", fontsize=7.1, color=CORAL)
        elif k == 5:
            ax.text(k + 0.8, p_val - 6.8, f"{p_val:.1f}%", ha="center", fontsize=7.1, color=CORAL)
        elif k == 10:
            ax.text(k, p_val - 6.8, f"{p_val:.1f}%", ha="center", fontsize=7.1, color=CORAL)
        else:
            ax.text(k, p_val + 4.0, f"{p_val:.1f}%", ha="center", fontsize=7.1, color=CORAL)
    ax.set_xticks(ks)
    ax.set_xlim(1.5, 22.0)
    ax.set_ylim(20, 108)
    ax.set_xlabel("Observed prefix calls K")
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(b) Survivor bias as K increases", loc="left", pad=8)
    ax.legend(handles=[l1, l2], loc="lower left", fontsize=7.1)

    # (c) Cold-task + Cold-model vs Cold-benchmark transfer (K=5, N-grams)
    ax = axs[2]
    style_grid(ax, "x")
    m_rows = sorted([r for r in transfer if r["axis"] == "model" and r["feature"] == "grams"], key=lambda r: float(r["auroc"]))
    b_rows = sorted([r for r in transfer if r["axis"] == "benchmark" and r["feature"] == "grams"], key=lambda r: float(r["auroc"]))

    labels = [BENCH_LABELS[r["heldout"]] for r in b_rows] + [""] + [MODEL_LABELS[r["heldout"]] for r in m_rows]
    vals = [float(r["auroc"]) for r in b_rows] + [np.nan] + [float(r["auroc"]) for r in m_rows]

    ax.axvline(0.50, color=NAVY, linestyle="--", linewidth=0.9, alpha=0.7, zorder=2)
    for i, v in enumerate(vals):
        if np.isnan(v):
            continue
        is_bench = i < len(b_rows)
        col = CORAL if is_bench else BLUE
        ax.hlines(i, 0.50, v, color=col, lw=2.2, alpha=0.85, zorder=3)
        ax.scatter([v], [i], color=col, s=36, zorder=4)
        offset = 0.015 if v >= 0.50 else -0.015
        ha = "left" if v >= 0.50 else "right"
        ax.text(v + offset, i, f"{v:.3f}", va="center", ha=ha, fontsize=7.3, color=NAVY, fontweight="bold" if (v > 0.65 or v < 0.46) else "normal")

    ax.axhline(len(b_rows), color="#CBD5E1", lw=0.8, linestyle=":")
    ax.text(0.79, len(b_rows) - 0.6, "Cold Benchmark\n(0.399 - 0.585)", fontsize=7.2, color=CORAL, fontweight="bold", ha="right", va="top")
    ax.text(0.79, len(b_rows) + 0.6, "Cold Model\n(0.565 - 0.686)", fontsize=7.2, color=BLUE, fontweight="bold", ha="right", va="bottom")

    ax.set_yticks([i for i, l in enumerate(labels) if l])
    ax.set_yticklabels([l for l in labels if l], fontsize=7.7)
    ax.set_xlim(0.30, 0.80)
    ax.set_xlabel("Held-out failure AUROC (K = 5, N-grams)")
    ax.set_title("(c) Cold-model vs. cold-benchmark transfer", loc="left", pad=8)

    save(fig, "fig03_early_risk_and_transfer")


# ---------------------------------------------------------------------------
# Figure 4: Fair Common-Direction Ranking Across K = 5, 10, 20
# ---------------------------------------------------------------------------
def make_fig04_ranking():
    mm = read_csv(RES / "mining_metrics.csv")
    fig, axs = plt.subplots(1, 3, figsize=(12.6, 3.85))
    fig.subplots_adjust(wspace=0.28, top=0.80)

    methods = [
        ("cab", "Full CAB", TEAL, "o", "-", 2.3),
        ("dual_adjusted", "Dual Adjusted", BLUE, "s", "-", 2.0),
        ("task_only", "Task-Only", AMBER, "^", "--", 1.7),
        ("support", "Support", GRAY, "D", ":", 1.5),
        ("global_or", "Global OR", CORAL, "X", "-", 2.1),
    ]
    ks = [5, 10, 20]
    metrics = [
        ("replication", "(a) Held-out direction replication", "Replication rate", (-0.04, 1.13), False),
        ("task_model", "(b) Same Task + Model concordance", "Pair concordance", (0.44, 0.635), True),
        ("task_harness", "(c) Same Task + Harness concordance", "Pair concordance", (0.44, 0.635), True),
    ]

    handles = []
    for ax, (met, title, ylabel, ylim, chance) in zip(axs, metrics):
        style_grid(ax, "y")
        if chance:
            ax.axhline(0.50, color=NAVY, linestyle="--", lw=0.9, alpha=0.65, zorder=1)
            ax.text(20.3, 0.502, "chance", fontsize=7.0, color=SLATE, ha="right", va="bottom")
        for mkey, mlbl, col, mk, ls, lw in methods:
            means, lows, highs = [], [], []
            for k in ks:
                vals = [float(r[met]) for r in mm if r["representation"] == "ordered" and r["method"] == mkey and int(r["k"]) == k]
                means.append(np.mean(vals))
                lows.append(min(vals))
                highs.append(max(vals))
            line, = ax.plot(ks, means, marker=mk, linestyle=ls, color=col, lw=lw, ms=5.5, label=mlbl, zorder=4)
            if ax is axs[0]:
                handles.append(line)
            if mkey in ("cab", "global_or"):
                ax.fill_between(ks, lows, highs, color=col, alpha=0.11, zorder=2)
            if mkey == "cab":
                ax.annotate(f"{means[1]:.3f}" if met != "replication" else "1.00", (10, means[1]), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5, fontweight="bold", color=TEAL)
            if mkey == "global_or":
                y_off = 9 if met == "replication" else -13
                ax.annotate(f"{means[1]:.3f}" if met != "replication" else "0.07", (10, means[1]), textcoords="offset points", xytext=(0, y_off), ha="center", fontsize=7.5, fontweight="bold", color=CORAL)

        ax.set_xticks(ks)
        ax.set_xlim(3.5, 21.5)
        ax.set_ylim(ylim)
        ax.set_xlabel("Requested pattern library size K")
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", pad=8)

    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.98),
        ncol=5, fontsize=8.2, frameon=True, edgecolor="#CBD5E1"
    )
    fig.text(
        0.5, -0.02,
        "Shared protocol: identical N-gram + PrefixSpan candidates (finish excluded), common Task x Model direction calibration, Jaccard > 0.9 pruning, 3 task-disjoint splits (9,369 traces). Shaded bands show 3-split min-max range.",
        ha="center", va="top", fontsize=7.6, color=SLATE
    )
    save(fig, "fig04_common_direction_ranking")


# ---------------------------------------------------------------------------
# Figure 5: Incremental Value of Full CAB & Refitted Unordered Count Control
# ---------------------------------------------------------------------------
def make_fig05_incremental_and_count():
    boot = read_csv(RES / "mining_paired_bootstrap.csv")
    unord = read_csv(RES / "ordered_vs_refit_unordered.csv")

    fig, axs = plt.subplots(1, 2, figsize=(12.4, 4.15))
    fig.subplots_adjust(wspace=0.40, top=0.80)

    # (a) Full CAB minus Dual Adjusted (K=10)
    ax = axs[0]
    style_grid(ax, "x")
    rows_a = [r for r in boot if int(r["k"]) == 10 and r["method"] == "cab" and r["baseline"] == "dual_adjusted" and r["context"] in ("task_model", "task_harness")]
    rows_a.sort(key=lambda r: (int(r["seed"]), r["context"]))

    ax.axvline(0.0, color=NAVY, linestyle="--", lw=1.0, alpha=0.75, zorder=2)
    for i, r in enumerate(rows_a):
        d, lo, hi = float(r["delta"]), float(r["ci_low"]), float(r["ci_high"])
        col = TEAL if lo > 0 else SLATE
        ax.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o", color=col, ecolor=col, elinewidth=1.9, capsize=3.5, ms=5.8, zorder=4)
        txt = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]" if (hi - lo) > 0 else "0.000 (identical top-10)"
        ax.text(0.045, i, txt, va="center", ha="left", fontsize=7.5, color=col, fontweight="bold" if lo > 0 else "normal")

    ax.set_yticks(range(len(rows_a)))
    ax.set_yticklabels([f"Split {r['seed']} / {r['context'].replace('task_', 'Task+')}" for r in rows_a], fontsize=8.0)
    ax.invert_yaxis()
    ax.set_xlim(-0.006, 0.088)
    ax.set_xlabel("Paired task concordance difference (95% bootstrap CI)")
    ax.set_title("(a) Full CAB minus Simple Dual Adjustment (K = 10)", loc="left", pad=10)

    # (b) Ordered minus Refitted Unordered (K=10, CAB + Dual Adjusted)
    ax = axs[1]
    style_grid(ax, "x")
    rows_b = [r for r in unord if int(r["k"]) == 10 and r["method"] in ("cab", "dual_adjusted") and r["context"] in ("task_model", "task_harness")]
    rows_b.sort(key=lambda r: (0 if r["method"] == "cab" else 1, int(r["seed"]), r["context"]))

    ax.axvline(0.0, color=NAVY, linestyle="--", lw=1.0, alpha=0.75, zorder=2)
    for i, r in enumerate(rows_b):
        d, lo, hi = float(r["delta"]), float(r["ci_low"]), float(r["ci_high"])
        col = TEAL if lo > 0 else (CORAL if hi < 0 else BLUE)
        ax.errorbar(d, i, xerr=[[d - lo], [hi - d]], fmt="o" if r["method"] == "cab" else "s", color=col, ecolor=col, elinewidth=1.6, capsize=3.0, ms=4.8, zorder=4)
        ax.text(0.118, i, f"{d:+.3f}", va="center", ha="left", fontsize=7.3, color=col, fontweight="bold" if (lo > 0 or hi < 0) else "normal")

    ax.axhline(5.5, color="#CBD5E1", linestyle=":", lw=1.0)
    ax.text(-0.088, 0.1, "Full CAB", fontsize=7.4, fontweight="bold", color=NAVY, va="top")
    ax.text(-0.088, 6.1, "Dual Adj.", fontsize=7.4, fontweight="bold", color=NAVY, va="top")

    ax.set_yticks(range(len(rows_b)))
    ax.set_yticklabels([f"{r['seed']} / {r['context'].replace('task_', '')}" for r in rows_b], fontsize=7.5)
    ax.invert_yaxis()
    ax.set_xlim(-0.095, 0.155)
    ax.set_xlabel("Ordered minus refitted unordered concordance (95% CI)")
    ax.set_title("(b) Sequential order vs. refitted unordered counts (K = 10)", loc="left", pad=10)

    legend_els = [
        Line2D([0], [0], marker="o", color=TEAL, lw=1.6, ms=5, label="CI > 0 (favors Full CAB / Ordered)"),
        Line2D([0], [0], marker="o", color=BLUE, lw=1.6, ms=5, label="95% CI crosses 0"),
        Line2D([0], [0], marker="s", color=CORAL, lw=1.6, ms=5, label="CI < 0 (favors Unordered)"),
    ]
    fig.legend(handles=legend_els, loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=3, fontsize=8.0, frameon=True, edgecolor="#CBD5E1")

    save(fig, "fig05_incremental_and_count_controls")


# ---------------------------------------------------------------------------
# Figure 6: Controlled Semi-Synthetic Identification Boundary
# ---------------------------------------------------------------------------
def make_fig06_semisynthetic():
    rows = read_csv(RES / "semisynthetic.csv")
    fig, axs = plt.subplots(1, 3, figsize=(12.8, 3.85), gridspec_kw={"width_ratios": [1.05, 1.15, 0.95]})
    fig.subplots_adjust(wspace=0.30, top=0.80)

    strengths = [0.0, 1.5, 3.0]
    styles = [
        ("oracle_context_reference", "Oracle (Upper Bound)", NAVY, "D", "--", 1.8, 0.0),
        ("cab", "Full CAB", TEAL, "o", "-", 2.3, 0.012),
        ("dual_adjusted", "Dual Adjusted", BLUE, "s", "-", 1.9, -0.012),
        ("task_only", "Task-Only", AMBER, "^", "-.", 1.7, -0.025),
        ("global_or", "Global OR", CORAL, "X", "-", 2.1, 0.0),
    ]

    handles = []
    # (a) Task confounding
    ax = axs[0]
    style_grid(ax, "y")
    for mkey, mlbl, col, mk, ls, lw, dy in styles:
        means = [np.mean([float(r["precision_at4"]) for r in rows if r["regime"] == "task" and r["method"] == mkey and float(r["strength"]) == s]) for s in strengths]
        y_plot = [m + (dy if m == 1.0 else 0.0) for m in means]
        line, = ax.plot(strengths, y_plot, marker=mk, linestyle=ls, color=col, lw=lw, ms=5.2, label=mlbl, zorder=4)
        handles.append(line)
    ax.annotate("All stratified methods\nrecover 100% true cues", xy=(1.8, 0.98), xytext=(1.65, 0.65),
                fontsize=7.3, color=TEAL, fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9))
    ax.annotate("Global OR collapses\nto 0.00 at s >= 1.5", xy=(1.5, 0.02), xytext=(1.95, 0.24),
                fontsize=7.3, color=CORAL, fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.9))
    ax.set_xticks(strengths)
    ax.set_ylim(-0.06, 1.09)
    ax.set_xlabel("Confounding strength s")
    ax.set_ylabel("Known direct-pattern Precision@4")
    ax.set_title("(a) Task-only confounding", loc="left", pad=8)

    # (b) Joint confounding
    ax = axs[1]
    style_grid(ax, "y")
    for mkey, mlbl, col, mk, ls, lw, _ in styles:
        means, lows, highs = [], [], []
        for s in strengths:
            vs = [float(r["precision_at4"]) for r in rows if r["regime"] == "joint" and r["method"] == mkey and float(r["strength"]) == s]
            means.append(np.mean(vs))
            lows.append(min(vs))
            highs.append(max(vs))
        ax.plot(strengths, means, marker=mk, linestyle=ls, color=col, lw=lw, ms=5.2, zorder=4)
        if mkey == "cab":
            ax.fill_between(strengths, lows, highs, color=col, alpha=0.11, zorder=2)

    ax.annotate("CAB 0.825\nDual 0.750", xy=(1.5, 0.825), xytext=(0.95, 0.62),
                fontsize=7.3, color=TEAL, fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9))
    ax.annotate("Both collapse\nto 0.025", xy=(2.95, 0.03), xytext=(2.05, 0.16),
                fontsize=7.4, color=CORAL, fontweight="bold", ha="center",
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0))
    ax.set_xticks(strengths)
    ax.set_ylim(-0.06, 1.09)
    ax.set_xlabel("Confounding strength s")
    ax.set_ylabel("Known direct-pattern Precision@4")
    ax.set_title("(b) Joint Task + Model + Harness confounding", loc="left", pad=8)

    # (c) Replication trap at Joint s = 3.0 (Full CAB)
    ax = axs[2]
    style_grid(ax, "y")
    sub = [r for r in rows if r["regime"] == "joint" and float(r["strength"]) == 3.0 and r["method"] == "cab"]
    vals = [
        np.mean([float(r["precision_at4"]) for r in sub]) * 100,
        np.mean([float(r["false_context_at4"]) for r in sub]) * 100,
        np.mean([float(r["heldout_direction"]) for r in sub]) * 100,
    ]
    bars = ax.bar(
        ["True direct\ncues", "Spurious\ncontext cues", "Held-out\nreplication"],
        vals, width=0.56, color=[TEAL, CORAL, BLUE], edgecolor="white", zorder=3
    )
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 2.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=NAVY)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Share of requested Top-4 (%)")
    ax.set_title("(c) The replication trap (Joint s = 3)", loc="left", pad=8)

    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=5, fontsize=8.0, frameon=True, edgecolor="#CBD5E1")
    fig.text(
        0.5, -0.02,
        "10 repetitions per regime x strength over the real 10,038-trace context graph with equal marginal exposure (0.30) and synthetic outcomes (4 direct, 4 context-only, 4 noise).",
        ha="center", va="top", fontsize=7.6, color=SLATE
    )
    save(fig, "fig06_semisynthetic_boundary")


# ---------------------------------------------------------------------------
# Figure 7: Deep Analysis of All 13 Internally Replicated Patterns
# ---------------------------------------------------------------------------
def make_fig07_replicated_atlas():
    lib = json.loads((RES / "pattern_knowledge.json").read_text())
    rep13 = [p for p in lib if p["status"] == "internally replicated"]

    fam_a = [p for p in rep13 if not any(t.startswith("code_") for t in p["tokens"])]
    fam_b = [p for p in rep13 if any(t.startswith("code_") for t in p["tokens"])]
    fam_a.sort(key=lambda p: p["tm_delta"])
    fam_b.sort(key=lambda p: p["tm_delta"])
    ordered = fam_a + fam_b

    domains = ["browsecompplus", "tau2_retail", "appworld", "tau2_airline", "swebench", "tau2_telecom"]
    dom_labels = [BENCH_LABELS[d] for d in domains]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8), gridspec_kw={"width_ratios": [1.05, 1.25]})
    fig.subplots_adjust(wspace=0.10, top=0.86)

    y_pos = np.array([i if i < len(fam_a) else i + 0.55 for i in range(len(ordered))])

    # Left panel: Global pooled vs Adjusted (TM & TH) dumbbell exposing Simpson's Paradox
    style_grid(ax1, "x")
    ax1.axvline(0.0, color=NAVY, linestyle="--", lw=1.0, alpha=0.8, zorder=2)

    for idx, p in enumerate(ordered):
        yy = y_pos[idx]
        gd = p["global_delta"] * 100
        tm = p["tm_delta"] * 100
        th = p["th_delta"] * 100
        flipped = (gd * tm < 0)
        line_col = CORAL if flipped else "#94A3B8"
        ax1.plot([min(gd, tm, th), max(gd, tm, th)], [yy, yy], color=line_col, lw=1.8 if flipped else 1.2, alpha=0.75, zorder=3)
        ax1.scatter([gd], [yy], color=CORAL if gd > 0 else "#94A3B8", marker="D", s=34, zorder=5)
        ax1.scatter([tm], [yy], color=TEAL, marker="o", s=38, zorder=6)
        ax1.scatter([th], [yy], color=BLUE, marker="s", s=32, zorder=5)
        if flipped:
            ax1.text(gd + 0.8, yy, "flip", va="center", ha="left", fontsize=6.9, color=CORAL, fontweight="bold")

    ax1.axhline(len(fam_a) - 0.22, color="#CBD5E1", linestyle="-", lw=1.0)
    ax1.text(-19.5, -0.78, "Family A: Search-Read Retrieval (11 patterns; 8 sign-reversed)", fontsize=7.6, fontweight="bold", color=TEAL, va="center")
    ax1.text(-19.5, len(fam_a) + 0.02, "Family B: SWE-bench Verification (2 patterns)", fontsize=7.6, fontweight="bold", color=BLUE, va="center")

    ylabels = [f"{'Sub' if p['family']=='subsequence' else 'Ngr'}: {p['pattern']}" for p in ordered]
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(ylabels, fontsize=7.9, family="DejaVu Sans")
    ax1.set_ylim(y_pos[-1] + 0.75, -1.15)
    ax1.set_xlim(-20.0, 12.8)
    ax1.set_xlabel("Failure minus success prevalence (percentage points)")
    ax1.set_title("(a) Pooled confounding vs. context adjustment", loc="left", pad=8)

    leg_handles = [
        Line2D([0], [0], marker="D", ls="", color=CORAL, ms=5.8, label="Global pooled (>0 = false failure cue)"),
        Line2D([0], [0], marker="D", ls="", color="#94A3B8", ms=5.5, label="Global pooled (<0 = same sign)"),
        Line2D([0], [0], marker="o", ls="", color=TEAL, ms=6.2, label="Task + Model adjusted"),
        Line2D([0], [0], marker="s", ls="", color=BLUE, ms=5.8, label="Task + Harness adjusted"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.5, 0.97), ncol=4, fontsize=7.8, frameon=True, edgecolor="#CBD5E1")

    # Right panel: Domain scope heatmap with exact pp values inside cells
    mat = np.full((len(ordered), len(domains)), np.nan)
    task_mat = np.zeros((len(ordered), len(domains)), dtype=int)
    for i, p in enumerate(ordered):
        for cx in p["contexts"]:
            if cx["axis"] == "benchmark" and cx["group"] in domains:
                j = domains.index(cx["group"])
                mat[i, j] = cx["delta"] * 100
                task_mat[i, j] = cx["tasks"]

    cmap = LinearSegmentedColormap.from_list("agent_div", ["#0B665F", "#2A9D8F", "#CBEAE6", "#FFFFFF", "#F7CAC2", "#C8553D"])
    norm = plt.Normalize(vmin=-35, vmax=35)
    for i in range(len(ordered)):
        yy = y_pos[i]
        for j in range(len(domains)):
            val = mat[i, j]
            fc = cmap(norm(val)) if not np.isnan(val) else "#EEF2F5"
            rect = mpatches.Rectangle((j - 0.48, yy - 0.43), 0.96, 0.86, facecolor=fc, edgecolor="white", linewidth=1.1, zorder=2)
            ax2.add_patch(rect)
            if not np.isnan(val):
                txt_col = "white" if abs(val) > 19 else NAVY
                ax2.text(j, yy - 0.06, f"{val:+.1f}", ha="center", va="center", fontsize=7.6, fontweight="bold" if abs(val) >= 10 else "normal", color=txt_col, zorder=3)
                ax2.text(j, yy + 0.25, f"({task_mat[i,j]})", ha="center", va="center", fontsize=6.0, color="#E2F4F2" if abs(val) > 19 else SLATE, zorder=3)
            else:
                ax2.text(j, yy, "—", ha="center", va="center", fontsize=7.5, color="#94A3B8", zorder=3)

    ax2.axhline(len(fam_a) - 0.22, color="#CBD5E1", linestyle="-", lw=1.0)
    ax2.set_xlim(-0.55, len(domains) - 0.45)
    ax2.set_ylim(y_pos[-1] + 0.75, -1.15)
    ax2.set_xticks(range(len(domains)))
    ax2.set_xticklabels(dom_labels, fontsize=8.0, rotation=18, ha="right")
    ax2.set_yticks([])
    ax2.spines["left"].set_visible(False)
    ax2.set_title("(b) Domain-specific task-adjusted effect in pp (informative tasks)", loc="left", pad=8)

    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=ax2, fraction=0.036, pad=0.02, shrink=0.84)
    cbar.set_label("Within-benchmark delta (pp)", fontsize=8.0)
    cbar.ax.tick_params(labelsize=7.5)

    fig.text(
        0.5, -0.01,
        "All 13 internally replicated patterns are success-enriched (delta < 0) and have 0.0% prevalence in smolagents_code (Python code_text serialization). Gray cells: <5 informative tasks.",
        ha="center", va="top", fontsize=7.6, color=SLATE
    )
    save(fig, "fig07_replicated_patterns_atlas")


# ---------------------------------------------------------------------------
# Figure 8: Source-Backed Semantic Boundary Case Study (SWE-bench)
# ---------------------------------------------------------------------------
def make_fig08_source_evidence():
    cases = json.loads((ROOT / "results_phase2" / "evidence_cases.json").read_text())
    c = cases[0]  # swebench:django__django-15315

    fig = plt.figure(figsize=(12.8, 5.75))
    gs = fig.add_gridspec(3, 1, height_ratios=[1.15, 1.10, 1.25], hspace=0.45, top=0.88, bottom=0.05)

    act_colors = {
        "code_inspect": "#4E79A7",
        "code_edit": "#0F766E",
        "code_test": "#C98A2C",
        "code_other": "#8B6F9C",
        "finish": "#475569",
    }

    # Shared legend cleanly placed at top
    leg_els = [
        Line2D([0], [0], marker="X", ls="", color=CORAL, ms=6.5, label="Nonzero exit / explicit error"),
        Line2D([0], [0], marker="o", ls="", color=TEAL, ms=5.5, label="Exit code 0 (process ran)"),
        mpatches.Patch(facecolor=act_colors["code_inspect"], alpha=0.35, label="code_inspect"),
        mpatches.Patch(facecolor=act_colors["code_edit"], alpha=0.35, label="code_edit"),
        mpatches.Patch(facecolor=act_colors["code_test"], alpha=0.35, label="code_test"),
        mpatches.Patch(facecolor=act_colors["code_other"], alpha=0.35, label="code_other"),
    ]
    fig.legend(handles=leg_els, loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=6, fontsize=7.7, frameon=True, edgecolor="#CBD5E1")

    # (a) Success trace: gemini-3-pro-preview
    ax0 = fig.add_subplot(gs[0])
    tl_s = c["success_timeline"]
    for v in tl_s:
        ix = v["tool_index"]
        ac = act_colors.get(v["action"], SLATE)
        ax0.add_patch(mpatches.Rectangle((ix - 0.42, -0.35), 0.84, 0.70, facecolor=ac, alpha=0.22, edgecolor="none", zorder=1))
        if v["feedback"] == "error":
            ax0.scatter([ix], [0], marker="X", s=44, color=CORAL, edgecolors="white", linewidths=0.4, zorder=4)
        elif v["feedback"] == "ok":
            ax0.scatter([ix], [0], marker="o", s=26, color=TEAL, zorder=3)
        else:
            ax0.scatter([ix], [0], marker="s", s=26, color=SLATE, zorder=3)

    ax0.annotate(
        "Tool #2 (span 74979831)\nSetup error [exit 1]:\nModuleNotFoundError: 'repro_app'",
        xy=(2, 0.16), xytext=(8.5, 0.92),
        fontsize=7.2, fontweight="bold", color=CORAL,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=CORAL_LIGHT, edgecolor=CORAL, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.1, connectionstyle="arc3,rad=0.14"),
        zorder=6
    )
    ax0.annotate(
        "Tool #3 (span 613231d7)\nExit code 0, YET output says:\n\"Assertion failed: f is not in d\"",
        xy=(3, -0.16), xytext=(24.5, 0.92),
        fontsize=7.2, fontweight="bold", color=NAVY,
        bbox=dict(boxstyle="round,pad=0.3", facecolor=AMBER_LIGHT, edgecolor=AMBER, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=AMBER, lw=1.1, connectionstyle="arc3,rad=-0.12"),
        zorder=6
    )
    ax0.annotate(
        "Iterative edit -> inspect -> test\n(52 linked calls, 7 errors -> resolved)",
        xy=(44, 0.35), xytext=(45.5, 0.98),
        fontsize=7.1, color=TEAL, ha="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=TEAL_LIGHT, edgecolor=TEAL, lw=0.7)
    )

    ax0.set_xlim(-1.2, 56.5)
    ax0.set_ylim(-0.62, 1.58)
    ax0.set_yticks([])
    ax0.spines["left"].set_visible(False)
    ax0.set_title("(a) Resolved trajectory — gemini-3-pro-preview / tool_calling (score = 1.0, session 85f3f982da8d_f29ceb6e)", loc="left", color=TEAL, pad=6)

    # (b) Failure trace: Kimi-K2.5
    ax1 = fig.add_subplot(gs[1])
    tl_f = c["failure_timeline"]
    n_err_f = sum(1 for v in tl_f if v["feedback"] == "error")
    for v in tl_f:
        ix = v["tool_index"]
        ac = act_colors.get(v["action"], SLATE)
        ax1.add_patch(mpatches.Rectangle((ix - 0.42, -0.35), 0.84, 0.70, facecolor=ac, alpha=0.22, edgecolor="none", zorder=1))
        if v["feedback"] == "error":
            ax1.scatter([ix], [0], marker="X", s=44, color=CORAL, edgecolors="white", linewidths=0.4, zorder=4)
        elif v["feedback"] == "ok":
            ax1.scatter([ix], [0], marker="o", s=26, color=TEAL, zorder=3)
        else:
            ax1.scatter([ix], [0], marker="s", s=26, color=SLATE, zorder=3)

    ax1.annotate(
        "Tools #6, #10, #12 [exit 1]:\nDjango test-env config errors\n(No module 'tests' / RuntimeError)",
        xy=(10, 0.16), xytext=(15.5, 0.92),
        fontsize=7.2, color=CORAL,
        bbox=dict(boxstyle="round,pad=0.28", facecolor=CORAL_LIGHT, edgecolor=CORAL, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0),
        zorder=6
    )
    ax1.annotate(
        f"{len(tl_f)} linked calls, {n_err_f} nonzero exits -> final patch unresolved\n(error count alone does not isolate the causal root cause)",
        xy=(40, 0.35), xytext=(42.5, 0.92),
        fontsize=7.1, color=SLATE, ha="center",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=BG_PANEL, edgecolor="#CBD5E1", lw=0.7)
    )

    ax1.set_xlim(-1.2, 56.5)
    ax1.set_ylim(-0.62, 1.54)
    ax1.set_yticks([])
    ax1.spines["left"].set_visible(False)
    ax1.set_xlabel("Linked tool-span index in Exgentic full-v2 (task: swebench:django__django-15315; same harness, different models)", fontsize=8.0, labelpad=4)
    ax1.set_title("(b) Unresolved trajectory — Kimi-K2.5 / tool_calling (score = 0.0, session c0d1d84c7898_76b4d7a8)", loc="left", color=CORAL, pad=6)

    # (c) Bottom evidence contrast cards
    ax2 = fig.add_subplot(gs[2])
    ax2.set_xlim(0, 12.8)
    ax2.set_ylim(0, 1.70)
    ax2.axis("off")

    cards = [
        (0.05, 4.08, CORAL, CORAL_LIGHT,
         "1. Raw Tool #2 Output (exit 1)",
         "Cmd:  python3 /testbed/reproduce_issue.py\n"
         "Out:  ModuleNotFoundError: No module named 'repro_app'\n"
         "Loc:  0007.parquet | rg=78 | row=3 | span 74979831458fd34b"),
        (4.36, 4.08, AMBER, AMBER_LIGHT,
         "2. Raw Tool #3 Output (exit 0 — Misleading!)",
         "Cmd:  revised reproduce_issue.py (INSTALLED_APPS=[])\n"
         "Out:  Hash before != Hash after; Assertion failed: f not in d\n"
         "Loc:  0007.parquet | rg=78 | row=3 | span 613231d7fc74f1b7"),
        (8.67, 4.08, NAVY, BG_PANEL,
         "3. Semantic Boundary Takeaway",
         "Exit 0 recovers bug REPRODUCTION, not bug RESOLUTION.\n"
         "Coarse 'error -> exit 0' rules conflate script setup fixes\n"
         "with true patch verification; raw logs remain essential."),
    ]
    for x, w, ec, fc, hdr, body in cards:
        box = FancyBboxPatch((x, 0.08), w, 1.44, boxstyle="round,pad=0.02,rounding_size=0.08", linewidth=1.0, edgecolor=ec, facecolor=fc)
        ax2.add_patch(box)
        ax2.text(x + 0.14, 1.32, hdr, fontsize=7.8, fontweight="bold", color=NAVY, va="center")
        ax2.text(x + 0.14, 1.04, body, fontsize=6.8, color="#334155", va="top", linespacing=1.45, family="DejaVu Sans")

    save(fig, "fig08_source_evidence_case_study")


def main():
    make_fig01_framework()
    make_fig02_data_audit()
    make_fig03_early_and_transfer()
    make_fig04_ranking()
    make_fig05_incremental_and_count()
    make_fig06_semisynthetic()
    make_fig07_replicated_atlas()
    make_fig08_source_evidence()
    print("All 8 publication figures generated in", OUT)


if __name__ == "__main__":
    main()
