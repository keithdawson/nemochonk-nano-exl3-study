#!/usr/bin/env python3
"""Regenerate all 4 study charts strictly from ./data/*.json -> ./charts/*.png."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "data"
OUT = REPO / "charts"
OUT.mkdir(parents=True, exist_ok=True)

BG = "#0e1117"
PANEL = "#161b22"
GRID = "#262c36"
TEXT = "#e6edf3"
MUTED = "#8b949e"
BLUE = "#58a6ff"
GREEN = "#3fb950"
AMBER = "#d29922"
RED = "#f85149"
PURPLE = "#bc8cff"
CYAN = "#39c5cf"

plt.rcParams.update({
    "figure.facecolor": BG,
    "axes.facecolor": PANEL,
    "axes.edgecolor": GRID,
    "axes.labelcolor": TEXT,
    "text.color": TEXT,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "legend.facecolor": "#1c2128",
    "legend.edgecolor": GRID,
})


def load_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def chart1_dead_pair_fix():
    d3 = load_json(DATA / "dead_pair_summary.json")

    cfgs = ["(1.5, 1.5)", "(1.5, 2.0)", "(2.0, 2.0)"]
    cfg_keys = ["mul1_1.5_1.5", "mul1_1.5_2", "mul1_2_2"]

    def get_m(cfg_k, tr_k):
        for r in d3["mul1_summary_by_cfg_tr"]:
            if r["config"] == cfg_k and r["treatment"] == tr_k:
                return r
        for r in d3["mul1_summary_by_cfg_tr"]:
            if r["config"].replace(".0", "") == cfg_k.replace(".0", "") and r["treatment"] == tr_k:
                return r
        raise KeyError(f"Missing ({cfg_k}, {tr_k})")

    t0_pre = [get_m(m, "T0_baseline")["pre_full_sqnr_db_mean"] for m in cfg_keys]
    t2_pre = [get_m(m, "T2_zero_w1_lock_suh")["pre_full_sqnr_db_mean"] for m in cfg_keys]
    t0_ref = [get_m(m, "T0_baseline")["ref_full_sqnr_db_mean"] for m in cfg_keys]
    t2_ref = [get_m(m, "T2_zero_w1_lock_suh")["ref_full_sqnr_db_mean"] for m in cfg_keys]

    strata_order = [
        ("highest_50_79pct", "50–79%\n(n=8)"),
        ("high_25_50pct", "25–50%\n(n=8)"),
        ("medium_15_25pct", "15–25%\n(med L03, n=8)"),
        ("low_lt_10pct", "<10%\n(n=8)"),
    ]
    sd = d3["mul1_2_2_stratum_deltas"]
    pre_gains = [sd[sk]["pre_full_dsqnr_db_mean"] for sk, _ in strata_order]
    ref_gains = [sd[sk]["ref_full_dsqnr_db_mean"] for sk, _ in strata_order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
    fig.subplots_adjust(top=0.80, bottom=0.16, left=0.065, right=0.97, wspace=0.25)

    x = np.arange(len(cfgs))
    w = 0.19
    b1 = ax1.bar(x - 1.5 * w, t0_pre, w, label="T0 Baseline (pre-refit)", color=RED, alpha=0.82)
    b2 = ax1.bar(x - 0.5 * w, t0_ref, w, label="T0 Baseline (post-refit)", color=AMBER, alpha=0.88)
    b3 = ax1.bar(x + 0.5 * w, t2_pre, w, label="T2 Dead-Zero + Lock (pre-refit)", color=CYAN, alpha=0.90)
    b4 = ax1.bar(x + 1.5 * w, t2_ref, w, label="T2 Dead-Zero + Lock (post-refit)", color=GREEN, alpha=0.95)

    for bars in (b1, b2, b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"{h:.1f}",
                     ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=TEXT)

    ax1.axhline(t0_ref[2], color=AMBER, linestyle="--", linewidth=1.0, alpha=0.65)
    ax1.annotate(
        f"Zeroed (1.5, 1.5) = {t2_ref[0]:.2f} dB\nbeats raw (2.0, 2.0) = {t0_ref[2]:.2f} dB\n(+{t2_ref[0]-t0_ref[2]:.2f} dB at 25% fewer bits!)",
        xy=(0 + 1.5 * w, t2_ref[0] + 0.3), xytext=(0.78, 16.55),
        fontsize=8.3, color=GREEN, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#122117", edgecolor=GREEN, lw=0.9),
        arrowprops=dict(arrowstyle="->", color=GREEN, lw=1.1, connectionstyle="arc3,rad=0.14"),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([f"mul1 {c}" for c in cfgs], fontsize=9.8, color=TEXT)
    ax1.set_ylabel("Mean Full Output SQNR (dB) — Higher is Better")
    ax1.set_ylim(0, 20.5)
    ax1.set_title("L03 Full Expert Output SQNR (n = 32 Stratified Experts)", fontsize=11, fontweight="bold", pad=10)
    ax1.grid(axis="y", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=7.7, ncol=1, framealpha=0.92)

    xs = np.arange(len(strata_order))
    ws = 0.34
    g1 = ax2.bar(xs - ws / 2, pre_gains, ws, label="Pre-refit ΔSQNR (pure PTQ)", color=CYAN, alpha=0.92)
    g2 = ax2.bar(xs + ws / 2, ref_gains, ws, label="Post-refit ΔSQNR (after Scale Refit)", color=GREEN, alpha=0.95)
    for bars in (g1, g2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.25, f"+{h:.2f}",
                     ha="center", va="bottom", fontsize=8.2, fontweight="bold", color=TEXT)

    ax2.set_xticks(xs)
    ax2.set_xticklabels([lbl for _, lbl in strata_order], fontsize=8.8, color=TEXT)
    ax2.set_ylabel("T2 − T0 Gain (dB) at mul1 (2.0, 2.0)")
    ax2.set_ylim(0, 17.5)
    ax2.set_title("Gain by Dead w2 Column Fraction (mul1 2.0 / 2.0)", fontsize=11, fontweight="bold", pad=10)
    ax2.grid(axis="y", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=8.3, framealpha=0.92)

    fig.suptitle(
        "NemoChonk-Nano-95B: Zero-Cost Lossless Dead-Pair Fix Recovers +3.8 to +5.0 dB Post-Refit",
        fontsize=14, fontweight="bold", y=0.95,
    )
    fig.text(
        0.5, 0.885,
        "1,272,835 exact ±0.0 w2 cols pair with tiny nonzero w1 rows (0 exact zero) — stock exllamav3 regularize() amplifies them ~200–4,400× before Hadamard",
        ha="center", fontsize=9.4, color=MUTED,
    )
    fig.text(
        0.065, 0.03,
        "Source: Local teacher audit + real L0→L3 held-out val activations (96 seqs, 98K tok). Teacher diff = 0.0 exactly; stock LinearEXL3 CUDA & refit_scales verified with zero kernel change.",
        fontsize=8.0, color=MUTED,
    )
    fig.savefig(OUT / "nano-01-dead-pair-fix.png", dpi=180, facecolor=BG)
    plt.close(fig)


def chart2_dead_pairs_vs_traffic():
    comp = load_json(DATA / "allocation_comparison.json")
    rows = comp["per_layer_diagnostics"]
    layers = [r["layer"] for r in rows]
    xi = np.arange(len(layers))

    dead_mean = [r["dead_w2_mean_pct"] for r in rows]
    dead_traf = [r["dead_w2_traffic_weighted_pct"] for r in rows]
    dead_tool = [r["dead_w2_tool_weighted_pct"] for r in rows]
    sp_pm_dead = [r["spearman_pm_vs_dead_count"] for r in rows]
    tv_t1 = [r["tv_agentic_vs_contrast"] for r in rows]
    tv_tool = [r["tv_tool_vs_contrast"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13.6, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.05, 1.0]})
    fig.subplots_adjust(top=0.84, bottom=0.11, left=0.07, right=0.96, hspace=0.22)

    ax1.bar(xi, dead_mean, width=0.68, color=RED, alpha=0.45, edgecolor=RED, linewidth=0.7, label="Mean dead w2 cols / layer (%)")
    ax1.plot(xi, dead_traf, "-o", color=CYAN, linewidth=2.0, markersize=4.5, label="All-traffic weighted dead (%)")
    ax1.plot(xi, dead_tool, "--s", color=AMBER, linewidth=1.8, markersize=4.2, label="Tool-call span weighted dead (%)")

    ax1.annotate(
        f"L03: {dead_mean[0]:.1f}% mean\n{dead_traf[0]:.1f}% traffic-wtd\n{dead_tool[0]:.1f}% tool-wtd",
        xy=(0, dead_mean[0]), xytext=(2.1, 14.2),
        fontsize=8.3, color=TEXT, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#221719", edgecolor=RED, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.0),
    )

    ax1.set_ylabel("Dead w2 Column Share (%)")
    ax1.set_ylim(0, 21.0)
    ax1.set_title("Early MoE Layers Carry Heavy Dead-Pair Density — Even on Routed & Tool-Call Traffic", fontsize=10.8, fontweight="bold", pad=8)
    ax1.grid(axis="y", alpha=0.55)
    ax1.legend(loc="upper right", fontsize=8.4, framealpha=0.92)

    ax2.plot(xi, tv_t1, "-o", color=GREEN, linewidth=2.1, markersize=4.5, label="TV distance: Agentic/SWE (T1) vs Contrast")
    ax2.plot(xi, tv_tool, "-s", color=PURPLE, linewidth=2.0, markersize=4.2, label="TV distance: Tool spans vs Contrast")
    ax2.plot(xi, [max(0.0, -s) for s in sp_pm_dead], ":", color=BLUE, linewidth=1.8, label="−Spearman(traffic, dead_count) [avoidance]")

    ax2.annotate(
        "Late layers: 77–80% mass differs\nbetween Agentic/Tool vs Contrast",
        xy=(len(layers) - 1, tv_tool[-1]), xytext=(16.5, 0.24),
        fontsize=8.3, color=PURPLE, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#1d1629", edgecolor=PURPLE, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.0, connectionstyle="arc3,rad=0.18"),
    )

    ax2.set_xticks(xi)
    ax2.set_xticklabels([f"L{l:02d}" for l in layers], rotation=45, ha="right", fontsize=8.5, color=TEXT)
    ax2.set_ylabel("Divergence / Avoidance (0–1)")
    ax2.set_ylim(0, 0.92)
    ax2.set_title("Router Avoids Dead Experts Early (L03–L10) While Domain Specialization Climbs to ~0.80 Late", fontsize=10.8, fontweight="bold", pad=8)
    ax2.grid(axis="y", alpha=0.55)
    ax2.legend(loc="upper left", fontsize=8.4, framealpha=0.92)

    fig.suptitle(
        "NemoChonk-Nano-95B: Live 28-Layer Routing Profile (471K Tekken Tokens, 90 Domains)",
        fontsize=14, fontweight="bold", y=0.955,
    )
    fig.text(
        0.5, 0.90,
        "150 experts have ≥25% dead pairs (44 have ≥50%) yet still receive 0.47–0.56× average traffic — they are NOT dead to the router",
        ha="center", fontsize=9.4, color=MUTED,
    )
    fig.text(
        0.07, 0.025,
        "Fit vs within-fit holdout routing Spearman: mean 0.917 (min 0.843). Active experts/layer: 509–512/512; N_eff: 333–464. Top 20 experts hold 26.1% of tool mass and 27.7% of think mass.",
        fontsize=8.0, color=MUTED,
    )
    fig.savefig(OUT / "nano-02-dead-pairs-vs-traffic.png", dpi=180, facecolor=BG)
    plt.close(fig)


def chart3_mckp_tier_allocations():
    comp = load_json(DATA / "allocation_comparison.json")
    b166 = comp["budgets"]["1p66_17p43gib"]
    b170 = comp["budgets"]["1p70_17p81gib_v5iso"]

    tiers = [
        ("tier1_agentic_swe", "Agentic / SWE\n(T1)"),
        ("tool_spans", "Tool Spans\n[TOOL_*]"),
        ("tier2_systems_hw_re", "Systems / HW\n(T2)"),
        ("tier4_protected_langs", "Protected Langs\n(T4)"),
        ("tier5_contrast", "Contrast\n(shed target)"),
    ]
    allocs = [
        ("wynnd_v6", "WynnD V6 (neutral)", BLUE),
        ("reap_ean_up_normed", "REAP ean_up (normed)", CYAN),
        ("tiered_work", "Ergo tiered-work", GREEN),
        ("tiered_work_k3", "tiered-work (k=3 bkt)", AMBER),
        ("agentic_heavy", "Ergo agentic-heavy", PURPLE),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.9), gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(top=0.80, bottom=0.16, left=0.06, right=0.97, wspace=0.25)

    x = np.arange(len(tiers))
    w = 0.155
    for idx, (ak, alabel, col) in enumerate(allocs):
        vals = [b166[ak]["tier_weighted_mean_bpw"][tk] for tk, _ in tiers]
        bars = ax1.bar(x + (idx - 2) * w, vals, w, label=alabel, color=col, alpha=0.92)
        if ak in ("wynnd_v6", "agentic_heavy"):
            for bar in bars:
                h = bar.get_height()
                ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}",
                         ha="center", va="bottom", fontsize=6.9, color=TEXT, rotation=90)

    ax1.axhline(1.66, color=MUTED, linestyle="--", linewidth=1.0, alpha=0.75, label="1.66 bpw uniform avg")
    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl in tiers], fontsize=8.8, color=TEXT)
    ax1.set_ylabel("Traffic-Weighted Mean Expert bpw")
    ax1.set_ylim(1.40, 2.30)
    ax1.set_title("Effective Bitrate by Domain @ Exact 17.43 GiB (1.66 bpw)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(axis="y", alpha=0.55)
    ax1.legend(loc="upper right", fontsize=7.6, ncol=2, framealpha=0.92)

    p_labels = [
        "V5 uniform*\n(1.70 bpw iso)",
        "WynnD V6\n(k=3 bucketed)",
        "REAP ean_up\n(normed)",
        "tiered-work\n(1.66 bpw)",
        "agentic-heavy\n(1.66 bpw)",
    ]
    d_v6 = [
        b170["wynnd_v5_178_ref"]["proxy_cost_vs_wynnd_v6_pct"]["wynnd_v6"],
        b166["wynnd_v6_k3"]["proxy_cost_vs_wynnd_v6_pct"]["wynnd_v6"],
        b166["reap_ean_up_normed"]["proxy_cost_vs_wynnd_v6_pct"]["wynnd_v6"],
        b166["tiered_work"]["proxy_cost_vs_wynnd_v6_pct"]["wynnd_v6"],
        b166["agentic_heavy"]["proxy_cost_vs_wynnd_v6_pct"]["wynnd_v6"],
    ]
    d_ah = [
        b170["wynnd_v5_178_ref"]["proxy_cost_vs_wynnd_v6_pct"]["agentic_heavy"],
        b166["wynnd_v6_k3"]["proxy_cost_vs_wynnd_v6_pct"]["agentic_heavy"],
        b166["reap_ean_up_normed"]["proxy_cost_vs_wynnd_v6_pct"]["agentic_heavy"],
        b166["tiered_work"]["proxy_cost_vs_wynnd_v6_pct"]["agentic_heavy"],
        b166["agentic_heavy"]["proxy_cost_vs_wynnd_v6_pct"]["agentic_heavy"],
    ]
    d_tw = [
        b170["wynnd_v5_178_ref"]["proxy_cost_vs_wynnd_v6_pct"]["tiered_work"],
        b166["wynnd_v6_k3"]["proxy_cost_vs_wynnd_v6_pct"]["tiered_work"],
        b166["reap_ean_up_normed"]["proxy_cost_vs_wynnd_v6_pct"]["tiered_work"],
        b166["tiered_work"]["proxy_cost_vs_wynnd_v6_pct"]["tiered_work"],
        b166["agentic_heavy"]["proxy_cost_vs_wynnd_v6_pct"]["tiered_work"],
    ]

    xp = np.arange(len(p_labels))
    wp = 0.25
    pb1 = ax2.bar(xp - wp, d_v6, wp, label="Neutral V6 proxy", color=BLUE, alpha=0.9)
    pb2 = ax2.bar(xp, d_tw, wp, label="tiered-work proxy", color=GREEN, alpha=0.9)
    pb3 = ax2.bar(xp + wp, d_ah, wp, label="agentic-heavy proxy", color=PURPLE, alpha=0.9)
    ax2.axhline(0, color=TEXT, linewidth=0.9)
    for bars in (pb1, pb2, pb3):
        for bar in bars:
            h = bar.get_height()
            va = "bottom" if h >= 0 else "top"
            off = 0.45 if h >= 0 else -0.45
            ax2.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.1f}%",
                     ha="center", va=va, fontsize=6.5, fontweight="bold", color=TEXT, rotation=90)

    ax2.set_xticks(xp)
    ax2.set_xticklabels(p_labels, fontsize=8.0, color=TEXT)
    ax2.set_ylabel("Proxy Distortion Δ vs WynnD V6 MCKP (%)")
    ax2.set_ylim(-16.5, 29.0)
    ax2.set_title("Proxy Distortion Δ vs V6 MCKP (Lower is Better)", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(axis="y", alpha=0.55)
    ax2.legend(loc="upper right", fontsize=7.6, framealpha=0.92)

    fig.suptitle(
        "NemoChonk-Nano-95B: Live Global MCKP Allocations (WynnD V6 vs REAP vs Ergo Tiered)",
        fontsize=14, fontweight="bold", y=0.95,
    )
    fig.text(
        0.5, 0.885,
        "At equal 17.43 GiB trellis: tiered shedding lifts Agentic/Tool +0.18 to +0.21 bpw; bucketed k=3 grouped_mm costs only +0.4% to +0.8%",
        ha="center", fontsize=9.4, color=MUTED,
    )
    fig.text(
        0.06, 0.03,
        "*V5 uniform (1.78bpw-QAD = 17.8125 GiB routed trellis) scored vs V6 MCKP at matching 17.8125 GiB. All runs honor L3/L37 ≥ 1.75 bpw floors and w1 ≤ w2; LP gap ≤ 3e-3.",
        fontsize=8.0, color=MUTED,
    )
    fig.savefig(OUT / "nano-03-mckp-tier-allocations.png", dpi=180, facecolor=BG)
    plt.close(fig)


def chart4_cptc_orthogonal():
    d2 = load_json(DATA / "cptc_probe_summary.json")
    d3 = load_json(DATA / "dead_pair_summary.json")

    ks = [r["K"] for r in d2["summary"]["exp_A_by_K"]]
    edge_hi = [r["edge_pct_mean"] for r in d2["summary"]["exp_A_by_K"]]
    edge_hval = [r["hval_edge_pct_mean"] for r in d2["summary"]["exp_B_by_K"]]
    wins_hi = [r["cptc_better_mean"] * 100 for r in d2["summary"]["exp_A_by_K"]]

    c_by_tr = {r["treatment"]: r for r in d3["cptc_paired_vs_mul1_all"]}
    c_t0 = c_by_tr["T0_baseline"]
    c_t2 = c_by_tr["T2_zero_w1_lock_suh"]

    metrics = [
        ("w1_live (pre)", c_t0["pre_w1_live_edge"]["mean"], c_t2["pre_w1_live_edge"]["mean"]),
        ("w1_live (ref)", c_t0["ref_w1_live_edge"]["mean"], c_t2["ref_w1_live_edge"]["mean"]),
        ("w2_only (ref)", c_t0["ref_w2_only_edge"]["mean"], c_t2["ref_w2_only_edge"]["mean"]),
        ("full (ref)", c_t0["ref_full_edge"]["mean"], c_t2["ref_full_edge"]["mean"]),
        ("latent_up (ref)", c_t0["ref_latent_up_edge"]["mean"], c_t2["ref_latent_up_edge"]["mean"]),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.7), gridspec_kw={"width_ratios": [1.18, 1.0]})
    fig.subplots_adjust(top=0.80, bottom=0.16, left=0.065, right=0.97, wspace=0.25)

    xk = np.arange(len(ks))
    wk = 0.34
    colors_a = [GREEN if v >= 0 else RED for v in edge_hi]
    colors_b = [CYAN if v >= 0 else "#cf5a5a" for v in edge_hval]
    ba = ax1.bar(xk - wk / 2, edge_hi, wk, label="H = I (mean MSE Δ%)", color=colors_a, alpha=0.92)
    bb = ax1.bar(xk + wk / 2, edge_hval, wk, label="Correlated H_val (mean MSE Δ%)", color=colors_b, alpha=0.88)
    ax1.axhline(0, color=TEXT, linewidth=0.9)

    for bar, win in zip(ba, wins_hi):
        h = bar.get_height()
        va = "bottom" if h >= 0 else "top"
        off = 0.25 if h >= 0 else -0.25
        ax1.text(bar.get_x() + bar.get_width() / 2, h + off, f"{h:+.1f}%\n({win:.0f}%)",
                 ha="center", va=va, fontsize=7.5, fontweight="bold", color=TEXT)

    ax1.annotate(
        "E2M5 Q=6 has 127 levels\nvs mul1's 913 levels →\nwins K=2..5, crashes at K=6",
        xy=(5 - wk / 2 - 0.12, -5.2), xytext=(0.45, -6.9),
        fontsize=8.0, color=RED, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#221517", edgecolor=RED, lw=0.8),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.0),
    )

    ax1.set_xticks(xk)
    ax1.set_xticklabels([f"K={k}" for k in ks], fontsize=9.8, color=TEXT)
    ax1.set_ylabel("CPTC MSE Reduction vs mul1 (%) — Higher is Better")
    ax1.set_ylim(-9.8, 6.8)
    ax1.set_title("Track 2: 104 Real Nano Matrices (K=1..6, Win Rate in %)", fontsize=10.8, fontweight="bold", pad=10)
    ax1.grid(axis="y", alpha=0.55)
    ax1.legend(loc="upper left", fontsize=8.1, framealpha=0.92)

    xm = np.arange(len(metrics))
    wm = 0.34
    t0_vals = [m[1] for m in metrics]
    t2_vals = [m[2] for m in metrics]
    m1 = ax2.bar(xm - wm / 2, t0_vals, wm, label="T0 raw (peaky dead w1, g1=0.51)", color=AMBER, alpha=0.86)
    m2 = ax2.bar(xm + wm / 2, t2_vals, wm, label="T2 dead-zeroed (clean, g1=0.78)", color=CYAN, alpha=0.94)
    for bars in (m1, m2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.08, f"+{h:.2f}%",
                     ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=TEXT)

    ax2.set_xticks(xm)
    ax2.set_xticklabels([m[0] for m in metrics], rotation=18, ha="right", fontsize=8.6, color=TEXT)
    ax2.set_ylabel("CPTC MSE Reduction vs mul1 (%) at (2.0, 2.0)")
    ax2.set_ylim(0, 4.55)
    ax2.set_title("Track 3: CPTC Stacks Orthogonally After Dead-Pair Zeroing", fontsize=10.8, fontweight="bold", pad=10)
    ax2.grid(axis="y", alpha=0.55)
    ax2.legend(loc="upper right", fontsize=8.0, framealpha=0.92)

    fig.suptitle(
        "NemoChonk-Nano-95B: CPTC (E2M5 Q=6) Wins 100% at K=2..5 & Stacks With Dead-Pair Fix",
        fontsize=14, fontweight="bold", y=0.95,
    )
    fig.text(
        0.5, 0.885,
        "Scale-Only Refit retains ~99–100% of CPTC's edge at K=2..4; dead-pair zeroing (~63–68% MSE cut) is ~35× larger and comes first",
        ha="center", fontsize=9.4, color=MUTED,
    )
    fig.text(
        0.065, 0.03,
        "Source: Track 2 (96 MXFP4 routed across L03/L20/L37 + 8 BF16 dense/shared/attn) & Track 3 (32 stratified L03 experts, real held-out val activations, exact cptc_lut_fp32 Viterbi).",
        fontsize=8.0, color=MUTED,
    )
    fig.savefig(OUT / "nano-04-cptc-orthogonal-edge.png", dpi=180, facecolor=BG)
    plt.close(fig)


def chart5_v7_multilayer_ablations():
    d5 = load_json(DATA / "v7_ablations_summary.json")

    pairs = [
        (1.5, 1.5, "1.5/1.5"),
        (1.5, 2.0, "1.5/2.0"),
        (2.0, 1.5, "2.0/1.5"),
        (2.0, 2.0, "2.0/2.0"),
        (2.5, 1.5, "2.5/1.5"),
        (2.0, 2.5, "2.0/2.5"),
        (2.5, 2.0, "2.5/2.0"),
    ]
    g_map = {
        (float(r["K1"]), float(r["K2"])): r
        for r in d5["summary_global"]
        if r["exp_group"] == "ExpA_asymmetry" and r["variant"] == "H_clean"
    }
    pre_vals = [g_map[(k1, k2)]["pre_full_sqnr_db_mean"] for k1, k2, _ in pairs]
    ref_vals = [g_map[(k1, k2)]["ref_full_sqnr_db_mean"] for k1, k2, _ in pairs]
    beta_vals = [g_map[(k1, k2)]["beta_full_sqnr_db_mean"] for k1, k2, _ in pairs]

    # Right panel: Exp C w1 apply_out_scales=False at (2.0, 2.0) by layer + Exp B H_mid variants at (2.0, 2.0) ALL
    c_map = {
        str(r["layer"]): r["ref_full_dB"]["delta_mean"]
        for r in d5["exp_c_apply_out_comparisons"]
        if r["test"] == "w1_applyFalse_w2_auto" and r["pair"] == [2.0, 2.0]
    }
    b_map = {
        r["variant"]: r["ref_full_dB"]["delta_mean"]
        for r in d5["exp_b_hmid_comparisons"]
        if r["scope"] == "ALL" and r["pair"] == [2.0, 2.0]
    }

    r_labels = [
        "w1 Out=F\nL03",
        "w1 Out=F\nL20",
        "w1 Out=F\nL37",
        "H_hat_only\n(Â Hess.)",
        "H_hat_res\n(λ=1e-1)",
        "H_hat_comp\n(λ=1e-2)",
    ]
    r_vals = [
        c_map["3"],
        c_map["20"],
        c_map["37"],
        b_map["H_hat_only"],
        b_map["H_hat_comp_res_1e-1"],
        b_map["H_hat_comp_1e-2"],
    ]
    r_cols = [
        GREEN,
        RED,
        RED,
        MUTED,
        AMBER,
        RED,
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.9), gridspec_kw={"width_ratios": [1.32, 1.0]})
    fig.subplots_adjust(top=0.80, bottom=0.17, left=0.06, right=0.97, wspace=0.25)

    x = np.arange(len(pairs))
    w = 0.26
    ax1.bar(x - w, pre_vals, w, label="pre (pure PTQ)", color=BLUE, alpha=0.82)
    ax1.bar(x, ref_vals, w, label="ref (full ALS refit_scales)", color=AMBER, alpha=0.88)
    b_bars = ax1.bar(x + w, beta_vals, w, label="β_e (1-scalar folded w2.svh)", color=GREEN, alpha=0.95)
    for bar in b_bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.14, f"{h:.2f}",
                 ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=GREEN)

    # Highlight brackets/annotations cleanly in open space
    ax1.annotate(
        "(2.0, 1.5) > (1.5, 2.0)\n+0.62 dB ref (70/72)\n+0.31 dB β_e (60/72)",
        xy=(2 + w, beta_vals[2] + 0.52), xytext=(0.15, 13.05),
        fontsize=7.7, color=CYAN, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#122126", edgecolor=CYAN, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=CYAN, lw=1.0, connectionstyle="arc3,rad=-0.12"),
    )
    ax1.annotate(
        "Avoid 1.0-bit gap:\n(2.5,1.5) −0.69 dB vs (2.0,2.0)",
        xy=(4 + w, beta_vals[4] + 0.52), xytext=(2.85, 14.35),
        fontsize=7.5, color=RED, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#221517", edgecolor=RED, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=RED, lw=1.0, connectionstyle="arc3,rad=0.14"),
    )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, _, lbl in pairs], fontsize=8.8, color=TEXT)
    ax1.set_ylabel("Mean Full Output SQNR (dB) — Higher is Better")
    ax1.set_ylim(7.0, 16.0)
    ax1.set_title("Exp A & D: Iso-Byte w1 > w2 & β_e vs Full ALS Refit (n = 72)", fontsize=10.7, fontweight="bold", pad=10)
    ax1.grid(axis="y", alpha=0.55)
    ax1.legend(loc="upper left", fontsize=7.6, framealpha=0.92)

    xr = np.arange(len(r_labels))
    rb = ax2.bar(xr, r_vals, width=0.58, color=r_cols, alpha=0.92)
    ax2.axhline(0, color=TEXT, linewidth=0.9)
    for bar, v in zip(rb, r_vals):
        off = 0.09 if v >= 0 else -0.09
        va = "bottom" if v >= 0 else "top"
        ax2.text(bar.get_x() + bar.get_width() / 2, v + off, f"{v:+.2f}",
                 ha="center", va=va, fontsize=7.8, fontweight="bold", color=TEXT)

    ax2.axvline(2.5, color=GRID, linestyle="--", linewidth=1.1)
    ax2.text(1.0, 0.90, "Exp C: Depth-Gate Only", ha="center", fontsize=7.8, color=MUTED, fontweight="bold")
    ax2.text(4.0, 0.90, "Exp B: H_mid(Â) vs H_clean", ha="center", fontsize=7.8, color=MUTED, fontweight="bold")

    ax2.set_xticks(xr)
    ax2.set_xticklabels(r_labels, fontsize=7.6, color=TEXT)
    ax2.set_ylabel("Δ ref_full SQNR vs Stock Baseline (dB)")
    ax2.set_ylim(-3.95, 1.15)
    ax2.set_title("Exp B & C: Depth-Gating & H_mid Traps (2.0 / 2.0)", fontsize=10.7, fontweight="bold", pad=10)
    ax2.grid(axis="y", alpha=0.55)

    fig.suptitle(
        "NemoChonk-Nano-95B Track 5: V7 Multi-Layer PTQ Ablations (L03, L20, L37)",
        fontsize=14, fontweight="bold", y=0.95,
    )
    fig.text(
        0.5, 0.885,
        "1-scalar β_e gain folding beats full ALS refit on 62–69/72 experts · w1>w2 (0.5-bit) wins · gate applyOut=False to L03 only · skip H_hat_comp",
        ha="center", fontsize=9.3, color=MUTED,
    )
    fig.text(
        0.06, 0.03,
        "Source: 72 stratified real experts (24 each L03/L20/L37), 160 fit / 80 val seqs @ 1024 tok (disjoint split_group), post-P0 baseline (max_svh_dead=0.0, max_suh_dead=0.0), stock exllamav3 mul1.",
        fontsize=8.0, color=MUTED,
    )
    fig.savefig(OUT / "nano-05-v7-multilayer-ablations.png", dpi=180, facecolor=BG)
    plt.close(fig)


if __name__ == "__main__":
    chart1_dead_pair_fix()
    chart2_dead_pairs_vs_traffic()
    chart3_mckp_tier_allocations()
    chart4_cptc_orthogonal()
    chart5_v7_multilayer_ablations()
    print("Generated all 5 charts in", OUT)
