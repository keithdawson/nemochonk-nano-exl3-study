#!/usr/bin/env python3
"""Compare Nano-95B live routing, REAP latent energy, dead-pair overlap, and MCKP allocations.

Consumes:
  - routes_nano_live.npz (from Track 4b stream_nano_routing.py)
  - dead_neuron_audit.npz (from Track 3 audit_dead_pairs.py)

Outputs:
  - allocation_comparison.json (aggregate, public-safe, zero prompt text)
  - live_allocations.npz (per-expert rate matrices for plotting)
  - LIVE_ROUTING_AND_MCKP_REPORT.md (draft markdown summary)

CPU-only (safe while or after GPU runs).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from nano_arch import (  # noqa: E402
    MOE_LAYERS,
    MOE_LAYER_TO_POS,
    MOE_NUM_EXPERTS,
    N_MOE_LAYERS,
    TOTAL_ROUTED_PARAMS,
    TP1_1P66_TRELLIS_GIB,
    WYNND_178_ROUTED_TRELLIS_BYTES,
    build_rate_pairs,
    compute_routed_bytes,
    expert_trellis_bytes,
    wynnd_qad_178_rates,
)
from allocate_nano_mckp import (  # noqa: E402
    DOMAIN_TIERS,
    _layer_min_bytes_from_floor,
    build_cost_tensor,
    build_pair_distortion,
    build_tiered_traffic,
    build_wynnd_v6_importance,
    parse_layer_floors,
    solve_mckp_convex_hull,
    solve_mckp_menu_constrained,
)


def spearman_corr(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    ok = np.isfinite(af) & np.isfinite(bf)
    if ok.sum() < 3:
        return float("nan")
    af, bf = af[ok], bf[ok]
    if np.std(af) == 0 or np.std(bf) == 0:
        return float("nan")
    ra = np.argsort(np.argsort(af)).astype(np.float64)
    rb = np.argsort(np.argsort(bf)).astype(np.float64)
    ra -= ra.mean()
    rb -= rb.mean()
    denom = float(np.sqrt((ra * ra).sum() * (rb * rb).sum()))
    return float((ra * rb).sum() / denom) if denom > 0 else float("nan")


def pearson_corr(a: np.ndarray, b: np.ndarray) -> float:
    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    ok = np.isfinite(af) & np.isfinite(bf)
    if ok.sum() < 3:
        return float("nan")
    af, bf = af[ok], bf[ok]
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = float(np.sqrt((af * af).sum() * (bf * bf).sum()))
    return float((af * bf).sum() / denom) if denom > 0 else float("nan")


def row_norm_probs(x: np.ndarray, eps: float = 1e-20) -> np.ndarray:
    x = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    return x / np.maximum(x.sum(axis=-1, keepdims=True), eps)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--routes",
        type=str,
        default=str(Path(__file__).resolve().parent / "routes_nano_live.npz"),
    )
    ap.add_argument(
        "--dead-audit",
        type=str,
        default=str(Path(__file__).resolve().parent.parent / "data" / "dead_neuron_audit.npz"),
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "comparison"),
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rt = np.load(args.routes, allow_pickle=False)
    da = np.load(args.dead_audit, allow_pickle=False)

    moe_layers = [int(x) for x in rt["moe_layers"]]
    assert moe_layers == list(MOE_LAYERS), f"MoE layers mismatch: {moe_layers}"
    domains = [str(x) for x in rt["domains"]]
    keep_mask = rt["keep"].astype(bool)
    mass_split = rt["mass"].astype(np.float64)        # (28, 90, 2, 512)
    dom_mass = mass_split.sum(axis=2)                 # (28, 90, 512)
    dom_mass_fit = mass_split[:, :, 0, :]
    dom_mass_val = mass_split[:, :, 1, :]
    raw_pm = dom_mass.sum(axis=1)                     # (28, 512)
    pm_fit = dom_mass_fit.sum(axis=1)
    pm_val = dom_mass_val.sum(axis=1)

    tool_mass = rt["tool_mass"].sum(axis=1).astype(np.float64)   # (28, 512)
    think_mass = rt["think_mass"].sum(axis=1).astype(np.float64) # (28, 512)
    span_mass = rt["span_mass"].sum(axis=2).astype(np.float64)   # (28, 9, 512)
    span_names = [str(x) for x in rt["span_names"]]
    span_tokens = rt["span_tokens"].sum(axis=1).astype(np.float64)

    frob_rt = rt["frob_norm_sq"].astype(np.float64)              # (28, 512) from streamer
    ean_up = rt["ean_up_rms_sum"].astype(np.float64)             # (28, 512)
    ean_up_normed = rt["ean_up_normed_rms_sum"].astype(np.float64)
    ean_up_lat = rt["ean_up_lat_rms_sum"].astype(np.float64)
    ean_up_dom = rt["ean_up_domain"].astype(np.float64)          # (28, 90, 512)

    # Dead audit arrays (check exact keys)
    da_files = list(da.files)
    dead_count = da["dead_w2_count"].astype(np.float64) if "dead_w2_count" in da_files else None
    frob_w1_raw = da["frob_w1_raw_sq"].astype(np.float64) if "frob_w1_raw_sq" in da_files else None
    frob_w1_live = da["frob_w1_live_sq"].astype(np.float64) if "frob_w1_live_sq" in da_files else None
    frob_w2 = da["frob_w2_sq"].astype(np.float64) if "frob_w2_sq" in da_files else None

    if frob_w1_raw is not None and frob_w2 is not None:
        frob_raw_tot = frob_w1_raw + frob_w2
        frob_live_tot = frob_w1_live + frob_w2
    else:
        frob_raw_tot = frob_rt
        frob_live_tot = frob_rt

    # Split-half routing stability (fit vs within-fit holdout)
    fit_val_layer_spearman = [
        round(spearman_corr(pm_fit[l], pm_val[l]), 5) for l in range(N_MOE_LAYERS)
    ]

    # Importance signals
    imp_wynnd_raw = build_wynnd_v6_importance(raw_pm, frob_raw_tot, alpha=0.75)
    imp_wynnd_live = build_wynnd_v6_importance(raw_pm, frob_live_tot, alpha=0.75)
    imp_reap_up = ean_up / np.maximum(ean_up.sum(axis=1, keepdims=True), 1e-20)
    imp_reap_normed = ean_up_normed / np.maximum(ean_up_normed.sum(axis=1, keepdims=True), 1e-20)
    # Match scale per layer to mean(imp_wynnd_raw) so distortion magnitudes are easy to read
    layer_mean_w = imp_wynnd_raw.mean(axis=1, keepdims=True)
    imp_reap_up = imp_reap_up / np.maximum(imp_reap_up.mean(axis=1, keepdims=True), 1e-20) * layer_mean_w
    imp_reap_normed = imp_reap_normed / np.maximum(imp_reap_normed.mean(axis=1, keepdims=True), 1e-20) * layer_mean_w

    # Ergo-style multi-tier traffic (returns normalized (28,512) + tier shares)
    traffic_tw, tier_shares = build_tiered_traffic(
        dom_mass, domains, keep_mask=keep_mask,
        tier_preset="tiered-work",
        tool_mass=tool_mass, tool_weight=0.15,
        think_mass=think_mass, think_weight=0.05,
    )
    traffic_ah, _ = build_tiered_traffic(
        dom_mass, domains, keep_mask=keep_mask,
        tier_preset="agentic-heavy",
        tool_mass=tool_mass, tool_weight=0.20,
        think_mass=think_mass, think_weight=0.05,
    )
    # Scale-matched REAP domain-tiered variant (use ean_up_domain directly instead of raw routing mass)
    traffic_reap_tw, _ = build_tiered_traffic(
        ean_up_dom, domains, keep_mask=keep_mask,
        tier_preset="tiered-work",
        tool_mass=tool_mass, tool_weight=0.15,
        think_mass=think_mass, think_weight=0.05,
    )
    imp_tw = traffic_tw / np.maximum(traffic_tw.mean(axis=1, keepdims=True), 1e-20) * layer_mean_w
    imp_ah = traffic_ah / np.maximum(traffic_ah.mean(axis=1, keepdims=True), 1e-20) * layer_mean_w
    imp_reap_tw = traffic_reap_tw / np.maximum(traffic_reap_tw.mean(axis=1, keepdims=True), 1e-20) * layer_mean_w

    # Also build REAP-weighted ratio multiplier relative to prob_mass: ean_up_normed / prob_mass
    pm_norm = row_norm_probs(raw_pm)
    reap_normed_p = row_norm_probs(ean_up_normed)
    reap_up_p = row_norm_probs(ean_up)
    reap_ratio = reap_normed_p / np.maximum(pm_norm, 1e-12)
    frob_ratio = row_norm_probs(frob_raw_tot) / np.maximum(pm_norm * 0 + 1.0 / MOE_NUM_EXPERTS, 1e-12)

    # Layer-level routing & entropy diagnostics
    router_tokens = rt["router_tokens"].astype(np.float64)
    router_ent = rt["router_entropy_sum"].astype(np.float64) / np.maximum(router_tokens, 1.0)
    router_topk_ent = rt["router_topk_entropy_sum"].astype(np.float64) / np.maximum(router_tokens, 1.0)
    router_max_score = rt["router_max_score_sum"].astype(np.float64) / np.maximum(router_tokens, 1.0)
    router_neff = rt["router_neff_by_layer"].astype(np.float64)
    router_active = rt["router_active_experts_by_layer"].astype(np.int64)

    # Domain specialization: Jensen-Shannon / variance across normalized domain distributions
    dom_p = row_norm_probs(dom_mass)  # (28, 90, 512)
    keep_p = dom_p[:, keep_mask, :].mean(axis=1)
    cont_p = dom_p[:, ~keep_mask, :].mean(axis=1)
    dom_to_idx = {d: i for i, d in enumerate(domains)}
    t1_idxs = [dom_to_idx[d] for d in DOMAIN_TIERS["tier1_agentic_swe"] if d in dom_to_idx]
    t1_p = dom_p[:, t1_idxs, :].mean(axis=1) if t1_idxs else keep_p
    tool_p = row_norm_probs(tool_mass)
    think_p = row_norm_probs(think_mass)

    # Dead-pair vs traffic overlap (critical insight!)
    dead_overlap_summary: dict[str, Any] = {}
    per_layer_diagnostics: list[dict[str, Any]] = []
    for l_pos, l_idx in enumerate(MOE_LAYERS):
        pm_l = pm_norm[l_pos]
        p_t1 = t1_p[l_pos]
        p_c = cont_p[l_pos]
        # Domain L1 divergence between keep tier1 (agentic/SWE) and contrast domains
        tv_t1_contrast = 0.5 * float(np.abs(p_t1 - p_c).sum())
        tv_tool_contrast = 0.5 * float(np.abs(tool_p[l_pos] - p_c).sum())
        # Probability mass concentration
        top10_share = float(np.sort(pm_l)[-10:].sum())
        top50_share = float(np.sort(pm_l)[-50:].sum())
        entry: dict[str, Any] = {
            "layer": l_idx,
            "router_entropy_nats": round(float(router_ent[l_pos]), 4),
            "router_topk_entropy_nats": round(float(router_topk_ent[l_pos]), 4),
            "router_max_score_mean": round(float(router_max_score[l_pos]), 4),
            "neff_experts": round(float(router_neff[l_pos]), 2),
            "active_experts": int(router_active[l_pos]),
            "fit_val_prob_spearman": fit_val_layer_spearman[l_pos],
            "top10_prob_share": round(top10_share, 4),
            "top50_prob_share": round(top50_share, 4),
            "tv_agentic_vs_contrast": round(tv_t1_contrast, 4),
            "tv_tool_vs_contrast": round(tv_tool_contrast, 4),
            "spearman_pm_vs_reap_up": round(spearman_corr(pm_l, reap_up_p[l_pos]), 4),
            "spearman_pm_vs_reap_normed": round(spearman_corr(pm_l, reap_normed_p[l_pos]), 4),
            "spearman_wynnd_vs_reap_normed": round(spearman_corr(imp_wynnd_raw[l_pos], imp_reap_normed[l_pos]), 4),
            "spearman_wynnd_vs_tiered_work": round(spearman_corr(imp_wynnd_raw[l_pos], imp_tw[l_pos]), 4),
            "spearman_wynnd_vs_agentic_heavy": round(spearman_corr(imp_wynnd_raw[l_pos], imp_ah[l_pos]), 4),
            "spearman_pm_vs_frob": round(spearman_corr(pm_l, frob_raw_tot[l_pos]), 4),
        }
        if dead_count is not None:
            dc_l = dead_count[l_pos]
            w_dead_frac = float((pm_l * (dc_l / 4096.0)).sum())
            entry["dead_w2_mean_pct"] = round(float(dc_l.mean() / 4096.0 * 100.0), 3)
            entry["dead_w2_traffic_weighted_pct"] = round(w_dead_frac * 100.0, 3)
            entry["dead_w2_t1_weighted_pct"] = round(float((p_t1 * (dc_l / 4096.0)).sum() * 100.0), 3)
            entry["dead_w2_tool_weighted_pct"] = round(float((tool_p[l_pos] * (dc_l / 4096.0)).sum() * 100.0), 3)
            entry["spearman_pm_vs_dead_count"] = round(spearman_corr(pm_l, dc_l), 4)
        per_layer_diagnostics.append(entry)

    if dead_count is not None:
        # Global correlations & hot-vs-cold dead neuron breakdown
        dead_frac = dead_count / 4096.0
        # Within-layer prob_mass rank quintiles
        high_dead_mask = dead_count >= 1024  # >=25% dead
        extreme_dead_mask = dead_count >= 2048  # >=50% dead
        dead_overlap_summary = {
            "global_spearman_pm_vs_dead": round(spearman_corr(pm_norm, dead_count), 4),
            "global_pearson_pm_vs_dead": round(pearson_corr(pm_norm, dead_count), 4),
            "l03_spearman_pm_vs_dead": round(spearman_corr(pm_norm[0], dead_count[0]), 4),
            "l03_mean_dead_pct": round(float(dead_frac[0].mean() * 100.0), 3),
            "l03_traffic_weighted_dead_pct": round(float((pm_norm[0] * dead_frac[0]).sum() * 100.0), 3),
            "l03_tool_weighted_dead_pct": round(float((tool_p[0] * dead_frac[0]).sum() * 100.0), 3),
            "l03_t1_weighted_dead_pct": round(float((t1_p[0] * dead_frac[0]).sum() * 100.0), 3),
            "n_experts_ge25pct_dead": int(high_dead_mask.sum()),
            "n_experts_ge50pct_dead": int(extreme_dead_mask.sum()),
            "mean_rel_traffic_ge25pct_dead": round(float((pm_norm * MOE_NUM_EXPERTS)[high_dead_mask].mean()), 4) if high_dead_mask.any() else 0.0,
            "mean_rel_traffic_ge50pct_dead": round(float((pm_norm * MOE_NUM_EXPERTS)[extreme_dead_mask].mean()), 4) if extreme_dead_mask.any() else 0.0,
            "mean_rel_traffic_lt5pct_dead": round(float((pm_norm * MOE_NUM_EXPERTS)[dead_frac < 0.05].mean()), 4),
            "frob_raw_vs_live_rel_diff_max": round(float(np.max(np.abs(frob_raw_tot - frob_live_tot) / np.maximum(frob_raw_tot, 1e-20))), 6),
            "global_spearman_wynnd_raw_vs_live": round(spearman_corr(imp_wynnd_raw, imp_wynnd_live), 8),
        }

    # Global correlation summary across all 14,336 experts
    global_correlations = {
        "pm_vs_reap_up_spearman": round(spearman_corr(pm_norm, reap_up_p), 4),
        "pm_vs_reap_normed_spearman": round(spearman_corr(pm_norm, reap_normed_p), 4),
        "wynnd_v6_vs_reap_normed_spearman": round(spearman_corr(imp_wynnd_raw, imp_reap_normed), 4),
        "wynnd_v6_vs_reap_up_spearman": round(spearman_corr(imp_wynnd_raw, imp_reap_up), 4),
        "wynnd_v6_vs_tiered_work_spearman": round(spearman_corr(imp_wynnd_raw, imp_tw), 4),
        "wynnd_v6_vs_agentic_heavy_spearman": round(spearman_corr(imp_wynnd_raw, imp_ah), 4),
        "reap_normed_vs_reap_up_spearman": round(spearman_corr(imp_reap_normed, imp_reap_up), 4),
        "mean_layer_fit_val_prob_spearman": round(float(np.mean(fit_val_layer_spearman)), 4),
        "min_layer_fit_val_prob_spearman": round(float(np.min(fit_val_layer_spearman)), 4),
        "mean_layer_tv_agentic_vs_contrast": round(float(np.mean([r["tv_agentic_vs_contrast"] for r in per_layer_diagnostics])), 4),
        "mean_layer_tv_tool_vs_contrast": round(float(np.mean([r["tv_tool_vs_contrast"] for r in per_layer_diagnostics])), 4),
    }

    # Top domain/tool/think specialization check: top-20 tool specialists vs uniform
    tool_top20_share = [round(float(np.sort(tool_p[l])[-20:].sum()), 4) for l in range(N_MOE_LAYERS)]
    think_top20_share = [round(float(np.sort(think_p[l])[-20:].sum()), 4) for l in range(N_MOE_LAYERS)]

    # -----------------------------------------------------------------------
    # Run MCKP Comparisons at 17.43 GiB (1.66 bpw) and 17.8125 GiB (1.78-QAD iso)
    # -----------------------------------------------------------------------
    rates = (1.5, 2.0, 2.5, 3.0)
    pairs = build_rate_pairs(rates=rates, w1_le_w2=True)
    pair_arr = np.asarray(pairs, dtype=np.float32)
    pair_b = np.array([expert_trellis_bytes(k1, k2) for k1, k2 in pairs], dtype=np.int64)
    p_dist = build_pair_distortion(pairs, beta=2.0, w1_sens=1.0, w2_sens=1.25)

    floors = parse_layer_floors("3:1.75,37:1.75")
    l_min = np.zeros(N_MOE_LAYERS, dtype=np.int64)
    for li, mb in floors.items():
        l_min[MOE_LAYER_TO_POS[li]] = _layer_min_bytes_from_floor(mb, MOE_NUM_EXPERTS, include_overhead=False)

    # Evaluator importance matrices for cross-scoring
    eval_imps = {
        "wynnd_v6": imp_wynnd_raw,
        "reap_ean_up_normed": imp_reap_normed,
        "tiered_work": imp_tw,
        "agentic_heavy": imp_ah,
        "reap_tiered_work": imp_reap_tw,
    }
    eval_costs = {k: build_cost_tensor(v, p_dist) for k, v in eval_imps.items()}

    def score_assignment(chosen_idx: np.ndarray, baseline_costs: dict[str, float] | None = None) -> dict[str, Any]:
        w1 = pair_arr[chosen_idx, 0]
        w2 = pair_arr[chosen_idx, 1]
        exp_avg = 0.5 * (w1 + w2)
        trellis_b = compute_routed_bytes(w1, w2, include_overhead=False)
        tier_bpw = {
            tname: round(float((sh * exp_avg).sum(axis=1).mean()), 5)
            for tname, sh in tier_shares.items()
        }
        # Also raw prob_mass weighted mean bpw and REAP-normed weighted mean bpw
        tier_bpw["all_prob_mass"] = round(float((pm_norm * exp_avg).sum(axis=1).mean()), 5)
        tier_bpw["reap_normed_mass"] = round(float((reap_normed_p * exp_avg).sum(axis=1).mean()), 5)
        pair_counts = {
            f"{p[0]:.1f}/{p[1]:.1f}": int((chosen_idx == i).sum())
            for i, p in enumerate(pairs)
            if (chosen_idx == i).any()
        }
        proxy_cost: dict[str, float] = {}
        proxy_vs_base_pct: dict[str, float] = {}
        for k, cmat in eval_costs.items():
            val = float(cmat[np.arange(N_MOE_LAYERS)[:, None], np.arange(MOE_NUM_EXPERTS)[None, :], chosen_idx].sum())
            proxy_cost[k] = val
            if baseline_costs is not None:
                proxy_vs_base_pct[k] = round((val / baseline_costs[k] - 1.0) * 100.0, 4)
        out = {
            "trellis_gib": round(trellis_b / (1024.0 ** 3), 6),
            "mean_bpw": round(trellis_b / (TOTAL_ROUTED_PARAMS / 8.0), 6),
            "pair_counts": pair_counts,
            "tier_weighted_mean_bpw": tier_bpw,
            "layer_mean_bpw": [round(float(exp_avg[l].mean()), 5) for l in range(N_MOE_LAYERS)],
            "proxy_cost": proxy_cost,
        }
        if baseline_costs is not None:
            out["proxy_cost_vs_wynnd_v6_pct"] = proxy_vs_base_pct
        return out

    budgets = {
        "1p66_17p43gib": int(round(TP1_1P66_TRELLIS_GIB * (1024.0 ** 3))),
        "1p70_17p81gib_v5iso": int(WYNND_178_ROUTED_TRELLIS_BYTES),
    }

    # Build WynnD V5 1.78bpw-QAD uniform reference assignment (same pair table)
    v5_w1, v5_w2 = wynnd_qad_178_rates()
    pair_to_idx = {p: i for i, p in enumerate(pairs)}
    v5_chosen = np.zeros((N_MOE_LAYERS, MOE_NUM_EXPERTS), dtype=np.int32)
    for l in range(N_MOE_LAYERS):
        for e in range(MOE_NUM_EXPERTS):
            v5_chosen[l, e] = pair_to_idx[(float(v5_w1[l, e]), float(v5_w2[l, e]))]

    saved_allocs: dict[str, np.ndarray] = {"moe_layers": np.asarray(MOE_LAYERS, dtype=np.int32)}
    budget_results: dict[str, Any] = {}

    for bname, target_b in budgets.items():
        runs: list[tuple[str, str, int]] = [
            ("wynnd_v6", "wynnd_v6", 0),
            ("reap_ean_up_normed", "reap_ean_up_normed", 0),
            ("tiered_work", "tiered_work", 0),
            ("agentic_heavy", "agentic_heavy", 0),
            ("reap_tiered_work", "reap_tiered_work", 0),
            ("wynnd_v6_k3", "wynnd_v6", 3),
            ("tiered_work_k3", "tiered_work", 3),
            ("agentic_heavy_k3", "agentic_heavy", 3),
        ]
        raw_res: dict[str, Any] = {}
        base_costs: dict[str, float] | None = None
        summary_b: dict[str, Any] = {}
        for rname, key, k_cap in runs:
            cmat = eval_costs[key]
            if k_cap > 0:
                res = solve_mckp_menu_constrained(cmat, pair_b, target_b, k_cap, layer_min_bytes=l_min)
            else:
                res = solve_mckp_convex_hull(cmat, pair_b, target_b, layer_min_bytes=l_min)
            raw_res[rname] = res
            if rname == "wynnd_v6":
                base_costs = {}
                for ek, ec in eval_costs.items():
                    base_costs[ek] = float(
                        ec[np.arange(N_MOE_LAYERS)[:, None], np.arange(MOE_NUM_EXPERTS)[None, :], res.chosen].sum()
                    )
            sc = score_assignment(res.chosen, baseline_costs=base_costs)
            sc["method"] = res.method
            sc["lp_gap_rel"] = float(res.gap_rel)
            sc["floor_violations"] = res.floor_violations
            # Agreement vs wynnd_v6
            diff_bpw = 0.5 * (
                pair_arr[res.chosen, 0] + pair_arr[res.chosen, 1]
                - pair_arr[raw_res["wynnd_v6"].chosen, 0]
                - pair_arr[raw_res["wynnd_v6"].chosen, 1]
            )
            sc["diff_vs_wynnd_v6"] = {
                "frac_experts_changed": round(float((res.chosen != raw_res["wynnd_v6"].chosen).mean()), 4),
                "mean_abs_bpw_diff": round(float(np.abs(diff_bpw).mean()), 4),
                "max_abs_bpw_diff": round(float(np.abs(diff_bpw).max()), 4),
            }
            summary_b[rname] = sc
            saved_allocs[f"{bname}__{rname}__avg_bpw"] = 0.5 * (pair_arr[res.chosen, 0] + pair_arr[res.chosen, 1])

        if bname == "1p70_17p81gib_v5iso":
            v5_sc = score_assignment(v5_chosen, baseline_costs=base_costs)
            v5_sc["method"] = "wynnd_v5_178_uniform_ref"
            summary_b["wynnd_v5_178_ref"] = v5_sc
            saved_allocs["v5_178_ref__avg_bpw"] = 0.5 * (v5_w1 + v5_w2)

        budget_results[bname] = summary_b

    # Save top-level JSON & NPZ
    out_obj: dict[str, Any] = {
        "routes_path": str(args.routes),
        "dead_audit_path": str(args.dead_audit),
        "n_moe_layers": N_MOE_LAYERS,
        "n_experts_total": N_MOE_LAYERS * MOE_NUM_EXPERTS,
        "n_domains": len(domains),
        "n_keep_domains": int(keep_mask.sum()),
        "n_contrast_domains": int((~keep_mask).sum()),
        "total_tokens_profiled": int(rt["tokens"].sum()),
        "span_tokens": {span_names[i]: int(span_tokens[i]) for i in range(len(span_names))},
        "global_correlations": global_correlations,
        "dead_overlap_summary": dead_overlap_summary,
        "tool_top20_share_mean": round(float(np.mean(tool_top20_share)), 4),
        "think_top20_share_mean": round(float(np.mean(think_top20_share)), 4),
        "tool_top20_share_by_layer": tool_top20_share,
        "think_top20_share_by_layer": think_top20_share,
        "budgets": budget_results,
        "per_layer_diagnostics": per_layer_diagnostics,
    }
    json_p = out_dir / "allocation_comparison.json"
    json_p.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")

    saved_allocs["pm_norm"] = pm_norm.astype(np.float32)
    saved_allocs["reap_normed_p"] = reap_normed_p.astype(np.float32)
    saved_allocs["imp_wynnd_v6"] = imp_wynnd_raw.astype(np.float32)
    saved_allocs["imp_tiered_work"] = imp_tw.astype(np.float32)
    saved_allocs["imp_agentic_heavy"] = imp_ah.astype(np.float32)
    saved_allocs["router_neff"] = router_neff.astype(np.float32)
    saved_allocs["router_entropy"] = router_ent.astype(np.float32)
    if dead_count is not None:
        saved_allocs["dead_w2_count"] = dead_count.astype(np.int32)
    np.savez_compressed(out_dir / "live_allocations.npz", **saved_allocs)

    # Print crisp console summary
    print(f"Wrote {json_p}")
    print("\n=== Global Correlations ===")
    print(json.dumps(global_correlations, indent=2))
    print("\n=== Dead-Pair Overlap Summary ===")
    print(json.dumps(dead_overlap_summary, indent=2))
    for bname, bres in budget_results.items():
        print(f"\n=== Budget: {bname} ===")
        for rname, sc in bres.items():
            tw = sc["tier_weighted_mean_bpw"]
            pc = sc.get("proxy_cost_vs_wynnd_v6_pct", {})
            df = sc.get("diff_vs_wynnd_v6", {})
            print(
                f"  {rname:22s} | bpw={sc['mean_bpw']:.4f} | "
                f"T1={tw.get('tier1_agentic_swe', 0):.3f} T4={tw.get('tier4_protected_langs', 0):.3f} "
                f"C={tw.get('tier5_contrast', 0):.3f} Tool={tw.get('tool_spans', 0):.3f} | "
                f"dW={pc.get('wynnd_v6', 0):+.2f}% dR={pc.get('reap_ean_up_normed', 0):+.2f}% "
                f"dTW={pc.get('tiered_work', 0):+.2f}% dAH={pc.get('agentic_heavy', 0):+.2f}% | "
                f"chg={df.get('frac_experts_changed', 0)*100:.1f}%"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
