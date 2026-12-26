#!/usr/bin/env python3
"""Exp E (Track 5): Fit empirical (w1_sens, w2_sens, beta) from measured
L03/L20/L37 EXL3 mul1 Exp A MSEs, then re-solve global MCKP on live
`routes_nano_live.npz` at 17.43 GiB (1.66 bpw) comparing `--w1-le-w2` vs
unconstrained (`w1 > w2` unlocked) for:
  - wynnd-v6 (unconstrained & k=3 bucketed grouped_mm)
  - tiered-work (unconstrained & k=3 bucketed grouped_mm)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

LAB_ROOT = Path.cwd()
TRACK1_DIR = LAB_ROOT / "runs" / "nemochonk-nano" / "track1_routing_mckp"
TRACK4_DIR = LAB_ROOT / "runs" / "nemochonk-nano" / "track4_live_routing"
OUT_DIR = LAB_ROOT / "runs" / "nemochonk-nano" / "track5_v7_ablations"

if str(TRACK1_DIR) not in sys.path:
    sys.path.insert(0, str(TRACK1_DIR))

import allocate_nano_mckp as mckp  # noqa: E402
from nano_arch import (  # noqa: E402
    EXPERT_OVERHEAD_BYTES,
    MOE_LAYER_TO_POS,
    MOE_NUM_EXPERTS,
    N_MOE_LAYERS,
    TP1_1P66_TRELLIS_GIB,
    build_rate_pairs,
    expert_trellis_bytes,
)

PAIRS_7 = [(1.5, 1.5), (1.5, 2.0), (2.0, 1.5), (2.0, 2.0), (2.5, 1.5), (2.0, 2.5), (2.5, 2.0)]


def fit_distortion_params(
    pairs: list[tuple[float, float]],
    mses: np.ndarray,
    fixed_beta: float | None = None,
) -> dict[str, Any]:
    """Fit D(k1, k2) = w1 * 2^(-beta*k1) + w2 * 2^(-beta*k2) via weighted/log-safe OLS."""
    k1 = np.array([p[0] for p in pairs], dtype=np.float64)
    k2 = np.array([p[1] for p in pairs], dtype=np.float64)
    y = np.asarray(mses, dtype=np.float64)
    assert y.shape == (len(pairs),) and np.all(y > 0)

    def solve_for_beta(beta: float) -> tuple[float, float, float, float, np.ndarray]:
        X = np.stack([2.0 ** (-beta * k1), 2.0 ** (-beta * k2)], axis=1)
        # Solve relative-error OLS: minimize sum ((X@c - y)/y)^2 so all bitrates get balanced weight!
        Xw = X / y[:, None]
        yw = np.ones_like(y)
        c, _, _, _ = np.linalg.lstsq(Xw, yw, rcond=None)
        c = np.maximum(c, 1e-12)
        pred = X @ c
        rel_err = (pred - y) / y
        rss_rel = float(np.sum(rel_err ** 2))
        log_r2 = 1.0 - float(np.sum((np.log(pred) - np.log(y)) ** 2)) / max(float(np.sum((np.log(y) - np.mean(np.log(y))) ** 2)), 1e-30)
        return float(c[0]), float(c[1]), rss_rel, log_r2, pred

    if fixed_beta is not None:
        w1, w2, rss_rel, log_r2, pred = solve_for_beta(fixed_beta)
        best_beta = fixed_beta
    else:
        best = None
        for b in np.linspace(0.8, 3.2, 241):
            w1, w2, rss_rel, log_r2, pred = solve_for_beta(float(b))
            if best is None or rss_rel < best[0]:
                best = (rss_rel, float(b), w1, w2, log_r2, pred)
        rss_rel, best_beta, w1, w2, log_r2, pred = best

    return {
        "beta": round(best_beta, 4),
        "w1_sens_raw": w1,
        "w2_sens_raw": w2,
        "w1_sens": 1.0,
        "w2_sens_over_w1": w2 / max(w1, 1e-30),
        "rss_rel": rss_rel,
        "log_r2": log_r2,
        "rmse_rel_pct": float(100.0 * np.sqrt(rss_rel / len(pairs))),
        "measured": [float(v) for v in y],
        "predicted": [float(v) for v in pred],
    }


def extract_pair_stats(rows: list[dict], layer: int | str, field: str, agg: str = "mean") -> np.ndarray:
    vals = []
    for k1, k2 in PAIRS_7:
        sub = [
            r[field] for r in rows
            if r["exp_group"] == "ExpA_asymmetry"
            and (r["K1"], r["K2"]) == (k1, k2)
            and (layer == "ALL" or r["layer"] == layer)
        ]
        assert len(sub) > 0, f"No rows for {(layer, k1, k2, field)}"
        vals.append(float(np.mean(sub) if agg == "mean" else np.median(sub)))
    return np.asarray(vals, dtype=np.float64)


def run_mckp_case(
    rt: dict[str, Any],
    objective: str,
    w1_sens: float,
    w2_sens: float,
    beta: float,
    w1_le_w2: bool,
    max_pairs_per_layer: int,
    layer_floors_str: str = "3:1.75,37:1.75",
    rates: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0),
) -> dict[str, Any]:
    pairs = build_rate_pairs(rates=rates, w1_le_w2=w1_le_w2)
    pair_b = np.array([expert_trellis_bytes(k1, k2) for k1, k2 in pairs], dtype=np.int64)
    p_dist = mckp.build_pair_distortion(pairs, beta=beta, w1_sens=w1_sens, w2_sens=w2_sens)

    doms = [str(x) for x in rt["domains"]]
    keep_mask = rt.get("keep")
    dom_mass = rt["mass"].sum(axis=2)
    frob = rt.get("frob_norm_sq", np.ones((N_MOE_LAYERS, MOE_NUM_EXPERTS), dtype=np.float64))

    tier_shares = None
    if objective == "wynnd-v6":
        imp = mckp.build_wynnd_v6_importance(dom_mass.sum(axis=1), frob, alpha=0.75)
    elif objective == "tiered-work":
        tool_m = rt["tool_mass"].sum(axis=1) if "tool_mass" in rt else None
        think_m = rt["think_mass"].sum(axis=1) if "think_mass" in rt else None
        imp, tier_shares = mckp.build_tiered_traffic(
            dom_mass, doms, keep_mask=keep_mask, tier_preset="tiered-work",
            tool_mass=tool_m, tool_weight=0.15, think_mass=think_m, think_weight=0.05,
        )
    else:
        raise ValueError(objective)

    cost = mckp.build_cost_tensor(imp, p_dist)
    target_bytes = int(round(TP1_1P66_TRELLIS_GIB * (1024.0 ** 3)))
    floors = mckp.parse_layer_floors(layer_floors_str)
    l_min = np.zeros(N_MOE_LAYERS, dtype=np.int64)
    for l_idx, min_bpw in floors.items():
        l_min[MOE_LAYER_TO_POS[l_idx]] = mckp._layer_min_bytes_from_floor(min_bpw, MOE_NUM_EXPERTS, include_overhead=False)

    if max_pairs_per_layer > 0:
        res = mckp.solve_mckp_menu_constrained(cost, pair_b, target_bytes, max_pairs_per_layer, layer_min_bytes=l_min)
    else:
        res = mckp.solve_mckp_convex_hull(cost, pair_b, target_bytes, layer_min_bytes=l_min)

    summary = mckp.summarize_allocation(res, pairs, tier_shares=tier_shares)
    pair_arr = np.asarray(pairs, dtype=np.float32)
    w1_c = pair_arr[res.chosen, 0]
    w2_c = pair_arr[res.chosen, 1]
    summary["n_w1_gt_w2"] = int((w1_c > w2_c + 1e-6).sum())
    summary["n_w1_eq_w2"] = int((np.abs(w1_c - w2_c) <= 1e-6).sum())
    summary["n_w1_lt_w2"] = int((w1_c < w2_c - 1e-6).sum())
    summary["mean_w1_global"] = float(w1_c.mean())
    summary["mean_w2_global"] = float(w2_c.mean())
    return summary


def main() -> int:
    ab_path = OUT_DIR / "v7_ablations_results.json"
    ab = json.loads(ab_path.read_text(encoding="utf-8"))
    rows = ab["rows"]

    fits: dict[str, Any] = {}
    for metric in ("ref_full_rel_mse", "ref_latent_up_rel_mse"):
        fits[metric] = {}
        for lscope in ("ALL", 3, 20, 37):
            key = f"L{lscope:02d}" if isinstance(lscope, int) else lscope
            ym = extract_pair_stats(rows, lscope, metric, agg="mean")
            yd = extract_pair_stats(rows, lscope, metric, agg="median")
            fits[metric][key] = {
                "mean_fixed_beta2": fit_distortion_params(PAIRS_7, ym, fixed_beta=2.0),
                "mean_free_beta": fit_distortion_params(PAIRS_7, ym, fixed_beta=None),
                "median_fixed_beta2": fit_distortion_params(PAIRS_7, yd, fixed_beta=2.0),
                "median_free_beta": fit_distortion_params(PAIRS_7, yd, fixed_beta=None),
            }

    print("=== EMPIRICAL (w1_sens, w2_sens, beta) FITS ON EXP A (7 PAIRS) ===", flush=True)
    for metric in ("ref_full_rel_mse", "ref_latent_up_rel_mse"):
        print(f"\nMetric: {metric}", flush=True)
        for key in ("ALL", "L03", "L20", "L37"):
            fb = fits[metric][key]["mean_fixed_beta2"]
            fr = fits[metric][key]["mean_free_beta"]
            print(
                f"  {key:3s} | fixed b=2.0: w2/w1={fb['w2_sens_over_w1']:.3f} (rmse={fb['rmse_rel_pct']:.1f}%, logR2={fb['log_r2']:.4f}) "
                f"| free b={fr['beta']:.2f}: w2/w1={fr['w2_sens_over_w1']:.3f} (rmse={fr['rmse_rel_pct']:.1f}%, logR2={fr['log_r2']:.4f})",
                flush=True,
            )

    rt = mckp.load_routes_npz(TRACK4_DIR / "routes_nano_live.npz")
    mckp_runs: list[dict[str, Any]] = []
    # Run MCKP using BOTH pooled ref_full (free beta) and pooled ref_lat (free beta), plus fixed beta=2.0 check
    fit_specs = [
        ("ref_full_free_beta", fits["ref_full_rel_mse"]["ALL"]["mean_free_beta"]),
        ("ref_lat_free_beta", fits["ref_latent_up_rel_mse"]["ALL"]["mean_free_beta"]),
        ("ref_full_beta2", fits["ref_full_rel_mse"]["ALL"]["mean_fixed_beta2"]),
        ("ref_lat_beta2", fits["ref_latent_up_rel_mse"]["ALL"]["mean_fixed_beta2"]),
    ]

    for fname, fp in fit_specs:
        w1s = 1.0
        w2s = fp["w2_sens_over_w1"]
        beta = fp["beta"]
        for obj in ("wynnd-v6", "tiered-work"):
            for k_cap in (0, 3):
                r_locked = run_mckp_case(rt, obj, w1s, w2s, beta, w1_le_w2=True, max_pairs_per_layer=k_cap)
                r_free = run_mckp_case(rt, obj, w1s, w2s, beta, w1_le_w2=False, max_pairs_per_layer=k_cap)
                cost_red_pct = 100.0 * (r_locked["total_cost"] - r_free["total_cost"]) / max(r_locked["total_cost"], 1e-30)
                rec = {
                    "fit_name": fname,
                    "beta": beta,
                    "w1_sens": w1s,
                    "w2_sens": round(w2s, 4),
                    "objective": obj,
                    "max_pairs_per_layer": k_cap,
                    "cost_reduction_unlocking_w1_gt_w2_pct": round(cost_red_pct, 4),
                    "w1_le_w2": {k: v for k, v in r_locked.items() if k != "per_layer"},
                    "unconstrained": {k: v for k, v in r_free.items() if k != "per_layer"},
                    "w1_le_w2_per_layer": r_locked["per_layer"],
                    "unconstrained_per_layer": r_free["per_layer"],
                }
                mckp_runs.append(rec)
                print(
                    f"  [{fname:18s}] {obj:11s} k={k_cap} | b={beta:.2f} w2/w1={w2s:.3f} | "
                    f"cost_red={cost_red_pct:+.3f}% | "
                    f"free w1>w2={r_free['n_w1_gt_w2']:5d} w1=w2={r_free['n_w1_eq_w2']:5d} w1<w2={r_free['n_w1_lt_w2']:5d} | "
                    f"mean_w1/w2={r_free['mean_w1_global']:.3f}/{r_free['mean_w2_global']:.3f} | "
                    f"pairs={r_free['pair_counts']}",
                    flush=True,
                )

    out_obj = {
        "pairs_7": [list(p) for p in PAIRS_7],
        "target_trellis_gib": TP1_1P66_TRELLIS_GIB,
        "target_bpw": 1.66,
        "layer_floors": "3:1.75,37:1.75",
        "rates": [1.5, 2.0, 2.5, 3.0],
        "empirical_fits": fits,
        "mckp_comparisons": mckp_runs,
    }
    out_p = OUT_DIR / "v7_empirical_mckp.json"
    out_p.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
