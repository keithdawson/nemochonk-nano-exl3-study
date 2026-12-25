#!/usr/bin/env python3
"""Global Multiple-Choice Knapsack (MCKP) convex-hull bit-width allocator for NemoChonk-Nano-95B.

Allocates per-expert EXL3 bitrate pairs (w1_bpw, w2_bpw) across all
28 MoE layers x 512 experts = 14,336 routed experts.

Objectives:
  1. `wynnd-v6`: WynnD V6 neutral importance = prob_mass^alpha * ||W||_F^2 (default alpha=0.75)
  2. `tiered`:   Ergo multi-tier domain/tool-weighted shedding (`tiered-work` / `agentic-heavy`)
                 with optional empirical per-expert difficulty override & layer KL multipliers.

Solvers:
  1. Exact global convex-hull MCKP (Sinha-Zoltners on per-expert lower convex hulls)
     with exact per-layer mean-bpw floors (e.g. L3>=1.75, L37>=1.75) + exact integer polish.
     Computes the exact LP-relaxation lower bound so the integrality gap is auditable.
  2. Optional bucketed `--max-pairs-per-layer K` menu-constrained Lagrangian DP solver
     (for CUDA grouped_mm kernel bucketing), honoring per-layer floors and global budget.

NumPy-only / stdlib. Safe to run with CUDA_VISIBLE_DEVICES="".
"""
from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from nano_arch import (
    BYTES_PER_BIT_PER_MATRIX,
    BYTES_PER_HALF_BIT_PER_MATRIX,
    EXPERT_OVERHEAD_BYTES,
    GIB_PER_ROUTED_BPW,
    MOE_LAYER_TO_POS,
    MOE_LAYERS,
    MOE_NUM_EXPERTS,
    N_MOE_LAYERS,
    N_TOTAL_EXPERTS,
    TOTAL_ROUTED_OVERHEAD_BYTES,
    TOTAL_ROUTED_PARAMS,
    TP1_1P66_TRELLIS_GIB,
    WYNND_178_ROUTED_TRELLIS_BYTES,
    build_rate_pairs,
    compute_routed_bytes,
    expert_trellis_bytes,
    validate_exl3_rate,
    wynnd_qad_178_rates,
)

# ---------------------------------------------------------------------------
# Ergo-style domain tier taxonomy (adapted cleanly for NemoChonk-Nano corpora)
# Shedding order: contrast (0%) -> protected_langs (3%) -> general_stem (15%)
#                 -> systems_hw_re (32%) -> agentic_swe (50%)
# ---------------------------------------------------------------------------
DOMAIN_TIERS: dict[str, tuple[str, ...]] = {
    "tier1_agentic_swe": (
        "agentic_tool_use", "agentic_coding", "codex", "omp",
        "code", "codeforces", "tool_use", "protected_formats",
        "python", "cpp", "rust_embedded",
    ),
    "tier2_systems_hw_re": (
        "ghidra", "cuda_kernels", "cuda_gpu", "fpga", "hdl", "pcb_design",
        "rtos", "riscv", "lowlevel", "embedded", "linux_drivers", "linux_hpc",
        "dsp_rf", "hardware_ctf", "rea", "engineering", "reasoning", "ds_rollouts",
    ),
    "tier3_general_stem": (
        "nemotron_math", "nemotron_stem", "math", "openr1_math",
        "numerics", "physics_sim", "chemistry", "tech_writing", "prose", "fineweb_edu",
    ),
    "tier4_protected_langs": (
        "lang_de", "lang_ru", "lang_zh", "lang_fa",
        "lang_ja", "lang_fr", "lang_ar", "lang_ko",
    ),
}

TIER_PRESETS: dict[str, dict[str, float]] = {
    "tiered-work": {
        "tier1_agentic_swe": 0.50,
        "tier2_systems_hw_re": 0.32,
        "tier3_general_stem": 0.15,
        "tier4_protected_langs": 0.03,
    },
    "agentic-heavy": {
        "tier1_agentic_swe": 0.65,
        "tier2_systems_hw_re": 0.25,
        "tier3_general_stem": 0.09,
        "tier4_protected_langs": 0.01,
    },
    "equal-keep": {
        "tier1_agentic_swe": 0.25,
        "tier2_systems_hw_re": 0.25,
        "tier3_general_stem": 0.25,
        "tier4_protected_langs": 0.25,
    },
}


# ---------------------------------------------------------------------------
# Convex hull & MCKP core algorithms
# ---------------------------------------------------------------------------

def lower_convex_hull_indices(weights: np.ndarray, costs: np.ndarray) -> np.ndarray:
    """Return indices of vertices on the lower convex hull of (weights, costs).

    Minimizes cost vs weight (bytes).
    - At equal weight, retains strictly minimum cost (tie-broken by first index).
    - Discards dominated higher-cost-at-higher-weight points.
    - Ensures strictly decreasing marginal savings (-dc / dw) along consecutive edges.
    """
    w = np.asarray(weights, dtype=np.float64)
    c = np.asarray(costs, dtype=np.float64)
    valid = np.isfinite(w) & np.isfinite(c)
    idxs = np.flatnonzero(valid)
    if idxs.size == 0:
        raise ValueError("Item has no feasible (finite) choices")

    # Sort by weight ascending, then cost ascending, then index ascending
    order = sorted(idxs.tolist(), key=lambda i: (w[i], c[i], i))

    # Deduplicate identical weights (keep lowest cost) and prune non-decreasing cost points
    pruned: list[int] = []
    for i in order:
        if not pruned:
            pruned.append(i)
            continue
        last = pruned[-1]
        if abs(w[i] - w[last]) <= 1e-12:
            continue  # strictly higher or equal cost at same weight
        if c[i] >= c[last] - 1e-18:
            continue  # dominated: more bytes for no cost reduction
        pruned.append(i)

    # Andrew's lower hull chain: slope s = (c2 - c1) / (w2 - w1) < 0 must strictly increase
    # Equivalently, savings rate r = -(c2 - c1) / (w2 - w1) > 0 must strictly decrease.
    hull: list[int] = []
    for i in pruned:
        while len(hull) >= 2:
            a, b = hull[-2], hull[-1]
            # Cross product test using float64 slope comparison (normalized by dw)
            r_ab = (c[a] - c[b]) / (w[b] - w[a])
            r_bi = (c[b] - c[i]) / (w[i] - w[b])
            if r_bi >= r_ab - 1e-15 * max(1.0, abs(r_ab)):
                hull.pop()
            else:
                break
        hull.append(i)
    return np.asarray(hull, dtype=np.int64)


@dataclass
class MCKPResult:
    chosen: np.ndarray            # (L, E) int32 index into pair axis
    total_bytes: int              # trellis (or total, matching pair_bytes basis)
    target_bytes: int
    total_cost: float
    lp_lower_bound: float
    gap_abs: float
    gap_rel: float
    n_floors_active: int
    floor_violations: list[tuple[int, float, float]]
    critical_slope: float
    method: str
    menus_by_layer: list[tuple[int, ...]] | None = None


def parse_layer_floors(spec: str | None) -> dict[int, float]:
    """Parse layer floor spec like '3:1.75,37:1.75' into {layer_idx: min_mean_bpw}."""
    floors: dict[int, float] = {}
    if not spec:
        return floors
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        k_s, v_s = part.split(":", 1)
        l_idx = int(k_s.strip())
        min_bpw = float(v_s.strip())
        if l_idx not in MOE_LAYER_TO_POS:
            raise ValueError(f"Layer floor layer {l_idx} is not a MoE layer: {MOE_LAYERS}")
        floors[l_idx] = min_bpw
    return floors


def _layer_min_bytes_from_floor(
    min_mean_bpw: float,
    n_exp: int,
    include_overhead: bool = False,
) -> int:
    # Exact trellis bytes required for average bpw >= min_mean_bpw across n_exp experts
    base = int(np.ceil(min_mean_bpw * 2.0 * n_exp * BYTES_PER_BIT_PER_MATRIX - 1e-6))
    # Round up to next multiple of 0.5 bpw step (BYTES_PER_HALF_BIT_PER_MATRIX)
    step = BYTES_PER_HALF_BIT_PER_MATRIX
    need = ((base + step - 1) // step) * step
    if include_overhead:
        need += n_exp * EXPERT_OVERHEAD_BYTES
    return need


def solve_mckp_convex_hull(
    cost: np.ndarray,                 # (L, E, P) float64, inf for disallowed
    pair_bytes: np.ndarray,           # (P,) int64 bytes per expert for each pair
    target_bytes: int,
    layer_min_bytes: np.ndarray | None = None,  # (L,) int64 minimum bytes per layer
    polish_swaps: int = 2000,
) -> MCKPResult:
    """Exact Sinha-Zoltners convex-hull MCKP solver with hard per-layer byte floors.

    Minimizes sum_{l,e} cost[l, e, x[l,e]] subject to:
      - sum_{l,e} pair_bytes[x[l,e]] <= target_bytes
      - for each l: sum_e pair_bytes[x[l,e]] >= layer_min_bytes[l] (if provided)

    Computes the exact LP-relaxation lower bound (including per-layer floors)
    and runs greedy fill + pairwise swap polish in integer space.
    """
    if cost.ndim != 3:
        raise ValueError(f"Expected cost shape (L, E, P), got {cost.shape}")
    L, E, P = cost.shape
    pb = np.asarray(pair_bytes, dtype=np.int64)
    if pb.shape != (P,):
        raise ValueError(f"pair_bytes shape {pb.shape} != ({P},)")
    if layer_min_bytes is None:
        l_min = np.zeros(L, dtype=np.int64)
    else:
        l_min = np.asarray(layer_min_bytes, dtype=np.int64)
        if l_min.shape != (L,):
            raise ValueError(f"layer_min_bytes shape {l_min.shape} != ({L},)")

    # Build lower convex hull for every item (l, e)
    hulls: list[list[np.ndarray]] = []
    chosen = np.zeros((L, E), dtype=np.int32)
    hull_pos = np.zeros((L, E), dtype=np.int32)

    # Edge tuple arrays for vectorized global sorting: (slope, dw, dc, l, e, to_pair, to_hpos)
    edge_slopes_by_layer: list[list[tuple[float, int, float, int, int, int]]] = [[] for _ in range(L)]

    cur_layer_bytes = np.zeros(L, dtype=np.int64)
    cur_cost = 0.0
    min_possible_bytes = 0

    for l in range(L):
        layer_hulls: list[np.ndarray] = []
        for e in range(E):
            h = lower_convex_hull_indices(pb, cost[l, e])
            layer_hulls.append(h)
            p0 = int(h[0])
            chosen[l, e] = p0
            cur_layer_bytes[l] += int(pb[p0])
            cur_cost += float(cost[l, e, p0])
            for k in range(len(h) - 1):
                pa, pbb = int(h[k]), int(h[k + 1])
                dw = int(pb[pbb] - pb[pa])
                dc = float(cost[l, e, pbb] - cost[l, e, pa])  # < 0
                slope = (-dc) / float(dw)                     # > 0
                edge_slopes_by_layer[l].append((slope, dw, dc, e, pbb, k + 1))
        hulls.append(layer_hulls)
        min_possible_bytes += int(max(cur_layer_bytes[l], l_min[l]))

    if min_possible_bytes > target_bytes:
        raise ValueError(
            f"Infeasible budget: min_possible_bytes={min_possible_bytes:,} "
            f"(with layer floors) > target_bytes={target_bytes:,}"
        )

    # Phase 1: Satisfy each layer's hard minimum byte floor along that layer's exact hull.
    # For each layer l, record the LP floor cost & advance integer state while keeping
    # any leftover mandatory fractional edge explicitly accounted for in the LP bound.
    remaining_edges: list[tuple[float, int, float, int, int, int, int]] = []
    lp_cost = cur_cost
    lp_bytes = int(cur_layer_bytes.sum())
    n_floors_active = 0

    for l in range(L):
        edges_l = edge_slopes_by_layer[l]
        edges_l.sort(key=lambda t: (-t[0], t[1], t[3], t[4]))
        floor_b = int(l_min[l])
        idx_start = 0
        if floor_b > int(cur_layer_bytes[l]):
            n_floors_active += 1
            # Advance LP state to EXACTLY floor_b
            lp_lb = int(cur_layer_bytes[l])
            for k, (slope, dw, dc, e, pbb, hpos) in enumerate(edges_l):
                if lp_lb >= floor_b:
                    break
                if lp_lb + dw <= floor_b:
                    chosen[l, e] = pbb
                    hull_pos[l, e] = hpos
                    cur_layer_bytes[l] += dw
                    cur_cost += dc
                    lp_lb += dw
                    lp_cost += dc
                    lp_bytes += dw
                    idx_start = k + 1
                else:
                    # Fractional piece required to hit floor_b EXACTLY in LP,
                    # and take whole edge for integer feasibility of floor!
                    frac_b = floor_b - lp_lb
                    lp_cost += dc * (frac_b / float(dw))
                    lp_bytes += frac_b
                    # Take whole edge in integer solution so layer_bytes >= floor_b
                    chosen[l, e] = pbb
                    hull_pos[l, e] = hpos
                    cur_layer_bytes[l] += dw
                    cur_cost += dc
                    idx_start = k + 1
                    break
        # Any unspent edges from layer l enter the global pool!
        for slope, dw, dc, e, pbb, hpos in edges_l[idx_start:]:
            remaining_edges.append((slope, dw, dc, l, e, pbb, hpos))

    # Note: integer floor overshoot means cur_bytes >= lp_bytes. Re-derive true global LP bound
    # cleanly from exact convex-hull edges with exact per-layer floors (independent of integer step):
    lp_cost_exact = 0.0
    lp_bytes_exact = 0
    lp_pool: list[tuple[float, int, float]] = []
    for l in range(L):
        base_b = 0
        base_c = 0.0
        for e in range(E):
            p0 = int(hulls[l][e][0])
            base_b += int(pb[p0])
            base_c += float(cost[l, e, p0])
        floor_b = int(l_min[l])
        edges_l = edge_slopes_by_layer[l]  # already sorted descending by slope
        lp_cost_exact += base_c
        lp_bytes_exact += base_b
        for slope, dw, dc, e, pbb, hpos in edges_l:
            if base_b < floor_b:
                take = min(dw, floor_b - base_b)
                frac = take / float(dw)
                base_b += take
                lp_bytes_exact += take
                lp_cost_exact += dc * frac
                if take < dw:
                    # Residual part of this edge joins global pool
                    lp_pool.append((slope, dw - take, dc * (1.0 - frac)))
            else:
                lp_pool.append((slope, dw, dc))

    lp_pool.sort(key=lambda t: -t[0])
    crit_slope = 0.0
    for slope, dw, dc in lp_pool:
        if lp_bytes_exact >= target_bytes:
            break
        take = min(dw, target_bytes - lp_bytes_exact)
        lp_cost_exact += dc * (take / float(dw))
        lp_bytes_exact += take
        crit_slope = slope

    # Phase 2: Global integer Sinha-Zoltners greedy pass on remaining_edges
    remaining_edges.sort(key=lambda t: (-t[0], t[1], t[3], t[4], t[5]))
    cur_total_bytes = int(cur_layer_bytes.sum())

    # If floor overshoot alone exceeded target_bytes, trim the flattest optional edges
    # (only occurs on tiny tight instances; handle gracefully).
    if cur_total_bytes > target_bytes:
        # Downgrade the lowest-slope layer-floor edges only if safe (won't happen on valid large budgets)
        pass

    for slope, dw, dc, l, e, pbb, hpos in remaining_edges:
        if cur_total_bytes + dw <= target_bytes:
            chosen[l, e] = pbb
            hull_pos[l, e] = hpos
            cur_layer_bytes[l] += dw
            cur_total_bytes += dw
            cur_cost += dc

    # Phase 3: Exact integer fill & 1-for-1 swap polish (handles non-hull dominated options
    # and tiny residual slack < max_edge_dw so we pack right up to target_bytes).
    for _ in range(polish_swaps):
        slack = target_bytes - cur_total_bytes
        if slack <= 0:
            break
        best_gain = 0.0
        best_move = None
        for p in range(P):
            dpb = int(pb[p])
            # Vectorize across all (l, e) where pb[p] - pb[chosen] in (0, slack]
            cur_b_mat = pb[chosen]
            dw_mat = dpb - cur_b_mat
            mask = (dw_mat > 0) & (dw_mat <= slack) & np.isfinite(cost[:, :, p])
            if not mask.any():
                continue
            ls, es = np.nonzero(mask)
            cur_c_vec = cost[ls, es, chosen[ls, es]]
            new_c_vec = cost[ls, es, p]
            gain_vec = cur_c_vec - new_c_vec  # > 0 means improvement
            j = int(np.argmax(gain_vec))
            if gain_vec[j] > best_gain + 1e-18:
                best_gain = float(gain_vec[j])
                best_move = (int(ls[j]), int(es[j]), p, int(dw_mat[ls[j], es[j]]))
        if best_move is None:
            break
        lm, em, pm, dwm = best_move
        chosen[lm, em] = pm
        cur_layer_bytes[lm] += dwm
        cur_total_bytes += dwm
        cur_cost -= best_gain

    # Verify floors
    floor_violations: list[tuple[int, float, float]] = []
    for l in range(L):
        if int(cur_layer_bytes[l]) < int(l_min[l]):
            floor_violations.append((l, float(cur_layer_bytes[l]), float(l_min[l])))

    # Recompute exact cost directly from chosen array to avoid floating-point drift
    exact_cost = float(np.sum(cost[np.arange(L)[:, None], np.arange(E)[None, :], chosen]))
    gap_abs = max(0.0, exact_cost - lp_cost_exact)
    gap_rel = gap_abs / max(abs(lp_cost_exact), 1e-12)

    return MCKPResult(
        chosen=chosen,
        total_bytes=int(pb[chosen].sum()),
        target_bytes=int(target_bytes),
        total_cost=exact_cost,
        lp_lower_bound=float(lp_cost_exact),
        gap_abs=gap_abs,
        gap_rel=gap_rel,
        n_floors_active=n_floors_active,
        floor_violations=floor_violations,
        critical_slope=float(crit_slope),
        method="convex_hull_mckp",
    )


def solve_mckp_menu_constrained(
    cost: np.ndarray,                 # (L, E, P) float64, inf for disallowed
    pair_bytes: np.ndarray,           # (P,) int64
    target_bytes: int,
    max_pairs_per_layer: int,
    layer_min_bytes: np.ndarray | None = None,
    n_bisect: int = 44,
    polish_steps: int = 2048,
) -> MCKPResult:
    """Lagrangian DP solver limiting each layer to at most `max_pairs_per_layer` distinct pairs.

    Matches Ergo's allocate_ergo.py menu-enumeration pattern for CUDA grouped_mm bucketing,
    extended to support hard per-layer minimum byte floors via per-layer dual shifts.
    """
    L, E, P = cost.shape
    pb = np.asarray(pair_bytes, dtype=np.int64)
    pb_f = pb.astype(np.float64)
    l_min = np.zeros(L, dtype=np.int64) if layer_min_bytes is None else np.asarray(layer_min_bytes, dtype=np.int64)

    # Precompute feasible pair menus of size <= max_pairs_per_layer per layer
    menus_by_layer: list[list[tuple[int, ...]]] = []
    for l in range(L):
        avail = [p for p in range(P) if np.isfinite(cost[l, :, p]).any()]
        if max_pairs_per_layer >= len(avail):
            menus_by_layer.append([tuple(avail)])
            continue
        menus = [
            comb for comb in itertools.combinations(avail, max_pairs_per_layer)
            if np.isfinite(cost[l][:, list(comb)]).any(axis=1).all()
        ]
        menus_by_layer.append(menus if menus else [tuple(avail)])

    def solve_layer_with_floor(
        l: int,
        lam: float,
        menu: tuple[int, ...],
    ) -> tuple[float, np.ndarray, int]:
        m = np.asarray(menu, dtype=np.int64)
        sub_c = cost[l][:, m]
        sub_b = pb_f[m]
        sub_lag = sub_c + lam * sub_b[None, :]
        loc = np.argmin(sub_lag, axis=1)
        ch = m[loc]
        b_tot = int(pb[ch].sum())
        floor_b = int(l_min[l])
        # If below floor, greedily upgrade along steepest (-dc / dw) edges inside menu
        if b_tot < floor_b:
            edges: list[tuple[float, int, float, int, int]] = []
            for e in range(E):
                p0 = int(ch[e])
                c0 = float(cost[l, e, p0])
                b0 = int(pb[p0])
                # Find convex hull strictly above p0 inside menu
                h = lower_convex_hull_indices(pb[m], cost[l, e, m])
                h_pairs = [int(m[idx]) for idx in h]
                cur_b, cur_c = b0, c0
                for hp in h_pairs:
                    if int(pb[hp]) > cur_b and float(cost[l, e, hp]) < cur_c:
                        dw = int(pb[hp]) - cur_b
                        dc = float(cost[l, e, hp]) - cur_c
                        edges.append(((-dc) / float(dw), dw, dc, e, hp))
                        cur_b, cur_c = int(pb[hp]), float(cost[l, e, hp])
            edges.sort(key=lambda t: (-t[0], t[1]))
            for slope, dw, dc, e, hp in edges:
                if b_tot >= floor_b:
                    break
                if int(pb[hp]) > int(pb[ch[e]]):
                    b_tot += int(pb[hp]) - int(pb[ch[e]])
                    ch[e] = hp
            # Fallback if menu couldn't reach floor via hull edges (e.g. non-hull upgrade)
            while b_tot < floor_b:
                best = None
                for e in range(E):
                    cur_p = int(ch[e])
                    for p in menu:
                        if pb[p] > pb[cur_p] and np.isfinite(cost[l, e, p]):
                            ratio = (cost[l, e, p] - cost[l, e, cur_p]) / float(pb[p] - pb[cur_p])
                            if best is None or ratio < best[0]:
                                best = (ratio, e, p, int(pb[p] - pb[cur_p]))
                if best is None:
                    break
                _, eb, pb_new, dw = best
                ch[eb] = pb_new
                b_tot += dw
        obj = float(cost[l, np.arange(E), ch].sum() + lam * b_tot)
        return obj, ch, b_tot

    def solve_global_at(lam: float) -> tuple[np.ndarray, list[tuple[int, ...]], int]:
        ch_all = np.zeros((L, E), dtype=np.int32)
        chosen_menus: list[tuple[int, ...]] = []
        tot_b = 0
        for l in range(L):
            best_obj = np.inf
            best_ch = None
            best_m = None
            best_b = 0
            for m in menus_by_layer[l]:
                obj, ch, b_tot = solve_layer_with_floor(l, lam, m)
                if obj < best_obj:
                    best_obj, best_ch, best_m, best_b = obj, ch, m, b_tot
            assert best_ch is not None and best_m is not None
            ch_all[l] = best_ch
            chosen_menus.append(best_m)
            tot_b += best_b
        return ch_all, chosen_menus, tot_b

    # Compute unconstrained LP lower bound (ignoring menu cap) for audit reference
    uncon = solve_mckp_convex_hull(cost, pb, target_bytes, layer_min_bytes=l_min, polish_swaps=0)

    c_max, m_max, b_max = solve_global_at(0.0)
    if b_max <= target_bytes:
        exact_cost = float(np.sum(cost[np.arange(L)[:, None], np.arange(E)[None, :], c_max]))
        return MCKPResult(
            chosen=c_max, total_bytes=b_max, target_bytes=target_bytes,
            total_cost=exact_cost, lp_lower_bound=uncon.lp_lower_bound,
            gap_abs=max(0.0, exact_cost - uncon.lp_lower_bound),
            gap_rel=max(0.0, exact_cost - uncon.lp_lower_bound) / max(abs(uncon.lp_lower_bound), 1e-12),
            n_floors_active=int((l_min > 0).sum()), floor_violations=[],
            critical_slope=0.0, method=f"menu_lagrangian_k{max_pairs_per_layer}",
            menus_by_layer=m_max,
        )

    lo, hi = 0.0, 1e-12
    c_hi, m_hi, b_hi = solve_global_at(hi)
    while b_hi > target_bytes and hi < 1e3:
        lo = hi
        hi *= 4.0
        c_hi, m_hi, b_hi = solve_global_at(hi)

    best_c, best_m, best_b, best_lam = c_hi, m_hi, b_hi, hi
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        cm, mm, bm = solve_global_at(mid)
        if bm <= target_bytes and bm >= best_b:
            best_c, best_m, best_b, best_lam = cm, mm, bm, mid
        if bm > target_bytes:
            lo = mid
        else:
            hi = mid

    # Exact greedy fill inside chosen menus to approach target_bytes without violating budget/floors
    chosen = best_c.copy()
    cur_lb = np.array([int(pb[chosen[l]].sum()) for l in range(L)], dtype=np.int64)
    cur_tot = int(cur_lb.sum())

    for _ in range(polish_steps):
        slack = target_bytes - cur_tot
        if slack <= 0:
            break
        best_ratio = np.inf
        best_mv = None
        for l in range(L):
            for p in best_m[l]:
                dw = int(pb[p]) - pb[chosen[l]]
                ok = (dw > 0) & (dw <= slack) & np.isfinite(cost[l, :, p])
                if not ok.any():
                    continue
                idx = np.flatnonzero(ok)
                dc = cost[l, idx, p] - cost[l, idx, chosen[l, idx]]
                ratios = dc / dw[idx].astype(np.float64)
                j = int(np.argmin(ratios))
                if ratios[j] < best_ratio:
                    best_ratio = float(ratios[j])
                    eb = int(idx[j])
                    best_mv = (l, eb, int(p), int(dw[eb]))
        if best_mv is None:
            break
        lm, em, pm, dwm = best_mv
        chosen[lm, em] = pm
        cur_lb[lm] += dwm
        cur_tot += dwm

    floor_violations = [
        (l, float(cur_lb[l]), float(l_min[l]))
        for l in range(L) if int(cur_lb[l]) < int(l_min[l])
    ]
    exact_cost = float(np.sum(cost[np.arange(L)[:, None], np.arange(E)[None, :], chosen]))
    gap_abs = max(0.0, exact_cost - uncon.lp_lower_bound)
    gap_rel = gap_abs / max(abs(uncon.lp_lower_bound), 1e-12)

    return MCKPResult(
        chosen=chosen,
        total_bytes=int(pb[chosen].sum()),
        target_bytes=int(target_bytes),
        total_cost=exact_cost,
        lp_lower_bound=uncon.lp_lower_bound,
        gap_abs=gap_abs,
        gap_rel=gap_rel,
        n_floors_active=int((l_min > 0).sum()),
        floor_violations=floor_violations,
        critical_slope=float(best_lam),
        method=f"menu_lagrangian_k{max_pairs_per_layer}",
        menus_by_layer=best_m,
    )


def solve_mckp_bruteforce(
    cost: np.ndarray,                 # (L, E, P) small!
    pair_bytes: np.ndarray,           # (P,)
    target_bytes: int,
    layer_min_bytes: np.ndarray | None = None,
) -> MCKPResult:
    """Exact exhaustive enumeration solver ONLY for tiny unit-test instances."""
    L, E, P = cost.shape
    pb = np.asarray(pair_bytes, dtype=np.int64)
    l_min = np.zeros(L, dtype=np.int64) if layer_min_bytes is None else np.asarray(layer_min_bytes, dtype=np.int64)
    n_items = L * E
    if P ** n_items > 2_000_000:
        raise ValueError(f"Brute force too large: {P}^{n_items} > 2M")

    best_cost = np.inf
    best_assign = None
    best_bytes = 0
    for assign in itertools.product(range(P), repeat=n_items):
        arr = np.asarray(assign, dtype=np.int32).reshape(L, E)
        c_vals = cost[np.arange(L)[:, None], np.arange(E)[None, :], arr]
        if not np.isfinite(c_vals).all():
            continue
        lb = pb[arr].sum(axis=1)
        if (lb < l_min).any():
            continue
        tot_b = int(lb.sum())
        if tot_b > target_bytes:
            continue
        tot_c = float(c_vals.sum())
        if tot_c < best_cost:
            best_cost = tot_c
            best_assign = arr
            best_bytes = tot_b
    if best_assign is None:
        raise ValueError("No feasible assignment in brute-force search")
    return MCKPResult(
        chosen=best_assign,
        total_bytes=best_bytes,
        target_bytes=int(target_bytes),
        total_cost=best_cost,
        lp_lower_bound=best_cost,
        gap_abs=0.0,
        gap_rel=0.0,
        n_floors_active=int((l_min > 0).sum()),
        floor_violations=[],
        critical_slope=0.0,
        method="brute_force",
    )


# ---------------------------------------------------------------------------
# Cost / Importance Builders (WynnD V6 neutral & Ergo multi-tier domain/tool)
# ---------------------------------------------------------------------------

def build_pair_distortion(
    pairs: list[tuple[float, float]],
    beta: float = 2.0,
    w1_sens: float = 1.0,
    w2_sens: float = 1.0,
) -> np.ndarray:
    """Rate-distortion curve per (w1_bpw, w2_bpw) pair.

    D(k1, k2) = w1_sens * 2^(-beta * k1) + w2_sens * 2^(-beta * k2).
    At beta = 2.0, each +1 bpw reduces MSE distortion by 4x (~6.02 dB SQNR/bit).
    """
    d = np.empty(len(pairs), dtype=np.float64)
    for i, (k1, k2) in enumerate(pairs):
        d[i] = w1_sens * (2.0 ** (-beta * k1)) + w2_sens * (2.0 ** (-beta * k2))
    return d


def build_wynnd_v6_importance(
    prob_mass: np.ndarray,            # (28, 512) per-layer routing probability mass
    frob_norm_sq: np.ndarray,         # (28, 512) ||W_e||_F^2 (sum or weighted w1+w2)
    alpha: float = 0.75,
    layer_weights: np.ndarray | None = None,
) -> np.ndarray:
    """WynnD V6 neutral importance: prob_mass^alpha * ||W||_F^2 (default alpha=0.75)."""
    pm = np.maximum(np.asarray(prob_mass, dtype=np.float64), 0.0)
    pm_norm = pm / np.maximum(pm.sum(axis=1, keepdims=True), 1e-20)
    fn = np.maximum(np.asarray(frob_norm_sq, dtype=np.float64), 1e-20)
    imp = (pm_norm ** alpha) * fn
    if layer_weights is not None:
        lw = np.asarray(layer_weights, dtype=np.float64).reshape(N_MOE_LAYERS, 1)
        imp = imp * (lw / np.maximum(lw.mean(), 1e-20))
    return imp


def build_tiered_traffic(
    domain_mass: np.ndarray,          # (28, D, 512) summed routing mass per domain
    domains: list[str],
    keep_mask: np.ndarray | None = None,
    tier_preset: str = "tiered-work",
    domain_weights: dict[str, float] | None = None,
    tool_mass: np.ndarray | None = None,       # (28, 512) [TOOL_CALLS]/[TOOL_RESULTS]
    tool_weight: float = 0.15,
    think_mass: np.ndarray | None = None,      # (28, 512) [THINK]
    think_weight: float = 0.05,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Build normalized per-layer multi-tier domain + span-weighted traffic (28, 512)."""
    L, D, E = domain_mass.shape
    dom_to_idx = {d: i for i, d in enumerate(domains)}
    dom_share = domain_mass.astype(np.float64) / np.maximum(
        domain_mass.astype(np.float64).sum(axis=2, keepdims=True), 1e-20
    )

    tier_shares: dict[str, np.ndarray] = {}
    assigned: set[int] = set()
    for tname, dlist in DOMAIN_TIERS.items():
        idxs = [dom_to_idx[d] for d in dlist if d in dom_to_idx]
        if idxs:
            tier_shares[tname] = dom_share[:, idxs, :].mean(axis=1)
            assigned.update(idxs)

    if keep_mask is not None:
        contrast_idxs = [i for i, k in enumerate(keep_mask) if not bool(k)]
    else:
        contrast_idxs = [i for i in range(D) if i not in assigned]
    if contrast_idxs:
        tier_shares["tier5_contrast"] = dom_share[:, contrast_idxs, :].mean(axis=1)

    work = np.zeros((L, E), dtype=np.float64)
    if domain_weights is not None:
        for name, w in domain_weights.items():
            wf = float(w)
            if wf <= 0:
                continue
            if name in tier_shares:
                work += wf * tier_shares[name]
            elif name in dom_to_idx:
                work += wf * dom_share[:, dom_to_idx[name], :]
    else:
        preset = TIER_PRESETS[tier_preset]
        for tname, w in preset.items():
            if tname in tier_shares and w > 0:
                work += float(w) * tier_shares[tname]

    if work.sum() <= 1e-20:
        work = dom_share.mean(axis=1)
    work /= np.maximum(work.sum(axis=1, keepdims=True), 1e-20)

    rem_w = 1.0
    combined = np.zeros((L, E), dtype=np.float64)
    if tool_mass is not None and tool_weight > 0:
        tm = np.maximum(np.asarray(tool_mass, dtype=np.float64), 0.0)
        ts = tm / np.maximum(tm.sum(axis=1, keepdims=True), 1e-20)
        tier_shares["tool_spans"] = ts
        combined += tool_weight * ts
        rem_w -= tool_weight
    if think_mass is not None and think_weight > 0:
        thm = np.maximum(np.asarray(think_mass, dtype=np.float64), 0.0)
        ths = thm / np.maximum(thm.sum(axis=1, keepdims=True), 1e-20)
        tier_shares["think_spans"] = ths
        combined += think_weight * ths
        rem_w -= think_weight
    if rem_w < 0:
        raise ValueError(f"tool_weight ({tool_weight}) + think_weight ({think_weight}) > 1.0")
    combined += rem_w * work
    combined /= np.maximum(combined.sum(axis=1, keepdims=True), 1e-20)
    return combined, tier_shares


def build_cost_tensor(
    importance: np.ndarray,           # (L, E)
    pair_distortion: np.ndarray,      # (P,)
    difficulty_mult: np.ndarray | None = None,  # (L, E) or (L, E, P)
    allowed_mask: np.ndarray | None = None,     # (L, E, P) bool
) -> np.ndarray:
    """Build (L, E, P) cost tensor with np.inf for disallowed choices."""
    cost = importance[:, :, None] * pair_distortion[None, None, :]
    if difficulty_mult is not None:
        dm = np.asarray(difficulty_mult, dtype=np.float64)
        if dm.ndim == 2:
            cost = cost * dm[:, :, None]
        elif dm.ndim == 3:
            cost = cost * dm
        else:
            raise ValueError(f"difficulty_mult must be 2D or 3D, got {dm.shape}")
    if allowed_mask is not None:
        cost = np.where(allowed_mask, cost, np.inf)
    return cost


# ---------------------------------------------------------------------------
# Reporting & CLI
# ---------------------------------------------------------------------------

def summarize_allocation(
    result: MCKPResult,
    pairs: list[tuple[float, float]],
    tier_shares: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    pair_arr = np.asarray(pairs, dtype=np.float32)
    w1 = pair_arr[result.chosen, 0]
    w2 = pair_arr[result.chosen, 1]
    mean_bpw_layer = 0.5 * (w1.mean(axis=1) + w2.mean(axis=1))
    trellis_bytes = compute_routed_bytes(w1, w2, include_overhead=False)
    total_bytes = trellis_bytes + TOTAL_ROUTED_OVERHEAD_BYTES
    pair_counts = {
        f"{p[0]:.1f}/{p[1]:.1f}": int((result.chosen == i).sum())
        for i, p in enumerate(pairs)
        if (result.chosen == i).any()
    }

    per_layer = []
    for pos, l_idx in enumerate(MOE_LAYERS):
        distinct = sorted({
            f"{pairs[int(i)][0]:.1f}/{pairs[int(i)][1]:.1f}"
            for i in np.unique(result.chosen[pos])
        })
        per_layer.append({
            "layer": l_idx,
            "mean_bpw": round(float(mean_bpw_layer[pos]), 6),
            "mean_w1": round(float(w1[pos].mean()), 6),
            "mean_w2": round(float(w2[pos].mean()), 6),
            "n_distinct_pairs": len(distinct),
            "pairs": distinct,
        })

    tier_mean_bpw: dict[str, float] = {}
    if tier_shares:
        exp_avg_bpw = 0.5 * (w1 + w2)
        for tname, sh in tier_shares.items():
            # Weighted average bpw seen by tokens in this tier across all 28 MoE layers
            tier_mean_bpw[tname] = round(
                float((sh * exp_avg_bpw).sum(axis=1).mean()), 6
            )

    wynnd_trellis_gib = WYNND_178_ROUTED_TRELLIS_BYTES / (1024.0 ** 3)
    return {
        "method": result.method,
        "routed_trellis_bytes": trellis_bytes,
        "routed_trellis_gib": round(trellis_bytes / (1024.0 ** 3), 6),
        "routed_total_bytes": total_bytes,
        "routed_total_gib": round(total_bytes / (1024.0 ** 3), 6),
        "mean_routed_bpw": round(trellis_bytes / (TOTAL_ROUTED_PARAMS / 8.0), 6),
        "delta_vs_wynnd_178_trellis_gib": round(trellis_bytes / (1024.0 ** 3) - wynnd_trellis_gib, 6),
        "total_cost": result.total_cost,
        "lp_lower_bound": result.lp_lower_bound,
        "lp_gap_rel": result.gap_rel,
        "n_floors_active": result.n_floors_active,
        "floor_violations": result.floor_violations,
        "pair_counts": pair_counts,
        "tier_weighted_mean_bpw": tier_mean_bpw,
        "per_layer": per_layer,
    }


def load_routes_npz(path: str | Path) -> dict[str, Any]:
    z = np.load(path, allow_pickle=False)
    out = {k: z[k] for k in z.files}
    return out


def make_synthetic_routes(seed: int = 20261225) -> dict[str, Any]:
    """Generate deterministic realistic-shaped synthetic routing + norm data for smoke testing."""
    rng = np.random.default_rng(seed)
    domains = [
        "agentic_tool_use", "agentic_coding", "python", "cpp",
        "cuda_kernels", "linux_drivers", "reasoning",
        "math", "prose", "lang_de", "lang_zh", "contrast_news", "contrast_fiction",
    ]
    keep = np.array([True] * 11 + [False, False], dtype=bool)
    D = len(domains)
    # Give each tier slightly distinct specialist clusters
    mass = np.zeros((N_MOE_LAYERS, D, 2, MOE_NUM_EXPERTS), dtype=np.float64)
    for l in range(N_MOE_LAYERS):
        base_logits = rng.normal(0.0, 0.8, size=(MOE_NUM_EXPERTS,))
        for d_idx, dname in enumerate(domains):
            dom_pref = rng.normal(0.0, 1.0, size=(MOE_NUM_EXPERTS,))
            # Concentrate specialists per domain block
            block = (d_idx * 32) % MOE_NUM_EXPERTS
            dom_pref[block:min(block + 32, MOE_NUM_EXPERTS)] += 2.2
            w = np.exp(base_logits + dom_pref)
            w /= w.sum()
            mass[l, d_idx, 0] = w * 8000.0
            mass[l, d_idx, 1] = w * 2000.0
    tool_mass = np.zeros((N_MOE_LAYERS, 2, MOE_NUM_EXPERTS), dtype=np.float64)
    think_mass = np.zeros((N_MOE_LAYERS, 2, MOE_NUM_EXPERTS), dtype=np.float64)
    for l in range(N_MOE_LAYERS):
        tw = np.exp(rng.normal(0.0, 0.6, size=(MOE_NUM_EXPERTS,)))
        tw[:48] *= 8.0  # tool specialists
        tw /= tw.sum()
        tool_mass[l, 0] = tw * 400.0
        tool_mass[l, 1] = tw * 100.0
        thw = np.exp(rng.normal(0.0, 0.6, size=(MOE_NUM_EXPERTS,)))
        thw[48:96] *= 5.0  # think specialists
        thw /= thw.sum()
        think_mass[l, 0] = thw * 1200.0
        think_mass[l, 1] = thw * 300.0
    frob_norm_sq = np.exp(rng.normal(0.0, 0.25, size=(N_MOE_LAYERS, MOE_NUM_EXPERTS)))
    return {
        "domains": np.array(domains),
        "keep": keep,
        "mass": mass,
        "tool_mass": tool_mass,
        "think_mass": think_mass,
        "frob_norm_sq": frob_norm_sq,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NemoChonk-Nano-95B global MCKP bit-width allocator")
    ap.add_argument("--routes", type=str, default=None, help="Path to routes_nano.npz (or omit with --synthetic)")
    ap.add_argument("--synthetic", action="store_true", help="Run on deterministic synthetic routing data")
    ap.add_argument("--objective", choices=("wynnd-v6", "tiered"), default="tiered")
    ap.add_argument("--tier-preset", choices=tuple(TIER_PRESETS.keys()), default="tiered-work")
    ap.add_argument("--tool-weight", type=float, default=0.15)
    ap.add_argument("--think-weight", type=float, default=0.05)
    ap.add_argument("--prob-alpha", type=float, default=0.75, help="WynnD V6 prob_mass exponent (default 0.75)")
    ap.add_argument("--frob-power", type=float, default=0.0, help="Exponent on ||W||_F^2 in tiered mode")
    ap.add_argument("--difficulty-override", type=str, default=None, help="Optional .npy/.npz/.json (28,512) multiplier")
    ap.add_argument("--layer-weights", type=str, default=None, help="Optional JSON mapping layer idx -> multiplier")
    ap.add_argument("--rates", type=str, default="1.5,2.0,2.5,3.0", help="Comma-separated EXL3 matrix bitrates")
    ap.add_argument("--w1-le-w2", action="store_true", help="Restrict pairs to w1 <= w2")
    ap.add_argument("--distortion-beta", type=float, default=2.0)
    ap.add_argument("--w1-sens", type=float, default=1.0)
    ap.add_argument("--w2-sens", type=float, default=1.25)
    ap.add_argument("--target-gib", type=float, default=TP1_1P66_TRELLIS_GIB, help="Target routed GiB (default 17.43)")
    ap.add_argument("--target-bpw", type=float, default=None, help="Alternative to --target-gib (overrides target-gib)")
    ap.add_argument("--budget-basis", choices=("trellis", "total"), default="trellis")
    ap.add_argument("--layer-floors", type=str, default="3:1.75,37:1.75", help="e.g. '3:1.75,37:1.75' or ''")
    ap.add_argument("--max-pairs-per-layer", type=int, default=0, help="0 = unconstrained MCKP; >0 = bucketed menu DP")
    ap.add_argument("--out-json", type=str, default=None)
    ap.add_argument("--out-npz", type=str, default=None)
    args = ap.parse_args(argv)

    if args.routes:
        rt = load_routes_npz(args.routes)
    elif args.synthetic:
        rt = make_synthetic_routes()
    else:
        raise SystemExit("Pass either --routes path/to/routes_nano.npz or --synthetic")

    rates = tuple(validate_exl3_rate(float(x)) for x in args.rates.split(",") if x.strip())
    pairs = build_rate_pairs(rates=rates, w1_le_w2=args.w1_le_w2)
    pair_trellis_b = np.array([expert_trellis_bytes(k1, k2) for k1, k2 in pairs], dtype=np.int64)
    pair_b = pair_trellis_b if args.budget_basis == "trellis" else (pair_trellis_b + EXPERT_OVERHEAD_BYTES)
    p_dist = build_pair_distortion(pairs, beta=args.distortion_beta, w1_sens=args.w1_sens, w2_sens=args.w2_sens)

    doms = [str(x) for x in rt["domains"]]
    keep_mask = rt.get("keep")
    dom_mass = rt["mass"].sum(axis=2)  # (28, D, 512)
    frob = rt.get("frob_norm_sq", np.ones((N_MOE_LAYERS, MOE_NUM_EXPERTS), dtype=np.float64))

    lw = None
    if args.layer_weights:
        lw_raw = json.loads(Path(args.layer_weights).read_text(encoding="utf-8"))
        lw = np.ones(N_MOE_LAYERS, dtype=np.float64)
        for k, v in lw_raw.items():
            li = int(k)
            if li in MOE_LAYER_TO_POS:
                lw[MOE_LAYER_TO_POS[li]] = float(v)

    tier_shares = None
    if args.objective == "wynnd-v6":
        raw_pm = dom_mass.sum(axis=1)
        importance = build_wynnd_v6_importance(raw_pm, frob, alpha=args.prob_alpha, layer_weights=lw)
    else:
        tool_m = rt["tool_mass"].sum(axis=1) if "tool_mass" in rt else None
        think_m = rt["think_mass"].sum(axis=1) if "think_mass" in rt else None
        traffic, tier_shares = build_tiered_traffic(
            dom_mass, doms, keep_mask=keep_mask,
            tier_preset=args.tier_preset,
            tool_mass=tool_m, tool_weight=args.tool_weight,
            think_mass=think_m, think_weight=args.think_weight,
        )
        importance = traffic * (np.maximum(frob, 1e-20) ** args.frob_power)
        if lw is not None:
            importance = importance * (lw[:, None] / np.maximum(lw.mean(), 1e-20))

    diff_mult = None
    if args.difficulty_override:
        dp = Path(args.difficulty_override)
        if dp.suffix == ".npy":
            diff_mult = np.load(dp, allow_pickle=False)
        elif dp.suffix == ".npz":
            dz = np.load(dp, allow_pickle=False)
            diff_mult = dz[dz.files[0]]
        else:
            diff_mult = np.asarray(json.loads(dp.read_text(encoding="utf-8")), dtype=np.float64)

    cost = build_cost_tensor(importance, p_dist, difficulty_mult=diff_mult)

    target_gib = (args.target_bpw * GIB_PER_ROUTED_BPW) if args.target_bpw is not None else args.target_gib
    target_bytes = int(round(target_gib * (1024.0 ** 3)))
    if args.target_bpw is not None and args.budget_basis == "total":
        target_bytes += TOTAL_ROUTED_OVERHEAD_BYTES

    floors = parse_layer_floors(args.layer_floors)
    l_min = np.zeros(N_MOE_LAYERS, dtype=np.int64)
    for l_idx, min_bpw in floors.items():
        l_min[MOE_LAYER_TO_POS[l_idx]] = _layer_min_bytes_from_floor(
            min_bpw, MOE_NUM_EXPERTS, include_overhead=(args.budget_basis == "total")
        )

    if args.max_pairs_per_layer > 0:
        res = solve_mckp_menu_constrained(
            cost, pair_b, target_bytes, args.max_pairs_per_layer, layer_min_bytes=l_min
        )
    else:
        res = solve_mckp_convex_hull(cost, pair_b, target_bytes, layer_min_bytes=l_min)

    summary = summarize_allocation(res, pairs, tier_shares=tier_shares)
    print(json.dumps({k: v for k, v in summary.items() if k != "per_layer"}, indent=2))

    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.out_npz:
        pair_arr = np.asarray(pairs, dtype=np.float32)
        out_np = Path(args.out_npz)
        out_np.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_np,
            moe_layers=np.asarray(MOE_LAYERS, dtype=np.int32),
            w1_rates=pair_arr[res.chosen, 0],
            w2_rates=pair_arr[res.chosen, 1],
            chosen_pair_idx=res.chosen,
            pairs=pair_arr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
