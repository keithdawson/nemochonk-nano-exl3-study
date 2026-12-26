#!/usr/bin/env python3
"""Phase 2 (Track 5): Multi-Lever EXL3 `mul1` PTQ Ablations across 72 experts
(24 stratified real experts each at L03, L20, L37).

Always applies P0 (T2_zero_w1_lock_suh: w1[dead]=0, lock w1.svh[dead]=0,
w2.suh[dead]=0) so dead pairs never confound comparisons.

Caches & reuses quantized w1 (and H_clean w2) across configs for speed.
Chunks large-token fit/val matmuls so VRAM stays <6 GiB even on hot L20/L37 experts.

Experiments:
  - Exp A: Exact iso-byte w1 > w2 vs w1 < w2 test:
      1.50: (1.5, 1.5)
      1.75: (1.5, 2.0) vs (2.0, 1.5)
      2.00: (2.0, 2.0) vs (2.5, 1.5)
      2.25: (2.0, 2.5) vs (2.5, 2.0)
  - Exp B: H_mid(A_hat) sequential compensation (BVT3 Trick 2) on
      (1.5, 1.5), (1.5, 2.0), (2.0, 1.5), (2.0, 2.0):
      H_clean, H_hat_only,
      H_hat_comp_{1e-2, 1e-1}     [exact prompt formula: (H_hat + lam I)^-1 C_hat W2_t]
      H_hat_comp_res_{1e-2, 1e-1} [diagnostic: W2_t + (H_hat + lam I)^-1 (C_hat - H_hat) W2_t]
  - Exp C: apply_out_scales=False across L03, L20, L37 on
      (1.5, 1.5), (2.0, 1.5), (1.5, 2.0), (2.0, 2.0):
      w1_apply_out=False (all 4) & w2_apply_out=False on (2.0, 1.5) and (2.0, 2.0).
      Verifies w1.svh[dead] == 0.0 and w2.suh[dead] == 0.0 throughout.
  - Exp D: Single-scalar beta_e gain folding (BVT3 Trick 3) vs pre vs full suh/svh refit
      computed on fit ONLY and folded into FP16 w2.svh for EVERY config above.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

LAB_ROOT = Path.cwd()
MODEL_DIR = LAB_ROOT / "models" / "NemoChonk-Nano-95B-A7B-Preview-HF"
TRACK3_DIR = LAB_ROOT / "runs" / "nemochonk-nano" / "track3_dead_pair_ablation"
OUT_DIR = LAB_ROOT / "runs" / "nemochonk-nano" / "track5_v7_ablations"
SCRATCH_DIR = Path.cwd() / "scratch" / "track5"

sys.path.insert(0, str(MODEL_DIR))
import modeling_nemochonk as nmod  # noqa: E402

from exllamav3.modules.quant.exl3_lib import quantize as qmod  # noqa: E402
from exllamav3.ext import exllamav3_ext as ext  # noqa: E402

SEED_BASE = 20261226
TARGET_LAYERS = (3, 20, 37)

EXP_A_PAIRS = [
    (1.5, 1.5),
    (1.5, 2.0), (2.0, 1.5),
    (2.0, 2.0), (2.5, 1.5),
    (2.0, 2.5), (2.5, 2.0),
]
EXP_B_PAIRS = [(1.5, 1.5), (1.5, 2.0), (2.0, 1.5), (2.0, 2.0)]
EXP_C_W1_PAIRS = [(1.5, 1.5), (2.0, 1.5), (1.5, 2.0), (2.0, 2.0)]
EXP_C_W2_PAIRS = [(2.0, 1.5), (2.0, 2.0)]
COMP_LAMBDAS = (1e-2, 1e-1)
TOK_CHUNK = 8192


def sqnr_db(rel_mse: float) -> float:
    if rel_mse <= 0.0:
        return 999.0
    if not math.isfinite(rel_mse):
        return -999.0
    return -10.0 * math.log10(rel_mse)


def make_h_data(H: torch.Tensor, dev: torch.device) -> dict:
    return {
        "H": H.clone(),
        "count": 1,
        "finalized": False,
        "device": dev,
        "n": H.shape[0],
        "packed": False,
        "L": None,
        "su": None,
        "diag": None,
        "q_fallback": False,
    }


def rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    var = x.pow(2).mean(dim=-1, keepdim=True)
    return x * torch.rsqrt(var + eps) * w


def reconstruct_w_raw(trellis_packed: torch.Tensor, in_d: int, out_d: int, K: float, dev: torch.device) -> torch.Tensor:
    w = torch.empty((in_d, out_d), dtype=torch.half, device=dev)
    ext.reconstruct(w, trellis_packed, K, False, True)
    w = w.float()
    w = qmod.preapply_had_l_(w, 128)
    w = qmod.preapply_had_r_(w, 128)
    return w


def quantize_and_refit_mul1(
    W_in_out: torch.Tensor,
    W_refit_target: torch.Tensor,
    H: torch.Tensor,
    K: float,
    seed: int,
    apply_out_scales: bool | None = None,
    lock_suh_mask: torch.Tensor | None = None,
    lock_svh_mask: torch.Tensor | None = None,
    als_rounds: int = 4,
) -> dict[str, Any]:
    dev = W_in_out.device
    in_d, out_d = W_in_out.shape
    K_arg = int(K) if float(K).is_integer() else float(K)
    qa = {
        "K": K_arg,
        "seed": seed,
        "sigma_reg": 0.025,
        "mul1": True,
        "mcg": False,
        "no_refit": True,
        "no_pack": False,
        "apply_out_scales": apply_out_scales,
        "devices": [dev.index if dev.index is not None else 0],
    }
    hd = make_h_data(H, dev)
    # CRITICAL: quantize_exl3 mutates weight in-place inside regularize()! Always .clone().
    _, perr, ot = qmod.quantize_exl3(W_in_out.float().contiguous().clone(), hd, qa, False)
    suh = ot["suh"].float().to(dev)
    svh = ot["svh"].float().to(dev)
    trellis = ot["trellis"].to(dev)
    del hd, ot

    if lock_suh_mask is not None and lock_suh_mask.any():
        suh = suh.masked_fill(lock_suh_mask, 0.0)
    if lock_svh_mask is not None and lock_svh_mask.any():
        svh = svh.masked_fill(lock_svh_mask, 0.0)

    W_raw = reconstruct_w_raw(trellis, in_d, out_d, K, dev)
    suh_h = suh.half().float()
    svh_h = svh.half().float()
    Q_pre = suh_h.view(in_d, 1) * W_raw * svh_h.view(1, out_d)

    # Scale-only ALS refit (frozen trellis, damping=0.025*mean_diag matching finalize_capture_H)
    H_d = H.clone()
    d_mean = H_d.diagonal().mean()
    if d_mean > 0:
        H_d.diagonal().add_(0.025 * d_mean)
    _, su_r, sv_r, _, _ = qmod.refit_scales(
        W_refit_target.float().contiguous().clone(),
        Q_pre.clone(),
        H_d,
        suh.view(in_d, 1).clone(),
        svh.view(1, out_d).clone(),
        rounds=als_rounds,
        damping=0.0,
        report_before=False,
    )
    del H_d
    su_rf = su_r.flatten()
    sv_rf = sv_r.flatten()
    # Explicitly re-enforce P0 dead locks after refit as well!
    if lock_suh_mask is not None and lock_suh_mask.any():
        su_rf = su_rf.masked_fill(lock_suh_mask, 0.0)
    if lock_svh_mask is not None and lock_svh_mask.any():
        sv_rf = sv_rf.masked_fill(lock_svh_mask, 0.0)

    finite_ok = bool(torch.isfinite(su_rf).all().item() and torch.isfinite(sv_rf).all().item())
    su_rh = su_rf.half().float()
    sv_rh = sv_rf.half().float()
    Q_ref = su_rh.view(in_d, 1) * W_raw * sv_rh.view(1, out_d)

    return {
        "W_raw": W_raw,
        "Q_pre": Q_pre,
        "Q_ref": Q_ref,
        "suh_pre": suh_h,
        "svh_pre": svh_h,
        "suh_ref": su_rh,
        "svh_ref": sv_rh,
        "g_scale": float(qa["g_scale"]) if qa.get("g_scale") is not None else None,
        "apply_out_scales_used": bool(qa.get("apply_out_scales")),
        "perr_internal": float(perr) if perr is not None else None,
        "finite_ok": finite_ok,
    }


def compute_beta_e_chunked(
    z_fit: torch.Tensor,
    Q1: torch.Tensor,
    W1_raw: torch.Tensor,
    W2_t: torch.Tensor,
    Q2: torch.Tensor,
    clamp_scale: float,
) -> float:
    """Closed-form scalar beta_e = <y_fit, y_hat_fit> / ||y_hat_fit||^2 computed strictly on fit."""
    num = 0.0
    den = 0.0
    n = int(z_fit.shape[0])
    for s in range(0, n, TOK_CHUNK):
        zf = z_fit[s : s + TOK_CHUNK]
        ht = nmod.clamped_relu2(zf @ W1_raw, clamp_scale)
        yt = ht @ W2_t
        hq = nmod.clamped_relu2(zf @ Q1, clamp_scale)
        yq = hq @ Q2
        num += float((yt * yq).sum().item())
        den += float(yq.square().sum().item())
    if den <= 1e-30 or not math.isfinite(num) or not math.isfinite(den):
        return 1.0
    beta = num / den
    if not math.isfinite(beta) or beta <= 0.0:
        return 1.0
    return beta


def apply_beta_to_w2(r2: dict[str, Any], beta: float, dm: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fold scalar beta_e into FP16 w2.svh while keeping dead suh locked 0.0."""
    su2 = r2["suh_pre"].masked_fill(dm, 0.0) if dm.any() else r2["suh_pre"]
    sv2_b = (r2["svh_pre"] * float(beta)).half().float()
    Q2_b = su2.view(4096, 1) * r2["W_raw"] * sv2_b.view(1, 768)
    return Q2_b, su2, sv2_b


def eval_stage_chunked(
    z_val: torch.Tensor,
    z_out_val_e: torch.Tensor,
    w_tok_val: torch.Tensor,
    W1_live_mask_cols: torch.Tensor,  # [4096] bool
    W1_raw: torch.Tensor,
    W2_t: torch.Tensor,
    Q1: torch.Tensor,
    Q2: torch.Tensor,
    norm_w: torch.Tensor,
    norm_eps: float,
    up_w: torch.Tensor,
    clamp_scale: float,
    u_t_sq: float,
    f_t_sq: float,
    h_t_sq: float,
    zW1_live_sq: float,
) -> dict[str, float]:
    n = int(z_val.shape[0])
    w1_err_sq = 0.0
    h_err_sq = 0.0
    w2_only_err_sq = 0.0
    full_err_sq = 0.0
    u_err_sq = 0.0

    E1_live = (W1_raw - Q1)[:, W1_live_mask_cols]
    for s in range(0, n, TOK_CHUNK):
        zv = z_val[s : s + TOK_CHUNK]
        zov = z_out_val_e[s : s + TOK_CHUNK]
        wtv = w_tok_val[s : s + TOK_CHUNK]

        w1_err_sq += float((zv @ E1_live).square().sum().item())

        ht = nmod.clamped_relu2(zv @ W1_raw, clamp_scale)
        ft = ht @ W2_t
        hq = nmod.clamped_relu2(zv @ Q1, clamp_scale)
        h_err_sq += float((hq - ht).square().sum().item())

        fq = hq @ Q2
        full_err_sq += float((fq - ft).square().sum().item())

        fw2 = ht @ Q2
        w2_only_err_sq += float((fw2 - ft).square().sum().item())

        ut = F.linear(rms_norm_f32(zov, norm_w, norm_eps), up_w)
        zov_q = zov + (fq - ft) * wtv.unsqueeze(-1)
        uq = F.linear(rms_norm_f32(zov_q, norm_w, norm_eps), up_w)
        u_err_sq += float((uq - ut).square().sum().item())

    w1_mse = w1_err_sq / max(zW1_live_sq, 1e-30)
    h_mse = h_err_sq / max(h_t_sq, 1e-30)
    w2_only_mse = w2_only_err_sq / max(f_t_sq, 1e-30)
    full_mse = full_err_sq / max(f_t_sq, 1e-30)
    lat_mse = u_err_sq / max(u_t_sq, 1e-30)
    return {
        "w1_live_mse": w1_mse,
        "w1_live_sqnr": sqnr_db(w1_mse),
        "h_act_rel_mse": h_mse,
        "w2_only_rel_mse": w2_only_mse,
        "full_rel_mse": full_mse,
        "full_sqnr_db": sqnr_db(full_mse),
        "latent_up_rel_mse": lat_mse,
        "latent_up_sqnr_db": sqnr_db(lat_mse),
    }


def compute_teacher_val_denoms(
    z_val: torch.Tensor,
    z_out_val_e: torch.Tensor,
    W1_raw: torch.Tensor,
    W2_t: torch.Tensor,
    live_mask: torch.Tensor,
    norm_w: torch.Tensor,
    norm_eps: float,
    up_w: torch.Tensor,
    clamp_scale: float,
) -> tuple[float, float, float, float]:
    zW1_sq = 0.0
    h_sq = 0.0
    f_sq = 0.0
    u_sq = 0.0
    W1_live = W1_raw[:, live_mask]
    n = int(z_val.shape[0])
    for s in range(0, n, TOK_CHUNK):
        zv = z_val[s : s + TOK_CHUNK]
        zov = z_out_val_e[s : s + TOK_CHUNK]
        zW1_sq += float((zv @ W1_live).square().sum().item())
        ht = nmod.clamped_relu2(zv @ W1_raw, clamp_scale)
        h_sq += float(ht.square().sum().item())
        f_sq += float((ht @ W2_t).square().sum().item())
        u_sq += float(F.linear(rms_norm_f32(zov, norm_w, norm_eps), up_w).square().sum().item())
    return zW1_sq, h_sq, f_sq, u_sq


def compute_fit_hessians(
    z_fit: torch.Tensor,
    W1_live: torch.Tensor,
    Q1_hat: torch.Tensor | None,
    clamp_scale: float,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Chunked float32 accumulation of H_clean or (H_hat, C_hat) on fit split."""
    n = int(z_fit.shape[0])
    if Q1_hat is None:
        H2 = torch.zeros((4096, 4096), dtype=torch.float32, device=dev)
        for s in range(0, n, TOK_CHUNK):
            zf = z_fit[s : s + TOK_CHUNK]
            h = nmod.clamped_relu2(zf @ W1_live, clamp_scale)
            H2.addmm_(h.T, h)
        H2.div_(float(n))
        return H2, None, None
    else:
        H_hat = torch.zeros((4096, 4096), dtype=torch.float32, device=dev)
        C_hat = torch.zeros((4096, 4096), dtype=torch.float32, device=dev)
        for s in range(0, n, TOK_CHUNK):
            zf = z_fit[s : s + TOK_CHUNK]
            ha = nmod.clamped_relu2(zf @ W1_live, clamp_scale)
            hh = nmod.clamped_relu2(zf @ Q1_hat, clamp_scale)
            H_hat.addmm_(hh.T, hh)
            C_hat.addmm_(hh.T, ha)
        H_hat.div_(float(n))
        C_hat.div_(float(n))
        return H_hat, H_hat, C_hat


def solve_compensated_w2(
    H_hat: torch.Tensor,
    C_hat: torch.Tensor,
    W2_t: torch.Tensor,
    lam_frac: float,
    dm: torch.Tensor,
    residual_centered: bool = False,
) -> torch.Tensor:
    """Ridge-damped LS compensated target in row-vector shape [4096, 768].

    - Exact prompt formula (residual_centered=False):
        W2_comp = (H_hat + lam*I)^{-1} (C_hat @ W2_t)
    - Residual-centered diagnostic (residual_centered=True):
        W2_comp = W2_t + (H_hat + lam*I)^{-1} ((C_hat - H_hat) @ W2_t)
    Masks dead rows to exact 0.0 before returning.
    """
    mean_d = float(H_hat.diagonal().mean().item())
    lam = lam_frac * max(mean_d, 1e-12)
    A_sys = H_hat.clone()
    A_sys.diagonal().add_(lam)
    L = torch.linalg.cholesky(A_sys)
    if residual_centered:
        rhs = (C_hat - H_hat) @ W2_t
        delta = torch.cholesky_solve(rhs, L)
        W2_c = W2_t + delta
    else:
        rhs = C_hat @ W2_t
        W2_c = torch.cholesky_solve(rhs, L)
    if dm.any():
        W2_c[dm, :] = 0.0
    del A_sys, L, rhs
    return W2_c


def run_layer(layer_idx: int, args: argparse.Namespace, dev: torch.device, lut_mxfp4: torch.Tensor, dead_masks_layer: np.ndarray) -> list[dict[str, Any]]:
    cap_path = SCRATCH_DIR / f"capture_L{layer_idx:02d}.pt"
    print(f"\n==================== L{layer_idx:02d}: loading {cap_path} ====================", flush=True)
    cap = torch.load(cap_path, weights_only=False)
    z_in_fit_all = cap["z_in_fit"]
    z_in_val_all = cap["z_in_val"]
    z_out_val_all = cap["z_out_val"]
    norm_w = cap["routed_expert_norm_weight"].to(device=dev, dtype=torch.float32)
    up_w = cap["routed_expert_up_proj"].to(device=dev, dtype=torch.float32)
    norm_eps = float(cap["config"]["norm_eps"])
    clamp_scale = float(cap["config"]["clamp_scale"])
    selected = cap["selected"]
    experts_pack = cap["experts"]

    def deq_f32(w_u8, s_u8):
        lo = lut_mxfp4[(w_u8 & 0x0F).long()]
        hi = lut_mxfp4[((w_u8 >> 4) & 0x0F).long()]
        n_out, k_half = w_u8.shape
        k_in = k_half * 2
        vals = torch.stack((lo, hi), dim=-1).reshape(n_out, k_in // 32, 32)
        sc = torch.exp2(s_u8.to(torch.float32) - 127.0).unsqueeze(-1)
        return (vals * sc).reshape(n_out, k_in)

    layer_rows: list[dict[str, Any]] = []
    n_exp = len(selected) if args.limit_experts <= 0 else min(args.limit_experts, len(selected))

    for i_e in range(n_exp):
        te0 = time.perf_counter()
        s = selected[i_e]
        eid = s["expert"]
        ep = experts_pack[eid]
        w1_pt = deq_f32(ep["w1_w"].to(dev), ep["w1_s"].to(dev))
        w2_pt = deq_f32(ep["w2_w"].to(dev), ep["w2_s"].to(dev))
        W1_raw = w1_pt.T.contiguous()  # [768, 4096]
        W2_t = w2_pt.T.contiguous()    # [4096, 768]
        dm = torch.from_numpy(dead_masks_layer[eid]).to(dev)
        lm = ~dm
        # Always apply P0: zero dead-paired w1 rows & dead w2 cols (exact teacher equiv)
        W1_live = W1_raw.clone()
        if dm.any():
            W1_live[:, dm] = 0.0
        W2_live = W2_t.clone()
        if dm.any():
            W2_live[dm, :] = 0.0

        zf = z_in_fit_all[ep["fit_tok_pos"]].to(device=dev, dtype=torch.float32)
        zv = z_in_val_all[ep["val_tok_pos"]].to(device=dev, dtype=torch.float32)
        zov = z_out_val_all[ep["val_tok_pos"]].to(device=dev, dtype=torch.float32)
        w_tok_val = ep["val_w"].to(device=dev, dtype=torch.float32)

        # Chunked H1 (w1 Hessian)
        H1 = torch.zeros((768, 768), dtype=torch.float32, device=dev)
        nf = int(zf.shape[0])
        for cs in range(0, nf, TOK_CHUNK):
            zc = zf[cs : cs + TOK_CHUNK]
            H1.addmm_(zc.T, zc)
        H1.div_(float(nf))

        # Clean H2 (w2 Hessian from teacher live activations)
        H2_clean, _, _ = compute_fit_hessians(zf, W1_live, None, clamp_scale, dev)

        # Teacher val denominators (reused across all evaluations!)
        zW1_sq, h_sq, f_sq, u_sq = compute_teacher_val_denoms(
            zv, zov, W1_raw, W2_t, lm, norm_w, norm_eps, up_w, clamp_scale
        )

        seed_w1 = SEED_BASE + layer_idx * 10007 + eid * 101 + 11
        seed_w2 = SEED_BASE + layer_idx * 10007 + eid * 101 + 22

        # --- Cache quantized w1 (key = (K1, w1_apply_out_arg)) ---
        w1_cache: dict[tuple[float, Any], dict[str, Any]] = {}
        def get_w1(K1: float, app_out: bool | None) -> dict[str, Any]:
            key = (float(K1), app_out)
            if key not in w1_cache:
                w1_cache[key] = quantize_and_refit_mul1(
                    W1_live, W1_live, H1, K1, seed_w1,
                    apply_out_scales=app_out, lock_svh_mask=dm,
                )
            return w1_cache[key]

        # --- Cache H_clean w2 (key = (K2, w2_apply_out_arg)) ---
        w2_clean_cache: dict[tuple[float, Any], dict[str, Any]] = {}
        def get_w2_clean(K2: float, app_out: bool | None) -> dict[str, Any]:
            key = (float(K2), app_out)
            if key not in w2_clean_cache:
                w2_clean_cache[key] = quantize_and_refit_mul1(
                    W2_live, W2_live, H2_clean, K2, seed_w2,
                    apply_out_scales=app_out, lock_suh_mask=dm,
                )
            return w2_clean_cache[key]

        # Helper to evaluate all 3 stages (pre, beta, ref) and append one clean row
        def record_config(
            exp_group: str,
            variant: str,
            K1: float,
            K2: float,
            w1_app_arg: bool | None,
            w2_app_arg: bool | None,
            r1: dict[str, Any],
            r2: dict[str, Any],
            extra: dict[str, Any] | None = None,
        ) -> None:
            m_pre = eval_stage_chunked(
                zv, zov, w_tok_val, lm, W1_raw, W2_t, r1["Q_pre"], r2["Q_pre"],
                norm_w, norm_eps, up_w, clamp_scale, u_sq, f_sq, h_sq, zW1_sq,
            )
            beta_e = compute_beta_e_chunked(zf, r1["Q_pre"], W1_raw, W2_t, r2["Q_pre"], clamp_scale)
            Q2_beta, _, _ = apply_beta_to_w2(r2, beta_e, dm)
            m_beta = eval_stage_chunked(
                zv, zov, w_tok_val, lm, W1_raw, W2_t, r1["Q_pre"], Q2_beta,
                norm_w, norm_eps, up_w, clamp_scale, u_sq, f_sq, h_sq, zW1_sq,
            )
            del Q2_beta
            m_ref = eval_stage_chunked(
                zv, zov, w_tok_val, lm, W1_raw, W2_t, r1["Q_ref"], r2["Q_ref"],
                norm_w, norm_eps, up_w, clamp_scale, u_sq, f_sq, h_sq, zW1_sq,
            )

            w1_svh_dead_pre = float(r1["svh_pre"][dm].abs().max().item()) if dm.any() else 0.0
            w1_svh_dead_ref = float(r1["svh_ref"][dm].abs().max().item()) if dm.any() else 0.0
            w2_suh_dead_pre = float(r2["suh_pre"][dm].abs().max().item()) if dm.any() else 0.0
            w2_suh_dead_ref = float(r2["suh_ref"][dm].abs().max().item()) if dm.any() else 0.0

            row = {
                "layer": layer_idx,
                "expert": eid,
                "stratum": s["stratum"],
                "tag": s["tag"],
                "dead_count": s["dead_w2_count"],
                "dead_frac": s["dead_w2_frac"],
                "fit_tokens": s["fit_tokens"],
                "val_tokens": s["val_tokens"],
                "exp_group": exp_group,
                "variant": variant,
                "K1": K1,
                "K2": K2,
                "avg_bpw": 0.5 * (K1 + K2),
                "w1_app_out_arg": "auto" if w1_app_arg is None else str(w1_app_arg),
                "w2_app_out_arg": "auto" if w2_app_arg is None else str(w2_app_arg),
                "w1_app_out_used": r1["apply_out_scales_used"],
                "w2_app_out_used": r2["apply_out_scales_used"],
                "w1_g_scale": r1["g_scale"],
                "w2_g_scale": r2["g_scale"],
                "beta_e": beta_e,
                "w1_svh_dead_max": max(w1_svh_dead_pre, w1_svh_dead_ref),
                "w2_suh_dead_max": max(w2_suh_dead_pre, w2_suh_dead_ref),
                "finite_ok": bool(r1["finite_ok"] and r2["finite_ok"]),
                **{f"pre_{k}": v for k, v in m_pre.items()},
                **{f"beta_{k}": v for k, v in m_beta.items()},
                **{f"ref_{k}": v for k, v in m_ref.items()},
            }
            if extra:
                row.update(extra)
            layer_rows.append(row)

        # ---- Exp A: w1 > w2 vs w1 < w2 exact iso-byte (H_clean, stock apply_out_scales=None) ----
        for K1, K2 in EXP_A_PAIRS:
            r1 = get_w1(K1, None)
            r2 = get_w2_clean(K2, None)
            record_config("ExpA_asymmetry", "H_clean", K1, K2, None, None, r1, r2)

        # ---- Exp B: H_mid(A_hat) sequential compensation (on K1 in {1.5, 2.0}, K2 in {1.5, 2.0}) ----
        for K1 in (1.5, 2.0):
            r1 = get_w1(K1, None)
            _, H_hat, C_hat = compute_fit_hessians(zf, W1_live, r1["Q_pre"], clamp_scale, dev)
            # Precompute compensated targets for this K1 (reused across K2=1.5 and K2=2.0!)
            comp_targets: list[tuple[str, torch.Tensor, dict[str, Any]]] = []
            for lam_f in COMP_LAMBDAS:
                lbl = f"{lam_f:.0e}".replace("-0", "-")
                w2_c = solve_compensated_w2(H_hat, C_hat, W2_live, lam_f, dm, residual_centered=False)
                # Diagnostic norm ratio of compensated vs original live W2
                rel_diff = float((w2_c - W2_live).square().sum().item() / W2_live.square().sum().clamp_min(1e-30).item())
                comp_targets.append((f"H_hat_comp_{lbl}", w2_c, {"lam_frac": lam_f, "w2_target_rel_diff": rel_diff, "residual_centered": False}))
                w2_cr = solve_compensated_w2(H_hat, C_hat, W2_live, lam_f, dm, residual_centered=True)
                rel_diff_r = float((w2_cr - W2_live).square().sum().item() / W2_live.square().sum().clamp_min(1e-30).item())
                comp_targets.append((f"H_hat_comp_res_{lbl}", w2_cr, {"lam_frac": lam_f, "w2_target_rel_diff": rel_diff_r, "residual_centered": True}))

            for K2 in (1.5, 2.0):
                # H_hat_only: H_hat Hessian, original W2_live
                r2_ho = quantize_and_refit_mul1(W2_live, W2_live, H_hat, K2, seed_w2, apply_out_scales=None, lock_suh_mask=dm)
                record_config("ExpB_Hmid", "H_hat_only", K1, K2, None, None, r1, r2_ho, {"lam_frac": 0.0, "w2_target_rel_diff": 0.0, "residual_centered": False})
                del r2_ho
                # Compensated targets
                for vname, w2_t_comp, emeta in comp_targets:
                    r2_c = quantize_and_refit_mul1(w2_t_comp, w2_t_comp, H_hat, K2, seed_w2, apply_out_scales=None, lock_suh_mask=dm)
                    record_config("ExpB_Hmid", vname, K1, K2, None, None, r1, r2_c, emeta)
                    del r2_c

            for _, w2_c, _ in comp_targets:
                del w2_c
            comp_targets.clear()
            del H_hat, C_hat

        # ---- Exp C: apply_out_scales=False across all 3 depths ----
        for K1, K2 in EXP_C_W1_PAIRS:
            r1_f = get_w1(K1, False)
            r2_t = get_w2_clean(K2, None)
            record_config("ExpC_apply_out", "w1_applyFalse_w2_auto", K1, K2, False, None, r1_f, r2_t)
        for K1, K2 in EXP_C_W2_PAIRS:
            r1_t = get_w1(K1, None)
            r2_f = get_w2_clean(K2, False)
            record_config("ExpC_apply_out", "w1_auto_w2_applyFalse", K1, K2, None, False, r1_t, r2_f)

        # Free caches cleanly
        w1_cache.clear()
        w2_clean_cache.clear()
        del H1, H2_clean, W1_raw, W1_live, W2_t, W2_live, zf, zv, zov, w_tok_val
        print(
            f"  [L{layer_idx:02d} {i_e+1:2d}/{n_exp}] e{eid:03d} ({s['stratum']:16s}, dead={s['dead_w2_count']:4d}, "
            f"fit={s['fit_tokens']:5d}, val={s['val_tokens']:4d}) done in {time.perf_counter()-te0:.1f}s",
            flush=True,
        )

    del cap, z_in_fit_all, z_in_val_all, z_out_val_all, experts_pack
    torch.cuda.empty_cache()
    gc.collect()

    partial_p = OUT_DIR / f"v7_partial_L{layer_idx:02d}.json"
    partial_p.write_text(json.dumps(layer_rows, indent=2), encoding="utf-8")
    print(f"  Saved partial results -> {partial_p} ({len(layer_rows)} rows)", flush=True)
    return layer_rows


def aggregate_rows(rows: list[dict[str, Any]], group_keys: list[str], metrics: list[str]) -> list[dict[str, Any]]:
    buckets: dict[tuple, list[dict]] = {}
    for r in rows:
        k = tuple(r[gk] for gk in group_keys)
        buckets.setdefault(k, []).append(r)
    out = []
    for k, grp in sorted(buckets.items()):
        d = {gk: kv for gk, kv in zip(group_keys, k)}
        d["n"] = len(grp)
        for m in metrics:
            vals = [x[m] for x in grp if x.get(m) is not None and math.isfinite(x[m])]
            d[f"{m}_mean"] = float(np.mean(vals)) if vals else None
            d[f"{m}_median"] = float(np.median(vals)) if vals else None
        out.append(d)
    return out


def paired_delta(rows: list[dict], filter_a, filter_b, key_fn, field: str, lower_is_better: bool = False) -> dict[str, Any]:
    """Compare B - A (or % MSE reduction if lower_is_better=True) across matched experts."""
    ma = {key_fn(r): r for r in rows if filter_a(r)}
    mb = {key_fn(r): r for r in rows if filter_b(r)}
    common = sorted(set(ma.keys()) & set(mb.keys()))
    diffs = []
    pcts = []
    wins = 0
    for k in common:
        va = ma[k][field]
        vb = mb[k][field]
        if lower_is_better:
            if va > 1e-30:
                pct = 100.0 * (va - vb) / va
                pcts.append(pct)
                diffs.append(vb - va)
                if vb < va:
                    wins += 1
        else:
            d = vb - va
            diffs.append(d)
            if d > 0:
                wins += 1
    out = {"n": len(common), "wins_b": wins}
    if lower_is_better:
        out["mse_red_pct_mean"] = float(np.mean(pcts)) if pcts else None
        out["mse_red_pct_med"] = float(np.median(pcts)) if pcts else None
    else:
        out["delta_mean"] = float(np.mean(diffs)) if diffs else None
        out["delta_med"] = float(np.median(diffs)) if diffs else None
    return out


def build_summary(all_rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics = [
        "w1_g_scale", "w2_g_scale", "beta_e",
        "pre_w1_live_sqnr", "pre_h_act_rel_mse", "pre_w2_only_rel_mse",
        "pre_full_rel_mse", "pre_full_sqnr_db", "pre_latent_up_rel_mse", "pre_latent_up_sqnr_db",
        "beta_full_rel_mse", "beta_full_sqnr_db", "beta_latent_up_rel_mse", "beta_latent_up_sqnr_db",
        "ref_w1_live_sqnr", "ref_h_act_rel_mse", "ref_w2_only_rel_mse",
        "ref_full_rel_mse", "ref_full_sqnr_db", "ref_latent_up_rel_mse", "ref_latent_up_sqnr_db",
    ]
    summary_global = aggregate_rows(all_rows, ["exp_group", "variant", "K1", "K2"], metrics)
    summary_by_layer = aggregate_rows(all_rows, ["layer", "exp_group", "variant", "K1", "K2"], metrics)
    summary_by_layer_stratum = aggregate_rows(all_rows, ["layer", "stratum", "exp_group", "variant", "K1", "K2"], metrics)

    # Dead lock & finite audit
    dead_lock_audit = {
        "max_w1_svh_dead": max(r["w1_svh_dead_max"] for r in all_rows),
        "max_w2_suh_dead": max(r["w2_suh_dead_max"] for r in all_rows),
        "any_non_finite": any(not r["finite_ok"] for r in all_rows),
        "total_rows": len(all_rows),
    }

    # --- Exp A iso-byte pairwise comparisons: B = (w1 > w2) vs A = (w1 < w2) ---
    exp_a_iso = [
        ((1.5, 2.0), (2.0, 1.5)),
        ((2.0, 2.0), (2.5, 1.5)),
        ((2.0, 2.5), (2.5, 2.0)),
    ]
    exp_a_comparisons = []
    for pa, pb in exp_a_iso:
        for lscope in ("ALL", 3, 20, 37):
            fa = lambda r, p=pa, ls=lscope: r["exp_group"] == "ExpA_asymmetry" and (r["K1"], r["K2"]) == p and (ls == "ALL" or r["layer"] == ls)
            fb = lambda r, p=pb, ls=lscope: r["exp_group"] == "ExpA_asymmetry" and (r["K1"], r["K2"]) == p and (ls == "ALL" or r["layer"] == ls)
            kf = lambda r: (r["layer"], r["expert"])
            exp_a_comparisons.append({
                "layer": lscope,
                "base_pair": list(pa),
                "alt_pair_hi_w1": list(pb),
                "avg_bpw": 0.5 * (pa[0] + pa[1]),
                "pre_full_dB": paired_delta(all_rows, fa, fb, kf, "pre_full_sqnr_db"),
                "ref_full_dB": paired_delta(all_rows, fa, fb, kf, "ref_full_sqnr_db"),
                "pre_lat_dB": paired_delta(all_rows, fa, fb, kf, "pre_latent_up_sqnr_db"),
                "ref_lat_dB": paired_delta(all_rows, fa, fb, kf, "ref_latent_up_sqnr_db"),
            })

    # --- Exp B H_mid vs H_clean (overall, by layer, and low-token <1000 vs high-token >=1000) ---
    exp_b_variants = ["H_hat_only", "H_hat_comp_1e-2", "H_hat_comp_1e-1", "H_hat_comp_res_1e-2", "H_hat_comp_res_1e-1"]
    exp_b_comparisons = []
    for pair in EXP_B_PAIRS:
        for vname in exp_b_variants:
            for scope_name, pred in (
                ("ALL", lambda r: True),
                ("L03", lambda r: r["layer"] == 3),
                ("L20", lambda r: r["layer"] == 20),
                ("L37", lambda r: r["layer"] == 37),
                ("low_tok_lt_1000", lambda r: r["fit_tokens"] < 1000),
                ("mid_tok_1k_3k", lambda r: 1000 <= r["fit_tokens"] < 3000),
                ("high_tok_ge_3k", lambda r: r["fit_tokens"] >= 3000),
            ):
                fa = lambda r, p=pair, pr=pred: r["exp_group"] == "ExpA_asymmetry" and (r["K1"], r["K2"]) == p and pr(r)
                fb = lambda r, p=pair, vn=vname, pr=pred: r["exp_group"] == "ExpB_Hmid" and r["variant"] == vn and (r["K1"], r["K2"]) == p and pr(r)
                kf = lambda r: (r["layer"], r["expert"])
                d_ref_full = paired_delta(all_rows, fa, fb, kf, "ref_full_sqnr_db")
                if d_ref_full["n"] == 0:
                    continue
                exp_b_comparisons.append({
                    "pair": list(pair),
                    "variant": vname,
                    "scope": scope_name,
                    "pre_full_dB": paired_delta(all_rows, fa, fb, kf, "pre_full_sqnr_db"),
                    "beta_full_dB": paired_delta(all_rows, fa, fb, kf, "beta_full_sqnr_db"),
                    "ref_full_dB": d_ref_full,
                    "ref_lat_dB": paired_delta(all_rows, fa, fb, kf, "ref_latent_up_sqnr_db"),
                })

    # --- Exp C apply_out_scales=False vs auto (True) ---
    exp_c_comparisons = []
    for pair in EXP_C_W1_PAIRS:
        for lscope in ("ALL", 3, 20, 37):
            fa = lambda r, p=pair, ls=lscope: r["exp_group"] == "ExpA_asymmetry" and (r["K1"], r["K2"]) == p and (ls == "ALL" or r["layer"] == ls)
            fb = lambda r, p=pair, ls=lscope: r["exp_group"] == "ExpC_apply_out" and r["variant"] == "w1_applyFalse_w2_auto" and (r["K1"], r["K2"]) == p and (ls == "ALL" or r["layer"] == ls)
            kf = lambda r: (r["layer"], r["expert"])
            exp_c_comparisons.append({
                "test": "w1_applyFalse_w2_auto",
                "pair": list(pair), "layer": lscope,
                "pre_full_dB": paired_delta(all_rows, fa, fb, kf, "pre_full_sqnr_db"),
                "ref_full_dB": paired_delta(all_rows, fa, fb, kf, "ref_full_sqnr_db"),
                "ref_lat_dB": paired_delta(all_rows, fa, fb, kf, "ref_latent_up_sqnr_db"),
            })
    for pair in EXP_C_W2_PAIRS:
        for lscope in ("ALL", 3, 20, 37):
            fa = lambda r, p=pair, ls=lscope: r["exp_group"] == "ExpA_asymmetry" and (r["K1"], r["K2"]) == p and (ls == "ALL" or r["layer"] == ls)
            fb = lambda r, p=pair, ls=lscope: r["exp_group"] == "ExpC_apply_out" and r["variant"] == "w1_auto_w2_applyFalse" and (r["K1"], r["K2"]) == p and (ls == "ALL" or r["layer"] == ls)
            kf = lambda r: (r["layer"], r["expert"])
            exp_c_comparisons.append({
                "test": "w1_auto_w2_applyFalse",
                "pair": list(pair), "layer": lscope,
                "pre_full_dB": paired_delta(all_rows, fa, fb, kf, "pre_full_sqnr_db"),
                "ref_full_dB": paired_delta(all_rows, fa, fb, kf, "ref_full_sqnr_db"),
                "ref_lat_dB": paired_delta(all_rows, fa, fb, kf, "ref_latent_up_sqnr_db"),
            })

    # --- Exp D: pre -> beta -> ref progression ---
    exp_d_progression = []
    for pair in EXP_A_PAIRS:
        for lscope in ("ALL", 3, 20, 37):
            sub = [r for r in all_rows if r["exp_group"] == "ExpA_asymmetry" and (r["K1"], r["K2"]) == pair and (lscope == "ALL" or r["layer"] == lscope)]
            if not sub:
                continue
            d_pb_full = [r["beta_full_sqnr_db"] - r["pre_full_sqnr_db"] for r in sub]
            d_pr_full = [r["ref_full_sqnr_db"] - r["pre_full_sqnr_db"] for r in sub]
            d_br_full = [r["ref_full_sqnr_db"] - r["beta_full_sqnr_db"] for r in sub]
            d_pb_lat = [r["beta_latent_up_sqnr_db"] - r["pre_latent_up_sqnr_db"] for r in sub]
            d_pr_lat = [r["ref_latent_up_sqnr_db"] - r["pre_latent_up_sqnr_db"] for r in sub]
            betas = [r["beta_e"] for r in sub]
            # Fraction of refit gain captured by single scalar beta_e
            tot = float(np.mean(d_pr_full))
            cap_frac = float(np.mean(d_pb_full)) / tot if abs(tot) > 1e-6 else None
            exp_d_progression.append({
                "pair": list(pair), "layer": lscope, "n": len(sub),
                "beta_e_mean": float(np.mean(betas)), "beta_e_med": float(np.median(betas)),
                "beta_e_min": float(np.min(betas)), "beta_e_max": float(np.max(betas)),
                "beta_minus_pre_full_dB": float(np.mean(d_pb_full)),
                "beta_wins_vs_pre_full": int(sum(x > 0 for x in d_pb_full)),
                "ref_minus_pre_full_dB": float(np.mean(d_pr_full)),
                "ref_minus_beta_full_dB": float(np.mean(d_br_full)),
                "beta_share_of_refit_full": cap_frac,
                "beta_minus_pre_lat_dB": float(np.mean(d_pb_lat)),
                "ref_minus_pre_lat_dB": float(np.mean(d_pr_lat)),
            })

    return {
        "dead_lock_audit": dead_lock_audit,
        "summary_global": summary_global,
        "summary_by_layer": summary_by_layer,
        "summary_by_layer_stratum": summary_by_layer_stratum,
        "exp_a_iso_byte_comparisons": exp_a_comparisons,
        "exp_b_hmid_comparisons": exp_b_comparisons,
        "exp_c_apply_out_comparisons": exp_c_comparisons,
        "exp_d_beta_progression": exp_d_progression,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=str, default="3,20,37")
    ap.add_argument("--limit-experts", type=int, default=0, help="0 = all 24 experts per layer")
    ap.add_argument("--out", type=str, default=str(OUT_DIR / "v7_ablations_results.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    print(f"[v7] GPU: {torch.cuda.get_device_name(0)} | exllamav3 mul1 PTQ ablations", flush=True)

    audit = np.load(TRACK3_DIR / "dead_neuron_audit.npz")
    moe_layers = audit["moe_layers"]
    lut_mxfp4 = torch.tensor(nmod._MXFP4_E2M1_LUT, dtype=torch.float32, device=dev)

    layers = [int(x.strip()) for x in args.layers.split(",") if x.strip()]
    all_rows: list[dict[str, Any]] = []
    for l_idx in layers:
        li = int(np.where(moe_layers == l_idx)[0][0])
        dm_layer = audit["dead_w2_mask"][li]
        l_rows = run_layer(l_idx, args, dev, lut_mxfp4, dm_layer)
        all_rows.extend(l_rows)

    summary = build_summary(all_rows)
    out_obj = {
        "config": {
            "gpu": torch.cuda.get_device_name(0),
            "venv": "nemochonk-exl3",
            "exllamav3_version": "1.7.6+cu128.torch2.10.0",
            "codebook": "mul1",
            "p0_baseline": "T2_zero_w1_lock_suh",
            "layers": layers,
            "n_experts_total": len({(r["layer"], r["expert"]) for r in all_rows}),
            "exp_a_pairs": [list(p) for p in EXP_A_PAIRS],
            "exp_b_pairs": [list(p) for p in EXP_B_PAIRS],
            "exp_c_w1_pairs": [list(p) for p in EXP_C_W1_PAIRS],
            "exp_c_w2_pairs": [list(p) for p in EXP_C_W2_PAIRS],
            "comp_lambdas": list(COMP_LAMBDAS),
            "als_rounds": 4,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        **summary,
        "rows": all_rows,
    }
    out_p = Path(args.out)
    out_p.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
    print(f"\n[v7] DONE in {out_obj['config']['elapsed_s']:.1f}s -> {out_p} ({out_p.stat().st_size/1e6:.2f} MB)", flush=True)
    print(f"[v7] Dead-lock audit: {summary['dead_lock_audit']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
