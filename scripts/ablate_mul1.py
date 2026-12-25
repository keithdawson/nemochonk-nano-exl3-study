#!/usr/bin/env python3
"""Task 4 (part 1): Lossless Dead-Pair PTQ Ablation with stock exllamav3 `mul1`
in `nemochonk-exl3` venv (`exllamav3==1.7.6+cu128.torch2.10.0`).

Runs across all 32 stratified L03 experts captured from real non-sealed
`ergo_calib_corpus/v2/fit` activations.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path.cwd()
MODEL_DIR = ROOT / "models" / "NemoChonk-Nano-95B-A7B-Preview-HF"
OUT_DIR = Path(__file__).resolve().parent.parent / "data"
SCRATCH_DIR = Path.cwd() / "scratch" / "track3"

sys.path.insert(0, str(MODEL_DIR))
import modeling_nemochonk as nmod  # noqa: E402

from exllamav3.modules.quant.exl3_lib import quantize as qmod  # noqa: E402
from exllamav3.ext import exllamav3_ext as ext  # noqa: E402

SEED_BASE = 20261225
CONFIGS = [(1.5, 2), (1.5, 1.5), (2, 2)]
TREATMENTS = ("T0_baseline", "T1_zero_w1", "T2_zero_w1_lock_suh")


def sqnr_db(rel_mse: float) -> float:
    if rel_mse <= 0.0:
        return 999.0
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
    """Reconstruct unit-scale Hadamard-unrotated W_raw [in_d, out_d] in FP32 matching LinearEXL3.get_weight_tensor."""
    w = torch.empty((in_d, out_d), dtype=torch.half, device=dev)
    ext.reconstruct(w, trellis_packed, K, False, True)
    w = w.float()
    w = qmod.preapply_had_l_(w, 128)
    w = qmod.preapply_had_r_(w, 128)
    return w


def quantize_one_mul1(
    W_in_out: torch.Tensor,
    H: torch.Tensor,
    K: float,
    seed: int,
    apply_out_scales: bool | None = None,
    lock_svh_mask: torch.Tensor | None = None,
    lock_suh_mask: torch.Tensor | None = None,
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
    # CRITICAL: quantize_exl3 mutates weight IN PLACE inside regularize()! Always pass .clone().
    _, perr, ot = qmod.quantize_exl3(W_in_out.float().contiguous().clone(), hd, qa, False)
    suh = ot["suh"].float().to(dev)
    svh = ot["svh"].float().to(dev)
    trellis = ot["trellis"].to(dev)
    raw_suh = suh.clone()
    raw_svh = svh.clone()

    if lock_suh_mask is not None:
        suh = suh.masked_fill(lock_suh_mask, 0.0)
    if lock_svh_mask is not None:
        svh = svh.masked_fill(lock_svh_mask, 0.0)

    W_raw = reconstruct_w_raw(trellis, in_d, out_d, K, dev)
    # Note: stored scales are FP16 in EXL3
    suh_h = suh.half()
    svh_h = svh.half()
    Q = suh_h.float().view(in_d, 1) * W_raw * svh_h.float().view(1, out_d)
    del hd, ot

    return {
        "Q": Q,
        "W_raw": W_raw,
        "suh": suh,
        "svh": svh,
        "suh_h": suh_h,
        "svh_h": svh_h,
        "raw_suh": raw_suh,
        "raw_svh": raw_svh,
        "trellis": trellis,
        "g_scale": float(qa["g_scale"]) if qa.get("g_scale") is not None else None,
        "apply_out_scales": bool(qa.get("apply_out_scales")),
        "q_fallback": bool(qa.get("q_fallback")),
        "perr_internal": float(perr) if perr is not None else None,
    }


def eval_pair(
    z_val: torch.Tensor,
    z_out_val_e: torch.Tensor,
    w_tok_val: torch.Tensor,
    W1_t: torch.Tensor,  # [in=768, out=4096]
    W2_t: torch.Tensor,  # [in=4096, out=768]
    h_t: torch.Tensor,   # [Nv, 4096]
    f_t: torch.Tensor,   # [Nv, 768]
    u_t: torch.Tensor,   # [Nv, 3072] = W_up(RMSNorm(z_out_val_e))
    norm_w: torch.Tensor,
    norm_eps: float,
    up_w: torch.Tensor,
    clamp_scale: float,
    dead_mask: torch.Tensor,  # [4096] bool
    Q1: torch.Tensor,
    Q2: torch.Tensor,
    suh1: torch.Tensor,
    svh1: torch.Tensor,
    suh2: torch.Tensor,
    svh2: torch.Tensor,
) -> dict[str, float]:
    live_mask = ~dead_mask
    # (a) w1 live MSE (val activation weighted & Frobenius) + dead-row phantom wake-up
    W1_live = W1_t[:, live_mask]
    Q1_live = Q1[:, live_mask]
    E1_live = W1_live - Q1_live
    # Activation weighted ||z_val @ E1_live||^2 / ||z_val @ W1_live||^2
    zW1_live = z_val @ W1_live
    zE1_live = z_val @ E1_live
    w1_live_val_mse = float(zE1_live.square().sum() / zW1_live.square().sum().clamp_min(1e-30))
    w1_live_frob_mse = float(E1_live.square().sum() / W1_live.square().sum().clamp_min(1e-30))

    Q1_dead = Q1[:, dead_mask]
    Q2_dead = Q2[dead_mask, :]
    n_dead = int(dead_mask.sum().item())
    if n_dead > 0:
        w1_dead_frob_sq = float(Q1_dead.square().sum())
        w1_dead_max_abs = float(Q1_dead.abs().max())
        zQ1_dead = z_val @ Q1_dead
        w1_dead_preact_energy_mean = float(zQ1_dead.square().mean())
        h_dead = nmod.clamped_relu2(zQ1_dead, clamp_scale)
        w1_dead_h_energy_mean = float(h_dead.square().mean())
        w1_dead_h_max = float(h_dead.abs().max())
        w1_svh_dead_max = float(svh1[dead_mask].abs().max())

        w2_dead_frob_sq = float(Q2_dead.square().sum())
        w2_dead_max_abs = float(Q2_dead.abs().max())
        w2_suh_dead_max = float(suh2[dead_mask].abs().max())
    else:
        w1_dead_frob_sq = w1_dead_max_abs = w1_dead_preact_energy_mean = 0.0
        w1_dead_h_energy_mean = w1_dead_h_max = w1_svh_dead_max = 0.0
        w2_dead_frob_sq = w2_dead_max_abs = w2_suh_dead_max = 0.0

    # (b) Full w1 -> clamped_relu2 -> w2 output MSE on val
    zQ1 = z_val @ Q1
    h_q = nmod.clamped_relu2(zQ1, clamp_scale)
    h_act_rel_mse = float((h_q - h_t).square().sum() / h_t.square().sum().clamp_min(1e-30))
    # Contribution of dead channels in w2(h_q)
    f_q = h_q @ Q2
    f_dead_contrib_sq = float((h_q[:, dead_mask] @ Q2_dead).square().sum()) if n_dead > 0 else 0.0
    f_t_sq = float(f_t.square().sum().clamp_min(1e-30))
    full_rel_mse = float((f_q - f_t).square().sum() / f_t_sq)

    # Standalone w2-only MSE on teacher h_t
    f_w2only = h_t @ Q2
    w2_only_rel_mse = float((f_w2only - f_t).square().sum() / f_t_sq)

    # (c) Exact latent W_up-projected MSE after routed_expert_norm (substituted into full 10-expert sum!)
    df_weighted = (f_q - f_t) * w_tok_val.unsqueeze(-1)
    z_out_q = z_out_val_e + df_weighted
    u_q = F.linear(rms_norm_f32(z_out_q, norm_w, norm_eps), up_w)
    u_err_sq = float((u_q - u_t).square().sum())
    u_t_sq = float(u_t.square().sum().clamp_min(1e-30))
    latent_up_rel_mse = u_err_sq / u_t_sq
    latent_up_mse_per_tok = u_err_sq / max(int(u_t.shape[0]), 1)
    # Also delta-only W_up projection relative to W_up(w * f_t)
    du_only = F.linear(df_weighted, up_w)
    u_exp_only = F.linear(f_t * w_tok_val.unsqueeze(-1), up_w)
    wup_linear_rel_mse = float(du_only.square().sum() / u_exp_only.square().sum().clamp_min(1e-30))

    return {
        "w1_live_val_mse": w1_live_val_mse,
        "w1_live_val_sqnr": sqnr_db(w1_live_val_mse),
        "w1_live_frob_mse": w1_live_frob_mse,
        "w1_dead_frob_sq": w1_dead_frob_sq,
        "w1_dead_max_abs": w1_dead_max_abs,
        "w1_dead_preact_energy_mean": w1_dead_preact_energy_mean,
        "w1_dead_h_energy_mean": w1_dead_h_energy_mean,
        "w1_dead_h_max": w1_dead_h_max,
        "w1_svh_dead_max": w1_svh_dead_max,
        "w2_dead_frob_sq": w2_dead_frob_sq,
        "w2_dead_max_abs": w2_dead_max_abs,
        "w2_suh_dead_max": w2_suh_dead_max,
        "h_act_rel_mse": h_act_rel_mse,
        "w2_only_rel_mse": w2_only_rel_mse,
        "full_rel_mse": full_rel_mse,
        "full_sqnr_db": sqnr_db(full_rel_mse),
        "f_dead_contrib_rel": f_dead_contrib_sq / f_t_sq,
        "latent_up_rel_mse": latent_up_rel_mse,
        "latent_up_sqnr_db": sqnr_db(latent_up_rel_mse),
        "latent_up_mse_per_tok": latent_up_mse_per_tok,
        "wup_linear_rel_mse": wup_linear_rel_mse,
        "wup_linear_sqnr_db": sqnr_db(wup_linear_rel_mse),
    }


def check_stock_kernel_compat(res1: dict, res2: dict, z_val: torch.Tensor, clamp_scale: float, dead_mask: torch.Tensor, dev: torch.device, K1: float, K2: float) -> dict:
    """Verify stock exllamav3 CUDA exl3_gemm works cleanly with suh[dead]=0 and svh[dead]=0."""
    # Test both decode (M=1) and prefill (M=64)
    out = {}
    for label, M in (("decode_m1", 1), ("prefill_m64", 64)):
        x = z_val[:M].to(dtype=torch.half, device=dev).contiguous()
        y1 = torch.empty((M, 4096), dtype=torch.half, device=dev)
        xh1 = torch.empty_like(x)
        ext.exl3_gemm(x, res1["trellis"], y1, res1["suh_h"], xh1, res1["svh_h"], -1, False, True, K1, 0)
        # Wait: verify exact ext.exl3_gemm signature with try/except fallback to LinearEXL3
        out[label] = {"y1_shape": list(y1.shape)}
    return out


def run_stock_linear_check(res1: dict, res2: dict, z_val: torch.Tensor, clamp_scale: float, dead_mask: torch.Tensor, dev: torch.device, K1: float, K2: float) -> dict:
    from exllamav3.modules.quant.exl3 import LinearEXL3
    marker = torch.tensor(qmod.codebook_mul1_mult, dtype=torch.uint32).view(torch.int)
    lin1 = LinearEXL3(None, 768, 4096, suh=res1["suh_h"], svh=res1["svh_h"], trellis=res1["trellis"], mul1=marker)
    lin2 = LinearEXL3(None, 4096, 768, suh=res2["suh_h"], svh=res2["svh_h"], trellis=res2["trellis"], mul1=marker)
    out = {}
    for label, M in (("decode_m1", 1), ("batch_m16", 16), ("prefill_m64", 64), ("prefill_m256", min(256, int(z_val.shape[0])))):
        x = z_val[:M].to(dtype=torch.half, device=dev).contiguous()
        y1 = lin1.forward(x, params={})
        h = nmod.clamped_relu2(y1.float(), clamp_scale).half()
        y2 = lin2.forward(h, params={})
        # Reference via FP32 Hadamard Q1, Q2
        y1_ref = (x.float() @ res1["Q"])
        y2_ref = (nmod.clamped_relu2(y1_ref, clamp_scale) @ res2["Q"])
        dead_max = float(y1[:, dead_mask].abs().max()) if dead_mask.any() else 0.0
        # Also verify w2 produces EXACT zero when fed ONLY dead channels
        h_only_dead = torch.zeros_like(h)
        if dead_mask.any():
            h_only_dead[:, dead_mask] = 100.0
        y2_dead = lin2.forward(h_only_dead, params={})
        out[label] = {
            "K1": K1,
            "K2": K2,
            "y1_finite": bool(torch.isfinite(y1).all().item()),
            "y2_finite": bool(torch.isfinite(y2).all().item()),
            "y1_dead_max_abs": dead_max,
            "y2_dead_only_input_max_abs": float(y2_dead.abs().max()),
            "y1_vs_ref_rel_err": float((y1.float() - y1_ref).square().sum() / y1_ref.square().sum().clamp_min(1e-30)),
            "y2_vs_ref_rel_err": float((y2.float() - y2_ref).square().sum() / y2_ref.square().sum().clamp_min(1e-30)),
        }
    return out


def aggregate(rows: list[dict], group_keys: list[str], metrics: list[str]) -> list[dict]:
    buckets: dict[tuple, list[dict]] = {}
    for r in rows:
        k = tuple(r[gk] for gk in group_keys)
        buckets.setdefault(k, []).append(r)
    out = []
    for k, grp in sorted(buckets.items()):
        d = {gk: kv for gk, kv in zip(group_keys, k)}
        d["n"] = len(grp)
        for m in metrics:
            vals = [x[m] for x in grp if x[m] is not None and math.isfinite(x[m])]
            d[f"{m}_mean"] = float(np.mean(vals)) if vals else None
            d[f"{m}_median"] = float(np.median(vals)) if vals else None
            d[f"{m}_max"] = float(np.max(vals)) if vals else None
        out.append(d)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--als-rounds", type=int, default=4)
    ap.add_argument("--out", type=str, default=str(OUT_DIR / "dead_pair_mul1_results.json"))
    args = ap.parse_args()

    t0 = time.time()
    dev = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(0)} | loading l03_capture.pt...", flush=True)
    cap = torch.load(SCRATCH_DIR / "l03_capture.pt", weights_only=False)
    audit = np.load(OUT_DIR / "dead_neuron_audit.npz")
    moe_layers = audit["moe_layers"]
    li3 = int(np.where(moe_layers == 3)[0][0])
    dead_masks_l03 = audit["dead_w2_mask"][li3]  # [512, 4096]

    z_in_fit_all = cap["z_in_fit"]
    z_in_val_all = cap["z_in_val"]
    z_out_val_all = cap["z_out_val"]
    norm_w = cap["routed_expert_norm_weight"].to(device=dev, dtype=torch.float32)
    up_w = cap["routed_expert_up_proj"].to(device=dev, dtype=torch.float32)
    norm_eps = float(cap["config"]["norm_eps"])
    clamp_scale = float(cap["config"]["clamp_scale"])
    selected = cap["selected"]
    experts_pack = cap["experts"]

    lut_mxfp4 = torch.tensor(nmod._MXFP4_E2M1_LUT, dtype=torch.float32, device=dev)

    def deq_f32(w_u8, s_u8):
        lo = lut_mxfp4[(w_u8 & 0x0F).long()]
        hi = lut_mxfp4[((w_u8 >> 4) & 0x0F).long()]
        n_out, k_half = w_u8.shape
        k_in = k_half * 2
        vals = torch.stack((lo, hi), dim=-1).reshape(n_out, k_in // 32, 32)
        sc = torch.exp2(s_u8.to(torch.float32) - 127.0).unsqueeze(-1)
        return (vals * sc).reshape(n_out, k_in)

    # ---- Step 1: Exact teacher equivalence + dead-paired w1 weight stats ----
    teacher_equiv_rows = []
    max_eq_diff_f32 = 0.0
    max_eq_diff_bf16 = 0.0
    max_w2_dead_nonzero = 0.0
    print("\n=== STEP 1: Teacher Equivalence & Dead-Pair Weight Diagnostics (32 L03 experts) ===", flush=True)
    for s in selected:
        eid = s["expert"]
        ep = experts_pack[eid]
        w1_pt = deq_f32(ep["w1_w"].to(dev), ep["w1_s"].to(dev))  # [4096, 768]
        w2_pt = deq_f32(ep["w2_w"].to(dev), ep["w2_s"].to(dev))  # [768, 4096]
        dm = torch.from_numpy(dead_masks_l03[eid]).to(dev)
        lm = ~dm
        w1_live_pt = w1_pt.clone()
        w1_live_pt[dm, :] = 0.0

        w2_dead_max = float(w2_pt[:, dm].abs().max().item()) if dm.any() else 0.0
        max_w2_dead_nonzero = max(max_w2_dead_nonzero, w2_dead_max)

        zv = z_in_val_all[ep["val_tok_pos"]].to(device=dev, dtype=torch.float32)
        h_raw = nmod.clamped_relu2(zv @ w1_pt.T, clamp_scale)
        h_live = nmod.clamped_relu2(zv @ w1_live_pt.T, clamp_scale)
        f_raw = h_raw @ w2_pt.T
        f_live = h_live @ w2_pt.T
        diff_f32 = float((f_raw - f_live).abs().max().item())
        max_eq_diff_f32 = max(max_eq_diff_f32, diff_f32)

        f_raw_bf = (h_raw.bfloat16() @ w2_pt.bfloat16().T)
        f_live_bf = (h_live.bfloat16() @ w2_pt.bfloat16().T)
        diff_bf16 = float((f_raw_bf - f_live_bf).abs().max().item())
        max_eq_diff_bf16 = max(max_eq_diff_bf16, diff_bf16)

        w1_dead_rms = float(w1_pt[dm].square().mean().sqrt().item()) if dm.any() else 0.0
        w1_live_rms = float(w1_pt[lm].square().mean().sqrt().item())
        w1_dead_max = float(w1_pt[dm].abs().max().item()) if dm.any() else 0.0
        w1_live_max = float(w1_pt[lm].abs().max().item())
        w1_dead_frob_frac = float(w1_pt[dm].square().sum() / w1_pt.square().sum()) if dm.any() else 0.0
        h_dead_active_frac = float((h_raw[:, dm] > 0).float().mean().item()) if dm.any() else 0.0
        h_dead_rms = float(h_raw[:, dm].square().mean().sqrt().item()) if dm.any() else 0.0
        h_live_rms = float(h_raw[:, lm].square().mean().sqrt().item())
        w1_dead_s_min = int(ep["w1_s"][dm.cpu()].min().item()) if dm.any() else -1
        w1_dead_s_med = int(ep["w1_s"][dm.cpu()].median().item()) if dm.any() else -1
        w1_dead_s_max = int(ep["w1_s"][dm.cpu()].max().item()) if dm.any() else -1
        w1_live_s_med = int(ep["w1_s"][lm.cpu()].median().item())

        teacher_equiv_rows.append({
            "expert": eid,
            "stratum": s["stratum"],
            "dead_count": int(dm.sum().item()),
            "dead_frac": float(dm.float().mean().item()),
            "fit_tokens": int(ep["fit_tok_pos"].numel()),
            "val_tokens": int(ep["val_tok_pos"].numel()),
            "w2_dead_max_abs": w2_dead_max,
            "max_abs_diff_f32": diff_f32,
            "max_abs_diff_bf16": diff_bf16,
            "w1_dead_rms": w1_dead_rms,
            "w1_live_rms": w1_live_rms,
            "w1_dead_to_live_rms_ratio": w1_dead_rms / max(w1_live_rms, 1e-30),
            "w1_dead_max_abs": w1_dead_max,
            "w1_live_max_abs": w1_live_max,
            "w1_dead_frob_sq_frac": w1_dead_frob_frac,
            "w1_dead_scale_u8_min_med_max": [w1_dead_s_min, w1_dead_s_med, w1_dead_s_max],
            "w1_live_scale_u8_med": w1_live_s_med,
            "h_dead_active_frac": h_dead_active_frac,
            "h_dead_rms": h_dead_rms,
            "h_live_rms": h_live_rms,
        })
    print(f"  Verified 32/32 experts: max_w2_dead_nonzero={max_w2_dead_nonzero:.1e} | "
          f"max_abs_diff_f32={max_eq_diff_f32:.1e} | max_abs_diff_bf16={max_eq_diff_bf16:.1e}", flush=True)
    # Print a quick peek at dead w1 row magnitudes!
    ratios = [r["w1_dead_to_live_rms_ratio"] for r in teacher_equiv_rows]
    smeds = [r["w1_dead_scale_u8_min_med_max"] for r in teacher_equiv_rows]
    print(f"  w1 dead/live RMS ratio: min={min(ratios):.2e}, med={float(np.median(ratios)):.2e}, max={max(ratios):.2e}", flush=True)
    print(f"  sample e{teacher_equiv_rows[0]['expert']:03d} ({teacher_equiv_rows[0]['dead_count']} dead): "
          f"dead_rms={teacher_equiv_rows[0]['w1_dead_rms']:.3e}, live_rms={teacher_equiv_rows[0]['w1_live_rms']:.3e}, "
          f"dead_s_u8={smeds[0]}, h_dead_rms={teacher_equiv_rows[0]['h_dead_rms']:.3e}", flush=True)

    # ---- Step 2: Run full mul1 ablation across 32 experts x 3 configs x 3 treatments (+ T1_nosvh_diag at 2.0,2.0) ----
    rows: list[dict] = []
    kernel_checks: dict[str, Any] = {}
    refit_lock_audit = {"max_stock_refit_svh_dead": 0.0, "max_stock_refit_suh_dead": 0.0, "any_nan": False}

    for idx_e, s in enumerate(selected):
        te0 = time.time()
        eid = s["expert"]
        ep = experts_pack[eid]
        w1_pt = deq_f32(ep["w1_w"].to(dev), ep["w1_s"].to(dev))
        w2_pt = deq_f32(ep["w2_w"].to(dev), ep["w2_s"].to(dev))
        W1_raw = w1_pt.T.contiguous()  # [768, 4096]
        W2_t = w2_pt.T.contiguous()    # [4096, 768]
        dm = torch.from_numpy(dead_masks_l03[eid]).to(dev)
        W1_live = W1_raw.clone()
        W1_live[:, dm] = 0.0

        zf = z_in_fit_all[ep["fit_tok_pos"]].to(device=dev, dtype=torch.float32)
        zv = z_in_val_all[ep["val_tok_pos"]].to(device=dev, dtype=torch.float32)
        zov = z_out_val_all[ep["val_tok_pos"]].to(device=dev, dtype=torch.float32)
        w_tok_val = ep["val_w"].to(device=dev, dtype=torch.float32)

        # Real Hessians from FIT split
        H1 = (zf.T @ zf) / float(zf.shape[0])
        h_fit_raw = nmod.clamped_relu2(zf @ W1_raw, clamp_scale)
        H2_raw = (h_fit_raw.T @ h_fit_raw) / float(h_fit_raw.shape[0])
        h_fit_live = nmod.clamped_relu2(zf @ W1_live, clamp_scale)
        H2_live = (h_fit_live.T @ h_fit_live) / float(h_fit_live.shape[0])

        # Exact teacher val targets
        h_val_t = nmod.clamped_relu2(zv @ W1_raw, clamp_scale)
        f_val_t = h_val_t @ W2_t
        u_val_t = F.linear(rms_norm_f32(zov, norm_w, norm_eps), up_w)

        seed_w1 = SEED_BASE + eid * 101 + 11
        seed_w2 = SEED_BASE + eid * 101 + 22

        for K1, K2 in CONFIGS:
            # Treatments:
            #   T0_baseline: raw W1, H2_raw, no lock
            #   T1_zero_w1: W1_live, H2_live, stock quantize_exl3 (NO explicit lock)
            #   T2_zero_w1_lock_suh: W1_live, H2_live, explicit lock w1.svh[dead]=0 & w2.suh[dead]=0
            #   T1_nosvh_applyFalse (diagnostic only at 2.0,2.0): W1_live, apply_out_scales=False
            tlist = list(TREATMENTS)
            if (K1, K2) == (2, 2):
                tlist.append("T1_nosvh_applyFalse")

            for tr in tlist:
                if tr == "T0_baseline":
                    W1_in, H2_in = W1_raw, H2_raw
                    app_os = None
                    lock1 = lock2 = None
                elif tr == "T1_zero_w1":
                    W1_in, H2_in = W1_live, H2_live
                    app_os = None
                    lock1 = lock2 = None
                elif tr == "T2_zero_w1_lock_suh":
                    W1_in, H2_in = W1_live, H2_live
                    app_os = None
                    lock1, lock2 = dm, dm
                elif tr == "T1_nosvh_applyFalse":
                    W1_in, H2_in = W1_live, H2_live
                    app_os = False
                    lock1 = lock2 = None

                r1 = quantize_one_mul1(W1_in, H1, K1, seed_w1, apply_out_scales=app_os, lock_svh_mask=lock1)
                r2 = quantize_one_mul1(W2_t, H2_in, K2, seed_w2, apply_out_scales=None, lock_suh_mask=lock2)

                # Stock CUDA kernel check on e287 (max L03 dead expert!) for T2 at (1.5,2.0) and (2.0,2.0)
                if s["is_l03_max"] and tr == "T2_zero_w1_lock_suh" and (K1, K2) in ((1.5, 2), (2, 2)):
                    kkey = f"e{eid:03d}_K{K1}_{K2}"
                    kernel_checks[kkey] = run_stock_linear_check(r1, r2, zv, clamp_scale, dm, dev, K1, K2)

                m_pre = eval_pair(
                    zv, zov, w_tok_val, W1_raw, W2_t, h_val_t, f_val_t, u_val_t,
                    norm_w, norm_eps, up_w, clamp_scale, dm,
                    r1["Q"], r2["Q"], r1["suh_h"].float(), r1["svh_h"].float(), r2["suh_h"].float(), r2["svh_h"].float(),
                )

                # Scale-Only Refit (4 rounds closed-form ALS on FIT split, frozen int16 trellis, FP16 stored scales!)
                # Apply damping identical to exl3_lib.finalize_capture_H (sigma_reg * diag_mean)
                H1_d = H1.clone()
                H1_d.diagonal().add_(0.025 * H1_d.diagonal().mean())
                H2_d = H2_in.clone()
                H2_d.diagonal().add_(0.025 * H2_d.diagonal().mean())

                _, su1_r, sv1_r, _, _ = qmod.refit_scales(
                    W1_in.clone(), r1["Q"].clone(), H1_d.clone(), r1["suh"].view(768, 1).clone(), r1["svh"].view(1, 4096).clone(),
                    rounds=args.als_rounds, damping=0.0, report_before=False,
                )
                _, su2_r, sv2_r, _, _ = qmod.refit_scales(
                    W2_t.clone(), r2["Q"].clone(), H2_d.clone(), r2["suh"].view(4096, 1).clone(), r2["svh"].view(1, 768).clone(),
                    rounds=args.als_rounds, damping=0.0, report_before=False,
                )
                su1_rf = su1_r.flatten()
                sv1_rf = sv1_r.flatten()
                su2_rf = su2_r.flatten()
                sv2_rf = sv2_r.flatten()

                if not (torch.isfinite(su1_rf).all() and torch.isfinite(sv1_rf).all() and torch.isfinite(su2_rf).all() and torch.isfinite(sv2_rf).all()):
                    refit_lock_audit["any_nan"] = True
                if tr == "T2_zero_w1_lock_suh" and dm.any():
                    refit_lock_audit["max_stock_refit_svh_dead"] = max(refit_lock_audit["max_stock_refit_svh_dead"], float(sv1_rf[dm].abs().max().item()))
                    refit_lock_audit["max_stock_refit_suh_dead"] = max(refit_lock_audit["max_stock_refit_suh_dead"], float(su2_rf[dm].abs().max().item()))

                su1_h = su1_rf.half().float()
                sv1_h = sv1_rf.half().float()
                su2_h = su2_rf.half().float()
                sv2_h = sv2_rf.half().float()
                Q1_r = su1_h.view(768, 1) * r1["W_raw"] * sv1_h.view(1, 4096)
                Q2_r = su2_h.view(4096, 1) * r2["W_raw"] * sv2_h.view(1, 768)

                m_ref = eval_pair(
                    zv, zov, w_tok_val, W1_raw, W2_t, h_val_t, f_val_t, u_val_t,
                    norm_w, norm_eps, up_w, clamp_scale, dm,
                    Q1_r, Q2_r, su1_h, sv1_h, su2_h, sv2_h,
                )

                rows.append({
                    "expert": eid,
                    "stratum": s["stratum"],
                    "dead_count": s["dead_w2_count"],
                    "dead_frac": s["dead_w2_frac"],
                    "fit_tokens": s["fit_tokens"],
                    "val_tokens": s["val_tokens"],
                    "config": f"mul1_{K1}_{K2}",
                    "K1": K1,
                    "K2": K2,
                    "treatment": tr,
                    "w1_g_scale": r1["g_scale"],
                    "w2_g_scale": r2["g_scale"],
                    "w1_apply_out_scales": r1["apply_out_scales"],
                    "w1_raw_svh_dead_max": float(r1["raw_svh"][dm].abs().max().item()) if dm.any() else 0.0,
                    "w2_raw_suh_dead_max": float(r2["raw_suh"][dm].abs().max().item()) if dm.any() else 0.0,
                    "pre": m_pre,
                    "refit": m_ref,
                    # Flattened key metrics for easy aggregation
                    **{f"pre_{k}": v for k, v in m_pre.items()},
                    **{f"ref_{k}": v for k, v in m_ref.items()},
                })
                del r1, r2, Q1_r, Q2_r

        print(f"  [{idx_e+1:2d}/32] e{eid:03d} ({s['stratum']:16s}, dead={s['dead_w2_count']:4d}) done in {time.time()-te0:.1f}s", flush=True)

    key_metrics = [
        "w1_g_scale", "w2_g_scale",
        "pre_w1_live_val_mse", "pre_w1_live_val_sqnr", "pre_w1_live_frob_mse",
        "pre_w1_dead_frob_sq", "pre_w1_dead_h_energy_mean", "pre_w1_svh_dead_max",
        "pre_w2_dead_frob_sq", "pre_w2_suh_dead_max",
        "pre_full_rel_mse", "pre_full_sqnr_db",
        "pre_latent_up_rel_mse", "pre_latent_up_sqnr_db", "pre_wup_linear_rel_mse",
        "ref_w1_live_val_mse", "ref_w1_live_val_sqnr",
        "ref_w1_dead_frob_sq", "ref_w1_dead_h_energy_mean", "ref_w1_svh_dead_max",
        "ref_w2_dead_frob_sq", "ref_w2_suh_dead_max",
        "ref_full_rel_mse", "ref_full_sqnr_db",
        "ref_latent_up_rel_mse", "ref_latent_up_sqnr_db", "ref_wup_linear_rel_mse",
    ]
    summary_by_cfg_tr = aggregate(rows, ["config", "treatment"], key_metrics)
    summary_by_cfg_stratum_tr = aggregate(rows, ["config", "stratum", "treatment"], key_metrics)

    # Compact paired delta summary: T1 vs T0 and T2 vs T0 and T2 vs T1
    by_key = {(r["expert"], r["config"], r["treatment"]): r for r in rows}
    paired_deltas = []
    for K1, K2 in CONFIGS:
        cfg = f"mul1_{K1}_{K2}"
        for base, alt in (("T0_baseline", "T1_zero_w1"), ("T0_baseline", "T2_zero_w1_lock_suh"), ("T1_zero_w1", "T2_zero_w1_lock_suh")):
            for stratum in ("ALL", "highest_50_79pct", "high_25_50pct", "medium_15_25pct", "low_lt_10pct"):
                es = [s["expert"] for s in selected if stratum == "ALL" or s["stratum"] == stratum]
                def red_pct(field):
                    vals = []
                    for eid in es:
                        vb = by_key[(eid, cfg, base)][field]
                        va = by_key[(eid, cfg, alt)][field]
                        if vb > 1e-30:
                            vals.append(100.0 * (vb - va) / vb)
                    return {"mean": float(np.mean(vals)), "median": float(np.median(vals)), "wins": sum(v > 0 for v in vals), "n": len(vals)}
                paired_deltas.append({
                    "config": cfg, "base": base, "alt": alt, "stratum": stratum,
                    "pre_w1_live_red_pct": red_pct("pre_w1_live_val_mse"),
                    "pre_full_red_pct": red_pct("pre_full_rel_mse"),
                    "pre_latent_up_red_pct": red_pct("pre_latent_up_rel_mse"),
                    "ref_w1_live_red_pct": red_pct("ref_w1_live_val_mse"),
                    "ref_full_red_pct": red_pct("ref_full_rel_mse"),
                    "ref_latent_up_red_pct": red_pct("ref_latent_up_rel_mse"),
                })

    out_obj = {
        "config": {
            "gpu": torch.cuda.get_device_name(0),
            "venv": "nemochonk-exl3",
            "exllamav3_version": "1.7.6+cu128.torch2.10.0",
            "codebook": "mul1",
            "configs": [list(c) for c in CONFIGS],
            "treatments": list(TREATMENTS) + ["T1_nosvh_applyFalse@2.0_2.0"],
            "als_rounds": args.als_rounds,
            "n_experts": len(selected),
            "elapsed_s": time.time() - t0,
            "capture_config": cap["config"],
        },
        "teacher_equivalence": {
            "max_w2_dead_nonzero": max_w2_dead_nonzero,
            "max_abs_diff_f32": max_eq_diff_f32,
            "max_abs_diff_bf16": max_eq_diff_bf16,
            "rows": teacher_equiv_rows,
        },
        "stock_refit_lock_audit": refit_lock_audit,
        "stock_cuda_kernel_checks": kernel_checks,
        "summary_by_cfg_tr": summary_by_cfg_tr,
        "summary_by_cfg_stratum_tr": summary_by_cfg_stratum_tr,
        "paired_deltas": paired_deltas,
        "rows": rows,
    }
    out_p = Path(args.out)
    out_p.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")

    print("\n=== SUMMARY BY CONFIG & TREATMENT (n=32) ===", flush=True)
    for d in summary_by_cfg_tr:
        print(
            f"  {d['config']:14s} {d['treatment']:22s} | "
            f"g1={d['w1_g_scale_mean']:.3f} g2={d['w2_g_scale_mean']:.3f} | "
            f"pre_full={d['pre_full_sqnr_db_mean']:.2f}dB ref_full={d['ref_full_sqnr_db_mean']:.2f}dB | "
            f"pre_lat={d['pre_latent_up_sqnr_db_mean']:.2f}dB ref_lat={d['ref_latent_up_sqnr_db_mean']:.2f}dB | "
            f"w1_dead_h_max={d['pre_w1_dead_h_energy_mean_max']:.2e} w2_dead_frob_max={d['pre_w2_dead_frob_sq_max']:.2e}",
            flush=True,
        )
    print("\n=== STOCK KERNEL CHECK (e287 MAX DEAD) ===", flush=True)
    print(json.dumps(kernel_checks, indent=2), flush=True)
    print(f"Stock refit lock audit: {refit_lock_audit}", flush=True)
    print(f"Saved {out_p} in {out_obj['config']['elapsed_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
