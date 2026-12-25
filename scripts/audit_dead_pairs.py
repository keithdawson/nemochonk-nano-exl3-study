#!/usr/bin/env python3
"""Task 1: Full 14,336-expert dead-pair audit across all 28 MoE layers of
NemoChonk-Nano-95B-A7B-Preview-HF.

Saves:
  - dead_neuron_audit.npz
  - dead_neuron_audit_summary.json

Reads each safetensors shard sequentially (read-only) with zero full-model RAM load.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

ROOT = Path.cwd()
MODEL_DIR = ROOT / "models" / "NemoChonk-Nano-95B-A7B-Preview-HF"
OUT_DIR = Path(__file__).resolve().parent.parent / "data"

_MXFP4_E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def dequant_mxfp4_f32(w_u8: torch.Tensor, s_u8: torch.Tensor, lut: torch.Tensor) -> torch.Tensor:
    lo = lut[(w_u8 & 0x0F).long()]
    hi = lut[((w_u8 >> 4) & 0x0F).long()]
    *prefix, n_out, k_half = w_u8.shape
    k_in = k_half * 2
    vals = torch.stack((lo, hi), dim=-1).reshape(*prefix, n_out, k_in // 32, 32)
    scale = torch.exp2(s_u8.to(torch.float32) - 127.0).unsqueeze(-1)
    return (vals * scale).reshape(*prefix, n_out, k_in)


def main() -> int:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    idx = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]

    moe_layers = sorted({int(k.split(".")[3]) for k in wm if "experts_w2_weight" in k})
    assert len(moe_layers) == 28, f"Expected 28 MoE layers, got {len(moe_layers)}"
    n_layers = len(moe_layers)
    n_experts = 512
    h_dim = 4096

    dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    lut = torch.tensor(_MXFP4_E2M1_LUT, dtype=torch.float32, device=dev)
    print(f"Scanning {n_layers} MoE layers ({n_layers * n_experts:,} experts) on {dev}...", flush=True)

    dead_w2_count = np.zeros((n_layers, n_experts), dtype=np.uint16)
    dead_w1_count = np.zeros((n_layers, n_experts), dtype=np.uint16)
    dead_both_count = np.zeros((n_layers, n_experts), dtype=np.uint16)
    dead_w2_mask = np.zeros((n_layers, n_experts, h_dim), dtype=bool)
    frob_w1_raw_sq = np.zeros((n_layers, n_experts), dtype=np.float64)
    frob_w1_live_sq = np.zeros((n_layers, n_experts), dtype=np.float64)
    frob_w1_dead_pair_sq = np.zeros((n_layers, n_experts), dtype=np.float64)
    frob_w2_sq = np.zeros((n_layers, n_experts), dtype=np.float64)
    w1_nan_scale = np.zeros((n_layers, n_experts), dtype=bool)
    w2_nan_scale = np.zeros((n_layers, n_experts), dtype=bool)
    w1_zero_scale_blocks = np.zeros((n_layers, n_experts), dtype=np.uint32)
    w2_zero_scale_blocks = np.zeros((n_layers, n_experts), dtype=np.uint32)
    w2_all_pos_zero_cols = np.zeros((n_layers, n_experts), dtype=np.uint16)
    w2_neg_zero_nibbles_in_dead = 0
    w2_pos_zero_nibbles_in_dead = 0

    # Track shard handles lazily (close previous when switching)
    shard_cache: dict[str, object] = {}

    def get_tensor(key: str) -> torch.Tensor:
        sname = wm[key]
        if sname not in shard_cache:
            # keep at most 4 open handles
            if len(shard_cache) >= 4:
                old_k = next(iter(shard_cache))
                del shard_cache[old_k]
            shard_cache[sname] = safe_open(str(MODEL_DIR / sname), framework="pt", device="cpu")
        return shard_cache[sname].get_tensor(key)

    max_dead_info = (-1, -1, -1)  # (count, layer, expert)
    l03_stats = None
    verified_dequant_parity = False

    for li, L in enumerate(moe_layers):
        tl0 = time.time()
        p = f"model.language_model.layers.{L}.ffn"
        w1_w = get_tensor(f"{p}.experts_w1_weight")  # [512, 4096, 384] uint8
        w1_s = get_tensor(f"{p}.experts_w1_scale")   # [512, 4096, 24] uint8
        w2_w = get_tensor(f"{p}.experts_w2_weight")  # [512, 768, 2048] uint8
        w2_s = get_tensor(f"{p}.experts_w2_scale")   # [512, 768, 128] uint8

        # Process in chunks of 32 experts to keep VRAM tiny (<2 GiB)
        chunk = 32
        for e0 in range(0, n_experts, chunk):
            e1 = e0 + chunk
            cw1w = w1_w[e0:e1].to(dev)
            cw1s = w1_s[e0:e1].to(dev)
            cw2w = w2_w[e0:e1].to(dev)
            cw2s = w2_s[e0:e1].to(dev)

            # Check UE8M0 sentinels (255 = NaN in OCP MX, 0 = min scale 2^-127)
            w1_nan_scale[li, e0:e1] = (cw1s == 255).any(dim=(1, 2)).cpu().numpy()
            w2_nan_scale[li, e0:e1] = (cw2s == 255).any(dim=(1, 2)).cpu().numpy()
            w1_zero_scale_blocks[li, e0:e1] = (cw1s == 0).sum(dim=(1, 2)).cpu().numpy().astype(np.uint32)
            w2_zero_scale_blocks[li, e0:e1] = (cw2s == 0).sum(dim=(1, 2)).cpu().numpy().astype(np.uint32)

            # Exact ±0.0 nibble detection: E2M1 zero codes are 0x0 (+0.0) and 0x8 (-0.0) => (nib & 0x7) == 0
            lo2 = cw2w & 0x0F
            hi2 = (cw2w >> 4) & 0x0F
            zero2_lo = (lo2 & 0x07) == 0
            zero2_hi = (hi2 & 0x07) == 0
            # Interleave [chunk, 768, 4096]
            col_zero_lo = zero2_lo.all(dim=1)  # even cols [chunk, 2048]
            col_zero_hi = zero2_hi.all(dim=1)  # odd cols [chunk, 2048]
            m2 = torch.stack((col_zero_lo, col_zero_hi), dim=-1).reshape(chunk, h_dim)  # [chunk, 4096]

            # Also track pure +0.0 columns (no -0.0 nibbles) for exact metadata check
            pos_zero_lo = (lo2 == 0).all(dim=1)
            pos_zero_hi = (hi2 == 0).all(dim=1)
            mp2 = torch.stack((pos_zero_lo, pos_zero_hi), dim=-1).reshape(chunk, h_dim)
            w2_all_pos_zero_cols[li, e0:e1] = mp2.sum(dim=1).cpu().numpy().astype(np.uint16)

            # Count +0 vs -0 nibbles in dead columns
            m2_even = m2[:, 0::2].unsqueeze(1)  # [chunk, 1, 2048]
            m2_odd = m2[:, 1::2].unsqueeze(1)
            dead_lo_vals = lo2.masked_select(m2_even.expand_as(lo2))
            dead_hi_vals = hi2.masked_select(m2_odd.expand_as(hi2))
            w2_neg_zero_nibbles_in_dead += int((dead_lo_vals == 8).sum().item() + (dead_hi_vals == 8).sum().item())
            w2_pos_zero_nibbles_in_dead += int((dead_lo_vals == 0).sum().item() + (dead_hi_vals == 0).sum().item())

            # w1 dead rows
            lo1 = cw1w & 0x0F
            hi1 = (cw1w >> 4) & 0x0F
            m1 = (((lo1 & 0x07) == 0) & ((hi1 & 0x07) == 0)).all(dim=2)  # [chunk, 4096]

            # Dequantize in FP32 to get exact squared Frobenius norms
            w1_f = dequant_mxfp4_f32(cw1w, cw1s, lut)  # [chunk, 4096, 768]
            w2_f = dequant_mxfp4_f32(cw2w, cw2s, lut)  # [chunk, 768, 4096]

            if not verified_dequant_parity:
                m2_deq = (w2_f == 0.0).all(dim=1)
                m1_deq = (w1_f == 0.0).all(dim=2)
                assert torch.equal(m2, m2_deq), "w2 nibble zero mask disagrees with dequant==0.0!"
                assert torch.equal(m1, m1_deq), "w1 nibble zero mask disagrees with dequant==0.0!"
                verified_dequant_parity = True

            w1_row_sq = w1_f.to(torch.float64).square().sum(dim=2)  # [chunk, 4096]
            w2_sq = w2_f.to(torch.float64).square().sum(dim=(1, 2))  # [chunk]

            live_mask_f = (~m2).to(torch.float64)
            dead_mask_f = m2.to(torch.float64)
            raw_sq = w1_row_sq.sum(dim=1)
            live_sq = (w1_row_sq * live_mask_f).sum(dim=1)
            dead_sq = (w1_row_sq * dead_mask_f).sum(dim=1)

            dead_w2_count[li, e0:e1] = m2.sum(dim=1).cpu().numpy().astype(np.uint16)
            dead_w1_count[li, e0:e1] = m1.sum(dim=1).cpu().numpy().astype(np.uint16)
            dead_both_count[li, e0:e1] = (m1 & m2).sum(dim=1).cpu().numpy().astype(np.uint16)
            dead_w2_mask[li, e0:e1, :] = m2.cpu().numpy()
            frob_w1_raw_sq[li, e0:e1] = raw_sq.cpu().numpy()
            frob_w1_live_sq[li, e0:e1] = live_sq.cpu().numpy()
            frob_w1_dead_pair_sq[li, e0:e1] = dead_sq.cpu().numpy()
            frob_w2_sq[li, e0:e1] = w2_sq.cpu().numpy()

            del cw1w, cw1s, cw2w, cw2s, w1_f, w2_f, w1_row_sq

        cnt = dead_w2_count[li]
        e_max = int(np.argmax(cnt))
        c_max = int(cnt[e_max])
        if c_max > max_dead_info[0]:
            max_dead_info = (c_max, L, e_max)
        raw_sum = float(frob_w1_raw_sq[li].sum())
        dead_sum = float(frob_w1_dead_pair_sq[li].sum())
        print(
            f"  L{L:02d} ({time.time()-tl0:.2f}s): dead_w2 sum={int(cnt.sum()):6d} "
            f"med={float(np.median(cnt)):6.1f} max={c_max:4d} (e{e_max:03d}) | "
            f"dead_w1={int(dead_w1_count[li].sum()):5d} both={int(dead_both_count[li].sum()):5d} | "
            f"w1_dead_frob_frac={100*dead_sum/max(raw_sum,1e-30):.2f}%",
            flush=True,
        )
        if L == 3:
            l03_stats = {
                "layer": 3,
                "total_dead_w2": int(cnt.sum()),
                "min": int(cnt.min()),
                "p25": float(np.percentile(cnt, 25)),
                "median": float(np.median(cnt)),
                "mean": float(cnt.mean()),
                "p75": float(np.percentile(cnt, 75)),
                "p90": float(np.percentile(cnt, 90)),
                "max": c_max,
                "max_expert": e_max,
                "total_dead_w1": int(dead_w1_count[li].sum()),
                "total_both": int(dead_both_count[li].sum()),
                "w1_dead_pair_frob_sq_frac": dead_sum / max(raw_sum, 1e-30),
                "n_experts_50_to_100pct": int((cnt >= 2048).sum()),
                "n_experts_25_to_50pct": int(((cnt >= 1024) & (cnt < 2048)).sum()),
                "n_experts_15_to_25pct": int(((cnt >= 614) & (cnt < 1024)).sum()),
                "n_experts_lt_10pct": int((cnt < 410).sum()),
            }

    shard_cache.clear()
    npz_path = OUT_DIR / "dead_neuron_audit.npz"
    # Save boolean mask compressed — super fast to load and tiny on disk!
    np.savez_compressed(
        npz_path,
        moe_layers=np.array(moe_layers, dtype=np.int32),
        dead_w2_count=dead_w2_count,
        dead_w1_count=dead_w1_count,
        dead_both_count=dead_both_count,
        dead_w2_mask=dead_w2_mask,
        frob_w1_raw_sq=frob_w1_raw_sq,
        frob_w1_live_sq=frob_w1_live_sq,
        frob_w1_dead_pair_sq=frob_w1_dead_pair_sq,
        frob_w2_sq=frob_w2_sq,
        w1_nan_scale=w1_nan_scale,
        w2_nan_scale=w2_nan_scale,
        w2_all_pos_zero_cols=w2_all_pos_zero_cols,
    )

    total_dead_w2 = int(dead_w2_count.sum())
    total_neurons = n_layers * n_experts * h_dim
    total_dead_w1 = int(dead_w1_count.sum())
    total_both = int(dead_both_count.sum())
    total_w1_raw_sq = float(frob_w1_raw_sq.sum())
    total_w1_live_sq = float(frob_w1_live_sq.sum())
    total_w1_dead_sq = float(frob_w1_dead_pair_sq.sum())
    per_layer_rows = []
    for li, L in enumerate(moe_layers):
        c = dead_w2_count[li]
        em = int(np.argmax(c))
        rs = float(frob_w1_raw_sq[li].sum())
        ds = float(frob_w1_dead_pair_sq[li].sum())
        per_layer_rows.append({
            "layer": int(L),
            "dead_w2_sum": int(c.sum()),
            "dead_w2_frac": float(c.sum() / (n_experts * h_dim)),
            "dead_w2_min": int(c.min()),
            "dead_w2_median": float(np.median(c)),
            "dead_w2_mean": float(c.mean()),
            "dead_w2_p95": float(np.percentile(c, 95)),
            "dead_w2_max": int(c[em]),
            "dead_w2_max_expert": em,
            "dead_w1_sum": int(dead_w1_count[li].sum()),
            "dead_both_sum": int(dead_both_count[li].sum()),
            "w1_dead_pair_frob_sq_frac": ds / max(rs, 1e-30),
        })

    summary = {
        "model_dir": str(MODEL_DIR),
        "n_moe_layers": n_layers,
        "moe_layers": moe_layers,
        "n_experts_per_layer": n_experts,
        "n_experts_total": n_layers * n_experts,
        "expert_hidden_dim": h_dim,
        "total_neuron_pairs": total_neurons,
        "verified_nibble_vs_dequant_exact_parity": verified_dequant_parity,
        "total_dead_w2_cols": total_dead_w2,
        "total_dead_w2_frac": total_dead_w2 / total_neurons,
        "total_dead_w1_rows": total_dead_w1,
        "total_both_dead": total_both,
        "dead_w2_with_nonzero_w1": total_dead_w2 - total_both,
        "w2_pos_zero_nibbles_in_dead": w2_pos_zero_nibbles_in_dead,
        "w2_neg_zero_nibbles_in_dead": w2_neg_zero_nibbles_in_dead,
        "w2_all_pos_zero_cols_total": int(w2_all_pos_zero_cols.sum()),
        "w1_nan_scale_experts": int(w1_nan_scale.sum()),
        "w2_nan_scale_experts": int(w2_nan_scale.sum()),
        "w1_zero_scale_blocks_total": int(w1_zero_scale_blocks.sum()),
        "w2_zero_scale_blocks_total": int(w2_zero_scale_blocks.sum()),
        "global_max_dead_w2": {
            "count": int(max_dead_info[0]),
            "layer": int(max_dead_info[1]),
            "expert": int(max_dead_info[2]),
            "frac": max_dead_info[0] / h_dim,
        },
        "total_frob_w1_raw_sq": total_w1_raw_sq,
        "total_frob_w1_live_sq": total_w1_live_sq,
        "total_frob_w1_dead_pair_sq": total_w1_dead_sq,
        "global_w1_dead_pair_frob_sq_frac": total_w1_dead_sq / max(total_w1_raw_sq, 1e-30),
        "l03_summary": l03_stats,
        "per_layer": per_layer_rows,
        "npz_path": str(npz_path),
        "npz_size_bytes": npz_path.stat().st_size,
        "elapsed_s": time.time() - t0,
    }
    sum_path = OUT_DIR / "dead_neuron_audit_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== AUDIT SUMMARY ===", flush=True)
    print(f"Total dead w2 cols: {total_dead_w2:,} / {total_neurons:,} ({100*total_dead_w2/total_neurons:.3f}%)", flush=True)
    print(f"Total dead w1 rows: {total_dead_w1:,} | Both dead: {total_both:,} | Dead w2 w/ LIVE w1 row: {total_dead_w2-total_both:,}", flush=True)
    print(f"w2 dead nibbles: +0.0={w2_pos_zero_nibbles_in_dead:,}, -0.0={w2_neg_zero_nibbles_in_dead:,}", flush=True)
    print(f"Global max dead w2: {max_dead_info[0]}/4096 at L{max_dead_info[1]:02d} e{max_dead_info[2]:03d}", flush=True)
    print(f"Global w1 dead-pair Frobenius^2 frac: {100*total_w1_dead_sq/total_w1_raw_sq:.3f}%", flush=True)
    print(f"NaN scales: w1={int(w1_nan_scale.sum())}, w2={int(w2_nan_scale.sum())}", flush=True)
    print(f"Saved {npz_path} ({npz_path.stat().st_size/1e6:.2f} MB) and {sum_path} in {summary['elapsed_s']:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
