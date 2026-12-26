#!/usr/bin/env python3
"""Phase 1 (Track 5): Multi-Depth Real Activation Capture at L03, L20, L37.

Streams L0 -> L37 on local NemoChonk-Nano-95B-A7B-Preview-HF using strictly
non-sealed disjoint fit/val text from `ergo_calib_corpus/v2/fit/data/*.jsonl`:
  - 160 fit seqs + 80 val seqs @ seq_len = 1024 (245,760 active tokens total)
  - Double-buffered FP32 3-stream memmaps on ./scratch/track5/
  - Reuses exact GDP chunked_wy + DSA + Wide Residual math from Track 4
    `stream_nano_routing.py`.
  - Captures 24 stratified real experts per layer (72 total) with exact
    routed inputs, routing weights, teacher 10-expert z_out_val sum,
    routed_expert_norm, routed_expert_up_proj, and raw MXFP4 expert weights.
  - Cleans up the ~16.9 GiB FP32 stream memmaps immediately after L37.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

LAB_ROOT = Path.cwd()
MODEL_DIR = LAB_ROOT / "models" / "NemoChonk-Nano-95B-A7B-Preview-HF"
FIT_DATA_DIR = LAB_ROOT / "ergo_calib_corpus" / "v2" / "fit" / "data"
SCRIPTS_DIR = Path(__file__).resolve().parent
TRACK3_DIR = SCRIPTS_DIR.parent / "data"
TRACK4_DIR = SCRIPTS_DIR.parent / "data"
OUT_DIR = SCRIPTS_DIR.parent / "data"
SCRATCH_DIR = Path.cwd() / "scratch" / "track5"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from nano_arch import (  # noqa: E402
    HIDDEN_SIZE,
    LAYER_SPECS,
    MOE_EXPERT_LATENT_DIM,
    MOE_NUM_EXPERTS,
    MOE_NUM_EXPERTS_PER_TOK,
    MOE_ROUTED_SCALE,
    MOE_ROUTER_BIAS_SPACE,
    RMS_NORM_EPS,
    SQUARED_RELU_TANH_CLAMP_SCALE,
    WIDE_RESIDUAL_NUM_STREAMS,
)
from stream_nano_routing import (  # noqa: E402
    SafetensorsLayerLoader,
    clamped_relu2,
    dequantize_mxfp4,
    gdp_forward,
    rms_norm,
    run_decoder_layer,
    sparse_mqa_forward,
    wide_read,
    wide_write,
)

TARGET_LAYERS = (3, 20, 37)


def select_fit_val_rows(
    n_fit: int = 160,
    n_val: int = 80,
    seq_len: int = 1024,
    seed: int = 20261226,
) -> tuple[list[dict], list[dict]]:
    """Deterministically select disjoint fit/val rows from ergo_calib_corpus/v2/fit ONLY."""
    assert "fit" in FIT_DATA_DIR.parts
    for forbidden in ("eval", "pools", "heldout_score"):
        assert forbidden not in FIT_DATA_DIR.parts, f"Forbidden path segment: {forbidden}"

    by_domain: dict[str, list[dict]] = {}
    for p in sorted(FIT_DATA_DIR.glob("*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if int(r.get("tokens", 0)) >= seq_len:
                    h = hashlib.sha256(f"{seed}:{r['split_group']}:{r['id']}".encode()).hexdigest()
                    by_domain.setdefault(r["domain"], []).append({
                        "id": r["id"],
                        "domain": r["domain"],
                        "bucket": r.get("bucket", ""),
                        "split_group": r["split_group"],
                        "text": r["text"],
                        "hash": h,
                        "est_tokens": int(r["tokens"]),
                    })

    for dom in by_domain:
        by_domain[dom].sort(key=lambda x: x["hash"])

    fit_pool: dict[str, list[dict]] = {}
    val_pool: dict[str, list[dict]] = {}
    seen_sg_split: dict[str, str] = {}
    for dom in sorted(by_domain):
        for r in by_domain[dom]:
            sg = r["split_group"]
            if sg not in seen_sg_split:
                hv = int(hashlib.sha256(f"split:{seed}:{sg}".encode()).hexdigest()[:8], 16)
                seen_sg_split[sg] = "fit" if (hv % 1000) < 667 else "val"
            if seen_sg_split[sg] == "fit":
                fit_pool.setdefault(dom, []).append(r)
            else:
                val_pool.setdefault(dom, []).append(r)

    def round_robin(pool: dict[str, list[dict]], target: int) -> list[dict]:
        selected: list[dict] = []
        used_sg: set[str] = set()
        doms = sorted(pool.keys())
        idx = {d: 0 for d in doms}
        while len(selected) < target:
            progressed = False
            for d in doms:
                if len(selected) >= target:
                    break
                lst = pool[d]
                while idx[d] < len(lst) and lst[idx[d]]["split_group"] in used_sg:
                    idx[d] += 1
                if idx[d] < len(lst):
                    item = lst[idx[d]]
                    idx[d] += 1
                    used_sg.add(item["split_group"])
                    selected.append(item)
                    progressed = True
            if not progressed:
                break
        return selected

    fit_rows = round_robin(fit_pool, int(n_fit * 1.4))
    val_rows = round_robin(val_pool, int(n_val * 1.4))
    fit_sgs = {r["split_group"] for r in fit_rows}
    val_sgs = {r["split_group"] for r in val_rows}
    assert fit_sgs.isdisjoint(val_sgs), "fit/val split_group overlap!"
    return fit_rows, val_rows


def tokenize_exact(rows: list[dict], tok, seq_len: int, target_n: int) -> tuple[np.ndarray, list[dict]]:
    seqs = []
    kept = []
    for r in rows:
        ids = tok(r["text"], add_special_tokens=True, truncation=False)["input_ids"]
        if len(ids) >= seq_len:
            seqs.append(ids[:seq_len])
            kept.append({k: r[k] for k in ("id", "domain", "bucket", "split_group", "est_tokens")})
            if len(seqs) >= target_n:
                break
    assert len(seqs) == target_n, f"Only got {len(seqs)}/{target_n} sequences >= {seq_len} tokens"
    return np.asarray(seqs, dtype=np.int32), kept


def pick_spaced(pool: list[int], k: int) -> list[int]:
    if k <= 0 or not pool:
        return []
    if len(pool) <= k:
        return list(pool)
    idxs = np.linspace(0, len(pool) - 1, k, dtype=int)
    out = []
    seen = set()
    for i in idxs:
        v = pool[int(i)]
        if v not in seen:
            out.append(v)
            seen.add(v)
    # Fill any duplicate rounding gaps deterministically
    if len(out) < k:
        for v in pool:
            if v not in seen:
                out.append(v)
                seen.add(v)
                if len(out) == k:
                    break
    return out


def select_24_experts_for_layer(
    layer_idx: int,
    audit_npz: Path,
    fit_counts: np.ndarray,
    val_counts: np.ndarray,
) -> list[dict[str, Any]]:
    data = np.load(audit_npz)
    moe_layers = data["moe_layers"]
    li = int(np.where(moe_layers == layer_idx)[0][0])
    dead_cnt = data["dead_w2_count"][li]
    frob_raw = data["frob_w1_raw_sq"][li]
    frob_dead = data["frob_w1_dead_pair_sq"][li]
    max_dead_e = int(np.argmax(dead_cnt))

    def make_rec(e: int, stratum: str, extra_tag: str = "") -> dict[str, Any]:
        return {
            "layer": layer_idx,
            "expert": int(e),
            "stratum": stratum,
            "tag": extra_tag,
            "dead_w2_count": int(dead_cnt[e]),
            "dead_w2_frac": float(dead_cnt[e] / 4096.0),
            "w1_dead_pair_frob_sq_frac": float(frob_dead[e] / max(float(frob_raw[e]), 1e-30)),
            "fit_tokens": int(fit_counts[e]),
            "val_tokens": int(val_counts[e]),
            "is_layer_max_dead": bool(e == max_dead_e),
        }

    selected: list[dict[str, Any]] = []
    if layer_idx == 3:
        # Stratify across 4 dead-pair strata (6 experts each = 24), spreading across traffic tiers
        strata = [
            ("highest_50_79pct", 2048, 4096, max_dead_e),
            ("high_25_50pct", 1024, 2047, None),
            ("medium_15_25pct", 614, 1023, None),
            ("low_lt_10pct", 0, 409, None),
        ]
        for sname, lo, hi, force_e in strata:
            cands = [int(e) for e in range(MOE_NUM_EXPERTS) if lo <= int(dead_cnt[e]) <= hi]
            # Prefer fit>=1000, val>=400; fallback cleanly
            pool = [e for e in cands if fit_counts[e] >= 1000 and val_counts[e] >= 400]
            if len(pool) < 6:
                pool = [e for e in cands if fit_counts[e] >= 500 and val_counts[e] >= 200]
            if len(pool) < 6:
                pool = [e for e in cands if fit_counts[e] >= 150 and val_counts[e] >= 75]
            if len(pool) < 6:
                pool = cands
            # Sort by traffic ascending so pick_spaced spans cold -> mid -> hot!
            pool.sort(key=lambda e: (int(fit_counts[e]), int(val_counts[e]), -int(dead_cnt[e]), e))
            chosen: list[int] = []
            if force_e is not None and fit_counts[force_e] >= 150 and val_counts[force_e] >= 75:
                chosen.append(int(force_e))
            rem = [e for e in pool if e not in chosen]
            chosen.extend(pick_spaced(rem, 6 - len(chosen)))
            assert len(set(chosen)) == 6
            for e in chosen:
                tag = "l03_max_dead" if e == max_dead_e else ""
                selected.append(make_rec(e, sname, tag))
    else:
        # L20 and L37: stratify across hot / mid / cold traffic (8 each = 24),
        # preferring fit>=1000, val>=400 where available; force-include L20 e497 / L37 e303 if covered.
        p35 = float(np.percentile(fit_counts, 35))
        p75 = float(np.percentile(fit_counts, 75))
        all_e = list(range(MOE_NUM_EXPERTS))
        hot_cands = [e for e in all_e if fit_counts[e] >= p75]
        mid_cands = [e for e in all_e if p35 <= fit_counts[e] < p75]
        cold_cands = [e for e in all_e if fit_counts[e] < p35]

        force_e = 497 if layer_idx == 20 else 303
        force_ok = bool(fit_counts[force_e] >= 150 and val_counts[force_e] >= 75)
        force_stratum = None
        if force_ok:
            if fit_counts[force_e] >= p75:
                force_stratum = "traffic_hot"
            elif fit_counts[force_e] >= p35:
                force_stratum = "traffic_mid"
            else:
                force_stratum = "traffic_cold"

        strata_t = [
            ("traffic_hot", hot_cands),
            ("traffic_mid", mid_cands),
            ("traffic_cold", cold_cands),
        ]
        for sname, cands in strata_t:
            pool = [e for e in cands if fit_counts[e] >= 1000 and val_counts[e] >= 400]
            if len(pool) < 8:
                pool = [e for e in cands if fit_counts[e] >= 500 and val_counts[e] >= 200]
            if len(pool) < 8:
                pool = [e for e in cands if fit_counts[e] >= 150 and val_counts[e] >= 75]
            if len(pool) < 8:
                pool = sorted(cands, key=lambda e: -(int(fit_counts[e]) + int(val_counts[e])))[:max(8, len(cands))]
            pool.sort(key=lambda e: (int(fit_counts[e]), int(val_counts[e]), e))
            chosen = []
            if force_ok and force_stratum == sname:
                chosen.append(force_e)
            rem = [e for e in pool if e not in chosen]
            chosen.extend(pick_spaced(rem, 8 - len(chosen)))
            assert len(set(chosen)) == 8
            for e in chosen:
                tag = f"l{layer_idx:02d}_max_dead_outlier" if e == force_e else ""
                selected.append(make_rec(e, sname, tag))

    assert len(selected) == 24
    assert len({r["expert"] for r in selected}) == 24
    return selected


def pack_and_save_layer_capture(
    layer_idx: int,
    z_in_fit: torch.Tensor,
    z_in_val: torch.Tensor,
    idx_fit: torch.Tensor,
    idx_val: torch.Tensor,
    w_fit: torch.Tensor,
    w_val: torch.Tensor,
    z_out_val: torch.Tensor,
    w: dict[str, torch.Tensor],
    audit_npz: Path,
    base_cfg: dict[str, Any],
    scratch_dir: Path,
) -> list[dict[str, Any]]:
    fit_counts = np.bincount(idx_fit.reshape(-1).numpy().astype(np.int64), minlength=MOE_NUM_EXPERTS)
    val_counts = np.bincount(idx_val.reshape(-1).numpy().astype(np.int64), minlength=MOE_NUM_EXPERTS)
    selected = select_24_experts_for_layer(layer_idx, audit_npz, fit_counts, val_counts)

    print(f"\n=== L{layer_idx:02d}: 24 SELECTED EXPERTS ===", flush=True)
    print(f"  all-512 fit min/p10/med/max = {fit_counts.min()}/{int(np.percentile(fit_counts,10))}/{int(np.median(fit_counts))}/{fit_counts.max()}", flush=True)
    print(f"  all-512 val min/p10/med/max = {val_counts.min()}/{int(np.percentile(val_counts,10))}/{int(np.median(val_counts))}/{val_counts.max()}", flush=True)
    for r in selected:
        tag = f" [{r['tag']}]" if r["tag"] else ""
        print(f"  {r['stratum']:16s} e{r['expert']:03d}{tag:24s} dead={r['dead_w2_count']:4d} ({100*r['dead_w2_frac']:4.1f}%) fit={r['fit_tokens']:5d} val={r['val_tokens']:4d}", flush=True)

    w1_w_all = w["ffn.experts_w1_weight"].cpu()
    w1_s_all = w["ffn.experts_w1_scale"].cpu()
    w2_w_all = w["ffn.experts_w2_weight"].cpu()
    w2_s_all = w["ffn.experts_w2_scale"].cpu()

    fit_idx_np = idx_fit.numpy()
    fit_w_np = w_fit.numpy()
    val_idx_np = idx_val.numpy()
    val_w_np = w_val.numpy()

    experts_pack = {}
    for r in selected:
        eid = r["expert"]
        ft, fs = np.where(fit_idx_np == eid)
        vt, vs = np.where(val_idx_np == eid)
        experts_pack[eid] = {
            "w1_w": w1_w_all[eid].clone(),
            "w1_s": w1_s_all[eid].clone(),
            "w2_w": w2_w_all[eid].clone(),
            "w2_s": w2_s_all[eid].clone(),
            "fit_tok_pos": torch.from_numpy(ft.astype(np.int64)),
            "fit_w": torch.from_numpy(fit_w_np[ft, fs].astype(np.float32)),
            "val_tok_pos": torch.from_numpy(vt.astype(np.int64)),
            "val_w": torch.from_numpy(val_w_np[vt, vs].astype(np.float32)),
        }

    cfg_layer = dict(base_cfg)
    cfg_layer["layer"] = layer_idx
    cfg_layer["fit_token_counts_summary"] = {
        "min": int(fit_counts.min()), "p10": int(np.percentile(fit_counts, 10)),
        "median": int(np.median(fit_counts)), "p90": int(np.percentile(fit_counts, 90)),
        "max": int(fit_counts.max()),
    }
    cfg_layer["val_token_counts_summary"] = {
        "min": int(val_counts.min()), "p10": int(np.percentile(val_counts, 10)),
        "median": int(np.median(val_counts)), "p90": int(np.percentile(val_counts, 90)),
        "max": int(val_counts.max()),
    }

    cap_path = scratch_dir / f"capture_L{layer_idx:02d}.pt"
    torch.save({
        "config": cfg_layer,
        "z_in_fit": z_in_fit,
        "z_in_val": z_in_val,
        "z_out_val": z_out_val,
        "routed_expert_norm_weight": w["ffn.routed_expert_norm.weight"].cpu().clone(),
        "routed_expert_up_proj": w["ffn.routed_expert_up_proj.weight"].cpu().clone(),
        "selected": selected,
        "experts": experts_pack,
    }, cap_path)
    print(f"  Saved {cap_path} ({cap_path.stat().st_size / 1e6:.1f} MB)", flush=True)
    return selected


def run_capture(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")
    compute_dtype = torch.bfloat16
    audit_npz = TRACK3_DIR / "dead_neuron_audit.npz"

    n_fit, n_val, seq_len = args.n_fit, args.n_val, args.seq_len
    n_seqs = n_fit + n_val
    n_fit_tok = n_fit * seq_len
    n_val_tok = n_val * seq_len
    total_tok = n_seqs * seq_len

    print(f"[cap] Selecting {n_fit} fit + {n_val} val seqs @ seq_len={seq_len} ({total_tok:,} active tokens)...", flush=True)
    fit_rows, val_rows = select_fit_val_rows(n_fit=n_fit, n_val=n_val, seq_len=seq_len, seed=args.seed)
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=False)
    fit_ids, fit_meta = tokenize_exact(fit_rows, tok, seq_len, n_fit)
    val_ids, val_meta = tokenize_exact(val_rows, tok, seq_len, n_val)
    assert {m["split_group"] for m in fit_meta}.isdisjoint({m["split_group"] for m in val_meta})
    all_ids = np.concatenate([fit_ids, val_ids], axis=0)  # [240, 1024]
    print(
        f"[cap] Tokenized: fit={fit_ids.shape} ({len({m['domain'] for m in fit_meta})} doms), "
        f"val={val_ids.shape} ({len({m['domain'] for m in val_meta})} doms) | disjoint_split_group=True",
        flush=True,
    )

    base_cfg = {
        "n_fit_seqs": n_fit,
        "n_val_seqs": n_val,
        "seq_len": seq_len,
        "n_fit_tokens": n_fit_tok,
        "n_val_tokens": n_val_tok,
        "clamp_scale": float(SQUARED_RELU_TANH_CLAMP_SCALE),
        "norm_eps": float(RMS_NORM_EPS),
        "routed_scale": float(MOE_ROUTED_SCALE),
        "fit_domains": len({m["domain"] for m in fit_meta}),
        "val_domains": len({m["domain"] for m in val_meta}),
        "source_dir": str(FIT_DATA_DIR),
        "sealed_overlap": False,
        "disjoint_split_group": True,
        "seed": args.seed,
    }

    # Double-buffered FP32 3-stream memmaps on ./scratch/track5/
    buf_paths = [SCRATCH_DIR / "streams_buf_0.fp32", SCRATCH_DIR / "streams_buf_1.fp32"]
    bytes_per_buf = total_tok * WIDE_RESIDUAL_NUM_STREAMS * HIDDEN_SIZE * 4
    print(f"[cap] Allocating double-buffered FP32 memmaps: {bytes_per_buf/2**30:.3f} GiB x 2 on {SCRATCH_DIR}", flush=True)
    buf0 = np.memmap(buf_paths[0], dtype=np.float32, mode="w+", shape=(total_tok, WIDE_RESIDUAL_NUM_STREAMS, HIDDEN_SIZE))
    buf1 = np.memmap(buf_paths[1], dtype=np.float32, mode="w+", shape=(total_tok, WIDE_RESIDUAL_NUM_STREAMS, HIDDEN_SIZE))
    bufs = [buf0, buf1]

    loader = SafetensorsLayerLoader(MODEL_DIR)
    lut_cache: dict[tuple[torch.device, torch.dtype], torch.Tensor] = {}

    # Step 0: Embeddings -> buf0
    t_emb = time.perf_counter()
    embed_w = loader.load_tensor("model.language_model.embed_tokens.weight", device=torch.device("cpu"), dtype=compute_dtype)
    flat_ids = all_ids.reshape(-1)
    with torch.no_grad():
        for cs in range(0, total_tok, 8192):
            ce = min(cs + 8192, total_tok)
            emb = F.embedding(torch.from_numpy(flat_ids[cs:ce].astype(np.int64)), embed_w).float().numpy()
            buf0[cs:ce, 0, :] = emb
            buf0[cs:ce, 1, :] = emb
            buf0[cs:ce, 2, :] = emb
    buf0.flush()
    del embed_w
    gc.collect()
    print(f"[cap] embed_tokens done in {time.perf_counter()-t_emb:.2f}s", flush=True)

    # Verify exact batching cleanly separates fit [0..n_fit) and val [n_fit..n_seqs)
    bs = args.batch_size
    fit_batches = [list(range(i, min(i + bs, n_fit))) for i in range(0, n_fit, bs)]
    val_batches = [list(range(i, min(i + bs, n_seqs))) for i in range(n_fit, n_seqs, bs)]
    all_batches = [(False, b) for b in fit_batches] + [(True, b) for b in val_batches]
    max_layer = max(TARGET_LAYERS)

    all_selected: dict[str, list[dict[str, Any]]] = {}

    with torch.no_grad():
        for layer_idx in range(0, max_layer + 1):
            tl0 = time.perf_counter()
            spec = LAYER_SPECS[layer_idx]
            buf_in = bufs[layer_idx % 2]
            buf_out = bufs[(layer_idx + 1) % 2]
            w = loader.load_layer(layer_idx, device=dev, compute_dtype=compute_dtype)
            t_load = time.perf_counter() - tl0
            tf0 = time.perf_counter()

            is_target = layer_idx in TARGET_LAYERS
            if not is_target:
                for _, b_seqs in all_batches:
                    s0 = b_seqs[0] * seq_len
                    s1 = (b_seqs[-1] + 1) * seq_len
                    bsz = len(b_seqs)
                    x_t = torch.from_numpy(np.asarray(buf_in[s0:s1]).reshape(bsz, seq_len, WIDE_RESIDUAL_NUM_STREAMS, HIDDEN_SIZE)).to(dev)
                    vm_t = torch.ones((bsz, seq_len), dtype=torch.bool, device=dev)
                    out_t = run_decoder_layer(
                        streams=x_t, layer_idx=layer_idx, w=w, compute_dtype=compute_dtype,
                        valid_mask=vm_t, lut_cache=lut_cache, gdp_mode="chunked_wy",
                        gdp_chunk_size=64, record_stats=False,
                    )
                    buf_out[s0:s1] = out_t.float().cpu().numpy().reshape(-1, WIDE_RESIDUAL_NUM_STREAMS, HIDDEN_SIZE)
                buf_out.flush()
            else:
                z_in_fit = torch.empty((n_fit_tok, MOE_EXPERT_LATENT_DIM), dtype=torch.bfloat16)
                z_in_val = torch.empty((n_val_tok, MOE_EXPERT_LATENT_DIM), dtype=torch.bfloat16)
                idx_fit = torch.empty((n_fit_tok, MOE_NUM_EXPERTS_PER_TOK), dtype=torch.int16)
                idx_val = torch.empty((n_val_tok, MOE_NUM_EXPERTS_PER_TOK), dtype=torch.int16)
                w_fit = torch.empty((n_fit_tok, MOE_NUM_EXPERTS_PER_TOK), dtype=torch.float32)
                w_val = torch.empty((n_val_tok, MOE_NUM_EXPERTS_PER_TOK), dtype=torch.float32)
                z_out_val = torch.empty((n_val_tok, MOE_EXPERT_LATENT_DIM), dtype=torch.float32)

                w1_packed = w["ffn.experts_w1_weight"]
                w1_scale = w["ffn.experts_w1_scale"]
                w2_packed = w["ffn.experts_w2_weight"]
                w2_scale = w["ffn.experts_w2_scale"]
                norm_w = w["ffn.routed_expert_norm.weight"]
                up_w = w["ffn.routed_expert_up_proj.weight"].to(compute_dtype)
                need_next = (layer_idx < max_layer)

                for is_val, b_seqs in all_batches:
                    s0 = b_seqs[0] * seq_len
                    s1 = (b_seqs[-1] + 1) * seq_len
                    bsz = len(b_seqs)
                    n_tok_b = bsz * seq_len
                    streams_pre = torch.from_numpy(np.asarray(buf_in[s0:s1]).reshape(bsz, seq_len, WIDE_RESIDUAL_NUM_STREAMS, HIDDEN_SIZE)).to(dev)

                    if need_next:
                        vm_t = torch.ones((bsz, seq_len), dtype=torch.bool, device=dev)
                        x_mix = rms_norm(
                            wide_read(streams_pre, w["attention_connection.reader.read_logit"], compute_dtype),
                            w["attention_norm.weight"],
                        )
                        if spec.mixer_type == "gdp":
                            u_mix = gdp_forward(x_mix, w, compute_dtype, mode="chunked_wy", chunk_size=64)
                        else:
                            u_mix = sparse_mqa_forward(x_mix, w, compute_dtype, attention_mask=vm_t)
                        streams_mid = wide_write(
                            streams_pre, u_mix,
                            w["attention_connection.writer.write_logit"],
                            w["attention_connection.writer.retention_logit"],
                        )

                    # Exact shortcut MoE reading streams_pre
                    x_sc = rms_norm(
                        wide_read(streams_pre, w["ffn.shortcut_moe_reader.read_logit"], compute_dtype),
                        w["ffn.shortcut_moe_pre_norm.weight"],
                        eps=RMS_NORM_EPS,
                    )
                    x_sc_flat = x_sc.reshape(n_tok_b, HIDDEN_SIZE)
                    router_logits = F.linear(x_sc_flat.float(), w["ffn.gate.weight"].float())
                    router_scores = torch.sigmoid(router_logits)
                    assert MOE_ROUTER_BIAS_SPACE == "score"
                    sel_scores = router_scores + w["ffn.router_biases"].float()
                    topk_idx = torch.topk(sel_scores, k=MOE_NUM_EXPERTS_PER_TOK, dim=-1).indices
                    topk_w = torch.gather(router_scores, dim=-1, index=topk_idx)
                    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)) * MOE_ROUTED_SCALE
                    z_in = F.linear(x_sc_flat, w["ffn.routed_expert_down_proj.weight"])

                    # Store captured inputs & routing
                    if is_val:
                        vo0, vo1 = s0 - n_fit_tok, s1 - n_fit_tok
                        z_in_val[vo0:vo1] = z_in.cpu()
                        idx_val[vo0:vo1] = topk_idx.to(torch.int16).cpu()
                        w_val[vo0:vo1] = topk_w.float().cpu()
                    else:
                        z_in_fit[s0:s1] = z_in.cpu()
                        idx_fit[s0:s1] = topk_idx.to(torch.int16).cpu()
                        w_fit[s0:s1] = topk_w.float().cpu()

                    # Run 512-expert routed MoE if we need next layer OR val z_out_val
                    if need_next or is_val:
                        z_out_f32 = torch.zeros((n_tok_b, MOE_EXPERT_LATENT_DIM), device=dev, dtype=torch.float32)
                        flat_eid = topk_idx.reshape(-1)
                        flat_w = topk_w.reshape(-1)
                        order = torch.argsort(flat_eid, stable=True)
                        sorted_eid = flat_eid[order]
                        sorted_tok = torch.div(order, MOE_NUM_EXPERTS_PER_TOK, rounding_mode="floor")
                        sorted_w = flat_w[order]
                        unique_eids, counts_e = torch.unique_consecutive(sorted_eid, return_counts=True)
                        off = 0
                        for eid, cnt in zip(unique_eids.tolist(), counts_e.tolist()):
                            tp = sorted_tok[off : off + cnt]
                            wt = sorted_w[off : off + cnt]
                            off += cnt
                            w1_e = dequantize_mxfp4(w1_packed[eid], w1_scale[eid], compute_dtype, lut_cache)
                            w2_e = dequantize_mxfp4(w2_packed[eid], w2_scale[eid], compute_dtype, lut_cache)
                            h = clamped_relu2(F.linear(z_in[tp], w1_e), SQUARED_RELU_TANH_CLAMP_SCALE)
                            out_e = F.linear(h, w2_e)
                            z_out_f32.index_add_(0, tp, out_e.float() * wt.unsqueeze(-1))

                        if is_val:
                            z_out_val[vo0:vo1] = z_out_f32.cpu()

                        if need_next:
                            z_out_dt = z_out_f32.to(norm_w.dtype)
                            z_normed = rms_norm(z_out_dt, norm_w, eps=RMS_NORM_EPS).to(compute_dtype)
                            u_routed = F.linear(z_normed, up_w).view(bsz, seq_len, HIDDEN_SIZE)
                            x_ffn = rms_norm(
                                wide_read(streams_mid, w["ffn_connection.reader.read_logit"], compute_dtype),
                                w["ffn_norm.weight"],
                            )
                            h_sh = clamped_relu2(F.linear(x_ffn.to(compute_dtype), w["ffn.shared_w1.weight"]), SQUARED_RELU_TANH_CLAMP_SCALE)
                            u_shared = F.linear(h_sh, w["ffn.shared_w2.weight"])
                            out_s = wide_write(
                                streams_mid, u_routed + u_shared,
                                w["ffn_connection.writer.write_logit"],
                                w["ffn_connection.writer.retention_logit"],
                            )
                            buf_out[s0:s1] = out_s.float().cpu().numpy().reshape(-1, WIDE_RESIDUAL_NUM_STREAMS, HIDDEN_SIZE)

                if need_next:
                    buf_out.flush()

                sel_l = pack_and_save_layer_capture(
                    layer_idx=layer_idx,
                    z_in_fit=z_in_fit, z_in_val=z_in_val,
                    idx_fit=idx_fit, idx_val=idx_val,
                    w_fit=w_fit, w_val=w_val,
                    z_out_val=z_out_val, w=w,
                    audit_npz=audit_npz, base_cfg=base_cfg,
                    scratch_dir=SCRATCH_DIR,
                )
                all_selected[f"L{layer_idx:02d}"] = sel_l
                del z_in_fit, z_in_val, idx_fit, idx_val, w_fit, w_val, z_out_val

            t_fwd = time.perf_counter() - tf0
            del w
            loader.release_shards_not_needed_for(layer_idx + 1 if layer_idx < max_layer else 999)
            torch.cuda.empty_cache()
            gc.collect()
            pv = torch.cuda.max_memory_allocated(dev) / (1024.0 ** 3)
            print(
                f"[L{layer_idx:02d}] mixer={spec.mixer_type:10s} ffn={spec.ffn_type:5s} "
                f"target={str(is_target):5s} load={t_load:5.2f}s fwd+io={t_fwd:6.2f}s peak_vram={pv:5.2f}GiB "
                f"elapsed={time.perf_counter()-t0:6.1f}s",
                flush=True,
            )

    loader.close()
    # Cleanly close & delete double-buffered FP32 memmaps (WinError 32 safe)
    if "buf_in" in locals():
        del buf_in
    if "buf_out" in locals():
        del buf_out
    del buf0, buf1, bufs
    gc.collect()
    for bp in buf_paths:
        if bp.exists():
            bp.unlink()
            print(f"[cap] deleted temp memmap {bp}", flush=True)

    sel_out = OUT_DIR / "selected_experts_72.json"
    sel_out.write_text(json.dumps({
        "config": {
            **base_cfg,
            "target_layers": list(TARGET_LAYERS),
            "n_experts_total": 72,
            "fit_ids": [m["id"] for m in fit_meta],
            "val_ids": [m["id"] for m in val_meta],
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "selected_by_layer": all_selected,
    }, indent=2), encoding="utf-8")
    print(f"[cap] ALL DONE in {time.perf_counter()-t0:.1f}s -> {sel_out}", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-fit", type=int, default=160)
    ap.add_argument("--n-val", type=int, default=80)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261226)
    args = ap.parse_args()
    return run_capture(args)


if __name__ == "__main__":
    raise SystemExit(main())
