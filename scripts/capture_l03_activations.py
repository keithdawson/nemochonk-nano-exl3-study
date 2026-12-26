#!/usr/bin/env python3
"""Task 2 & 3 helper: Clean streaming L0->L3 forward pass on local
NemoChonk-Nano-95B-A7B-Preview-HF using strictly non-sealed text from
`ergo_calib_corpus/v2/fit/data/*.jsonl`.

Disjoint fit/val split by `split_group`, balanced across all 90 domains.
Saves L03 routed expert inputs (z_in), routing (topk_idx, topk_w), exact teacher
val routed sum (z_out_val), routed_expert_norm, routed_expert_up_proj, and the
32 selected stratified L03 experts + their raw MXFP4 tensors to scratch on F:.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

ROOT = Path.cwd()
MODEL_DIR = ROOT / "models" / "NemoChonk-Nano-95B-A7B-Preview-HF"
FIT_DATA_DIR = ROOT / "ergo_calib_corpus" / "v2" / "fit" / "data"
AUDIT_DIR = Path(__file__).resolve().parent.parent / "data"
SCRATCH_DIR = Path.cwd() / "scratch" / "track3"

sys.path.insert(0, str(MODEL_DIR))
import configuration_nemochonk as ncfg  # noqa: E402
import modeling_nemochonk as nmod  # noqa: E402


def select_fit_val_rows(
    n_fit: int = 160,
    n_val: int = 96,
    seq_len: int = 1024,
    seed: int = 20261225,
) -> tuple[list[dict], list[dict]]:
    """Deterministically select disjoint fit/val rows from ergo_calib_corpus/v2/fit ONLY."""
    assert "fit" in FIT_DATA_DIR.parts
    for forbidden in ("eval", "pools", "heldout_score"):
        assert forbidden not in FIT_DATA_DIR.parts, f"Forbidden path segment: {forbidden}"

    # Group eligible rows (>= seq_len tokens per manifest estimate) by domain
    by_domain: dict[str, list[dict]] = {}
    for p in sorted(FIT_DATA_DIR.glob("*.jsonl")):
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if int(r.get("tokens", 0)) >= seq_len:
                    # Deterministic order independent of filesystem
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

    # Assign each unique split_group deterministically to fit (62.5%) or val (37.5%)
    fit_pool: dict[str, list[dict]] = {}
    val_pool: dict[str, list[dict]] = {}
    seen_sg_split: dict[str, str] = {}
    for dom in sorted(by_domain):
        for r in by_domain[dom]:
            sg = r["split_group"]
            if sg not in seen_sg_split:
                hv = int(hashlib.sha256(f"split:{seed}:{sg}".encode()).hexdigest()[:8], 16)
                seen_sg_split[sg] = "fit" if (hv % 1000) < 625 else "val"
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

    # Request extra headroom in case tokenizer produces slightly fewer than est_tokens
    fit_rows = round_robin(fit_pool, int(n_fit * 1.35))
    val_rows = round_robin(val_pool, int(n_val * 1.35))

    fit_sgs = {r["split_group"] for r in fit_rows}
    val_sgs = {r["split_group"] for r in val_rows}
    assert fit_sgs.isdisjoint(val_sgs), "fit/val split_group overlap!"
    return fit_rows, val_rows


def tokenize_exact(rows: list[dict], tok, seq_len: int, target_n: int) -> tuple[torch.Tensor, list[dict]]:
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
    return torch.tensor(seqs, dtype=torch.long), kept


def load_prefix_weights(text_cfg: ncfg.NemoChonkTextConfig, dev: torch.device):
    """Load embed_tokens + L0, L1, L2 + L3 non-expert MoE components directly into exact module classes."""
    idx = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    handles: dict[str, object] = {}

    def get_t(key: str) -> torch.Tensor:
        sn = wm[key]
        if sn not in handles:
            handles[sn] = safe_open(str(MODEL_DIR / sn), framework="pt", device="cpu")
        return handles[sn].get_tensor(key)

    embed = torch.nn.Embedding(text_cfg.vocab_size, text_cfg.hidden_size, dtype=torch.bfloat16)
    embed.weight.data.copy_(get_t("model.language_model.embed_tokens.weight"))
    embed.to(dev).eval()

    layers = []
    for l in (0, 1, 2):
        spec = text_cfg.layer_specs[l]
        mod = nmod.NemoChonkDecoderLayer(text_cfg, l, spec)
        sd = mod.state_dict()
        loaded = 0
        for sk in list(sd.keys()):
            fk = f"model.language_model.layers.{l}.{sk}"
            assert fk in wm, f"Missing key in checkpoint: {fk}"
            t = get_t(fk)
            assert tuple(t.shape) == tuple(sd[sk].shape), f"Shape mismatch {fk}: {t.shape} vs {sd[sk].shape}"
            sd[sk] = t.to(dtype=sd[sk].dtype if sk in ("router_biases",) else torch.bfloat16)
            loaded += 1
        mod.load_state_dict(sd, strict=True)
        mod.to(device=dev, dtype=torch.bfloat16).eval()
        layers.append(mod)
        print(f"  Loaded L{l} ({spec['mixer_type']}/{spec['ffn_type']}): {loaded} tensors", flush=True)

    # L3 non-expert routed shortcut MoE components
    l3_mod = {
        "shortcut_moe_reader": nmod.WideResidualReader(text_cfg.wide_residual_num_streams),
        "shortcut_moe_pre_norm": nmod.NemoChonkRMSNorm(text_cfg.hidden_size, eps=text_cfg.rms_norm_eps),
        "gate": torch.nn.Linear(text_cfg.hidden_size, text_cfg.moe_num_experts, bias=False),
        "routed_expert_down_proj": torch.nn.Linear(text_cfg.hidden_size, text_cfg.moe_expert_latent_dim, bias=False),
        "routed_expert_norm": nmod.NemoChonkRMSNorm(text_cfg.moe_expert_latent_dim, eps=text_cfg.rms_norm_eps),
        "routed_expert_up_proj": torch.nn.Linear(text_cfg.moe_expert_latent_dim, text_cfg.hidden_size, bias=False),
    }
    l3_p = "model.language_model.layers.3.ffn"
    l3_mod["shortcut_moe_reader"].read_logit.data.copy_(get_t(f"{l3_p}.shortcut_moe_reader.read_logit").float())
    l3_mod["shortcut_moe_pre_norm"].weight.data.copy_(get_t(f"{l3_p}.shortcut_moe_pre_norm.weight").float())
    l3_mod["gate"].weight.data.copy_(get_t(f"{l3_p}.gate.weight").float())
    l3_mod["routed_expert_down_proj"].weight.data.copy_(get_t(f"{l3_p}.routed_expert_down_proj.weight").float())
    l3_mod["routed_expert_norm"].weight.data.copy_(get_t(f"{l3_p}.routed_expert_norm.weight").float())
    l3_mod["routed_expert_up_proj"].weight.data.copy_(get_t(f"{l3_p}.routed_expert_up_proj.weight").float())
    for k, m in l3_mod.items():
        m.to(device=dev, dtype=torch.bfloat16).eval()
    router_biases = get_t(f"{l3_p}.router_biases").to(device=dev, dtype=torch.float32)

    handles.clear()
    return embed, layers, l3_mod, router_biases


@torch.no_grad()
def forward_to_l3_router(
    input_ids: torch.Tensor,
    embed: torch.nn.Embedding,
    layers: list[torch.nn.Module],
    l3_mod: dict[str, torch.nn.Module],
    router_biases: torch.Tensor,
    text_cfg: ncfg.NemoChonkTextConfig,
    batch_size: int = 16,
    dev: torch.device = torch.device("cuda:0"),
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_seqs, seq_len = input_ids.shape
    z_list, idx_list, w_list = [], [], []
    t0 = time.time()
    for i0 in range(0, n_seqs, batch_size):
        i1 = min(i0 + batch_size, n_seqs)
        ids = input_ids[i0:i1].to(dev)
        x = embed(ids)
        b, t, d = x.shape
        streams = x.unsqueeze(2).expand(b, t, text_cfg.wide_residual_num_streams, d).contiguous()
        for layer in layers:
            streams = layer(streams)

        # Exact L3 shortcut MoE reader + router + down_proj (modeling_nemochonk.py lines 540-555)
        x_sc = l3_mod["shortcut_moe_pre_norm"](l3_mod["shortcut_moe_reader"](streams))
        router_logits = F.linear(x_sc.float(), l3_mod["gate"].weight.float())
        router_scores = torch.sigmoid(router_logits)
        assert text_cfg.moe_router_bias_space == "score"
        sel_scores = router_scores + router_biases.float()
        topk_idx = torch.topk(sel_scores, k=text_cfg.moe_num_experts_per_tok, dim=-1).indices
        topk_w = torch.gather(router_scores, dim=-1, index=topk_idx)
        topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)) * text_cfg.moe_routed_scale
        z_in = l3_mod["routed_expert_down_proj"](x_sc)

        z_list.append(z_in.reshape(-1, text_cfg.moe_expert_latent_dim).cpu())
        idx_list.append(topk_idx.reshape(-1, text_cfg.moe_num_experts_per_tok).to(torch.int16).cpu())
        w_list.append(topk_w.reshape(-1, text_cfg.moe_num_experts_per_tok).float().cpu())
        print(f"    forwarded {i1}/{n_seqs} seqs ({time.time()-t0:.1f}s)", flush=True)

    return torch.cat(z_list, dim=0), torch.cat(idx_list, dim=0), torch.cat(w_list, dim=0)


@torch.no_grad()
def compute_exact_l3_z_out(
    z_in_cpu: torch.Tensor,
    topk_idx_cpu: torch.Tensor,
    topk_w_cpu: torch.Tensor,
    clamp_scale: float,
    dev: torch.device,
) -> torch.Tensor:
    """Compute exact teacher routed expert sum z_out_val [N_val, 768] for all 512 L03 experts."""
    t0 = time.time()
    idx = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx["weight_map"]
    p = "model.language_model.layers.3.ffn"
    handles = {}
    def get_t(key):
        sn = wm[key]
        if sn not in handles:
            handles[sn] = safe_open(str(MODEL_DIR / sn), framework="pt", device="cpu")
        return handles[sn].get_tensor(key)

    w1_w = get_t(f"{p}.experts_w1_weight")
    w1_s = get_t(f"{p}.experts_w1_scale")
    w2_w = get_t(f"{p}.experts_w2_weight")
    w2_s = get_t(f"{p}.experts_w2_scale")

    n_tok = z_in_cpu.shape[0]
    z_in_dev = z_in_cpu.to(device=dev, dtype=torch.bfloat16)
    flat_idx = topk_idx_cpu.to(dev)
    flat_w = topk_w_cpu.to(dev)
    z_out = torch.zeros((n_tok, z_in_cpu.shape[1]), dtype=torch.float32, device=dev)

    # Pre-sort token/slot pairs by expert id for fast vectorized dispatch
    flat_e = flat_idx.reshape(-1).long()
    flat_t = torch.arange(n_tok, device=dev).unsqueeze(1).expand_as(flat_idx).reshape(-1)
    flat_wv = flat_w.reshape(-1)
    order = torch.argsort(flat_e)
    e_sorted = flat_e[order]
    t_sorted = flat_t[order]
    w_sorted = flat_wv[order]
    counts = torch.bincount(e_sorted, minlength=512).cpu().tolist()
    offsets = np.zeros(513, dtype=np.int64)
    offsets[1:] = np.cumsum(counts)

    for eid in range(512):
        a, b = int(offsets[eid]), int(offsets[eid + 1])
        if b == a:
            continue
        tok_pos = t_sorted[a:b]
        w_pos = w_sorted[a:b]
        w1 = nmod.dequantize_mxfp4(w1_w[eid].to(dev), w1_s[eid].to(dev), torch.bfloat16)
        w2 = nmod.dequantize_mxfp4(w2_w[eid].to(dev), w2_s[eid].to(dev), torch.bfloat16)
        h = nmod.clamped_relu2(F.linear(z_in_dev[tok_pos], w1), clamp_scale)
        out = F.linear(h, w2).float() * w_pos.unsqueeze(-1)
        z_out.index_add_(0, tok_pos, out)
        if (eid + 1) % 128 == 0:
            print(f"    teacher L03 z_out_val: {eid+1}/512 experts ({time.time()-t0:.1f}s)", flush=True)

    handles.clear()
    return z_out.to(torch.bfloat16).cpu()


def select_32_experts(
    audit_npz: Path,
    fit_counts: np.ndarray,
    val_counts: np.ndarray,
) -> list[dict]:
    data = np.load(audit_npz)
    moe_layers = data["moe_layers"]
    li3 = int(np.where(moe_layers == 3)[0][0])
    dead_cnt = data["dead_w2_count"][li3]  # [512]
    frob_raw = data["frob_w1_raw_sq"][li3]
    frob_dead = data["frob_w1_dead_pair_sq"][li3]

    max_l03_e = int(np.argmax(dead_cnt))
    global_max_li, global_max_e = np.unravel_index(np.argmax(data["dead_w2_count"]), data["dead_w2_count"].shape)
    global_max_layer = int(moe_layers[global_max_li])
    global_max_cnt = int(data["dead_w2_count"][global_max_li, global_max_e])

    strata = [
        ("highest_50_79pct", 2048, 4096, True),
        ("high_25_50pct", 1024, 2047, False),
        ("medium_15_25pct", 614, 1023, False),
        ("low_lt_10pct", 0, 409, False),
    ]

    selected = []
    for sname, lo, hi, force_max in strata:
        cands = [int(e) for e in range(512) if lo <= int(dead_cnt[e]) <= hi]
        # Prefer experts with solid token coverage (fit>=200 & val>=100), spread across dead counts!
        good = [e for e in cands if fit_counts[e] >= 200 and val_counts[e] >= 100]
        if len(good) < 8:
            good = [e for e in cands if fit_counts[e] >= 50 and val_counts[e] >= 25]
        if len(good) < 8:
            good = cands
        # Sort by dead_cnt descending
        good.sort(key=lambda e: (-int(dead_cnt[e]), -int(fit_counts[e] + val_counts[e]), e))

        chosen: list[int] = []
        if force_max and lo <= int(dead_cnt[max_l03_e]) <= hi:
            chosen.append(max_l03_e)
        pool = [e for e in good if e not in chosen]
        need = 8 - len(chosen)
        if len(pool) <= need:
            chosen.extend(pool)
        else:
            # Evenly spaced across the dead-count range in this stratum
            picks = np.linspace(0, len(pool) - 1, need, dtype=int)
            for pi in picks:
                chosen.append(pool[int(pi)])
        # Ensure uniqueness
        assert len(set(chosen)) == 8, f"Duplicate pick in {sname}: {chosen}"
        for e in chosen:
            selected.append({
                "layer": 3,
                "expert": int(e),
                "stratum": sname,
                "is_l03_max": bool(e == max_l03_e),
                "is_global_max": bool(global_max_layer == 3 and e == int(global_max_e)),
                "dead_w2_count": int(dead_cnt[e]),
                "dead_w2_frac": float(dead_cnt[e] / 4096.0),
                "w1_dead_pair_frob_sq_frac": float(frob_dead[e] / max(frob_raw[e], 1e-30)),
                "fit_tokens": int(fit_counts[e]),
                "val_tokens": int(val_counts[e]),
                "stratum_pool_size": len(cands),
                "stratum_good_pool_size": len(good),
            })

    return selected


def main() -> int:
    t0 = time.time()
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda:0")

    cfg = ncfg.NemoChonkConfig.from_pretrained(str(MODEL_DIR))
    text_cfg = cfg.text_config
    print(f"Loaded config: hidden={text_cfg.hidden_size}, moe_latent={text_cfg.moe_expert_latent_dim}, "
          f"clamp_scale={text_cfg.squared_relu_tanh_clamp_scale}, routed_scale={text_cfg.moe_routed_scale}", flush=True)

    # 1. Select strictly non-sealed disjoint fit/val sequences from ergo_calib_corpus/v2/fit
    n_fit, n_val, seq_len = 160, 96, 1024
    print(f"Selecting {n_fit} fit + {n_val} val seqs x {seq_len} tokens from ergo_calib_corpus/v2/fit...", flush=True)
    fit_rows, val_rows = select_fit_val_rows(n_fit=n_fit, n_val=n_val, seq_len=seq_len)
    tok = AutoTokenizer.from_pretrained(str(MODEL_DIR), trust_remote_code=False)
    fit_ids, fit_meta = tokenize_exact(fit_rows, tok, seq_len, n_fit)
    val_ids, val_meta = tokenize_exact(val_rows, tok, seq_len, n_val)

    fit_sg = {m["split_group"] for m in fit_meta}
    val_sg = {m["split_group"] for m in val_meta}
    assert fit_sg.isdisjoint(val_sg)
    print(f"Tokenized: fit={tuple(fit_ids.shape)} ({len({m['domain'] for m in fit_meta})} domains), "
          f"val={tuple(val_ids.shape)} ({len({m['domain'] for m in val_meta})} domains) | disjoint_split_group=True",
          flush=True)

    # 2. Load prefix L0..L2 + L3 non-expert MoE
    print("Loading embed + L0..L2 + L3 router/latent projections...", flush=True)
    embed, layers, l3_mod, router_biases = load_prefix_weights(text_cfg, dev)

    # 3. Forward pass for fit and val
    print("Running L0->L2->L3_shortcut_router on FIT split...", flush=True)
    z_fit, idx_fit, w_fit = forward_to_l3_router(fit_ids, embed, layers, l3_mod, router_biases, text_cfg, batch_size=16, dev=dev)
    print("Running L0->L2->L3_shortcut_router on VAL split...", flush=True)
    z_val, idx_val, w_val = forward_to_l3_router(val_ids, embed, layers, l3_mod, router_biases, text_cfg, batch_size=16, dev=dev)

    # Save norm and up_proj before freeing model
    norm_w = l3_mod["routed_expert_norm"].weight.data.cpu().clone()
    up_w = l3_mod["routed_expert_up_proj"].weight.data.cpu().clone()
    norm_eps = float(text_cfg.rms_norm_eps)
    clamp_scale = float(text_cfg.squared_relu_tanh_clamp_scale)
    del embed, layers, l3_mod, router_biases
    torch.cuda.empty_cache()

    fit_counts = np.bincount(idx_fit.reshape(-1).numpy().astype(np.int64), minlength=512)
    val_counts = np.bincount(idx_val.reshape(-1).numpy().astype(np.int64), minlength=512)
    print(f"Routing coverage (512 experts): fit min/med/max={fit_counts.min()}/{int(np.median(fit_counts))}/{fit_counts.max()}, "
          f"val min/med/max={val_counts.min()}/{int(np.median(val_counts))}/{val_counts.max()}", flush=True)

    # 4. Exact teacher L03 z_out_val for exact routed_expert_norm + W_up MSE
    print("Computing exact teacher L03 z_out_val (512 experts)...", flush=True)
    z_out_val = compute_exact_l3_z_out(z_val, idx_val, w_val, clamp_scale, dev)

    # 5. Select 32 stratified L03 experts
    audit_npz = AUDIT_DIR / "dead_neuron_audit.npz"
    selected = select_32_experts(audit_npz, fit_counts, val_counts)
    print("\n=== 32 SELECTED L03 EXPERTS ===", flush=True)
    for s in selected:
        tag = " [MAX]" if s["is_l03_max"] else ""
        print(f"  {s['stratum']:16s} e{s['expert']:03d}{tag:6s}: dead={s['dead_w2_count']:4d}/4096 ({100*s['dead_w2_frac']:5.1f}%) "
              f"fit={s['fit_tokens']:5d} val={s['val_tokens']:5d} w1_dead_frob={100*s['w1_dead_pair_frob_sq_frac']:.4f}%",
              flush=True)

    # 6. Cache raw MXFP4 weights for the 32 selected experts + exact per-expert token packs
    # Also save compact full-val metadata so any script can run super fast!
    idx_json = json.loads((MODEL_DIR / "model.safetensors.index.json").read_text(encoding="utf-8"))
    wm = idx_json["weight_map"]
    p = "model.language_model.layers.3.ffn"
    handles = {}
    def get_t(key):
        sn = wm[key]
        if sn not in handles:
            handles[sn] = safe_open(str(MODEL_DIR / sn), framework="pt", device="cpu")
        return handles[sn].get_tensor(key)

    w1_w_all = get_t(f"{p}.experts_w1_weight")
    w1_s_all = get_t(f"{p}.experts_w1_scale")
    w2_w_all = get_t(f"{p}.experts_w2_weight")
    w2_s_all = get_t(f"{p}.experts_w2_scale")

    experts_pack = {}
    fit_idx_np = idx_fit.numpy()
    fit_w_np = w_fit.numpy()
    val_idx_np = idx_val.numpy()
    val_w_np = w_val.numpy()
    for s in selected:
        eid = s["expert"]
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
    handles.clear()

    cache_path = SCRATCH_DIR / "l03_capture.pt"
    torch.save({
        "config": {
            "n_fit_seqs": n_fit,
            "n_val_seqs": n_val,
            "seq_len": seq_len,
            "n_fit_tokens": int(z_fit.shape[0]),
            "n_val_tokens": int(z_val.shape[0]),
            "clamp_scale": clamp_scale,
            "norm_eps": norm_eps,
            "routed_scale": float(text_cfg.moe_routed_scale),
            "fit_domains": len({m["domain"] for m in fit_meta}),
            "val_domains": len({m["domain"] for m in val_meta}),
            "source_dir": str(FIT_DATA_DIR),
            "sealed_overlap": False,
        },
        "z_in_fit": z_fit,
        "z_in_val": z_val,
        "z_out_val": z_out_val,
        "routed_expert_norm_weight": norm_w,
        "routed_expert_up_proj": up_w,
        "selected": selected,
        "experts": experts_pack,
    }, cache_path)

    sel_path = AUDIT_DIR / "selected_experts.json"
    sel_path.write_text(json.dumps({
        "config": {
            "n_fit_seqs": n_fit,
            "n_val_seqs": n_val,
            "seq_len": seq_len,
            "n_fit_tokens": int(z_fit.shape[0]),
            "n_val_tokens": int(z_val.shape[0]),
            "fit_domains": len({m["domain"] for m in fit_meta}),
            "val_domains": len({m["domain"] for m in val_meta}),
            "fit_token_counts_summary": {
                "min": int(fit_counts.min()), "p10": int(np.percentile(fit_counts, 10)),
                "median": int(np.median(fit_counts)), "max": int(fit_counts.max()),
            },
            "val_token_counts_summary": {
                "min": int(val_counts.min()), "p10": int(np.percentile(val_counts, 10)),
                "median": int(np.median(val_counts)), "max": int(val_counts.max()),
            },
            "fit_ids": [m["id"] for m in fit_meta],
            "val_ids": [m["id"] for m in val_meta],
            "disjoint_split_group": True,
        },
        "selected": selected,
        "cache_path": str(cache_path),
        "cache_size_mb": cache_path.stat().st_size / 1e6,
    }, indent=2), encoding="utf-8")

    print(f"\nSaved {cache_path} ({cache_path.stat().st_size/1e6:.1f} MB) and {sel_path} in {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
