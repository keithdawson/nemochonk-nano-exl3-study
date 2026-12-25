#!/usr/bin/env python3
"""Routing profiler design & CPU-tested core for NemoChonk-Nano-95B-A7B-Preview.

Captures exact routing statistics across all 28 Latent Shortcut MoE layers:
  - Exact router math matching modeling_nemochonk.py (NemoChonkShortcutMoE):
      x_sc    = shortcut_moe_pre_norm(shortcut_moe_reader(streams_pre))
      logits  = x_sc.float() @ gate.weight.float().T
      scores  = sigmoid(logits)                           # NORMALIZED_SIGMOID
      sel     = scores + router_biases.float()            # bias_space == "score"
                (or logits + router_biases.float() if bias_space == "logit")
      topk_i  = topk(sel, k=10).indices
      topk_w  = gather(scores, topk_i)                    # UNBIASED scores!
      topk_w  = topk_w / clamp_min(sum, 1e-20) * 3.16     # moe_routed_scale = 3.16
  - Tekken chat-template span tagging from chat_template.jinja:
      [SYSTEM_PROMPT], [AVAILABLE_TOOLS], [MODEL_SETTINGS], [INST],
      [THINK], [TOOL_CALLS]/[ARGS], [TOOL_RESULTS], assistant_answer, prose.
  - Storage-aware design (per owner hardware note):
      D: is a QLC SSD (scripts, JSONs, read-mostly weight caches only).
      Any heavy GPU-coupled writes (streamed 3-stream FP32 residual memmaps,
      teacher activation caches, large shard writes) MUST target fast NVMe:
      ./scratch/route_profile (point this at a fast local NVMe drive).
      Never use drive-root temp folders!

Core math, span tagger, aggregator, and resource estimator are 100% NumPy/stdlib
and safe to import/run with CUDA_VISIBLE_DEVICES="". Live PyTorch/EXL3 hooks are
lazily imported only when executing on the RTX 4090.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from nano_arch import (
    HIDDEN_SIZE,
    MOE_LAYER_TO_POS,
    MOE_LAYERS,
    MOE_NUM_EXPERTS,
    MOE_NUM_EXPERTS_PER_TOK,
    MOE_ROUTED_SCALE,
    MOE_ROUTER_BIAS_SPACE,
    N_MOE_LAYERS,
    NUM_HIDDEN_LAYERS,
    WIDE_RESIDUAL_NUM_STREAMS,
    WYNND_178_INDEX_TOTAL_BYTES,
)

# Span taxonomy matching chat_template.jinja
SPAN_NAMES: tuple[str, ...] = (
    "prose",             # 0: unformatted raw text / no chat markers
    "system",            # 1: [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
    "available_tools",   # 2: [AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]
    "model_settings",    # 3: [MODEL_SETTINGS]...[/MODEL_SETTINGS]
    "user_inst",         # 4: [INST]...[/INST]
    "think",             # 5: [THINK]...[/THINK]
    "tool_call",         # 6: [TOOL_CALLS]...[ARGS]... (until next marker / eos)
    "tool_result",       # 7: [TOOL_RESULTS]...[/TOOL_RESULTS]
    "assistant_answer",  # 8: assistant text outside [THINK]/[TOOL_CALLS]
)
SPAN_TO_ID: dict[str, int] = {s: i for i, s in enumerate(SPAN_NAMES)}

# Recommended fast-NVMe scratch path (NOT D: QLC SSD, NOT drive-root temp)
DEFAULT_FAST_NVME_SCRATCH = "./scratch/route_profile"

# Regex capturing all Tekken control markers in chat_template.jinja
_MARKER_RE = re.compile(
    r"(\[SYSTEM_PROMPT\]|\[/SYSTEM_PROMPT\]"
    r"|\[AVAILABLE_TOOLS\]|\[/AVAILABLE_TOOLS\]"
    r"|\[MODEL_SETTINGS\]|\[/MODEL_SETTINGS\]"
    r"|\[INST\]|\[/INST\]"
    r"|\[THINK\]|\[/THINK\]"
    r"|\[TOOL_CALLS\]|\[ARGS\]"
    r"|\[TOOL_RESULTS\]|\[/TOOL_RESULTS\]"
    r"|</s>)"
)


def route_tokens_numpy(
    router_logits: np.ndarray,       # [N, 512] float32/float64
    router_biases: np.ndarray,       # [512] float32/float64
    top_k: int = MOE_NUM_EXPERTS_PER_TOK,
    routed_scale: float = MOE_ROUTED_SCALE,
    bias_space: str = MOE_ROUTER_BIAS_SPACE,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact CPU reference for NemoChonk NORMALIZED_SIGMOID top-K routing.

    Matches modeling_nemochonk.py lines 536-548 bit-for-algorithm:
      - Sigmoid applied to logits in FP32 (numerically clipped for exp stability).
      - Load-balancing bias added to `router_scores` ("score") or `router_logits` ("logit")
        ONLY for expert selection (topk).
      - Weights gathered from UNBIASED `router_scores`, normalized to sum=1, scaled by 3.16.
    """
    logits = np.asarray(router_logits, dtype=np.float64)
    biases = np.asarray(router_biases, dtype=np.float64)
    if logits.ndim != 2:
        raise ValueError(f"Expected logits [N, E], got {logits.shape}")
    if biases.shape != (logits.shape[1],):
        raise ValueError(f"Expected biases [{logits.shape[1]}], got {biases.shape}")

    # Stable sigmoid
    neg = logits < 0
    scores = np.empty_like(logits)
    scores[~neg] = 1.0 / (1.0 + np.exp(-logits[~neg]))
    ez = np.exp(logits[neg])
    scores[neg] = ez / (1.0 + ez)

    if bias_space == "score":
        sel = scores + biases[None, :]
    elif bias_space == "logit":
        sel = logits + biases[None, :]
    else:
        raise ValueError(f"Unsupported bias_space={bias_space!r}; expected 'score' or 'logit'")

    # Deterministic descending top-k selection (tie-break by ascending expert id)
    n_tok = logits.shape[0]
    topk_idx = np.empty((n_tok, top_k), dtype=np.int32)
    for t in range(n_tok):
        # argsort stable on (-sel, +id)
        order = np.argsort(-sel[t], kind="mergesort")[:top_k]
        topk_idx[t] = order

    row_arange = np.arange(n_tok)[:, None]
    topk_w = scores[row_arange, topk_idx]
    denom = np.maximum(topk_w.sum(axis=1, keepdims=True), 1e-20)
    topk_w = (topk_w / denom) * float(routed_scale)
    return topk_idx, topk_w


def tag_tekken_spans(text: str) -> list[tuple[int, int, str]]:
    """Tag character ranges (start, end, span_name) in a Tekken-formatted prompt.

    To map to token IDs on the 4090, pass HuggingFace tokenizer offset_mapping
    [(tok_s, tok_e), ...] into `map_char_spans_to_tokens()`.
    """
    has_chat_marker = bool(_MARKER_RE.search(text))
    if not has_chat_marker:
        return [(0, len(text), "prose")] if text else []

    out: list[tuple[int, int, str]] = []
    state = "assistant_answer"
    pos = 0
    for m in _MARKER_RE.finditer(text):
        ms, me = m.start(), m.end()
        tok = m.group(1)
        if ms > pos:
            out.append((pos, ms, state))
        if tok == "[SYSTEM_PROMPT]":
            state = "system"
            out.append((ms, me, "system"))
        elif tok == "[/SYSTEM_PROMPT]":
            out.append((ms, me, "system"))
            state = "assistant_answer"
        elif tok == "[AVAILABLE_TOOLS]":
            state = "available_tools"
            out.append((ms, me, "available_tools"))
        elif tok == "[/AVAILABLE_TOOLS]":
            out.append((ms, me, "available_tools"))
            state = "assistant_answer"
        elif tok == "[MODEL_SETTINGS]":
            state = "model_settings"
            out.append((ms, me, "model_settings"))
        elif tok == "[/MODEL_SETTINGS]":
            out.append((ms, me, "model_settings"))
            state = "assistant_answer"
        elif tok == "[INST]":
            state = "user_inst"
            out.append((ms, me, "user_inst"))
        elif tok == "[/INST]":
            out.append((ms, me, "user_inst"))
            state = "assistant_answer"
        elif tok == "[THINK]":
            state = "think"
            out.append((ms, me, "think"))
        elif tok == "[/THINK]":
            out.append((ms, me, "think"))
            state = "assistant_answer"
        elif tok == "[TOOL_CALLS]":
            state = "tool_call"
            out.append((ms, me, "tool_call"))
        elif tok == "[ARGS]":
            out.append((ms, me, "tool_call"))
            state = "tool_call"
        elif tok == "[TOOL_RESULTS]":
            state = "tool_result"
            out.append((ms, me, "tool_result"))
        elif tok == "[/TOOL_RESULTS]":
            out.append((ms, me, "tool_result"))
            state = "assistant_answer"
        elif tok == "</s>":
            out.append((ms, me, state))
            state = "assistant_answer"
        pos = me
    if pos < len(text):
        out.append((pos, len(text), state))
    return out


def map_char_spans_to_tokens(
    char_spans: list[tuple[int, int, str]],
    offsets: list[tuple[int, int]],
) -> np.ndarray:
    """Assign each token a SPAN_TO_ID label using maximum character overlap."""
    out = np.zeros(len(offsets), dtype=np.int32)
    si = 0
    n_sp = len(char_spans)
    for ti, (ts, te) in enumerate(offsets):
        if te <= ts:
            out[ti] = SPAN_TO_ID["prose"]
            continue
        while si < n_sp and char_spans[si][1] <= ts:
            si += 1
        best_id = SPAN_TO_ID["prose"]
        best_ov = 0
        j = si
        while j < n_sp and char_spans[j][0] < te:
            cs, ce, sname = char_spans[j]
            ov = min(te, ce) - max(ts, cs)
            if ov > best_ov:
                best_ov = ov
                best_id = SPAN_TO_ID[sname]
            j += 1
        out[ti] = best_id
    return out


class RouterAggregator:
    """Streaming float64 routing accumulator for NemoChonk-Nano's 28 MoE layers.

    Output `.npz` schema extends Ergo's `routes.npz` cleanly for `allocate_nano_mckp.py`:
      - moe_layers: (28,) int32
      - domains: (D,) str
      - keep: (D,) bool
      - mass: (28, D, 2, 512) float64          # summed routed weights (split 0=fit, 1=holdout)
      - counts: (28, D, 2, 512) int64          # top-10 selection counts
      - tokens: (D, 2) int64                   # token count per domain/split
      - span_names: (S,) str
      - span_mass: (28, S, 2, 512) float64     # summed routed weights per Tekken span
      - span_tokens: (S, 2) int64
      - tool_mass: (28, 2, 512) float64        # tool_call + tool_result convenience slice
      - think_mass: (28, 2, 512) float64       # [THINK] convenience slice
      - frob_norm_sq: (28, 512) float64        # optional ||W_e||_F^2 (filled separately)
    """

    def __init__(
        self,
        domains: list[str],
        keep_mask: list[bool] | np.ndarray | None = None,
        n_layers: int = N_MOE_LAYERS,
        n_experts: int = MOE_NUM_EXPERTS,
        expected_weight_sum: float | None = MOE_ROUTED_SCALE,
    ) -> None:
        self.domains = list(domains)
        self.domain_to_idx = {d: i for i, d in enumerate(self.domains)}
        D = len(self.domains)
        if keep_mask is None:
            self.keep = np.ones(D, dtype=bool)
        else:
            self.keep = np.asarray(keep_mask, dtype=bool)
            assert self.keep.shape == (D,)
        self.n_layers = n_layers
        self.n_experts = n_experts
        self.expected_weight_sum = expected_weight_sum
        S = len(SPAN_NAMES)

        self.mass = np.zeros((n_layers, D, 2, n_experts), dtype=np.float64)
        self.counts = np.zeros((n_layers, D, 2, n_experts), dtype=np.int64)
        self.tokens = np.zeros((D, 2), dtype=np.int64)
        self.span_mass = np.zeros((n_layers, S, 2, n_experts), dtype=np.float64)
        self.span_tokens = np.zeros((S, 2), dtype=np.int64)
        self.frob_norm_sq = np.ones((n_layers, n_experts), dtype=np.float64)
        self._tokens_counted_layer: int | None = None

    def add_batch(
        self,
        layer_idx: int,                # actual model layer idx (e.g. 3..37)
        topk_idx: np.ndarray,          # [N, top_k] int
        topk_w: np.ndarray,            # [N, top_k] float
        domain: str,
        split_id: int,                 # 0 = fit, 1 = within-fit holdout
        span_ids: np.ndarray | None = None,  # [N] int in [0, len(SPAN_NAMES))
        count_tokens: bool = True,
    ) -> None:
        if layer_idx not in MOE_LAYER_TO_POS:
            raise ValueError(f"Layer {layer_idx} is not a MoE layer")
        pos = MOE_LAYER_TO_POS[layer_idx]
        d_idx = self.domain_to_idx[domain]
        if split_id not in (0, 1):
            raise ValueError(f"split_id must be 0 or 1, got {split_id}")

        idx = np.asarray(topk_idx, dtype=np.int64)
        w = np.asarray(topk_w, dtype=np.float64)
        if idx.ndim != 2 or idx.shape != w.shape:
            raise ValueError(f"topk_idx {idx.shape} and topk_w {w.shape} must be matching 2D arrays")
        if (idx < 0).any() or (idx >= self.n_experts).any():
            raise ValueError("Expert index out of range")
        if (w < -1e-9).any():
            raise ValueError("Negative routing weight encountered")
        if self.expected_weight_sum is not None:
            row_sums = w.sum(axis=1)
            if not np.allclose(row_sums, self.expected_weight_sum, atol=1e-3, rtol=1e-3):
                raise ValueError(
                    f"Routing weight sums deviate from {self.expected_weight_sum}: "
                    f"min={row_sums.min():.6f}, max={row_sums.max():.6f}"
                )

        # Accumulate domain mass & counts
        np.add.at(self.mass[pos, d_idx, split_id], idx.ravel(), w.ravel())
        np.add.at(self.counts[pos, d_idx, split_id], idx.ravel(), 1)

        # Accumulate span mass
        n_tok = idx.shape[0]
        if span_ids is None:
            sp = np.zeros(n_tok, dtype=np.int64)
        else:
            sp = np.asarray(span_ids, dtype=np.int64)
            if sp.shape != (n_tok,):
                raise ValueError(f"span_ids shape {sp.shape} != ({n_tok},)")
        for sid in np.unique(sp):
            mask = (sp == sid)
            np.add.at(self.span_mass[pos, int(sid), split_id], idx[mask].ravel(), w[mask].ravel())

        if count_tokens and (self._tokens_counted_layer is None or self._tokens_counted_layer == layer_idx):
            self._tokens_counted_layer = layer_idx
            self.tokens[d_idx, split_id] += n_tok
            for sid in np.unique(sp):
                self.span_tokens[int(sid), split_id] += int((sp == sid).sum())

    def set_frob_norm_sq(self, frob_norm_sq: np.ndarray) -> None:
        arr = np.asarray(frob_norm_sq, dtype=np.float64)
        if arr.shape != (self.n_layers, self.n_experts):
            raise ValueError(f"Expected ({self.n_layers}, {self.n_experts}), got {arr.shape}")
        self.frob_norm_sq = arr.copy()

    def save(self, out_npz: str | Path, extra_manifest: dict[str, Any] | None = None) -> Path:
        out_p = Path(out_npz)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        tool_call_id = SPAN_TO_ID["tool_call"]
        tool_res_id = SPAN_TO_ID["tool_result"]
        think_id = SPAN_TO_ID["think"]
        tool_mass = self.span_mass[:, tool_call_id] + self.span_mass[:, tool_res_id]
        think_mass = self.span_mass[:, think_id]
        np.savez_compressed(
            out_p,
            moe_layers=np.asarray(MOE_LAYERS, dtype=np.int32),
            domains=np.asarray(self.domains),
            keep=self.keep,
            mass=self.mass,
            counts=self.counts,
            tokens=self.tokens,
            span_names=np.asarray(SPAN_NAMES),
            span_mass=self.span_mass,
            span_tokens=self.span_tokens,
            tool_mass=tool_mass,
            think_mass=think_mass,
            frob_norm_sq=self.frob_norm_sq,
        )
        manifest = {
            "model": "NemoChonk-Nano-95B-A7B-Preview",
            "n_moe_layers": self.n_layers,
            "moe_layers": list(MOE_LAYERS),
            "n_experts": self.n_experts,
            "top_k": MOE_NUM_EXPERTS_PER_TOK,
            "routed_scale": MOE_ROUTED_SCALE,
            "router_bias_space": MOE_ROUTER_BIAS_SPACE,
            "total_tokens_fit": int(self.tokens[:, 0].sum()),
            "total_tokens_holdout": int(self.tokens[:, 1].sum()),
            "span_tokens_total": {
                SPAN_NAMES[i]: int(self.span_tokens[i].sum()) for i in range(len(SPAN_NAMES))
            },
        }
        if extra_manifest:
            manifest.update(extra_manifest)
        man_p = out_p.with_suffix(".manifest.json")
        man_p.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return out_p


def estimate_resources(
    n_tokens: int = 1_000_000,
    seq_len: int = 4096,
    scratch_dir: str = DEFAULT_FAST_NVME_SCRATCH,
) -> dict[str, Any]:
    """Exact VRAM / Host RAM / Fast-NVMe disk estimates for RTX 4090 (24 GiB) live profiling."""
    # Path A: Live resident EXL3 1.78bpw-QAD in exllamav3 >= 1.7.5
    exl3_disk_gib = WYNND_178_INDEX_TOTAL_BYTES / (1024.0 ** 3)  # 22.46 GiB
    # Streaming embed_tokens (0.38 GiB) + pinned vision (1.19 GiB) + optional CPU MTP-3 (0.75 GiB)
    # Leaves ~20.14 GiB main trunk weights + ~2.3-2.8 GiB KV/workspace inside 24 GiB 4090!
    exl3_main_vram_gib = 20.14  # approx live weight footprint without embed/vision/mtp
    # Per-token saved routing if kept raw: (28 layers * 10 * (2B idx + 2B w)) = 1,120 B/tok
    raw_routes_bytes = n_tokens * N_MOE_LAYERS * MOE_NUM_EXPERTS_PER_TOK * 4
    # If aggregated online via RouterAggregator in RAM: negligible (~50 MiB!)
    agg_ram_mib = (
        (N_MOE_LAYERS * 90 * 2 * MOE_NUM_EXPERTS * 16)
        + (N_MOE_LAYERS * len(SPAN_NAMES) * 2 * MOE_NUM_EXPERTS * 8)
    ) / (1024.0 ** 2)

    # Path B: Native MXFP4 Teacher layer-by-layer streaming (from HF 61.25 GB checkpoint)
    # 3-stream wide residual buffer: [T, 3, 3072] fp32 = 36,864 B/tok (36 KiB/tok)
    bytes_per_tok_fp32_streams = WIDE_RESIDUAL_NUM_STREAMS * HIDDEN_SIZE * 4  # 36,864
    stream_buf_gib = (n_tokens * bytes_per_tok_fp32_streams) / (1024.0 ** 3)
    # Single MoE layer MXFP4 weights in VRAM: ~1.80 GiB (w1+w2+scales+dense/mixer)
    mxfp4_layer_peak_vram_gib = 3.2

    # Note: 4K prefill activations on 24 GiB 4090 with sparse MQA (dsa_topk=2048)
    return {
        "n_tokens": n_tokens,
        "seq_len": seq_len,
        "recommended_fast_nvme_scratch": scratch_dir,
        "qlc_warning": (
            "D: is a QLC SSD — keep scripts/JSONs/read-mostly weight caches on D:, "
            "but direct heavy GPU-coupled writes (streamed FP32 wide-residual memmaps, "
            "raw route logs, activation caches) to fast NVMe (F: 479 GiB free or C: 280 GiB free) "
            "under a dedicated subfolder."
        ),
        "path_a_exl3_178_resident": {
            "prerequisite": "exllamav3 >= 1.7.5 (local venv currently has 1.6.8 without nemochonk.py)",
            "model_cache_read_gib": round(exl3_disk_gib, 3),
            "main_trunk_vram_gib": exl3_main_vram_gib,
            "vram_with_kv_and_hooks_gib": "21.5 - 23.2 (fits 24 GiB RTX 4090; no MTP needed for prefill)",
            "host_ram_gib": "~4.0 (incl. 1.19 GiB pinned vision, 0.38 GiB page-cache embed, ~0.04 GiB aggregator)",
            "online_aggregator_ram_mib": round(agg_ram_mib, 2),
            "optional_raw_routes_fast_nvme_gib": round(raw_routes_bytes / (1024.0 ** 3), 3),
            "recommended_env": {
                "EXL3_VISION_PINNED": "1",
                "EXL3_EMBED_STREAM": "1",
                "EXL3_SPARSE_KV_SYSMEM": "1",
                "EXL3_QSA_HOT_TOKENS": "0",
            },
        },
        "path_b_mxfp4_teacher_streaming": {
            "model_cache_read_gb": 61.25,
            "peak_vram_gib": mxfp4_layer_peak_vram_gib,
            "fp32_3stream_buffer_bytes_per_tok": bytes_per_tok_fp32_streams,
            "fp32_3stream_buffer_fast_nvme_gib": round(stream_buf_gib, 3),
            "double_buffer_recommended_fast_nvme_gib": round(2.0 * stream_buf_gib, 3),
            "host_ram_gib": "~8-12 (staging one layer + ping-pong chunk I/O)",
        },
        "live_hook_targets": {
            "n_layers": N_MOE_LAYERS,
            "layer_indices": list(MOE_LAYERS),
            "module_pattern": "model.language_model.layers.{L}.ffn",
            "routing_formula": "sel = sigmoid(x_sc @ gate.T) + router_biases; topk(10); unbiased gather; scale=3.16",
        },
    }


def attach_hf_router_hooks(model: Any, aggregator: RouterAggregator, context_state: dict[str, Any]):
    """Attach PyTorch forward pre/post hooks to NemoChonkShortcutMoE layers (RTX 4090 live use).

    Lazy-imports torch so this module remains 100% CPU/NumPy-only until live execution.
    `context_state` must hold keys: {"domain": str, "split_id": int, "span_ids": np.ndarray | None}.
    """
    import torch
    import torch.nn.functional as F

    handles = []
    for l_idx in MOE_LAYERS:
        layer = model.model.language_model.layers[l_idx]
        moe = layer.ffn

        def make_hook(li: int, moe_mod: Any):
            def hook(_mod: Any, inputs: tuple[Any, ...]):
                streams_pre = inputs[0]
                with torch.no_grad():
                    x_sc = moe_mod.shortcut_moe_pre_norm(moe_mod.shortcut_moe_reader(streams_pre))
                    logits = F.linear(x_sc.float(), moe_mod.gate.weight.float())
                    scores = torch.sigmoid(logits)
                    if getattr(moe_mod, "router_bias_space", "score") == "score":
                        sel = scores + moe_mod.router_biases.float()
                    else:
                        sel = logits + moe_mod.router_biases.float()
                    topk_idx = torch.topk(sel, k=moe_mod.top_k, dim=-1).indices
                    topk_w = torch.gather(scores, dim=-1, index=topk_idx)
                    topk_w = (topk_w / topk_w.sum(dim=-1, keepdim=True).clamp_min(1e-20)) * moe_mod.routed_scale
                    aggregator.add_batch(
                        layer_idx=li,
                        topk_idx=topk_idx.reshape(-1, moe_mod.top_k).cpu().numpy(),
                        topk_w=topk_w.reshape(-1, moe_mod.top_k).cpu().numpy(),
                        domain=context_state["domain"],
                        split_id=int(context_state["split_id"]),
                        span_ids=context_state.get("span_ids"),
                    )
            return hook

        handles.append(moe.register_forward_pre_hook(make_hook(l_idx, moe)))
    return handles


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="NemoChonk-Nano-95B routing profiler & resource estimator")
    ap.add_argument("--dry-run-estimate", action="store_true", help="Print VRAM/RAM/fast-NVMe estimates")
    ap.add_argument("--n-tokens", type=int, default=1_000_000)
    ap.add_argument("--seq-len", type=int, default=4096)
    ap.add_argument("--scratch-dir", type=str, default=DEFAULT_FAST_NVME_SCRATCH)
    ap.add_argument("--out-json", type=str, default=None)
    args = ap.parse_args(argv)

    if args.dry_run_estimate or args.out_json is None:
        est = estimate_resources(n_tokens=args.n_tokens, seq_len=args.seq_len, scratch_dir=args.scratch_dir)
        print(json.dumps(est, indent=2))
        if args.out_json:
            p = Path(args.out_json)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(est, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
