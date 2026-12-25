#!/usr/bin/env python3
"""Exact NemoChonk-Nano-95B-A7B-Preview architecture & EXL3 byte accounting.

All constants verified directly against:
  - mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF
      config.json, modeling_nemochonk.py, model.safetensors.index.json,
      and HTTP byte-range safetensors headers (shards 00002, 00003, 00004).
  - WynnD/NemoChonk-Nano-95B-A7B-Preview-exl3-1.78bpw-QAD
      config.json, quantization_config.json, model.safetensors.index.json,
      and HTTP byte-range safetensors headers (shards 00001, 00002).
  - Local exllamav3 (1.6.8) trellis packing rules in
      exllamav3/modules/quant/exl3.py & exl3_lib/quantize.py:
      half-integer K = KA + 0.5 supported with mul1 codebook only;
      trellis_words(K) = 16 * K must be an integer.

NumPy-only / stdlib. Safe to import with CUDA_VISIBLE_DEVICES="".
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Architecture constants (from base config.json)
# ---------------------------------------------------------------------------
MODEL_NAME = "NemoChonk-Nano-95B-A7B-Preview"
NUM_HIDDEN_LAYERS = 40
HIDDEN_SIZE = 3072
INTERMEDIATE_SIZE = 12288
VOCAB_SIZE = 262144
MAX_POSITION_EMBEDDINGS = 1048576

WIDE_RESIDUAL_NUM_STREAMS = 3
WIDE_RESIDUAL_MAX_FORGET = 0.1
RMS_NORM_EPS = 1e-5

# Hybrid layer pattern:
#   M = GDP linear attention mixer (32)
#   * = NoPE Sparse MQA + DSA Lightning Indexer mixer (8)
#   - = Dense FFN (4)
#   E = Latent Shortcut MoE (28)
HYBRID_LAYER_PATTERN = (
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
)

# MoE geometry
MOE_NUM_EXPERTS = 512
MOE_NUM_EXPERTS_PER_TOK = 10
MOE_NUM_SHARED_EXPERTS = 1
MOE_EXPERT_LATENT_DIM = 768       # w1 in_features, w2 out_features
MOE_EXPERT_HIDDEN_DIM = 4096      # w1 out_features, w2 in_features
MOE_EXPERT_LATENT_RMS_NORM = True
MOE_ROUTED_SCALE = 3.16
MOE_ROUTER_BIAS_SPACE = "score"   # sel_scores = sigmoid(logits) + router_biases
MOE_SHORTCUT_POS1 = True          # routed branch reads streams_pre (before mixer)
MOE_FFN_TYPE = "squared_relu"     # clamped_relu2: relu(c * tanh(x / c))^2
SQUARED_RELU_TANH_CLAMP_SCALE = 16.0

# Attention / GDP / DSA geometry
NUM_ATTENTION_HEADS = 16
NUM_KEY_VALUE_HEADS = 1
HEAD_DIM = 256
DSA_N_HEADS = 4
DSA_HEAD_DIM = 128
DSA_TOPK = 2048
DSA_NORM_EPS = 1e-6
GDP_N_QK_HEADS = 24
GDP_N_V_HEADS = 24
GDP_QK_HEAD_DIM = 128
GDP_V_HEAD_DIM = 64
GDP_NUM_HOUSEHOLDER = 3
GDP_CONV_KERNEL_SIZE = 4


@dataclass(frozen=True)
class LayerSpec:
    layer_idx: int
    mixer_type: str   # "gdp" | "sparse_mqa"
    ffn_type: str     # "dense" | "moe" | "none"


def parse_hybrid_pattern(pattern: str = HYBRID_LAYER_PATTERN) -> tuple[LayerSpec, ...]:
    """Parse NemoChonk's hybrid_layer_pattern into 0-based LayerSpec records."""
    specs: list[LayerSpec] = []
    i = 0
    layer_idx = 0
    while i < len(pattern):
        m_ch = pattern[i]
        if m_ch == "M":
            mixer_type = "gdp"
        elif m_ch == "*":
            mixer_type = "sparse_mqa"
        else:
            raise ValueError(f"Unexpected mixer symbol {m_ch!r} at pos {i} of {pattern!r}")
        i += 1
        if i < len(pattern) and pattern[i] in ("-", "E"):
            ffn_type = "dense" if pattern[i] == "-" else "moe"
            i += 1
        else:
            ffn_type = "none"
        specs.append(LayerSpec(layer_idx=layer_idx, mixer_type=mixer_type, ffn_type=ffn_type))
        layer_idx += 1
    return tuple(specs)


LAYER_SPECS: tuple[LayerSpec, ...] = parse_hybrid_pattern(HYBRID_LAYER_PATTERN)
assert len(LAYER_SPECS) == NUM_HIDDEN_LAYERS

MOE_LAYERS: tuple[int, ...] = tuple(s.layer_idx for s in LAYER_SPECS if s.ffn_type == "moe")
DENSE_FFN_LAYERS: tuple[int, ...] = tuple(s.layer_idx for s in LAYER_SPECS if s.ffn_type == "dense")
DSA_LAYERS: tuple[int, ...] = tuple(s.layer_idx for s in LAYER_SPECS if s.mixer_type == "sparse_mqa")
GDP_LAYERS: tuple[int, ...] = tuple(s.layer_idx for s in LAYER_SPECS if s.mixer_type == "gdp")

N_MOE_LAYERS: int = len(MOE_LAYERS)  # 28
MOE_LAYER_TO_POS: dict[int, int] = {l: i for i, l in enumerate(MOE_LAYERS)}
N_TOTAL_EXPERTS: int = N_MOE_LAYERS * MOE_NUM_EXPERTS  # 14,336

assert MOE_LAYERS == (
    3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19,
    20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37,
)
assert DENSE_FFN_LAYERS == (0, 1, 38, 39)
assert DSA_LAYERS == (3, 7, 12, 17, 22, 27, 32, 36)
assert len(GDP_LAYERS) == 32

# ---------------------------------------------------------------------------
# EXL3 geometry & exact byte math
# ---------------------------------------------------------------------------
EXL3_TILE = 16
EXL3_VALID_RATES: tuple[float, ...] = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
EXL3_MIN_RATE_STEP = 0.5  # half-integer steps (mul1 codebook only)

# Per routed expert projection: 768 x 4096 = 3,145,728 weights
EXPERT_MATRIX_PARAMS = MOE_EXPERT_LATENT_DIM * MOE_EXPERT_HIDDEN_DIM  # 3,145,728
EXPERT_PARAMS = 2 * EXPERT_MATRIX_PARAMS                              # 6,291,456
TOTAL_ROUTED_PARAMS = N_TOTAL_EXPERTS * EXPERT_PARAMS                 # 90,194,313,216

# At K=1.0 bpw: 3,145,728 / 8 = 393,216 bytes = 384 KiB = 0.375 MiB per matrix
BYTES_PER_BIT_PER_MATRIX = EXPERT_MATRIX_PARAMS // 8                  # 393,216
BYTES_PER_HALF_BIT_PER_MATRIX = BYTES_PER_BIT_PER_MATRIX // 2         # 196,608
MIB_PER_BIT_PER_MATRIX = BYTES_PER_BIT_PER_MATRIX / (1024.0 ** 2)     # 0.375 MiB
GIB_PER_ROUTED_BPW = TOTAL_ROUTED_PARAMS / 8.0 / (1024.0 ** 3)        # 10.5 GiB exact!

# Per-matrix EXL3 metadata overhead (verified against WynnD quantization_config.json):
#   suh: fp16 [in_features], svh: fp16 [out_features], mul1: int32 []
#   w1: 768*2 + 4096*2 + 4 = 1536 + 8192 + 4 = 9,732 bytes
#   w2: 4096*2 + 768*2 + 4 = 8192 + 1536 + 4 = 9,732 bytes
MATRIX_OVERHEAD_BYTES = MOE_EXPERT_LATENT_DIM * 2 + MOE_EXPERT_HIDDEN_DIM * 2 + 4  # 9,732
EXPERT_OVERHEAD_BYTES = 2 * MATRIX_OVERHEAD_BYTES                                   # 19,464
TOTAL_ROUTED_OVERHEAD_BYTES = N_TOTAL_EXPERTS * EXPERT_OVERHEAD_BYTES               # 279,035,904
TOTAL_ROUTED_OVERHEAD_GIB = TOTAL_ROUTED_OVERHEAD_BYTES / (1024.0 ** 3)             # 0.259872 GiB

# WynnD/NemoChonk-Nano-95B-A7B-Preview-exl3-1.78bpw-QAD verified reference facts
WYNND_178_W2_1P5_LAYERS: tuple[int, ...] = (17, 18, 19, 20, 22, 23)
WYNND_178_MEAN_ROUTED_BPW = (28 * 1.5 + 22 * 2.0 + 6 * 1.5) / 56.0   # 95/56 = 1.69642857...
WYNND_178_ROUTED_TRELLIS_BYTES = 19_126_026_240                       # 17.812500 GiB
WYNND_178_ROUTED_TOTAL_BYTES = 19_405_062_144                         # 18.072372 GiB
WYNND_178_EMBED_BYTES = 408_950_784                                   # 0.380865 GiB (streamed)
WYNND_178_LM_HEAD_BYTES = 352_851_972                                 # 0.328619 GiB
WYNND_178_TRUNK_NON_ROUTED_BYTES = 1_801_349_790                      # 1.677638 GiB
WYNND_178_QC_TOTAL_BYTES = 21_968_214_690                             # 20.459494 GiB
WYNND_178_INDEX_TOTAL_BYTES = 24_118_073_878                          # 22.461707 GiB (incl. vision+mtp+extras)

# Common target budgets for TP=1 24 GiB RTX 3090/4090
TP1_1P66_TRELLIS_GIB = 17.43  # 10.5 * 1.66 exact
TP1_1P66_TOTAL_GIB = TP1_1P66_TRELLIS_GIB + TOTAL_ROUTED_OVERHEAD_GIB  # 17.689872 GiB
WYNND_178_ROUTED_TRELLIS_GIB = WYNND_178_ROUTED_TRELLIS_BYTES / (1024.0 ** 3)  # 17.8125 GiB
WYNND_178_ROUTED_TOTAL_GIB = WYNND_178_ROUTED_TOTAL_BYTES / (1024.0 ** 3)      # 18.072372 GiB

# Default Tekken chat/control markers from chat_template.jinja
TEKKEN_MARKERS: tuple[str, ...] = (
    "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]",
    "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
    "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
    "[INST]", "[/INST]",
    "[THINK]", "[/THINK]",
    "[TOOL_CALLS]", "[ARGS]",
    "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
    "[IMG]",
)


def validate_exl3_rate(k: float) -> float:
    """Validate that k is a native EXL3 single-matrix bitrate (integer or half-integer >= 1.0)."""
    kf = float(k)
    if kf < 1.0 or kf > 8.0:
        raise ValueError(f"EXL3 bitrate {k} out of supported range [1.0, 8.0]")
    words = 16.0 * kf
    # Half-integer steps satisfy trellis_words = 16*K integer AND 2*K integer
    if abs(words - round(words)) > 1e-9 or abs(2.0 * kf - round(2.0 * kf)) > 1e-9:
        raise ValueError(
            f"EXL3 single-matrix bitrate {k} is not integer or half-integer "
            "(quarter-integer rates like 1.25/1.75 are only achievable as expert averages "
            "such as w1=1.5, w2=2.0 -> avg 1.75 bpw)"
        )
    return round(kf * 2.0) / 2.0


def trellis_words(k: float) -> int:
    """uint16 words per 16x16 tile at EXL3 bitrate k."""
    kv = validate_exl3_rate(k)
    return int(round(EXL3_TILE * kv))


def trellis_shape(proj: str, k: float) -> tuple[int, int, int]:
    """Exact int16 trellis tensor shape for routed expert projection ('w1' or 'w2')."""
    tw = trellis_words(k)
    in_tiles = MOE_EXPERT_LATENT_DIM // EXL3_TILE   # 48
    out_tiles = MOE_EXPERT_HIDDEN_DIM // EXL3_TILE  # 256
    if proj == "w1":
        return (in_tiles, out_tiles, tw)   # (48, 256, 16*K)
    if proj == "w2":
        return (out_tiles, in_tiles, tw)   # (256, 48, 16*K)
    raise ValueError(f"Unknown routed projection {proj!r}; expected 'w1' or 'w2'")


def matrix_trellis_bytes(k: float) -> int:
    kv = validate_exl3_rate(k)
    return int(round(BYTES_PER_BIT_PER_MATRIX * kv))


def matrix_total_bytes(k: float) -> int:
    return matrix_trellis_bytes(k) + MATRIX_OVERHEAD_BYTES


def expert_trellis_bytes(k1: float, k2: float) -> int:
    return matrix_trellis_bytes(k1) + matrix_trellis_bytes(k2)


def expert_total_bytes(k1: float, k2: float) -> int:
    return expert_trellis_bytes(k1, k2) + EXPERT_OVERHEAD_BYTES


def hf_moe_tensor_names(layer_idx: int) -> dict[str, str]:
    """Exact HF MXFP4 tensor names for a MoE layer (mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF)."""
    if layer_idx not in MOE_LAYER_TO_POS:
        raise ValueError(f"Layer {layer_idx} is not a MoE layer")
    p = f"model.language_model.layers.{layer_idx}.ffn"
    return {
        "shortcut_reader": f"{p}.shortcut_moe_reader.read_logit",       # BF16 [3]
        "shortcut_pre_norm": f"{p}.shortcut_moe_pre_norm.weight",       # BF16 [3072]
        "gate": f"{p}.gate.weight",                                     # BF16 [512, 3072]
        "router_biases": f"{p}.router_biases",                          # F32  [512]
        "latent_down": f"{p}.routed_expert_down_proj.weight",           # BF16 [768, 3072]
        "latent_norm": f"{p}.routed_expert_norm.weight",                # BF16 [768]
        "latent_up": f"{p}.routed_expert_up_proj.weight",               # BF16 [3072, 768]
        "experts_w1_weight": f"{p}.experts_w1_weight",                  # U8   [512, 4096, 384]
        "experts_w1_scale": f"{p}.experts_w1_scale",                    # U8   [512, 4096, 24]
        "experts_w2_weight": f"{p}.experts_w2_weight",                  # U8   [512, 768, 2048]
        "experts_w2_scale": f"{p}.experts_w2_scale",                    # U8   [512, 768, 128]
        "shared_w1": f"{p}.shared_w1.weight",                           # BF16 [4096, 3072]
        "shared_w2": f"{p}.shared_w2.weight",                           # BF16 [3072, 4096]
    }


def exl3_expert_tensor_names(layer_idx: int, expert_idx: int, proj: str) -> dict[str, str]:
    """Exact EXL3 stored tensor names for one routed expert matrix."""
    if layer_idx not in MOE_LAYER_TO_POS:
        raise ValueError(f"Layer {layer_idx} is not a MoE layer")
    if not (0 <= expert_idx < MOE_NUM_EXPERTS):
        raise ValueError(f"Expert index {expert_idx} out of [0, {MOE_NUM_EXPERTS})")
    if proj not in ("w1", "w2"):
        raise ValueError(f"Unknown proj {proj!r}")
    base = f"model.language_model.layers.{layer_idx}.ffn.experts.{expert_idx}.{proj}"
    return {
        "module": base,
        "trellis": f"{base}.trellis",
        "suh": f"{base}.suh",
        "svh": f"{base}.svh",
        "mul1": f"{base}.mul1",
    }


def build_rate_pairs(
    rates: tuple[float, ...] = (1.5, 2.0, 2.5, 3.0),
    w1_le_w2: bool = False,
    min_pair_avg: float | None = None,
    max_pair_avg: float | None = None,
) -> list[tuple[float, float]]:
    """Build sorted unique valid (w1_bpw, w2_bpw) EXL3 rate pairs."""
    v_rates = sorted({validate_exl3_rate(r) for r in rates})
    pairs: list[tuple[float, float]] = []
    for k1 in v_rates:
        for k2 in v_rates:
            if w1_le_w2 and k1 > k2 + 1e-9:
                continue
            avg = 0.5 * (k1 + k2)
            if min_pair_avg is not None and avg < min_pair_avg - 1e-9:
                continue
            if max_pair_avg is not None and avg > max_pair_avg + 1e-9:
                continue
            pairs.append((k1, k2))
    # Sort by (total bits, w1, w2)
    pairs.sort(key=lambda p: (p[0] + p[1], p[0], p[1]))
    return pairs


def wynnd_qad_178_rates() -> tuple[np.ndarray, np.ndarray]:
    """Return exact (w1_rates, w2_rates) float32 arrays of shape (28, 512) for WynnD 1.78bpw-QAD."""
    w1 = np.full((N_MOE_LAYERS, MOE_NUM_EXPERTS), 1.5, dtype=np.float32)
    w2 = np.full((N_MOE_LAYERS, MOE_NUM_EXPERTS), 2.0, dtype=np.float32)
    for l_idx in WYNND_178_W2_1P5_LAYERS:
        w2[MOE_LAYER_TO_POS[l_idx], :] = 1.5
    return w1, w2


def compute_routed_bytes(
    w1_rates: np.ndarray,
    w2_rates: np.ndarray,
    include_overhead: bool = True,
) -> int:
    """Compute exact routed byte count for (28, 512) w1/w2 EXL3 rate arrays."""
    if w1_rates.shape != (N_MOE_LAYERS, MOE_NUM_EXPERTS) or w2_rates.shape != (N_MOE_LAYERS, MOE_NUM_EXPERTS):
        raise ValueError(f"Expected shapes ({N_MOE_LAYERS}, {MOE_NUM_EXPERTS})")
    # Check half-integer validity across unique values
    for val in np.unique(np.concatenate([w1_rates.ravel(), w2_rates.ravel()])):
        validate_exl3_rate(float(val))
    trellis_sum = int(np.round((w1_rates.astype(np.float64) + w2_rates.astype(np.float64)).sum() * BYTES_PER_BIT_PER_MATRIX))
    if include_overhead:
        return trellis_sum + TOTAL_ROUTED_OVERHEAD_BYTES
    return trellis_sum


def verify_quantization_config(qc_path: str | Path) -> dict[str, Any]:
    """Audit a downloaded EXL3 quantization_config.json against nano_arch formulas."""
    qc = json.loads(Path(qc_path).read_text(encoding="utf-8"))
    ts = qc["tensor_storage"]
    pat = re.compile(r"^model\.language_model\.layers\.(\d+)\.ffn\.experts\.(\d+)\.(w1|w2)$")
    n_checked = 0
    mismatches: list[str] = []
    routed_trellis = 0
    routed_ovh = 0
    layer_rates: dict[int, dict[str, dict[float, int]]] = {
        l: {"w1": {}, "w2": {}} for l in MOE_LAYERS
    }
    for name, entry in ts.items():
        m = pat.match(name)
        if not m:
            continue
        l_idx, e_idx, proj = int(m.group(1)), int(m.group(2)), m.group(3)
        bpw = validate_exl3_rate(float(entry["bits_per_weight"]))
        st = entry["stored_tensors"]
        exp_t_bytes = matrix_trellis_bytes(bpw)
        exp_t_shape = list(trellis_shape(proj, bpw))
        t_entry = st.get(f"{name}.trellis")
        if t_entry is None or t_entry["n_bytes"] != exp_t_bytes or t_entry["shape"] != exp_t_shape:
            mismatches.append(f"{name}: trellis mismatch {t_entry} vs bytes={exp_t_bytes} shape={exp_t_shape}")
        actual_total = sum(int(v["n_bytes"]) for v in st.values())
        exp_total = matrix_total_bytes(bpw)
        if actual_total != exp_total:
            mismatches.append(f"{name}: total bytes {actual_total} != {exp_total}")
        routed_trellis += exp_t_bytes
        routed_ovh += actual_total - exp_t_bytes
        lr = layer_rates[l_idx][proj]
        lr[bpw] = lr.get(bpw, 0) + 1
        n_checked += 1

    return {
        "n_matrices_checked": n_checked,
        "expected_matrices": 2 * N_TOTAL_EXPERTS,
        "mismatches": mismatches,
        "routed_trellis_bytes": routed_trellis,
        "routed_overhead_bytes": routed_ovh,
        "routed_total_bytes": routed_trellis + routed_ovh,
        "routed_trellis_gib": routed_trellis / (1024.0 ** 3),
        "routed_total_gib": (routed_trellis + routed_ovh) / (1024.0 ** 3),
        "mean_routed_bpw": routed_trellis / (TOTAL_ROUTED_PARAMS / 8.0),
        "layer_rates": layer_rates,
    }


if __name__ == "__main__":
    w1, w2 = wynnd_qad_178_rates()
    tr_b = compute_routed_bytes(w1, w2, include_overhead=False)
    tot_b = compute_routed_bytes(w1, w2, include_overhead=True)
    print(f"{MODEL_NAME}: {N_MOE_LAYERS} MoE layers x {MOE_NUM_EXPERTS} experts = {N_TOTAL_EXPERTS}")
    print(f"MoE layers: {list(MOE_LAYERS)}")
    print(f"DSA layers: {list(DSA_LAYERS)}")
    print(f"Dense FFN layers: {list(DENSE_FFN_LAYERS)}")
    print(f"TOTAL_ROUTED_PARAMS = {TOTAL_ROUTED_PARAMS:,} ({GIB_PER_ROUTED_BPW:.6f} GiB / bpw)")
    print(f"WynnD 1.78bpw-QAD routed trellis = {tr_b:,} B ({tr_b/2**30:.6f} GiB)")
    print(f"WynnD 1.78bpw-QAD routed total   = {tot_b:,} B ({tot_b/2**30:.6f} GiB)")
    print(f"TP=1 1.66 bpw target trellis     = {TP1_1P66_TRELLIS_GIB:.6f} GiB (+{TOTAL_ROUTED_OVERHEAD_GIB:.6f} ovh = {TP1_1P66_TOTAL_GIB:.6f} GiB)")
