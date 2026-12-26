# NemoChonk-Nano-95B EXL3 Study

**Live Interactive Expert Atlas:** https://keithdawson.github.io/nemochonk-nano-exl3-study/ *(offline-capable 28×512 routing heatmap, dead-pair explorer, 90×90 JS matrix, depth divergence, and P0/P1/P2 tables)*

Actionable empirical findings from auditing all **14,336 routed experts** of `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`mrfakename/NemoChonk-Nano-95B-A7B-Preview-HF`, lossless BF16 trunk + packed MXFP4 routed experts), ablating lossless dead-pair PTQ on real `L0→L3` activations, running a full **40-layer live routing + REAP latent-energy pass** (`471,183` native Tekken tokens across 90 domains), and probing `CPTC (cptc-e2m5-q6-l16)` vs `mul1`.

Built to support **NemoChonk-Nano-95B V6** (`https://qad.wynndrahorad.com/nemochonk-v6/`). For CPTC CUDA kernels and the prior Ergo study, see [`keithdawson/ergo-tiered-exl3-study`](https://github.com/keithdawson/ergo-tiered-exl3-study).

---

## P0 (Mandatory, Zero-Cost, Lossless): Dead-Pair `w1` Zeroing + `svh`/`suh` Lock

![Dead-Pair PTQ Fix](charts/nano-01-dead-pair-fix.png)

### Key Finding
- **1,272,835 / 58,720,256 (`2.168%`)** routed `w2` columns across the 28 MoE layers are exact `±0.0` (every dead column mixes E2M1 `+0.0` and `-0.0`; zero NaN UE8M0 scales). Early MoE layers carry the bulk: **`L03` has `379,214` (`18.1%`, global max `3,250 / 4,096` = `79.3%` at `e287`)**, followed by `L07` (`9.9%`), `L05` (`8.9%`), `L10` (`6.5%`), and `L04` (`6.0%`).
- **`0 / 1,272,835` paired `w1` rows are exact zero.** Their `dead/live RMS ratio` spans `6.83e-10` to `6.88e-3` (median `4.23e-3`; global `w1` dead-pair Frob² fraction is `6.025e-7`).
- **Stock `exllamav3` `regularize()` amplification:** `out_channel_scales` checks `abs < 1e-30`, so it **amplifies every dead `w1` noise row to unit RMS (`~200–4,400×`)** before blockwise Hadamard `H_128`. That poisons `15–79%` of pre-Hadamard `w1` and crushes `g_scale` from `0.775 → 0.508` (`0.412–0.446` on `50–79%` dead experts).
- **They are NOT dead to the router:** Across 471K real Tekken tokens, `L03` dead count correlates negatively with traffic (`Spearman = -0.526`; `L07 = -0.608`), **yet `L03` traffic-weighted dead share is still `16.07%` and tool-call span dead share is `17.81%`**. The `150` experts with `≥25%` dead pairs (`44` with `≥50%`) still receive `0.47–0.56×` average traffic.

### Drop-In Fix Before Stage 2 (Using `data/dead_neuron_audit.npz`)
```python
import numpy as np
audit = np.load("data/dead_neuron_audit.npz")  # (28, 512, 4096) bool mask
dead = audit["dead_w2_mask"][moe_pos, expert_idx]  # exact ±0.0 w2 cols
w1[dead, :] = 0.0                                  # lossless before PTQ
# After quantizing w1/w2 (both sit OUTSIDE H_128):
w1_q.svh[dead] = 0.0
w2_q.suh[dead] = 0.0
# During Stage 3 sparse row-masked AdamW, mask grads on svh[dead]/suh[dead] = 0.
```

### Verified Results (`n = 32` Stratified `L03` Experts, Held-Out `val` Activations)
- **Exact teacher equivalence:** `max_w2_dead_nonzero = 0.0`, `max_abs_diff_f32 = 0.0`, `max_abs_diff_bf16 = 0.0` (32/32 experts).
- **Zero `exllamav3` kernel change needed:** Stock `LinearEXL3` CUDA (`M = 1, 16, 64, 256`, `(1.5, 2.0)` and `(2.0, 2.0)`) passes with `y1_dead_max_abs = 0.0`, `y2_dead_only_input_max_abs = 0.0`, `rel_err = 2.9e-7..1.7e-6`. Stock `refit_scales` preserves `svh[dead] = 0.0` and `suh[dead] = 0.0` with zero NaNs. (Without explicit `w2.suh[dead] = 0.0`, stock `regularize()` sets `in_channel_scales[dead] = 0.1`, leaving `795–2,420` Frob² of phantom `w2` row weights.)

| `mul1` Config | `T0 → T2` `g1` | `full` Pre-Refit SQNR | `full` Post-Refit SQNR | `latent_up` Post-Refit SQNR |
|---|---:|---:|---:|---:|
| `(1.5, 1.5)` | `0.548 → 0.794` | `2.99 → 10.59 dB` (**`+7.60 dB`**) | `7.33 → 11.08 dB` (**`+3.75 dB`**) | `19.03 → 22.74 dB` (**`+3.72 dB`**) |
| `(1.5, 2.0)` | `0.548 → 0.794` | `3.48 → 11.62 dB` (**`+8.14 dB`**) | `7.84 → 12.10 dB` (**`+4.26 dB`**) | `19.81 → 24.21 dB` (**`+4.40 dB`**) |
| `(2.0, 2.0)` | `0.508 → 0.775` | `6.30 → 14.52 dB` (**`+8.22 dB`**) | `9.80 → 14.75 dB` (**`+4.95 dB`**) | `21.59 → 26.29 dB` (**`+4.70 dB`**) |

Dead-pair-zeroed **`(1.5, 1.5)` (`11.08 dB` post-refit)** beats un-zeroed **`(2.0, 2.0)` (`9.80 dB`)** by **`+1.28 dB` at 25% fewer bits**. Even median `L03` experts (`15–25%` dead, `242/512` experts) gain **`+5.10 dB` post-refit** at `(2.0, 2.0)`.

---

## P1 (Stage 2 / Stage 3 Checks): Live 40L Routing, REAP & MCKP Allocations

![Live Routing Profile](charts/nano-02-dead-pairs-vs-traffic.png)

![MCKP Allocations](charts/nano-03-mckp-tier-allocations.png)

1. **`apply_out_scales=False` on `w1` post-zeroing — GATE TO `L03` ONLY (see Track 5 below):** Boosts `L03` by `+0.36 to +0.56 dB` (`22–24/24`), **but loses on `L20` (`-0.04 to -0.06 dB`) and `L37` (`-0.09 to -0.16 dB`)**. Do NOT disable globally.
2. **Global MCKP vs V5 uniform:** At matching `17.8125 GiB` (`1.696 bpw`) routed trellis, V5 uniform (`1.78bpw-QAD`) is **`+12.62%` worse** on the V6 neutral proxy, **`+19.95%` worse** on REAP `ean_up_normed`, **`+21.86%` worse** on `tiered-work`, and **`+22.71%` worse** on `agentic-heavy`.
3. **Bucketed `k=3` `grouped_mm` overhead is tiny:** Capping each MoE layer to 3 distinct `(w1, w2)` pairs costs only **`+0.41%`** proxy distortion on neutral V6 (`+0.48%` at `1.70 bpw`) and **`+0.79%`** on `tiered-work`.
4. **REAP latent-projected energy (`ean_up_normed_rms_sum`) vs `prob^0.75 × ||W||_F^2`:** Global Spearman is **`0.9611`**, yet REAP shifts **`19.3%`** of expert bitrates at `1.66 bpw` (`-1.16%` REAP proxy for `+0.82%` V6 proxy). Note that `||W_raw||_F^2` vs `||W_live||_F^2` differs by at most `1.9e-5` (`Spearman = 1.00000000`).
5. **Strong late-layer domain specialization:** Fit-vs-holdout routing Spearman averages **`0.9172`** (`min 0.8426`; `509–512` active experts/layer; `N_eff = 333–464`). TV distance between Agentic/SWE (`T1`) and Contrast climbs from `0.244` (`L04`) to **`0.771` (`L37`)**, and Tool spans vs Contrast reach **`0.799` (`L37`)**. Just `20/512` experts hold `26.1%` of tool mass and `27.7%` of `[THINK]` mass.

| Allocation (`17.43 GiB` / `1.66 bpw`) | Agentic/SWE (`T1`) | Tool Spans | Protected Langs (`T4`) | Contrast | `dV6` | `dTW` | `dAH` | Experts Changed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `wynnd_v6` (neutral) | `1.898` | `1.838` | `1.819` | `1.825` | `0.00%` | `0.00%` | `0.00%` | `0.0%` |
| `reap_ean_up_normed` | `1.928` | `1.858` | `1.832` | `1.847` | `+0.82%` | `+0.35%` | `+0.27%` | `19.3%` |
| `tiered_work` | **`2.080`** | **`2.019`** | `1.644` | `1.602` | `+4.90%` | **`-8.48%`** | `-10.23%` | `35.0%` |
| `tiered_work_k3` | **`2.069`** | **`2.012`** | `1.643` | `1.604` | `+5.32%` | **`-7.69%`** | `-9.41%` | `33.1%` |
| `agentic_heavy` | **`2.099`** | **`2.045`** | `1.618` | `1.595` | `+5.75%` | `-8.24%` | **`-10.50%`** | `36.5%` |

---

## P2 (Optional Orthogonal Codebook): `CPTC (cptc-e2m5-q6-l16)` at `K=2..5`

![CPTC Orthogonal Edge](charts/nano-04-cptc-orthogonal-edge.png)

- **104 real Nano matrices (`96` MXFP4 routed across `L03/L20/L37` + `8` BF16 dense/shared/attn):** `cptc-e2m5-q6-l16` vs `mul1` wins **`100%`** at **`K=2` (`+1.96%` / `+1.94%`)**, **`K=3` (`+3.26%` / `+3.29%`)**, **`K=4` (`+4.86%` / `+4.76%`)**, and **`K=5` (`+4.86%` / `+4.74%`)**, retaining **`~99–100%`** after Scale-Only Refit (`K=2..4`).
- **Skip `K=6`:** `E2M5 Q=6` caps at `127` levels vs `mul1`'s `913`, dropping to **`-6.53%` (`5.8%` win)**.
- **Stacks orthogonally with P0:** After dead-pair zeroing (`T2`, `2.0/2.0`), CPTC keeps **`+1.76%` (`32/32`) pre / `+1.70%` (`32/32`) ref on `w1_live`**, **`+1.77%` (`29/32`) on `w2_only`**, **`+1.47%` / `+1.45%` on `full`**, and **`+1.74%` / `+1.93%` (`25/32`) on `latent_up`**.

---

## Track 5 · V7 Multi-Layer PTQ Ablations (`L03`, `L20`, `L37`, `n = 72`)

![V7 Multi-Layer PTQ Ablations](charts/nano-05-v7-multilayer-ablations.png)

Tested BVT3-inspired codec-agnostic levers inside stock `exllamav3` `mul1` across `72` stratified real experts (`24` each on `L03`, `L20`, `L37`, `160` fit / `80` val seqs @ `1,024` tok, disjoint `split_group`, **post-P0 baseline everywhere**; `max_w1_svh_dead = 0.0`, `max_w2_suh_dead = 0.0`, `0` non-finite).

| Lever | Verdict | Measured Result (`n = 72`, held-out `val`) |
|---|---|---|
| **Single-scalar `β_e` gain folding** *(BVT3 Trick 3)* | **STRONG WIN (beats ALS refit)** | Folded into FP16 `w2.svh` (zero kernel ops), **`β_e` beats full `suh`/`svh` ALS `refit_scales` on `62–69/72` experts** (`+0.12 to +0.43 dB` `full`, `+0.08 to +0.31 dB` `latent_up` across `1.5–2.5 bpw`). Stock linear `w1` ALS refit hurts nonlinear `clamped_relu2` `h_act` on `L20` (`-0.18 dB`) and `L37` (`-0.36 dB`). (`β_e ≈ 1.11` @ `K1=1.5`, `1.054` @ `K1=2.0`, `1.030` @ `K1=2.5`.) |
| **Unlock `w1 > w2` (`0.5`-bit gap)** *(BVT3 Trick 1)* | **WIN** | Exact iso-byte `(2.0, 1.5)` beats `(1.5, 2.0)` by **`+0.616 dB` ref (`70/72`) / `+0.311 dB` `β_e` (`60/72`)** (`L20 +0.330`, `L37 +0.360 dB` latent); `(2.5, 2.0)` beats `(2.0, 2.5)` by **`+0.571 dB` ref (`65/72`)**. **Avoid 1.0-bit gaps:** `(2.5, 1.5)` loses `-0.690 dB` (`2/72`) vs `(2.0, 2.0)`. Empirical MCKP fit: **`w2/w1 = 0.744` (`β = 2.06`, `logR² = 0.9988`)** full / **`0.910`** latent (`L03` latent still prefers `1.36`). Unlocking `w1 > w2` cuts `1.66 bpw` MCKP cost `-0.764%` (`wynnd-v6 k=0`, `3,619` `w1>w2`) and `-0.605%` (`tiered-work k=0`). |
| **`w1 apply_out_scales=False`** | **CONDITIONAL WIN (`L03` only)** | **`L03`:** **`+0.356 to +0.558 dB` ref (`22–24/24`)**. **`L20`:** `-0.035 to -0.064 dB` (`1–6/24`). **`L37`:** **`-0.088 to -0.164 dB` (`2–4/24`, `h_act -0.32 dB`)**. Keep `w2` at stock `auto`. |
| **`H_mid(Â)` sequential `W2` compensation** *(BVT3 Trick 2)* | **NEUTRAL / LOSE** | `H_hat_only` is neutral (`±0.004 dB`). Zero-centered ridge LS `H_hat_comp` is a **SEVERE LOSE (`-1.95 to -3.69 dB`, `0–4/72`, `-4.4 to -6.2 dB` on `fit < 1k`)** from zero-shrinking unfired `W2` rows. Even residual-centered `H_hat_comp_res` loses on `L20`/`L37` and globally after `β_e`/`ref` (`-0.08 to -0.37 dB`). |

### Recommended Nano V7 PTQ Recipe
1. **Apply P0 (`T2_zero_w1_lock_suh`)**: zero dead-paired `w1` rows using `data/dead_neuron_audit.npz`, lock `w1.svh[dead] = 0` & `w2.suh[dead] = 0` (keep masked frozen in Stage 3 AdamW).
2. **Replace blind ALS `refit_scales` with closed-form `β_e` gain folding** into FP16 `w2.svh`.
3. **Gate `w1 apply_out_scales=False` to `L03` only** (keep stock `auto` on `L20`/`L37` and all `w2`).
4. **Drop `--w1-le-w2` in MCKP** (use depth-aware `(w1_sens, w2_sens)` allowing `0.5`-bit `w1 > w2` pairs; skip `1.0`-bit gaps like `(2.5, 1.5)`).
5. **Keep clean `H2` (skip `H_hat_comp`)**.

---

## Repository Contents
- `data/dead_neuron_audit.npz` — compressed `(28, 512, 4096)` bool `dead_w2_mask` + per-expert counts & Frobenius² stats (pure numeric arrays from public HF teacher weights).
- `data/dead_neuron_audit_summary.json`, `data/dead_pair_summary.json`, `data/allocation_comparison.json`, `data/cptc_probe_summary.json`, `data/v7_ablations_summary.json` — sanitized aggregate outputs.
- `charts/` — 5 dark-mode summary charts regenerated from `data/` via `python scripts/make_charts.py`.
- `scripts/` — `nano_arch.py`, `allocate_nano_mckp.py`, `profile_nano_routes.py`, `audit_dead_pairs.py`, `capture_l03_activations.py`, `ablate_mul1.py`, `stream_nano_routing.py`, `compare_allocations.py`, `capture_multilayer_activations.py`, `run_v7_ablations.py`, `solve_empirical_mckp.py`, `make_charts.py`.

## Caveats
- Dead-pair PTQ ablation ran on **`L03`** (highest dead-pair density, `18.1%`). Layers `L23–L37` have median `0.0` dead pairs, so layer-average gains shrink late while extreme outliers (e.g., `L20 e497 = 2,699`, `L22 e270 = 2,110`) still recover heavily.
- MCKP comparisons report analytic rate-distortion proxy costs (`beta=2.0`, `w1_sens=1.0`, `w2_sens=1.25`), not end-to-end QAD KL. Verify P0 + `apply_out_scales=False` inside Stage 2/3.
- Live routing used `471,183` Tekken-formatted calibration tokens across 90 domains (`38` keep, `52` contrast) with exact teacher `NORMALIZED_SIGMOID` + score-space load-balancing bias math.
