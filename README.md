# RegionalFlash

**5.5 km** pan-European regional AI weather forecasting dataset and **2-frame JiT-3D DiT (x-prediction Rectified Flow)** pipeline fusing **CERRA 3D Reanalysis (`t`) + Google SatWeave (`t+2h`) + EUMETNET OPERA Radar (`t+2h`) + European METAR Airports (`t+2h`) + ESA WorldCover 2021 (`landcover_5km.zarr`)**.

- **Hugging Face Model:** [`meteolibre-dev/regionalflash`](https://huggingface.co/meteolibre-dev/regionalflash)
- **Hugging Face Dataset:** [`meteolibre-dev/regionalflash`](https://huggingface.co/datasets/meteolibre-dev/regionalflash)

---

## Sample Forecast: 24h Pan-European Épisode Cévenol (`1069 × 1069`)

Autoregressive 24-hour multi-diffusion rollout (`2022-03-12 18:00 → 03-13 18:00 UTC`, unseen validation event) from the **`v2-256`** (`175.78M`) checkpoint using overlapping `256 × 256` tiles (`stride=192`, 20-step ODE, 1 ensemble member — **53 seconds** for all of Europe on 1× H200):

![RegionalFlash 24h Pan-European Rollout](assets/cevenol_full_europe_256.jpg)

### Cévennes / Southern France Zoom
At the `+18h` peak of the event (`2022-03-13 12:00 UTC`), the model achieves **`CSI20 = 0.77`** and **`50.6 dBZ`** peak reflectivity (vs `52.4 dBZ` observed) with seamless tile boundaries across both OPERA Radar and SatWeave IR `11.2μm`:

![RegionalFlash 24h Cévennes Zoom](assets/cevenol_zoom_256.jpg)

---

## 1. Architecture (`RegionalFlashJiT3D`)
* **Core DiT Trunk (`regionalflash/model.py`):** `180.37M` params (`dim=1024, depth=12, heads=16, patch=(1, 8, 8)`), physics-structured `AtmosphericPatchEmbed` (3D vertical `Conv3d` + FiLM & **8-head floored vertical attention pooling** across 10 pressure levels), input-only ESA WorldCover `LandCoverEmbed` (`7` ch) + **2D TOA Solar Insolation** (`3` ch), `RMSNorm`, `SwiGLU`, `QK-Norm`, `3D Axial RoPE`, canonical **Low-rank AdaLN-Zero**, and **full bidirectional FlashAttention** across `T = 2` frames (frame 0 known context, frame 1 noisy target).
* **Dual Output Heads:**
  * `head_grid` (`69` ch): dense `CERRA(57)` + `SatWeave(11)` + `OPERA Radar dbzh(1)`
  * `head_metar` (`6` ch): dedicated 2D **`ConvGRUMetarHead`** airport head (`tmpc, dwpc, mslp_anom_hpa, u10, v10, p01m`) with configurable `metar_trunk_grad_scale` (detached in Stages 1–3, soft-joint `0.15` in Stage 4)
* **JiT x-Prediction Rectified Flow (`regionalflash/flow.py`):**
  * Linear flow `x_t = (1 - t) x_0 + t eps`, stratified 32-bin uniform `t in [0.005, 1.0]` + `8%` exact `t = 1.0` pure-noise forecasting batches, clamped `1 / (t + 0.01)^2` x-loss weighting
  * **Norm `v4` 3h-tendency residual targets** (`delta / delta_std_3h`) on CERRA + slow METAR vars (`tmpc, dwpc, mslp_anom_hpa`, clamped to `[-10, 10]`); absolute targets on Sat/Radar/wind/precip
  * **Modality-matched loss:** pure pixel MSE (`v`-loss) on smooth CERRA & sparse OPERA Radar + scheduled **Ortho-FFT Focal Log-Frequency Loss (`fv-loss`)** on broadband SatWeave
  * Full-Europe overlapping **Tiled Diffusion** sampler (`sample_tiled_europe`) with 2nd-order **Heun-11** ODE integration, raised-cosine blending, and on-manifold sensor forcing at every denoising step.

---

## 2. Quickstart: Train Directly from Hugging Face

```bash
uv sync --extra train

# Train on a GPU machine (auto-downloads selected half-year periods + radar + METAR + static from HF)
uv run python -m regionalflash.train \
  --hf-download \
  --hf-periods 2018_H1 2018_H2 2019_H1 2019_H2 2020_H1 2020_H2 2021_H1 2021_H2 2022_H1 \
  --data-dir data/hf_cache \
  --air-attn-heads 8 \
  --norm-version v4 \
  --sat-loss-weight 1.0 \
  --fv-lambda-start 0.85 --fv-lambda-end 0.15 \
  --fv-cerra-scale 0.0 --fv-radar-scale 0.0 \
  --time-sampler uniform --pure-noise-t-prob 0.08 \
  --epochs 180 --batch-size 64 --train-samples-per-epoch 32768 \
  --compile \
  --out-dir runs/jit3d_v51
```

---

## 3. Experimental Findings & Lessons Learned (`v1 → v5.1`)

Below is a summary of the main architectural, normalization, objective, and training lessons validated across our multi-year (`2014–2022`) training campaigns and unseen full-Europe (`1069 × 1069`) Épisode Cévenol 24h/48h rollouts.

### 3.1 Progressive Resolution (`128² → 256² → 512²`) Improves Long-Horizon Skill
* **Why it works:** Pretraining at `128 × 128` (`~704 km` FOV) rapidly teaches local 3h atmospheric physics, clouds, and precipitation at `~8.3 min/ep`. Scaling progressively to `256 × 256` (`~1,408 km`) and **`512 × 512` (`~2,816 km`)** gives full bidirectional self-attention a synoptic-scale receptive field and slashes the number of tile seams across Europe (`1069 × 1069`), directly boosting **+24h to +48h** rollout coherence.
* **Measured gains (`v4`, Heun-11 on unseen Cévenol 48h):**
  * `256²` (`best`) → `512²` (`ep30` detached): **24h `Z500`** `2.44 → 2.28 dam`, **48h `Z500`** `5.72 → 5.40 dam`, **48h `W10`** `4.45 → 4.33 m/s`, **24h/48h `IR11`** `8.66 → 8.25°C` / `10.24 → 10.02°C`, **Cévennes `CSI20`** `0.54 → 0.56–0.57`.
* **Best practices:**
  * Always warm-start the next resolution stage from the previous stage's cosine-decayed **`last.pt` EMA checkpoint** (single-epoch `best.pt` can reflect low-METAR-noise validation variance rather than best rollout skill).
  * Scale sparse METAR station-count loss by patch area `(H × W) / 128²` so modality loss balance stays invariant across `128 / 256 / 512`.

### 3.2 CERRA Vertical Attention Preprocessing: Single-Head Collapse vs 8-Head Floored Pooling
* **Failure mode (`v2–v4`):** `AtmosphericPatchEmbed` originally collapsed the 10 CERRA pressure levels (`1000 → 100 hPa`) with a **single-head scalar softmax** (`air_attn_score`). Weight probes revealed that even healthy `v4` collapsed ~5 of 10 pressure levels, and when early upper-air gradients were weak (e.g. early CERRA `f-loss`), `200 hPa` collapsed to `0.0000` weight and `250 hPa` to `0.0047` (`4.9×` worse `v_250` error). Resetting `air_attn_score` mid-training did *not* fix it — downstream layers immediately drove `200 hPa` back to `0.000` within 2 epochs.
* **Solution (`v5 / v5.1`):** Replace single-head pooling with **8-head vertical attention pooling (`air_attn_heads = 8`, `8 × 64-d`) + a hard probability floor `0.25 / L + 0.75 · softmax(...)`** (`≥ 0.025` weight per level; only `+3.6K` params, zero extra VRAM).
* **Result:** All 8 heads self-organize cleanly across physical layers (`1000`, `925/850`, `500`, `400`, `200`, `100 hPa`), zero pressure levels can ever go blind, and **50-channel upper-air CERRA MSE drops by `-40%` to `-46%`** compared to `v4`.

### 3.3 Normalization (`Norm v4`), Tendency Scaling & Diurnal/Terrain Conditioning
* **3-hour Tendency Normalization (`delta / delta_std_3h`):** Standardizing CERRA and slow METAR residuals by their empirical 3h tendency std places every channel at unit target variance (`SNR = 1` at `t = 0.5`), preventing slow-evolving synoptic variables from being drowned out by noisy boundary-layer fields.
* **METAR Outlier Clamping (`clamp(-10, 10)`):** Raw airport METAR reports occasionally contain sensor spikes that drove normalized residual METAR loss above `0.7`; clamping standardized METAR residuals to `[-10, 10]` immediately stabilized training and improved station accuracy.
* **2D TOA Solar Insolation (`3` ch) + ESA WorldCover (`7` ch):** Providing pixel-wise top-of-atmosphere solar geometry across `t → t+3h` eliminates east–west diurnal timing bias across Europe's wide longitude range; static landcover sharpens coastal/urban/orographic `T2m` gradients.
* **Surface `t2m` weighting (`--t2m-loss-weight 2.5` in Stages 2–4):** Under uniform 57-channel CERRA weighting, `t2m` receives only `1/57 = 1.75%` of the CERRA loss. Gently upweighting `t2m` in fine-tuning stages narrows surface temperature error without degrading upper-air skill.

### 3.4 Sparse METAR Head: `ConvGRU` + Detached-to-Soft-Joint Schedule
* **Why detach first:** Backpropagating sparse airport station losses (`~1,200` pixels out of `1.14M`) directly into the DiT trunk from scratch injects high-variance spatial gradients.
* **Two-phase recipe:**
  1. **Stages 1–3 (`metar_trunk_grad_scale = 0.0`):** Train the 2-layer `ConvGRUMetarHead` on detached trunk features with `15%` METAR context station dropout (teaches interpolation to unseen locations).
  2. **Stage 4 (`metar_trunk_grad_scale = 0.15`, 12 ep at `512²`):** Softly unfreeze trunk gradients from METAR. Consistently cuts METAR MAE (`v3`: `1.65 → 1.61°C`; `v4`: `1.84 → 1.79°C` 24h) and even improves 48h `CERRA57` (`0.674 → 0.659`) and `W10` (`4.19 → 4.08 m/s`) in `v3`.

### 3.5 Spectral Loss (`fv-loss`, arXiv:2609.02748): One Loss Does NOT Fit Every Modality
Pure pixel MSE (`v`-loss) suffers from a $1/f^2$ spectral bias that produces grainy / "cotton-ball" satellite cloud forecasts missing crisp cirrus filaments. Adding a pixel-space UNet refiner on a frozen trunk (`v4-satrad-unet`) failed to fix this (`IR11`: `8.25 → 8.22°C`) because `w_t = (1/(t+0.01)^2).clamp(0.9, 10)` put `~65%` of weight on `t < 0.31`, turning the refiner into a local clean-end denoiser rather than a generative structure builder.

Training from scratch with **Focal Log-Frequency Loss (`fv-loss`)** fixed satellite cloud texture — **but only after solving three critical domain pitfalls:**

| Pitfall Discovered | Symptom | Fix (`v5.1`) |
| :--- | :--- | :--- |
| **Per-channel FFT normalization `dim=(-2,-1)`** | With `log1p(10·e)`, already-converged channels stole `~7×` more gradient from unconverged channels ("rich-get-richer" inversion). | Normalize focal weights **jointly across `dim=(-3,-2,-1)`** with unitary `rfft2(..., norm="ortho")` on `(pred - target) * mask` (zero FOV leakage, resolution-invariant, zero wall-clock overhead). |
| **Applying `fv-loss` to smooth CERRA** | Upper-air fields (`100–200 hPa`) have `96–98%` energy at low frequencies; `log1p` crushes their gradients to `~0.25×` and slows convergence `~3×`. | **`--fv-cerra-scale 0.0`** — keep CERRA on 100% pure pixel MSE (`v`-loss). |
| **Applying `fv-loss` to sparse OPERA Radar** | `log1p(10·e)` is sub-linear (L1/median-like). On **95%-zero** heavy-tailed radar, it shrinks predictions toward **`0 dBZ`** — cutting predicted mean dBZ to `61%` of GT, halving `>25 dBZ` area (`0.41% → 0.20%`), and collapsing Cévennes `CSI35` (`0.20 → 0.04`) *despite* lower MSE! | **`--fv-radar-scale 0.0`** — keep OPERA Radar on 100% pure pixel MSE (preserves conditional mean & convective cores: `92–95%` of GT mean dBZ), and apply **`fv-loss` to SatWeave only**. |

### 3.6 Flow-Time Sampling in Weather Forecasting: The `t = 1.0` Synoptic-Leakage Cliff
* **The paradox (old `v5`):** Adopting ImageNet/SD3-style **`logit_normal`** time sampling (`uni_mix = 0.20`, `t ≤ 0.995`) cut single-step `val_cerra` by **`-40%`** (`0.33×–0.92×` of `v4` for all `t ≤ 0.96`), **yet worsened full-Europe Heun-11 rollout `CERRA57` by `+24%` (`0.519` vs `0.420`) and `W10` by `+28%` (`3.34` vs `2.62 m/s`)**.
* **Root cause:** Unlike natural images, smooth synoptic fields (`z_300..z_1000`, `msl`, `sp` — all 11 worst channels in the rollout) have `~100 px` spatial correlation length. Spatial averaging of `x_t = (1-t)x_0 + t·eps` leaks `x_0` **all the way up to `t = 0.98`**. `logit_normal` spent `~80%` of training in `t ∈ [0.20, 0.85]` (creating an ultra-strong denoiser) while starving `t ∈ [0.96, 1.00]` by `5–6×` and extrapolating `t = 1.00` (`1.93×` worse MSE on the very first ODE step, locking the trajectory onto a noisy synoptic state).
* **Fix (`v5.1`):**
  1. Use **`--time-sampler uniform`** on **`[0.005, 1.0]`** (remove the `0.995` upper clamp) + **`--pure-noise-t-prob 0.08`** (`8%` exact `t = 1.0` pure-forecasting batches every epoch, forcing true advection/dynamics from `frame0`).
  2. Log **physical ODE `C57 RMSE` and `Rad` mean dBZ (`pred / GT`)** every validation epoch alongside `T2m` and `IR11` — never trust single-step denoising loss alone.
* **Verified impact (`v5.1`):** Eliminated the `t = 1.0` cliff completely — Stage 1 finished at `VAL cerra = 0.1289` (`-43%` vs `v4`), `ODE CERRA T2m = 0.63°C`, `ODE METAR = 1.27°C`, `ODE IR11 = 5.02°C`, and `ODE Rad = 91%` of GT. On the unseen full-Europe 24h Cévenol rollout at only Stage 2 Ep 09 (`256²`), `v5.1` achieved an all-time-best **`IR11 = 7.84°C`** (beating `v4` `512²` final `8.25°C` and `v3` `512²` final `8.01°C`), **`Z500 = 1.97 dam`** (`-19%` vs `v4` `256²`), **`MSL = 1.76 hPa`** (`-20%`), and **`+18h` peak Cévennes Radar `CSI20 = 0.91`** (`0–24h Cév CSI20/35 = 0.55/0.18`).

### 3.7 ODE Samplers, Tiled Inference & Systems Throughput
* **Heun-11 (`t_power = 1.0`, 21 NFEs):** Consistently sharper convective peaks (`CSI35: 0.07 → 0.10–0.20`) than `Euler-20` at comparable runtime (`~98s` per 24h pan-European rollout at `256²` tiles).
* **No-LBC Regional Horizon:** Verified on the Dec 7, 2026 German *Dunkelflaute* low-wind benchmark against ICON-EU/IFS/AIFS: without lateral boundary conditions (LBCs), interior European skill is competitive out to ~24–36h, after which boundary inflow errors progressively enter the domain.
* **Training I/O & Stability:**
  * `--shard-reuse` (`8 / 16 / 32` across `128 / 256 / 512`) reuses 16-step Zarr temporal chunks in RAM for a **`6–10×`** DataLoader speedup.
  * Disabling Linux Transparent Huge Pages (`PR_SET_THP_DISABLE`) eliminates multi-minute kernel `compact_stall` pauses when OS page cache coexists with large DataLoader workers.
  * Auto-offsetting the training crop RNG seed by `(img_size, start_epoch)` prevents replaying identical crops across stages and resumes.

---

## 4. `v6` Experiment Post-Mortem: 1-Step FGN + Fair CRPS (`v6-fgn` — Did Not Work)

On branch `v6-fgn`, we attempted to replace `v5.1`'s Rectified Flow ODE with a 1-step **Functional Generative Network (FGN)** trained with **Fair CRPS** (inspired by WeatherNext 2, `arXiv:2506.10772`) — including `v6.1-fgn` with pure global 32-d `AdaLN`, `GridConvRefiner`, and spatial-gradient Fair CRPS.

* **Outcome:** **Did not work / did not match `v5.1`.** Moving away from iterative JiT x-prediction Rectified Flow degraded fine-scale convective structure, satellite realism, and autoregressive rollout stability compared to `v5.1` (`main`).
* **Conclusion:** Keep `v5.1`'s proven **JiT x-prediction Rectified Flow + Heun ODE + modality-matched `fv-loss`** backbone on `main`, and build the next generation (**`v7`**) around the native **Local-Window Single-Pass `flex_attention`** and **Clean-Anchored DRFM AR** breakthroughs validated on `flashnet_v2` (`ai4vigil v2.1` & `v2.2`).

---

## 5. RegionalFlash `v7` (`v7-flex-miniwx`: Local-Window `flex_attention` + Clean-Anchored DRFM + `miniwx` Upgrades)

Implemented on branch `v7-flex-miniwx` atop `v5.1` (`main`), combining `flashnet_v2`'s (`ai4vigil v2.1` & `v2.2`) native local-window single-pass inference & Clean-Anchored DRFM AR with the highest-ROI optimization and architectural upgrades from [`NVlabs/miniwx`](https://github.com/NVlabs/miniwx):

### 5.1 What's New in `v7`
* **Native Local-Window Single-Pass `flex_attention` ([`regionalflash/local_domain.py`](regionalflash/local_domain.py)):**
  * 2D spatial macro-block token layout (`bh=8, bw=8, T=2` → exact `128`-token `BlockMask` tiles) + analytic `O((Q/128)(KV/128))` `BlockMask.from_kv_blocks` builder (pure-integer `mask_mod`, `>97%` sparsity on full `1088 × 1088` Europe).
  * Zero-weight-surgery `LocalDomainRegionalFlash` wrapper with zero-copy block-grouped `AdaLN`, spatially varying per-macro-block solar `AdaLN`, and zero-tiling `sample_full_europe_local` single-pass ODE sampler (`1069 × 1069` auto-padded to `1088 × 1088`, cropped back cleanly).
* **Optimization & LR Schedule ([`regionalflash/optim.py`](regionalflash/optim.py)):**
  * **`NorMuon`** on 2D DiT trunk weights (`blocks.*.weight`) with logical splits (`attn.qkv`, `mlp.w12`, `adaln.up`), Polar Express orthogonalization, row/col variance reduction (`muon_beta2=0.95`), cautious weight decay, spectral-norm LR scaling, and `AdamW` on non-trunk modules (uses `dion.NorMuon` on CUDA when installed, with exact pure-PyTorch fallback).
  * **Orthogonal DiT trunk initialization** (`--init-style orthogonal`) per logical split + **Warmup–Stable–Decay (WSD) `1 - sqrt` cooldown** (`--lr-schedule wsd --lr-decay-frac 0.4`).
* **Attention, Decoder & Past-Tendency Upgrades ([`regionalflash/model.py`](regionalflash/model.py)):**
  * **XSA** (self-value projection removal, `arXiv:2603.09078`), learnable per-head **`q_gain`** (init `1.5`), **fused `SwiGLU` `w12`**, and **FP32 final output projections** (`head_grid`, `head_metar`).
  * **Zero-initialized `PastTendencyEmbed`** feeding `(x_t - x_{t-3h}) / delta_std_3h` (`69` ch: CERRA + masked SatWeave/Radar diffs) at zero extra DiT token cost (`T = 2`), updated dynamically across AR steps.
* **`miniwx` Pressure-Level + Upper-Air Wind CERRA Loss Weights ([`regionalflash/train.py`](regionalflash/train.py)):**
  * `--cerra-weight-mode miniwx`: `max((p / 1000)^0.5, 0.2)` vertical weighting + **`2×` upper-air `u`/`v` winds** (`~91%` upper-air / `~9%` surface share, mean-normalized to `1.0`).
* **Stage 5 Clean-Anchored DRFM AR Fine-Tuning ([`regionalflash/train_ar.py`](regionalflash/train_ar.py)):**
  * `diff_flow` (`--diff-t-min 0.5`, `--clean-anchor-weight 0.5`, `--fv-lambda-start 0.25 --fv-lambda-end 0.12`, `--pure-noise-t-prob 0.08`) with explicit non-closure gradient checkpointing, live `past_tendency` rollout feedback, and native `LocalDomainRegionalFlash` support.

### 5.2 Quickstart (`v7`)
```bash
# Stage 1 (128² -> 256² -> 512² progressive training with NorMuon + WSD + local flex_attention)
uv run python -m regionalflash.train \
  --data-dir data/hf_cache \
  --embed-dim 1024 --depth 12 --num-heads 16 --air-attn-heads 8 \
  --local-window --window-radius 8 \
  --xsa --q-gain --fused-swiglu --fp32-head --past-tendency --init-style orthogonal \
  --optimizer normuon --lr 3e-4 --muon-lr 5e-3 --muon-wd 0.10 --lr-schedule wsd --lr-decay-frac 0.4 \
  --cerra-weight-mode miniwx --upper-wind-weight 2.0 \
  --fv-lambda-start 0.85 --fv-lambda-end 0.15 --pure-noise-t-prob 0.08 \
  --epochs 180 --batch-size 64 --compile --out-dir runs/jit3d_v7_s1

# Stage 5 Clean-Anchored DRFM AR fine-tuning (K=3 -> +9h, 50% clean full-t anchor)
uv run python -m regionalflash.train_ar \
  --init-from runs/jit3d_v7_s4/last.pt --ar-mode diff_flow --max-steps 3 \
  --diff-t-min 0.5 --clean-anchor-weight 0.5 \
  --fv-lambda-start 0.25 --fv-lambda-end 0.12 --lr 1e-5 --min-lr 1e-6 \
  --batch-size 8 --grad-accum 4 --epochs 20 --out-dir runs/jit3d_v7_s5_drfm

# Single-pass pan-European Cévenol verification (auto-uses sample_full_europe_local)
uv run python -m regionalflash.eval_cevenol --ckpt runs/jit3d_v7_s5_drfm/best.pt --solver heun --ode-steps 11
```

### 5.3 Future Medium-Range Extension
* **Global Lateral Boundary Conditions (LBCs):** Add coarse global boundary/guidance conditioning (from open-weights IFS / AIFS / WeatherNext 2) to extend pan-European `5.5 km` skill from `36–48h` to **5+ days**.
