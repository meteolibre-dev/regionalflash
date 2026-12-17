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

## 5. Roadmap: RegionalFlash `v7` (Local-Window Single-Pass `flex_attention` + Clean-Anchored DRFM AR)

Building directly on `v5.1` (`main`) and porting the architecture + training breakthroughs proven on **`flashnet_v2` (`ai4vigil v2.1` & `v2.2`)**, **`v7`** targets **zero-tiling full-Europe single-pass inference (`~35–40%` faster, zero seams/overlap blur)** and **dramatically stronger multi-step autoregressive convective/precipitation retention** without sacrificing `v5.1`'s Rectified Flow sharpness.

### 5.1 Keep from `v5.1` (Proven Foundations)
* **`RegionalFlashJiT3D` `180M` backbone** on the quasi-equal-area `5.5 km` CERRA LCC grid: `8-head floored AtmosphericPatchEmbed`, `3D Axial RoPE`, `RMSNorm`, `SwiGLU`, `QK-Norm`, `ConvGRUMetarHead` (detached → soft-joint `0.15`), `Norm v4` 3h-tendency scaling + METAR `[-10, 10]` clamp, `2D TOA Solar` (`3` ch), `ESA WorldCover` (`7` ch).
* **JiT x-Prediction Rectified Flow + Heun ODE:** `--time-sampler uniform` + `--pure-noise-t-prob 0.08`, pure pixel MSE (`v`-loss) on smooth CERRA & sparse OPERA Radar, and ortho-FFT `fv-loss` on broadband SatWeave only.

### 5.2 Native Local-Window Full-Domain Single-Pass Inference (`flex_attention`)
Eliminate overlapping multi-diffusion tile averaging (`sample_tiled_europe`) entirely:
* **2D Spatial Macro-Block Layout + Analytic `BlockMask`:** Permute spatial tokens into `bh × bw` macro-blocks aligned to exact `128`-token `flex_attention` tiles, and construct `BlockMask.from_kv_blocks` analytically in `O((Q/128)(KV/128))` (~0.4s on CPU, ~20 MB — avoiding dense `N²` mask OOM).
* **Train–Inference Match:** Train natively on `256²` / `512²` patches with the **exact same Chebyshev local self-attention radius** (e.g., `r_dec = 8` → `17×17` patches per layer, `~98–99%` attention sparsity, `>1,000 km` effective receptive field across 12 layers) used in full-Europe (`1069 × 1069`, padded to macro-block multiple) single-pass inference.
* **Key Systems & Physics Details Validated in `flashnet_v2`:**
  * Use integer grid/milli-degree indices inside `mask_mod` closures (required for `torch.compile(flex_attention)` without `SymFloat` errors).
  * Use zero-copy block-grouped `AdaLN` (`~15%` VRAM savings) and **spatially varying per-macro-block solar `AdaLN`** for seamless east–west diurnal timing across Europe.
  * Apply on-manifold off-coverage zeroing inside every ODE step to prevent off-radar noise bleed into satellite/atmospheric channels.
* **Proven Payoff (`flashnet_v2` v2.1):** **37% faster** full-Europe 6h rollout (`8m 20s` vs `13m 07s` tiled on `1792 × 2560`, `25.3 GB` VRAM), zero tile seams, zero overlap blur, and lower validation loss (`0.2788` vs `0.2800`).

### 5.3 Stage 5 Autoregressive Fine-Tuning: Clean-Anchored DRFM (`diff_flow`)
Fix multi-step precipitation/storm dissipation and rollout drift while preserving single-step sharpness:
* **Differentiable Rollout Flow Matching (`diff_flow`):**
  * Unroll `K = 3–4` consecutive 3h steps (`+9h → +12h`) in a single differentiable forward pass using gradient checkpointing (`torch.utils.checkpoint(..., use_reentrant=False)`).
  * Sample intermediate steps `0..K-2` in the high-noise regime `t_s ~ U(0.5, 1.0)` (keeping 1-step `x_0` predictions sharp without ground-truth leakage) and feed predictions forward via on-manifold `project_ar_feedback`; sample the final step `K - 1` across the full flow-time regime `t ∈ (0.005, 1.0]` (`8%` at `t = 1.0`).
  * Gradients backpropagate directly through AR transitions (~3× faster per epoch than ODE-unrolled `flow_rollout`, with zero coarse-Euler discretization mismatch).
* **Critical Recipe Ingredients Proven in `flashnet_v2` v2.2:**
  1. **50% Clean-Context Full-`t` Anchor (`--clean-anchor-weight 0.5`):** Mix a step-0 clean-context Rectified Flow loss across the full `t ∈ (0.005, 1.0]` range (`50%` clean / `50%` DRFM AR). Without this anchor, small `t < 0.5` (which carries `10×` `w_t` weight) trains exclusively on predicted contexts and degrades single-step accuracy.
  2. **Explicit Checkpoint Arguments (No Loop Closures!):** Pass every per-step tensor (`t_s`, masks, solar, coords) explicitly into `checkpoint(...)` — never capture loop variables in a Python closure, or backward recomputation will silently corrupt steps `0..K-2` with step `K-1`'s `t` and solar/masks. Enforce `use_checkpoint=True` vs `False` gradient equivalence in unit tests.
  3. **Gentle Continuation Schedule:** Warm-start from converged Stage 4 EMA weights with gentle cosine LR (`1e-5 → 2e-6 → 3e-7`), slow EMA (`0.9985 → 0.999`), and `fv_lambda` continuation (`0.25 → 0.12`).
* **Verified Benchmark Proof (`flashnet_v2` / `ai4vigil v2.2`, 65 cumulative DRFM epochs on unseen 2026-08-16 6h pan-European severe storm):**
  * **99.2% precipitation volume conservation at `+6h`** after 18 AR steps (`2.35 / 2.37 dBZ` vs `1.21 / 2.37` pre-AR `v2.1`).
  * **`+6h` Radar `CSI20` `+32%`** (`0.117 → 0.154`), **`+6h CSI35` `10×`** (`0.003 → 0.030`), and **`+3h` Lightning `LI_F1` `+95%`** (`0.055 → 0.107`, staying alive at `+6h` `0.034` vs `0.000`).
  * Recovered 100% of single-step `+20m` (`0.659`) and `+40m` (`0.521`) radar `CSI20` while outperforming production `ai4vigil v1` at `+3h` by `+35% CSI10`, `+20% CSI20`, `+42% CSI35`, and `2.04×` precipitation volume.

### 5.4 Medium-Range Extensions Carried Into `v7`
* **Two-Frame Historical Context `(t-3h, t) → t+3h`:** Feed two consecutive past states into the 3D RoPE transformer so the model directly observes optical-flow motion and surface pressure tendency (`dp/dt`).
* **Global Lateral Boundary Conditions (LBCs):** Add coarse global boundary/guidance conditioning (from open-weights IFS / AIFS / WeatherNext 2) to extend pan-European `5.5 km` skill from `36–48h` to **5+ days**, and replace bounded `[-1, 1]` `(lat, lon)` static channels with periodic `sin/cos(lat, lon)` features.
