#!/usr/bin/env bash
# ==============================================================================
# RegionalFlash v7 Tuned 5-Stage Training Pipeline (RTX PRO 6000 Blackwell, ~30.5h)
#
# Architecture & Optimization (`v7-flex-miniwx`):
#   - 183.68M RegionalFlashJiT3D (dim=1024, depth=12, heads=16, air_attn_heads=8)
#   - Native local-window flex_attention (r=8 -> 17x17 patches = 748 km/layer)
#   - miniwx upgrades: NorMuon (dion/Triton) + Orthogonal Init + WSD (1-sqrt) LR,
#     XSA + q_gain + fused SwiGLU + FP32 heads + zero-init PastTendencyEmbed (69 ch),
#     and sqrt(p/1000) + 2x upper-air wind CERRA loss weights
#   - SatWeave-only fv-loss + uniform t + 8% pure-noise t=1.0 + Norm v4 + Solar2D
#
# Stages (resumable via .done markers + automatic last.pt resume):
#   Stage 1 (128x128 from scratch):       130 ep x 32,768 (B=64)         ~14.1h
#   Stage 2 (256x256 progressive):         20 ep x 16,384 (B=16)          ~4.3h
#   Stage 3 (512x512 high-res detached):   20 ep x  4,096 (B=4 x accum2)  ~4.4h
#   Stage 4 (512x512 joint METAR s=0.15):  10 ep x  4,096 (B=4 x accum2)  ~2.2h
#   Stage 5 (256x256 Clean-Anchored DRFM): 25 ep x  4,096 (K=3, B=8x4)    ~5.5h
#   + 48h Heun-11 Single-Pass Pan-European Cévenol Eval after S3, S4 & S5
#
# Usage:
#   # Full 8-year training (needs ~3.2 TB disk):
#   HF_DOWNLOAD=1 bash scripts/run_v7_pipeline.sh
#
#   # Subset test on smaller disk (e.g. 512 GB disk, 2 periods):
#   HF_DOWNLOAD=1 HF_PERIODS="2021_H2 2022_H1" S1_EPOCHS=20 S2_EPOCHS=5 S3_EPOCHS=5 S4_EPOCHS=3 S5_EPOCHS=5 \
#     bash scripts/run_v7_pipeline.sh
# ==============================================================================
set -euo pipefail

PYTHON="${PYTHON:-/venv/main/bin/python}"
DATA_DIR="${DATA_DIR:-/workspace/regionalflash/data/hf_cache}"
RUN_ROOT="${RUN_ROOT:-/workspace/regionalflash/runs/v7_8yr_flex_miniwx}"
LOG_DIR="${RUN_ROOT}/logs"

HF_DOWNLOAD="${HF_DOWNLOAD:-0}"
HF_PERIODS="${HF_PERIODS:-2014_H1 2014_H2 2015_H1 2015_H2 2016_H1 2016_H2 2017_H1 2017_H2 2018_H1 2018_H2 2019_H1 2019_H2 2020_H1 2020_H2 2021_H1 2021_H2 2022_H1}"

# Tuned stage epoch counts (~30.5h total on 1x RTX PRO 6000 Blackwell)
S1_EPOCHS="${S1_EPOCHS:-130}"
S2_EPOCHS="${S2_EPOCHS:-20}"
S3_EPOCHS="${S3_EPOCHS:-20}"
S4_EPOCHS="${S4_EPOCHS:-10}"
S5_EPOCHS="${S5_EPOCHS:-25}"

S1_SAMPLES="${S1_SAMPLES:-32768}"
S2_SAMPLES="${S2_SAMPLES:-16384}"
S3_SAMPLES="${S3_SAMPLES:-4096}"
S4_SAMPLES="${S4_SAMPLES:-4096}"
S5_SAMPLES="${S5_SAMPLES:-4096}"

WINDOW_RADIUS="${WINDOW_RADIUS:-8}"
NUM_WORKERS="${NUM_WORKERS:-8}"

S1_DIR="${RUN_ROOT}/stage1_128"
S2_DIR="${RUN_ROOT}/stage2_256"
S3_DIR="${RUN_ROOT}/stage3_512"
S4_DIR="${RUN_ROOT}/stage4_512_joint_s015"
S5_DIR="${RUN_ROOT}/stage5_256_drfm_k3"
EVAL_DIR="${RUN_ROOT}/eval_cevenol"

mkdir -p "${RUN_ROOT}" "${LOG_DIR}" "${EVAL_DIR}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

export PYTHONUNBUFFERED=1
export PYTHONPATH="${REPO_ROOT}:${PYTHONPATH:-}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export HF_HUB_ENABLE_HF_TRANSFER=1
export HF_XET_HIGH_PERFORMANCE=1
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_AUTOGRAD_CACHE=1
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-/tmp/rf_v7_inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-/tmp/rf_v7_triton}"

log() {
    echo "[$(date -u '+%Y-%m-%d %H:%M:%S UTC')] $*" | tee -a "${LOG_DIR}/pipeline.log"
}

COMMON_ARCH=(
    --data-dir "${DATA_DIR}"
    --embed-dim 1024
    --depth 12
    --num-heads 16
    --patch-xy 8
    --air-attn-heads 8
    --norm-version v4
    --local-window
    --window-radius "${WINDOW_RADIUS}"
    --xsa
    --q-gain
    --fused-swiglu
    --fp32-head
    --past-tendency
    --past-tendency-drop-prob 0.05
    --init-style orthogonal
    --metar-head-type convgru
    --metar-head-layers 2
    --cerra-weight-mode miniwx
    --upper-wind-weight 2.0
    --sat-loss-weight 1.0
    --fv-cerra-scale 0.0
    --fv-radar-scale 0.0
    --time-sampler uniform
    --pure-noise-t-prob 0.08
    --num-workers "${NUM_WORKERS}"
    --compile
)

log "=== RegionalFlash v7 Tuned 5-Stage Pipeline (flex_attention r=${WINDOW_RADIUS} + NorMuon/WSD + PastTendency + DRFM) ==="
log "  Python:   ${PYTHON}"
log "  Data:     ${DATA_DIR}"
log "  Run root: ${RUN_ROOT}"
log "  Schedule: S1=${S1_EPOCHS}ep(128) -> S2=${S2_EPOCHS}ep(256) -> S3=${S3_EPOCHS}ep(512) -> S4=${S4_EPOCHS}ep(512 joint) -> S5=${S5_EPOCHS}ep(256 DRFM K=3)"

# ------------------------------------------------------------------------------
# Step 0: Optional Hugging Face Dataset Download
# ------------------------------------------------------------------------------
if [[ "${HF_DOWNLOAD}" == "1" && ! -f "${DATA_DIR}/.v7_download_done" ]]; then
    log "=== Step 0: Downloading HF periods (${HF_PERIODS}) -> ${DATA_DIR} ==="
    "${PYTHON}" -c "
from pathlib import Path
from regionalflash.train import download_from_hf
download_from_hf(Path('${DATA_DIR}'), '${HF_PERIODS}'.split())
" 2>&1 | tee -a "${LOG_DIR}/download.log"
    touch "${DATA_DIR}/.v7_download_done"
fi

# ------------------------------------------------------------------------------
# Stage 1: 128x128 from scratch (130 ep x 32,768, B=64, NorMuon + WSD)
# ------------------------------------------------------------------------------
if [[ ! -f "${S1_DIR}/.done" ]]; then
    log "=== Stage 1: 128x128 from scratch (${S1_EPOCHS} ep, NorMuon + WSD 1-sqrt, fv=0.85->0.15) ==="
    RESUME_ARG=()
    if [[ -f "${S1_DIR}/last.pt" ]]; then
        log "  Resuming Stage 1 from ${S1_DIR}/last.pt"
        RESUME_ARG=(--resume "${S1_DIR}/last.pt")
    fi
    "${PYTHON}" -m regionalflash.train \
        "${COMMON_ARCH[@]}" \
        --out-dir "${S1_DIR}" \
        --img-size 128 \
        --metar-trunk-grad-scale 0.0 \
        --t2m-loss-weight 1.0 \
        --optimizer normuon \
        --lr 3e-4 --min-lr 1.5e-5 --weight-decay 0.0 \
        --muon-lr 5e-3 --muon-wd 0.10 --muon-beta2 0.95 --muon-momentum 0.95 --cautious-wd \
        --lr-schedule wsd --lr-decay-frac 0.35 --warmup-steps 800 \
        --fv-lambda-start 0.85 --fv-lambda-end 0.15 --fv-midpoint 0.55 \
        --epochs "${S1_EPOCHS}" \
        --batch-size 64 --grad-accum 1 \
        --train-samples-per-epoch "${S1_SAMPLES}" \
        --val-samples 1024 \
        --shard-reuse 8 \
        "${RESUME_ARG[@]}" \
        2>&1 | tee -a "${LOG_DIR}/stage1_128.log"
    touch "${S1_DIR}/.done"
fi

# ------------------------------------------------------------------------------
# Stage 2: 256x256 progressive fine-tune (20 ep x 16,384, B=16, NorMuon + WSD)
# ------------------------------------------------------------------------------
if [[ ! -f "${S2_DIR}/.done" ]]; then
    log "=== Stage 2: 256x256 progressive fine-tune (${S2_EPOCHS} ep, t2m_w=2.5, fv=0.40->0.10) ==="
    INIT_OR_RESUME=(--init-from "${S1_DIR}/last.pt")
    if [[ -f "${S2_DIR}/last.pt" ]]; then
        log "  Resuming Stage 2 from ${S2_DIR}/last.pt"
        INIT_OR_RESUME=(--resume "${S2_DIR}/last.pt")
    fi
    "${PYTHON}" -m regionalflash.train \
        "${COMMON_ARCH[@]}" \
        --out-dir "${S2_DIR}" \
        --img-size 256 \
        --metar-trunk-grad-scale 0.0 \
        --t2m-loss-weight 2.5 \
        --optimizer normuon \
        --lr 1e-4 --min-lr 1e-5 --weight-decay 0.0 \
        --muon-lr 1.5e-3 --muon-wd 0.05 --muon-beta2 0.95 --muon-momentum 0.95 --cautious-wd \
        --lr-schedule wsd --lr-decay-frac 0.40 --warmup-steps 400 \
        --fv-lambda-start 0.40 --fv-lambda-end 0.10 --fv-midpoint 0.45 \
        --epochs "${S2_EPOCHS}" \
        --batch-size 16 --grad-accum 1 \
        --train-samples-per-epoch "${S2_SAMPLES}" \
        --val-samples 1024 \
        --shard-reuse 16 \
        "${INIT_OR_RESUME[@]}" \
        2>&1 | tee -a "${LOG_DIR}/stage2_256.log"
    touch "${S2_DIR}/.done"
fi

# ------------------------------------------------------------------------------
# Stage 3: 512x512 high-res detached fine-tune (20 ep x 4,096, B=4 x accum2)
# ------------------------------------------------------------------------------
if [[ ! -f "${S3_DIR}/.done" ]]; then
    log "=== Stage 3: 512x512 high-res fine-tune (${S3_EPOCHS} ep, t2m_w=2.5, fv=0.25->0.08) ==="
    INIT_OR_RESUME=(--init-from "${S2_DIR}/last.pt")
    if [[ -f "${S3_DIR}/last.pt" ]]; then
        log "  Resuming Stage 3 from ${S3_DIR}/last.pt"
        INIT_OR_RESUME=(--resume "${S3_DIR}/last.pt")
    fi
    "${PYTHON}" -m regionalflash.train \
        "${COMMON_ARCH[@]}" \
        --out-dir "${S3_DIR}" \
        --img-size 512 \
        --metar-trunk-grad-scale 0.0 \
        --t2m-loss-weight 2.5 \
        --optimizer normuon \
        --lr 5e-5 --min-lr 5e-6 --weight-decay 0.0 \
        --muon-lr 7.5e-4 --muon-wd 0.05 --muon-beta2 0.95 --muon-momentum 0.95 --cautious-wd \
        --lr-schedule wsd --lr-decay-frac 0.40 --warmup-steps 300 \
        --fv-lambda-start 0.25 --fv-lambda-end 0.08 --fv-midpoint 0.40 \
        --epochs "${S3_EPOCHS}" \
        --batch-size 4 --grad-accum 2 \
        --train-samples-per-epoch "${S3_SAMPLES}" \
        --val-samples 512 \
        --shard-reuse 32 \
        "${INIT_OR_RESUME[@]}" \
        2>&1 | tee -a "${LOG_DIR}/stage3_512.log"
    touch "${S3_DIR}/.done"
fi

if [[ ! -f "${EVAL_DIR}/.eval_s3_done" ]]; then
    log "=== Eval Stage 3: 48h Heun-11 Single-Pass Pan-European Cévenol ==="
    "${PYTHON}" -m regionalflash.eval_cevenol \
        --ckpt "${S3_DIR}/last.pt" \
        --data-dir "${DATA_DIR}" \
        --out-dir "${EVAL_DIR}" \
        --local-single-pass \
        --solver heun --ode-steps 11 --lead-steps 16 \
        --tag v7_s3_512_detached_heun11_48h \
        2>&1 | tee -a "${LOG_DIR}/eval_stage3.log" || true
    touch "${EVAL_DIR}/.eval_s3_done"
fi

# ------------------------------------------------------------------------------
# Stage 4: 512x512 soft-joint METAR fine-tune (10 ep, metar_trunk_grad_scale=0.15)
# ------------------------------------------------------------------------------
if [[ ! -f "${S4_DIR}/.done" ]]; then
    log "=== Stage 4: 512x512 soft-joint METAR s=0.15 (${S4_EPOCHS} ep, AdamW + WSD) ==="
    INIT_OR_RESUME=(--init-from "${S3_DIR}/last.pt")
    if [[ -f "${S4_DIR}/last.pt" ]]; then
        log "  Resuming Stage 4 from ${S4_DIR}/last.pt"
        INIT_OR_RESUME=(--resume "${S4_DIR}/last.pt")
    fi
    "${PYTHON}" -m regionalflash.train \
        "${COMMON_ARCH[@]}" \
        --out-dir "${S4_DIR}" \
        --img-size 512 \
        --metar-trunk-grad-scale 0.15 \
        --t2m-loss-weight 2.5 \
        --optimizer adamw \
        --lr 2.5e-5 --min-lr 3e-6 --weight-decay 1e-2 \
        --lr-schedule wsd --lr-decay-frac 0.40 --warmup-steps 200 \
        --fv-lambda-start 0.12 --fv-lambda-end 0.08 --fv-midpoint 0.50 \
        --epochs "${S4_EPOCHS}" \
        --batch-size 4 --grad-accum 2 \
        --train-samples-per-epoch "${S4_SAMPLES}" \
        --val-samples 512 \
        --shard-reuse 32 \
        "${INIT_OR_RESUME[@]}" \
        2>&1 | tee -a "${LOG_DIR}/stage4_512_joint_s015.log"
    touch "${S4_DIR}/.done"
fi

if [[ ! -f "${EVAL_DIR}/.eval_s4_done" ]]; then
    log "=== Eval Stage 4: 48h Heun-11 Single-Pass Pan-European Cévenol ==="
    "${PYTHON}" -m regionalflash.eval_cevenol \
        --ckpt "${S4_DIR}/last.pt" \
        --data-dir "${DATA_DIR}" \
        --out-dir "${EVAL_DIR}" \
        --local-single-pass \
        --solver heun --ode-steps 11 --lead-steps 16 \
        --tag v7_s4_512_joint_heun11_48h \
        2>&1 | tee -a "${LOG_DIR}/eval_stage4.log" || true
    touch "${EVAL_DIR}/.eval_s4_done"
fi

# ------------------------------------------------------------------------------
# Stage 5: 256x256 Clean-Anchored DRFM AR Fine-Tuning (25 ep, K=3 -> +9h)
# ------------------------------------------------------------------------------
if [[ ! -f "${S5_DIR}/.done" ]]; then
    log "=== Stage 5: 256x256 Clean-Anchored DRFM AR (${S5_EPOCHS} ep, K=3, clean_anchor=0.5, fv=0.25->0.12) ==="
    RESUME_ARG=()
    if [[ -f "${S5_DIR}/last.pt" ]]; then
        log "  Resuming Stage 5 from ${S5_DIR}/last.pt"
        RESUME_ARG=(--resume "${S5_DIR}/last.pt")
    fi
    "${PYTHON}" -m regionalflash.train_ar \
        --data-dir "${DATA_DIR}" \
        --init-from "${S4_DIR}/last.pt" \
        --out-dir "${S5_DIR}" \
        --img-size 256 \
        --ar-mode diff_flow \
        --max-steps 3 \
        --fixed-k \
        --diff-t-min 0.5 \
        --clean-anchor-weight 0.5 \
        --local-window \
        --window-radius "${WINDOW_RADIUS}" \
        --optimizer adamw \
        --lr 1e-5 --min-lr 1e-6 --weight-decay 1e-2 \
        --lr-schedule wsd --lr-decay-frac 0.40 --warmup-steps 200 \
        --ema-decay 0.999 \
        --cerra-weight-mode miniwx --upper-wind-weight 2.0 --t2m-loss-weight 2.5 --sat-loss-weight 1.0 \
        --fv-lambda-start 0.25 --fv-lambda-end 0.12 --fv-cerra-scale 0.0 --fv-radar-scale 0.0 \
        --time-sampler uniform --pure-noise-t-prob 0.08 \
        --epochs "${S5_EPOCHS}" \
        --batch-size 8 --grad-accum 4 \
        --train-samples-per-epoch "${S5_SAMPLES}" \
        --val-samples 512 \
        --shard-reuse 16 \
        --num-workers "${NUM_WORKERS}" \
        --compile \
        "${RESUME_ARG[@]}" \
        2>&1 | tee -a "${LOG_DIR}/stage5_256_drfm_k3.log"
    touch "${S5_DIR}/.done"
fi

if [[ ! -f "${EVAL_DIR}/.eval_s5_done" ]]; then
    log "=== Eval Stage 5 (best & last): 48h Heun-11 Single-Pass Pan-European Cévenol ==="
    for tag_ckpt in "best:${S5_DIR}/best.pt" "last:${S5_DIR}/last.pt"; do
        name="${tag_ckpt%%:*}"
        ckpt="${tag_ckpt#*:}"
        if [[ -f "${ckpt}" ]]; then
            "${PYTHON}" -m regionalflash.eval_cevenol \
                --ckpt "${ckpt}" \
                --data-dir "${DATA_DIR}" \
                --out-dir "${EVAL_DIR}" \
                --local-single-pass \
                --solver heun --ode-steps 11 --lead-steps 16 \
                --tag "v7_s5_drfm_${name}_heun11_48h" \
                2>&1 | tee -a "${LOG_DIR}/eval_stage5_${name}.log" || true
        fi
    done
    touch "${EVAL_DIR}/.eval_s5_done"
fi

log "=== ALL REGIONALFLASH V7 STAGES + 48H SINGLE-PASS EVALS COMPLETE! ==="
