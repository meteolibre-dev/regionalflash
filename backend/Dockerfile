# RegionalFlash GPU Cloud Run Backend Docker Image (RTX PRO 6000 / L4)
FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime

RUN apt-get -o Acquire::Retries=5 update && apt-get -o Acquire::Retries=5 install -y --no-install-recommends \
    libhdf5-serial-dev \
    libgdal-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY backend/requirements.txt ./backend/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r backend/requirements.txt

COPY pyproject.toml ./
COPY regionalflash/ ./regionalflash/
COPY backend/ ./backend/

RUN useradd -m -s /bin/bash appuser && \
    chown -R appuser:appuser /app

USER appuser

ENV PYTHONPATH=/app
ENV MODE=cli
ENV LOG_LEVEL=INFO
ENV CACHE_DIR=/tmp/regionalflash_cache
ENV GCP_PROJECT_ID=meteoforecast
ENV GCP_SOURCE_BUCKET=eumetsat_mtg_preprocess
ENV GCP_SOURCE_PREFIX=regionalflash/inputs
ENV GCP_ASSETS_PREFIX=regionalflash/assets
ENV GCP_DEST_BUCKET=inference_result_flashedges_forecast
ENV GCP_DEST_PREFIX=forecasts
ENV MODEL_GCS_PATH=gs://eumetsat_mtg_preprocess/regionalflash/assets/jit3d_W1024_D12_LC_v3_8yr_convgru_512_joint_ep12_last_ema_bf16.safetensors
ENV MODEL_CONFIG_GCS_PATH=gs://eumetsat_mtg_preprocess/regionalflash/assets/jit3d_W1024_D12_LC_v3_8yr_convgru_512_joint_ep12_last_config.json
ENV SOLVER=heun
ENV ODE_STEPS=11
ENV T_POWER=1.0
ENV LEAD_STEPS=16
ENV TILE_BATCH_SIZE=9

CMD ["python3", "-m", "backend.main", "--mode=cli"]
