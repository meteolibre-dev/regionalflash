# RegionalFlash GCP Production Backend

Decoupled 2-stage production pipeline mirroring `flashnet/backend`:

1. **Stage 1 (CPU cron on `instance-jeanzay`, every 6h):**
   `backend/ingest_job.py` fetches live `ICON-EU + ICON-Global (t0)` + live `SatWeave / OPERA / METAR (t0 + 2h)` (~15–20s), writes a compressed HDF5 snapshot to:
   ```text
   gs://eumetsat_mtg_preprocess/regionalflash/inputs/YYYY-MM-DD_HH-MM_regionalflash.h5
   ```
   and triggers the Cloud Run GPU job (`regionalflash-backend-gpu-job`).
2. **Stage 2 (GPU Cloud Run Job on RTX PRO 6000 in `europe-west4`):**
   `backend/main.py` downloads the latest input `.h5` and compact EMA `bf16` `.safetensors` (~352 MB), runs a 24h **11-step Heun** full-Europe (`1069×1069`) rollout (~85s), reprojects to regular `EPSG:4326` (`0.05°`, `28°N–72°N`, `-25°E–48°E`), and streams Cloud-Optimized GeoTIFFs (COGs) with **explicit valid UTC timestamps** to:
   ```text
   gs://inference_result_flashedges_forecast/forecasts/YYYY-MM-DD/YYYY-MM-DD_HH-MM/
     ├── forecast_{obs_YYYYMMDDHHMM}_radar.tiff        (OPERA dBZ, valid at t0 + 3k + 2h)
     ├── forecast_{obs_YYYYMMDDHHMM}_sat_ir11.tiff     (SatWeave IR 11.2µm °C, valid at t0 + 3k + 2h)
     ├── forecast_{cerra_YYYYMMDDHHMM}_t2m.tiff        (2m Temp °C, valid at t0 + 3k)
     ├── forecast_{cerra_YYYYMMDDHHMM}_wind_speed.tiff (10m Wind m/s, valid at t0 + 3k)
     └── manifest.json
   gs://inference_result_flashedges_forecast/forecasts/latest.json
   ```

## One-Time Setup

### 1. Export Compact EMA `bf16` Weights & Static Assets to GCS
```bash
uv run python -m backend.export_weights --upload-gcs
```

### 2. Install Cron on `instance-jeanzay` (`/mnt/disks/eumetnet/regionalflash`)
```crontab
55 2,8,14,20 * * * /mnt/disks/eumetnet/regionalflash/backend/run_ingest_cron.sh >> /mnt/disks/eumetnet/regionalflash/cron_regionalflash.log 2>&1
```

### 3. Deploy GPU Cloud Run Job
Push to `main` (with GitHub secret `GCP_CREDENTIALS` configured) or run the workflows in `.github/workflows/`.
