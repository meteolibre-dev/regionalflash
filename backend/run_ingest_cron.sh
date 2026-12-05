#!/bin/bash
# Production 6-hourly cron wrapper for `instance-jeanzay.europe-west9-b.meteoforecast`.
# Recommended crontab entry (UTC, ~2h55m after 00/06/12/18 UTC ICON cycles so ICON + SatWeave + OPERA + METAR are all ready):
#   55 2,8,14,20 * * * /mnt/disks/eumetnet/regionalflash/backend/run_ingest_cron.sh >> /mnt/disks/eumetnet/regionalflash/cron_regionalflash.log 2>&1

set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT" || exit 1

VENV_PYTHON="${VENV_PYTHON:-$REPO_ROOT/.venv/bin/python}"
DATA_DIR="${DATA_DIR:-$REPO_ROOT/data/processed}"
CACHE_DIR="${CACHE_DIR:-$REPO_ROOT/data/live_cache}"
GCP_PROJECT="${GCP_PROJECT_ID:-meteoforecast}"
GCP_REGION="${GCP_REGION:-europe-west4}"
GPU_JOB_NAME="${GPU_JOB_NAME:-regionalflash-backend-gpu-job}"

if [ -f "$REPO_ROOT/backend/.env" ]; then
    set -a
    # shellcheck disable=SC1091
    source "$REPO_ROOT/backend/.env"
    set +a
fi

exec 9>/tmp/regionalflash_ingest.lock
if ! flock -n 9; then
    echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') - Previous RegionalFlash ingest still running, skipping."
    exit 0
fi

echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') - Starting RegionalFlash live ingest..."
timeout 10m "$VENV_PYTHON" -m backend.ingest_job \
    --data-dir "$DATA_DIR" \
    --cache-dir "$CACHE_DIR" \
    --valid-utc latest \
    --workers 12
EXIT_CODE=$?

flock -u 9

if [ $EXIT_CODE -eq 3 ]; then
    echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') - Cycle already ingested or incomplete (exit 3); skipping GPU job."
    exit 0
elif [ $EXIT_CODE -eq 124 ]; then
    echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') - ERROR: Ingest timed out after 10m; skipping GPU job."
    exit 1
elif [ $EXIT_CODE -ne 0 ]; then
    echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') - ERROR: Ingest failed with exit code $EXIT_CODE; skipping GPU job."
    exit 1
fi

echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') - Ingest uploaded to GCS. Triggering Cloud Run GPU job ($GPU_JOB_NAME)..."
gcloud run jobs execute "$GPU_JOB_NAME" \
    --region "$GCP_REGION" \
    --project "$GCP_PROJECT" 2>&1
