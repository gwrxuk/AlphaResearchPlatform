#!/bin/bash
set -e

# Alpha Research Platform - Docker Entrypoint Script

echo "============================================"
echo "  Alpha Research Platform"
echo "  Quantitative Research & Systematic Trading"
echo "============================================"

# Function to wait for a service
wait_for_service() {
    local host=$1
    local port=$2
    local max_attempts=${3:-30}
    local attempt=0
    
    echo "Waiting for $host:$port..."
    while ! nc -z "$host" "$port" 2>/dev/null; do
        attempt=$((attempt + 1))
        if [ $attempt -ge $max_attempts ]; then
            echo "Service $host:$port not available after $max_attempts attempts"
            return 1
        fi
        sleep 1
    done
    echo "Service $host:$port is available"
}

# Generate sample data if not exists
if [ ! -f "/app/data/sample_ohlcv.csv" ]; then
    echo "Generating sample data..."
    python /app/scripts/generate_sample_data.py || true
fi

# Set default values
WORKERS=${WORKERS:-4}
PORT=${PORT:-8000}
HOST=${HOST:-0.0.0.0}
LOG_LEVEL=${LOG_LEVEL:-info}
RELOAD=${RELOAD:-false}

# Build uvicorn command
UVICORN_CMD="uvicorn app.main:app --host $HOST --port $PORT --log-level $LOG_LEVEL"

if [ "$RELOAD" = "true" ]; then
    UVICORN_CMD="$UVICORN_CMD --reload"
else
    UVICORN_CMD="$UVICORN_CMD --workers $WORKERS"
fi

echo "Starting server with: $UVICORN_CMD"
echo "============================================"

# Execute command
exec $UVICORN_CMD

