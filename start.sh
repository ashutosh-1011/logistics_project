#!/usr/bin/env bash
set -e

# Launch FastAPI in the background
uvicorn app.main:app --host 0.0.0.0 --port 8000 &
UVICORN_PID=$!

# Give the API a moment to bind
sleep 3

# Launch Streamlit in the foreground so the container stays alive
exec streamlit run app/streamlit_app.py \
    --server.port 8501 \
    --server.address 0.0.0.0 \
    --server.headless true \
    --browser.gatherUsageStats false