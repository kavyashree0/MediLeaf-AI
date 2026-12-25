# MediLeaf AI — FastAPI Backend Dockerfile
# ==========================================
# Used when deploying via Docker on Render.
# For standard Python deployments, render.yaml handles this automatically.

FROM python:3.10-slim

# System dependencies for TensorFlow and image processing
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements first for layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY backend/ ./backend/

# Create cache directory for downloaded models
RUN mkdir -p /tmp/medileaf_models /tmp/gradcam

EXPOSE 8000

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000"]
