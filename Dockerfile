# =============================================================================
# Dockerfile for Movie Rating Prediction API
# DDM501 - Lab 1: First ML Product
# =============================================================================

# Same Python minor version as the environment that trains the model, because
# the model is a pickle.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

# Dependencies first, so code changes do not invalidate this layer
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Application code and the trained model (see .dockerignore for exclusions)
COPY . .

# Run without root privileges
RUN useradd --create-home --uid 1000 appuser
USER appuser

EXPOSE 8000

# /health answers 200 even when no model is loaded, so the check reads the body.
# The slim image has no curl, hence Python.
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \
  CMD ["python", "-c", "import json, sys, urllib.request as u; sys.exit(0 if json.load(u.urlopen('http://localhost:8000/health', timeout=5))['model_loaded'] else 1)"]

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
