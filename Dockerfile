FROM python:3.12-slim

WORKDIR /app

# Dependencies first, so this layer is cached and only rebuilds when
# requirements change, not on every code edit.
COPY requirements-api.txt .
# xgboost unconditionally declares nvidia-nccl-cu13 (multi-GPU distributed
# training) as a dependency, ~250MB, even though this container only does
# CPU inference on a pre-trained model and never touches that code path.
# Verified: predict_proba works identically without it.
RUN pip install --no-cache-dir -r requirements-api.txt && \
    pip uninstall -y nvidia-nccl-cu13

# The trained model, its feature schema, and the precomputed grounding
# statistics. These are gitignored (regenerable from the notebooks and
# scripts/build_grounding_stats.py), so they must exist locally before building.
COPY models/ ./models/

COPY src/ ./src/

EXPOSE 8000

# 0.0.0.0, not 127.0.0.1: the server must accept connections from outside
# the container, not just from within it.
CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
