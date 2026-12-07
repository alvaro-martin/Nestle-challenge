# One slim image for every Python service (dashboard, subscriber, simulator, seed, agent CLI).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src \
    LIDINSPECT_DB=/data/lidinspect.db

# Non-root user; /data exists and is owned by it so a fresh named volume inherits the permissions.
RUN useradd --create-home --uid 1000 app && mkdir /data && chown app:app /data
WORKDIR /app

# Dependencies first (cached until requirements.txt changes). pytest is not needed at runtime.
COPY requirements.txt .
RUN grep -v '^pytest' requirements.txt > /tmp/runtime-requirements.txt \
    && pip install -r /tmp/runtime-requirements.txt

COPY config ./config
COPY src ./src
COPY data/samples ./data/samples
COPY data/demo ./data/demo

USER app
EXPOSE 8501
CMD ["streamlit", "run", "src/lidinspect/dashboard.py", "--server.address=0.0.0.0", "--server.port=8501", \
     "--server.headless=true", "--browser.gatherUsageStats=false"]
