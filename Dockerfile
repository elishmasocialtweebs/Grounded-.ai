FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY smem ./smem
# Run as a normal user. /data is the persistent disk: the database, the model cache and backups live there.
RUN useradd --create-home --uid 10001 smem && mkdir -p /data && chown smem /data
USER smem
ENV SMEM_ENV=production SMEM_DB=/data/smem.db SMEM_EMBED_CACHE=/data/models SMEM_TRUST_PROXY=1
EXPOSE 8000
# ONE worker on purpose: rate limits are counted in memory (see DEPLOY.md).
CMD ["sh", "-c", "uvicorn smem.main:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers --forwarded-allow-ips='*'"]
