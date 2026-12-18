FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app/backend
COPY requirements.txt ./
RUN pip install --only-binary=:all: -r requirements.txt \
    && groupadd --system delve \
    && useradd --system --create-home --gid delve delve

COPY app ./app
USER delve
RUN python -c "from app.services.vector_store import model_path; model_path()"
EXPOSE 10000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.getenv('PORT','10000') + '/health', timeout=3)"

# Render injects PORT at runtime. Do not add secrets to this image.
CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-10000}"]
