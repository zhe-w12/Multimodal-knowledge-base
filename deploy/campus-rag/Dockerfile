FROM python:3.11-slim-bookworm

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/xiaoxiaozhi/agent-rag/data/home

RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libsm6 \
    libxext6 \
    libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY deploy/campus-rag/requirements.txt /app/requirements.txt
ARG PIP_INDEX_URL=https://pypi.org/simple
RUN python -m pip install --no-cache-dir --upgrade pip setuptools==81.0.0 \
    && python -m pip install --no-cache-dir --index-url "$PIP_INDEX_URL" -r /app/requirements.txt \
    && python -m pip install --no-cache-dir --index-url "$PIP_INDEX_URL" --no-deps paddleocr==3.0.0

COPY campus_rag /app/campus_rag

RUN mkdir -p /app/tmp/document_files

CMD ["python", "-m", "uvicorn", "campus_rag.api:app", "--host", "127.0.0.1", "--port", "8012", "--workers", "1"]
