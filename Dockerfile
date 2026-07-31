FROM python:3.12-slim

WORKDIR /app

COPY pyproject.toml Makefile ./
COPY configs/ ./configs/
COPY src/ ./src/
COPY data/ ./data/

RUN pip install --no-cache-dir -e .

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python -c "import httpx; r = httpx.get('http://localhost:8000/v1/health'); r.raise_for_status()"

CMD ["uvicorn", "costautopilot.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
