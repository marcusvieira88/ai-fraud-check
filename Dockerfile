FROM python:3.12.8-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app
WORKDIR /app

COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt

COPY fraudcheck ./fraudcheck
COPY config ./config
COPY tests ./tests
COPY pyproject.toml ./
RUN mkdir -p data reports && useradd --create-home --uid 1000 lab && chown -R lab /app
USER lab

EXPOSE 9000
CMD ["uvicorn", "fraudcheck.api.app:app", "--host", "0.0.0.0", "--port", "9000"]
