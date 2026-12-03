# syntax=docker/dockerfile:1

ARG PYTHON_VERSION=3.13
FROM python:${PYTHON_VERSION}-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

RUN --mount=type=cache,target=/root/.cache/pip \
    --mount=type=bind,source=requirements15.docker.txt,target=requirements.txt \
    python -m pip install -r requirements.txt

COPY lo02_api.py .

EXPOSE 9090

CMD ["uvicorn", "lo02_api:app", "--host", "0.0.0.0", "--port", "9090", "--workers", "1"]

