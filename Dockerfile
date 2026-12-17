FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /bin/uv
WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev

COPY *.py config.yaml ./
COPY conf/ conf/
ENV PATH="/app/.venv/bin:$PATH"
CMD ["python", "train.py"]
