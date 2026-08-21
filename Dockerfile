FROM python:3.12-slim

# Copy the uv binary directly from the official image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

COPY pyproject.toml uv.lock README.md ./
COPY src ./src
COPY artifacts ./artifacts

# Install dependencies system-wide using uv (fast & reliable)
RUN uv pip install --system .

WORKDIR /app/src/uplifting_api

EXPOSE 8000

CMD ["uvicorn", "app_api:app", "--host", "0.0.0.0", "--port", "8000"]