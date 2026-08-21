FROM python:3.12-slim

COPY pyproject.toml uv.lock README.md ./
COPY src ./src

RUN pip install .

EXPOSE 8000

CMD ["uvicorn", "app-api:app", "--host", "127.0.0.1", "--port", "8000"]