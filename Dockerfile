FROM python:3.12.8-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app

WORKDIR /app

RUN addgroup --system bondgroup && adduser --system --ingroup bondgroup bonduser

COPY requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir --no-deps -r /app/requirements.lock

COPY pyproject.toml /app/pyproject.toml
COPY src /app/src
COPY data /app/data
COPY tests /app/tests
COPY bench /app/bench
COPY docs /app/docs

RUN chown -R bonduser:bondgroup /app
USER bonduser

EXPOSE 8000

CMD ["uvicorn", "bondengine.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
