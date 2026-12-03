FROM python:3.12.8-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src

WORKDIR /app

RUN addgroup --system bondgroup && adduser --system --ingroup bondgroup bonduser

COPY requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir --no-deps -r /app/requirements.lock

COPY pyproject.toml /app/pyproject.toml
COPY src /app/src
COPY tests /app/tests
COPY docs /app/docs

RUN chown -R bonduser:bondgroup /app
USER bonduser

CMD ["python", "-m", "pytest", "-q"]
