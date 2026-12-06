FROM python:3.12.8-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src:/app

WORKDIR /app

RUN addgroup --system bondgroup && adduser --system --ingroup bondgroup bonduser

COPY requirements.lock /app/requirements.lock
RUN pip install --no-cache-dir --require-hashes --no-deps -r /app/requirements.lock

COPY pyproject.toml /app/pyproject.toml
COPY src /app/src
COPY data /app/data
COPY bench /app/bench
COPY docs /app/docs
COPY scripts /app/scripts

RUN chmod +x /app/scripts/docker-entrypoint.sh /app/scripts/check_clean_clone.sh \
    && chown -R bonduser:bondgroup /app


FROM base AS test

COPY requirements-dev.lock /app/requirements-dev.lock
RUN pip install --no-cache-dir --require-hashes --no-deps -r /app/requirements-dev.lock
COPY tests /app/tests
RUN chown -R bonduser:bondgroup /app
USER bonduser
CMD ["python", "-m", "pytest", "-q"]


FROM base AS runtime

USER bonduser

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["/app/scripts/docker-entrypoint.sh"]
