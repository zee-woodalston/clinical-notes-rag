# syntax=docker/dockerfile:1
FROM python:3.12-slim AS build
WORKDIR /build
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --upgrade pip build \
 && python -m build --wheel --outdir /dist

FROM python:3.12-slim
LABEL org.opencontainers.image.title="clinical-notes-rag" \
      org.opencontainers.image.description="Clinical notes question answering with de-identification (synthetic data only)" \
      org.opencontainers.image.licenses="MIT"
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    CNR_LOG_FORMAT=json
WORKDIR /app
COPY --from=build /dist/*.whl /tmp/
RUN pip install --no-cache-dir "$(ls /tmp/*.whl)[llm]" && rm /tmp/*.whl \
 && useradd --create-home --uid 10001 notes \
 && mkdir -p /app/data /app/artifacts && chown -R notes /app
COPY --chown=notes config ./config
USER notes
EXPOSE 8000
VOLUME ["/app/data", "/app/artifacts"]
ENTRYPOINT ["cnrag"]
CMD ["run"]
