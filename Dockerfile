# Home Credit Default Risk API
# Build:  docker build -t home-credit-api .
# Run:    docker run --rm -p 8000:8000 home-credit-api
# The model must be trained first (python -m src.train) so models/ contains
# model.joblib + metadata.json; they are copied into the image.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Optional extra root CAs for TLS-intercepting proxies / antivirus (see
# docker-certs/README.txt). With no *.crt files this step changes nothing.
COPY docker-certs/ /usr/local/share/ca-certificates/
RUN update-ca-certificates
ENV PIP_CERT=/etc/ssl/certs/ca-certificates.crt

# Install dependencies first so this layer is cached between code changes
COPY requirements-api.txt .
RUN pip install -r requirements-api.txt

# Application code and the trained compact pipeline (not the full model / data)
COPY src/ src/
COPY app/ app/
COPY models/model.joblib models/metadata.json models/application_model.joblib models/application_metadata.json models/

# Run as an unprivileged user
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
