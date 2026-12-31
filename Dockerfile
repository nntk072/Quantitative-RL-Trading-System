FROM python:3.12-slim AS builder

ARG TORCH_DEVICE=cpu

# Use distribution package updates for apt dependencies.
# hadolint ignore=DL3008
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    g++ \
    && rm -rf /var/lib/apt/lists/*

ENV SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt

RUN pip install --no-cache-dir uv==0.12.17

WORKDIR /build

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY . .
RUN uv sync --frozen --no-dev \
    && case "$TORCH_DEVICE" in \
        cpu) \
            TORCH_VER="$(.venv/bin/python -c 'import torch; print(torch.__version__.split("+")[0])')" \
            && uv pip install --python .venv/bin/python --reinstall-package torch \
                --index-url https://download.pytorch.org/whl/cpu "torch==${TORCH_VER}" \
            && .venv/bin/python -c 'import torch; assert torch.version.cuda is None, f"expected CPU torch, got {torch.__version__}"' ;; \
        gpu) \
            .venv/bin/python -c 'import torch; assert torch.version.cuda is not None, f"expected GPU torch, got {torch.__version__}"' ;; \
        *) \
            echo "Unsupported TORCH_DEVICE: $TORCH_DEVICE (expected cpu or gpu)" >&2; exit 2 ;; \
       esac

FROM python:3.12-slim AS runtime

RUN groupadd -g 1001 appgroup && useradd -u 1001 -g appgroup -m -d /app appuser

# Use distribution package updates for apt dependencies.
# hadolint ignore=DL3008
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder --chown=1001:1001 /build /app
COPY --from=builder --chown=1001:1001 /build/.venv /app/.venv

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    SSL_CERT_FILE=/etc/ssl/certs/ca-certificates.crt

WORKDIR /app

USER 1001

ENTRYPOINT ["python"]

FROM runtime AS dev

USER root
# Use distribution package updates for apt dependencies.
# hadolint ignore=DL3008
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir uv==0.12.17
USER 1001

FROM runtime AS test

USER root
COPY --from=builder /usr/local/bin/uv /usr/local/bin/uv
# Use distribution package updates for apt dependencies.
# hadolint ignore=DL3008
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    && rm -rf /var/lib/apt/lists/*
RUN uv sync --frozen --extra dev \
    && chown -R 1001:1001 /app/.venv
USER 1001
ENTRYPOINT ["python", "-m", "pytest"]
