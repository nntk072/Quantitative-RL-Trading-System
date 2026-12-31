FROM node:22-slim AS studio-frontend

WORKDIR /app/qrl/studio/frontend
COPY qrl/studio/frontend/package*.json ./
RUN npm ci
COPY qrl/studio/frontend/ ./
RUN npm run build

FROM python:3.12-slim

WORKDIR /app
COPY . /app
COPY --from=studio-frontend /app/qrl/studio/static/dist/ /app/qrl/studio/static/dist/

RUN pip install --no-cache-dir uv==0.12.17 \
    && uv export --locked --no-dev --no-emit-project --no-hashes --no-annotate --no-header --output-file /tmp/locked.txt \
    && python tools/studio_container_requirements.py /tmp/locked.txt /tmp/cpu.txt /tmp/torch.txt \
    && uv pip install --system --no-deps -r /tmp/cpu.txt \
    && uv pip install --system --no-deps --index-url https://download.pytorch.org/whl/cpu -r /tmp/torch.txt \
    && uv pip install --system --no-deps . \
    && uv pip check --system \
    && rm /tmp/locked.txt /tmp/cpu.txt /tmp/torch.txt

EXPOSE 8080
ENV QRL_STUDIO_HOST=0.0.0.0
ENV QRL_STUDIO_PORT=8080

CMD ["sh", "-c", "exec python -m qrl.studio --host \"$QRL_STUDIO_HOST\" --port \"$QRL_STUDIO_PORT\""]
