# CHOKE live demo (CPU). Verifier weights are baked in at build time, so the container runs offline.
#   docker compose up --build        -> http://127.0.0.1:8787
FROM python:3.12-slim
WORKDIR /app
ENV PIP_NO_CACHE_DIR=1 HF_HOME=/opt/hf CHOKE_HOST=0.0.0.0 CHOKE_PORT=8787 CHOKE_DB=/data/choke_runs.sqlite
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-demo.txt .
RUN pip install -r requirements-demo.txt
COPY choke ./choke
COPY src ./src
COPY app ./app
COPY scripts/download_verifiers.py scripts/73_score_minicheck.py ./scripts/
COPY results/riskcontrol ./results/riskcontrol
COPY results/guarded_chain ./results/guarded_chain
COPY results/inflation ./results/inflation
COPY results/car ./results/car
COPY research/retry-label-budget/out/summary.json ./research/retry-label-budget/out/summary.json
RUN python scripts/download_verifiers.py
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
VOLUME /data
EXPOSE 8787
HEALTHCHECK CMD python -c "import httpx; httpx.get('http://127.0.0.1:8787/api/health/live').raise_for_status()"
CMD ["python", "-m", "choke.server"]
