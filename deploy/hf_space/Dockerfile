# CHOKE on a Hugging Face Docker Space (CPU basic is enough). Verifier weights are downloaded at build time.
# Space settings: secret HF_TOKEN (or GROQ_API_KEY) for the generator; optional variable HF_MODEL.
FROM python:3.12-slim
RUN useradd -m -u 1000 user
WORKDIR /home/user/app
ENV PIP_NO_CACHE_DIR=1 HF_HOME=/home/user/hf PATH=/home/user/.local/bin:$PATH \
    CHOKE_HOST=0.0.0.0 CHOKE_PORT=7860 CHOKE_PUBLIC=1 CHOKE_DB=/tmp/choke_runs.sqlite
RUN pip install torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements-demo.txt .
RUN pip install -r requirements-demo.txt
COPY --chown=user . .
USER user
RUN python scripts/download_verifiers.py --minicheck
EXPOSE 7860
CMD ["python", "-m", "choke.server"]
