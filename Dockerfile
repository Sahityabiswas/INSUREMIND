FROM python:3.12-slim-bookworm

WORKDIR /app
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    OPENBLAS_NUM_THREADS=1 \
    INSURANCE_NLP_BACKEND=nb \
    INSURANCE_ENTITY_BACKEND=regex \
    INSURANCE_TTS_BACKEND=espeak \
    INSURANCE_QUOTE_PPO_CHECKPOINT=results/negotiation_quality/ppo_quote.npz

RUN apt-get update && apt-get install -y --no-install-recommends espeak-ng \
    && rm -rf /var/lib/apt/lists/*
COPY requirements-cloud.txt ./
RUN pip install --no-cache-dir -r requirements-cloud.txt

COPY cloud_demo.py demo_server.py setup_voice.py ./
COPY configs/ configs/
COPY src/ src/
COPY web/ web/
COPY results/ results/
RUN python setup_voice.py --download-model \
    && rm .runtime/speech/vosk-model-small-en-us-0.15.zip \
    && chown -R 10001:10001 .runtime

USER 10001:10001
EXPOSE 10000
CMD ["python", "cloud_demo.py"]
