# CUDA 12.8 es el piso para Blackwell (sm_120) y trae cuDNN 9, que es lo que espera
# ctranslate2 4.x. No usar latest, devel ni CUDA 13.
FROM docker.io/nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04

# Versión estable de Ollama validada con qwen3.5 y `format` con JSON Schema.
ARG OLLAMA_VERSION=0.40.21

ENV HF_HOME=/root/.cache/huggingface \
    PYTHONUNBUFFERED=1 \
    CUDA_CACHE_PATH=/root/.nv/ComputeCache \
    CUDA_CACHE_MAXSIZE=4294967296

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-pip \
        ffmpeg \
        curl \
        ca-certificates \
        zstd \
    && rm -rf /var/lib/apt/lists/*

# Se quitan los backends que no se usan (CUDA 13 y Vulkan, ~1,1 GB): Ollama usa su runtime
# CUDA 12, alineado con la base. Debe ser el mismo RUN para que no ocupen espacio en la imagen.
RUN curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=${OLLAMA_VERSION} sh \
    && rm -rf /usr/local/lib/ollama/cuda_v13 /usr/local/lib/ollama/vulkan

WORKDIR /app

COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

COPY prompts/*.md.example ./prompts/
COPY schema.py preflight.py app.py entrypoint.sh ./
RUN chmod +x entrypoint.sh

ENTRYPOINT ["./entrypoint.sh"]
