#!/usr/bin/env bash
# Respaldo de `podman compose run --rm meeting-notes` con podman run directo.
#
# Uso:
#   ./run-gpu.sh                          # corre el batch
#   ./run-gpu.sh --build                  # reconstruye la imagen y corre el batch
#   ./run-gpu.sh --entrypoint nvidia-smi  # opciones extra para `podman run`
#   ./run-gpu.sh --entrypoint python3 -- /app/preflight.py   # tras `--`: argumentos del contenedor
#
# Las variables del shell tienen prioridad sobre .env (igual que en compose):
#   MIN_VRAM_MIB=999999 ./run-gpu.sh --entrypoint python3 -- /app/preflight.py
set -euo pipefail

cd "$(dirname "$0")"
IMAGE="localhost/meeting-notes:latest"

build=0
if [[ "${1:-}" == "--build" ]]; then
    build=1
    shift
fi

# Carga .env sin pisar lo que ya viene del shell.
if [[ -f .env ]]; then
    while IFS= read -r line || [[ -n "${line}" ]]; do
        line="${line%%$'\r'}"
        [[ -z "${line// /}" || "${line}" =~ ^[[:space:]]*# ]] && continue
        key="${line%%=*}"
        key="${key//[[:space:]]/}"
        value="${line#*=}"
        value="${value%\"}"; value="${value#\"}"
        value="${value%\'}"; value="${value#\'}"
        [[ "${key}" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
        [[ -n "${!key+x}" ]] || export "${key}=${value}"
    done < .env
fi

VARS=(
    LLM_MODEL WHISPER_MODEL COMPUTE_TYPE LANGUAGE PROMPT_TEMPLATE
    WHISPER_BEAM_SIZE WHISPER_CPU_THREADS VAD_ENABLED VAD_MIN_SILENCE_MS
    NUM_CTX_MAP NUM_CTX_REDUCE MAP_CHUNK_TOKENS MAP_OVERLAP_TOKENS RESPONSE_TOKENS THINK
    NUM_GPU NUM_THREAD OLLAMA_FLASH_ATTENTION OLLAMA_KV_CACHE_TYPE OLLAMA_KEEP_ALIVE
    MEM_LIMIT CPUS SHM_SIZE
    GPU_INDEX MIN_VRAM_MIB MIN_DRIVER MIN_COMPUTE_CAP
    HF_HUB_OFFLINE HF_HUB_DISABLE_TELEMETRY
)
env_args=()
for var in "${VARS[@]}"; do
    if [[ -n "${!var+x}" ]]; then
        env_args+=(-e "${var}=${!var}")
    fi
done

podman_args=()
while [[ $# -gt 0 && "$1" != "--" ]]; do
    podman_args+=("$1")
    shift
done
[[ "${1:-}" == "--" ]] && shift

if [[ "${build}" -eq 1 ]] || ! podman image exists "${IMAGE}"; then
    podman build -t "${IMAGE}" .
fi

exec podman run --rm \
    --device nvidia.com/gpu=all \
    --security-opt=label=disable \
    --init \
    --memory "${MEM_LIMIT:-80g}" \
    --cpus "${CPUS:-24}" \
    --shm-size "${SHM_SIZE:-2g}" \
    -v ./audios:/app/audios:z \
    -v ./prompts:/app/prompts:z \
    -v meeting-notes-whisper-cache:/root/.cache/huggingface \
    -v meeting-notes-ollama-models:/root/.ollama \
    -v meeting-notes-cuda-cache:/root/.nv \
    "${env_args[@]}" \
    "${podman_args[@]}" \
    "${IMAGE}" \
    "$@"
