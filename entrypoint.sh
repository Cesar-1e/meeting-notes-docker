#!/usr/bin/env bash
set -euo pipefail

export LLM_MODEL="${LLM_MODEL:-qwen3.5:9b}"
export OLLAMA_FLASH_ATTENTION="${OLLAMA_FLASH_ATTENTION:-1}"
export OLLAMA_KV_CACHE_TYPE="${OLLAMA_KV_CACHE_TYPE:-q8_0}"
export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-5m}"
# Ollama escucha solo dentro del contenedor: no tiene autenticación.
export OLLAMA_HOST="127.0.0.1:11434"
OLLAMA_URL="http://${OLLAMA_HOST}"
OLLAMA_LOG="/tmp/ollama.log"
PROMPTS_DIR="${PROMPTS_DIR:-/app/prompts}"

# Siembra: crea cada prompt real a partir de su .md.example si todavía no existe.
shopt -s nullglob
for example in "${PROMPTS_DIR}"/*.md.example; do
    target="${example%.example}"
    if [ ! -e "${target}" ]; then
        cp "${example}" "${target}"
        echo "Prompt creado desde example: $(basename "${target}")"
    fi
done
shopt -u nullglob

# Valida el equipo antes de arrancar nada pesado; aborta con código != 0 si no cumple.
python3 /app/preflight.py

ollama_fail() {
    echo "ERROR: $1" >&2
    echo "--- últimas líneas de ${OLLAMA_LOG} ---" >&2
    tail -n 30 "${OLLAMA_LOG}" >&2 || true
    exit 1
}

echo "Arrancando Ollama (log en ${OLLAMA_LOG})..."
ollama serve >"${OLLAMA_LOG}" 2>&1 &

ready=0
for _ in $(seq 1 60); do
    if curl -sf "${OLLAMA_URL}/api/tags" >/dev/null 2>&1; then
        ready=1
        break
    fi
    sleep 1
done
[ "${ready}" -eq 1 ] || ollama_fail "Ollama no respondió en ${OLLAMA_URL} tras 60 s"
echo "Ollama listo ($(ollama --version 2>/dev/null | tail -n 1))."

# Pull idempotente: si el modelo ya está en el volumen solo verifica el manifiesto.
if ! ollama pull "${LLM_MODEL}"; then
    if ollama show "${LLM_MODEL}" >/dev/null 2>&1; then
        echo "AVISO: no se pudo actualizar ${LLM_MODEL} (¿sin red?); se usa la copia local."
    else
        ollama_fail "no se pudo descargar ${LLM_MODEL} y no hay copia local"
    fi
fi

# Smoke test: salida estructurada con un esquema mínimo. keep_alive=0 descarga el LLM
# al terminar para que no conviva con Whisper en la GPU.
echo "Smoke test de salida estructurada con ${LLM_MODEL}..."
if ! OLLAMA_URL="${OLLAMA_URL}" python3 - <<'PY'
import json, os, sys
import requests

url = os.environ["OLLAMA_URL"] + "/api/generate"
payload = {
    "model": os.environ["LLM_MODEL"],
    "prompt": 'Respondé con un JSON cuyo campo "ok" valga true.',
    "format": {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]},
    "stream": False,
    "think": False,
    "keep_alive": 0,
    "options": {"temperature": 0, "num_predict": 32},
}
r = requests.post(url, json=payload, timeout=600)
if r.status_code == 400 and "think" in r.text.lower():
    payload.pop("think")
    r = requests.post(url, json=payload, timeout=600)
r.raise_for_status()
text = r.json().get("response", "")
try:
    data = json.loads(text)
    assert isinstance(data.get("ok"), bool)
except Exception:
    print(f"Respuesta no válida: {text!r}", file=sys.stderr)
    sys.exit(1)
print(f"Smoke test OK: {text.strip()}")
PY
then
    ollama_fail "el smoke test de salida estructurada falló"
fi

exec python3 /app/app.py
