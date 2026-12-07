# meeting-notes-docker — Prompt de implementación: estandarización, preflight y minutas estructuradas

## 1. Objetivo

Evolucionar el repositorio `meeting-notes-docker` (job batch que transcribe audios/videos de `audios/` con faster-whisper y genera minutas con Ollama) para que: (a) valide el equipo antes de procesar y aborte con un mensaje claro si no cumple el piso de hardware, (b) deje RAM, CPU y GPU parametrizados en `.env`, (c) filtre silencios con VAD antes de transcribir, y (d) produzca minutas estructuradas (JSON validado + Markdown renderizado) con estrategia Map-Reduce para reuniones largas. El resultado observable es: `podman compose run --rm meeting-notes` genera por cada audio `<nombre>_notas.json` y `<nombre>_notas.md`, o aborta en menos de 10 s con un diagnóstico si el equipo no cumple.

## 2. Hardware y entorno objetivo

Este proyecto corre exclusivamente sobre equipos Bluefin con Podman rootless y una GPU NVIDIA de **16 GB de VRAM como mínimo**. El equipo de referencia es:

- **GPU:** NVIDIA RTX 5060 Ti 16 GB — arquitectura Blackwell, compute capability 12.0 (sm_120)
- **CPU:** Intel Core i7-14700KF (20 núcleos / 28 hilos, sin gráficos integrados)
- **RAM:** 96 GB DDR5
- **Entorno:** Bluefin (Fedora Atomic, imagen inmutable), Linux nativo. Driver NVIDIA open y `nvidia-container-toolkit` provistos por la imagen del host; no instalar nada en el host. SELinux en enforcing.
- **Motor de contenedores:** Podman rootless. La GPU se expone por CDI (`/etc/cdi/nvidia.yaml`). Compose con `podman compose`.
- **VRAM útil estimada:** ~14,5 GB (GNOME consume VRAM de la misma placa; medir con `nvidia-smi` en reposo).
- **Driver NVIDIA del host:** ≥ 570 (mínimo para CUDA 12.8). Registrar la versión real en el README tras correr V1.

Otro equipo Bluefin es apto si pasa el preflight: VRAM total ≥ 15360 MiB, driver ≥ 570 y compute capability ≥ 8.0. No se da soporte a Windows/WSL2, Docker Desktop ni ejecución sin GPU.

## 3. Arquitectura de la solución

Se mantiene **un solo contenedor** (Ollama + app Python) ejecutado como job efímero (`podman compose run --rm`). Razón: es un proceso batch de un usuario; separar servicios agrega coordinación de ciclos de vida sin beneficio, y la liberación de VRAM entre etapas ya se controla dentro de `app.py`.

Flujo:

1. `entrypoint.sh` siembra prompts desde `*.md.example`, ejecuta `preflight.py` (aborta con código ≠ 0 si falla), arranca `ollama serve`, espera con timeout, hace `ollama pull` idempotente y ejecuta `app.py`.
2. **Fase 1 — Transcripción:** faster-whisper `large-v3` en `float16` con `vad_filter=True` (Silero VAD integrado, corre en CPU). Se transcriben todos los audios pendientes; la transcripción se guarda con marcas de tiempo en `<nombre>_transcripcion.txt` (permite reanudar sin re-transcribir).
3. Se descarga Whisper de la GPU (`del model; gc.collect()`).
4. **Fase 2 — Extracción estructurada:**
   - Si la transcripción estimada (caracteres/4) cabe en `NUM_CTX_REDUCE - RESPONSE_TOKENS`: una sola llamada con el esquema completo.
   - Si no: **Map** — dividir en bloques de `MAP_CHUNK_TOKENS` con solapamiento de `MAP_OVERLAP_TOKENS`, cortando en límites de segmento; cada bloque se envía con `num_ctx=NUM_CTX_MAP` y devuelve un JSON parcial. **Reduce** — se envían los parciales con `num_ctx=NUM_CTX_REDUCE` para consolidar un JSON final sin duplicados.
   - Todas las llamadas usan `format=<JSON Schema>` de Ollama, `temperature: 0`, y se validan con Pydantic; si la validación falla, 1 reintento; si vuelve a fallar, el audio se marca como fallido.
5. Se escriben `<nombre>_notas.json` (fuente de verdad) y `<nombre>_notas.md` (renderizado desde el JSON).

**Presupuesto de VRAM (las etapas nunca coexisten en GPU):**

- Fase 1: Whisper `large-v3` float16 ~3,5 GB + buffers de decodificación ~1 GB + overhead CUDA ~1,5 GB → **~6 GB**
- Fase 2: `qwen3.5:9b` Q4_K_M ~6 GB + KV cache 16K tokens con `q8_0` ~1,3 GB + overhead ~1,5 GB → **~9 GB** (Map con 8K: ~8,2 GB)
- **Pico: ~9 GB sobre ~14,5 GB disponibles.** Con `NUM_CTX_REDUCE=32768` el pico sube a ~10,5 GB y sigue entrando.

**RAM y CPU:** el contenedor puede usar toda la RAM y la CPU que se configuren en `.env`. Si un modelo más grande no entra en VRAM, Ollama mueve capas a RAM (offload) usando `NUM_GPU` y `NUM_THREAD`.

## 4. Entregables

```
meeting-notes-docker/
├── Dockerfile
├── docker-compose.yml
├── entrypoint.sh
├── preflight.py
├── app.py
├── schema.py
├── requirements.txt
├── run-gpu.sh
├── .env.example
├── .gitignore
├── prompts/
│   ├── general.md.example
│   ├── standup.md.example
│   ├── retro.md.example
│   └── cliente.md.example
├── audios/.gitkeep
├── docs/prompts/PROMPT-001-estandarizacion-pipeline-inteligente.md
└── README.md
```

## 5. Especificación por archivo

### `Dockerfile`
- Base: `FROM nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04` — CUDA 12.8 es el piso que soporta Blackwell (sm_120) e incluye cuDNN 9, que es lo que espera ctranslate2 4.x. No usar `latest`, `devel` ni CUDA 13.
- `ENV HF_HOME=/root/.cache/huggingface PYTHONUNBUFFERED=1 CUDA_CACHE_PATH=/root/.nv/ComputeCache CUDA_CACHE_MAXSIZE=4294967296`.
- Un solo `RUN` de apt con `--no-install-recommends`: `python3-pip ffmpeg curl ca-certificates zstd`, y limpiar `/var/lib/apt/lists/*` en el mismo `RUN`. Quitar `python3-dev` (no se compila nada).
- Ollama pineado: `ARG OLLAMA_VERSION=<versión>` y `RUN curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION=${OLLAMA_VERSION} sh`. Fijar como default la versión estable vigente al implementar, que soporte `qwen3.5` y el parámetro `format` con JSON Schema; registrarla en el README.
- Orden de capas: `requirements.txt` + `pip3 install --no-cache-dir` antes de copiar `app.py`, `schema.py`, `preflight.py`, `entrypoint.sh`.
- Prohibido: descargar pesos de Whisper u Ollama en el build; instalar PyTorch (no hace falta en esta iteración).

### `requirements.txt`
- Todas las dependencias con `==`: `faster-whisper`, `ctranslate2` (rama 4.x compilada contra CUDA 12 y cuDNN 9), `requests`, `pydantic` (2.x). Fijar las versiones exactas que resuelvan al implementar y que pasen V4. Razón: con `>=` la misma build cambia de comportamiento sin aviso.

### `docker-compose.yml`
- Un servicio `meeting-notes`, `build: .`, `env_file: .env` (opcional: si no existe, los defaults `${VAR:-...}` aplican) y bloque `environment` con todas las variables de la sección 6 usando `${VAR:-default}`.
- GPU por CDI: `devices: ["nvidia.com/gpu=all"]` y `security_opt: ["label=disable"]`. Eliminar el bloque `deploy.resources.reservations.devices` con `count: all`. Verificar la sintaxis con `podman compose version` y dejar la que pase V3. Si el proveedor de compose no resuelve CDI, usar `run-gpu.sh`.
- Recursos: `mem_limit: ${MEM_LIMIT:-80g}`, `cpus: ${CPUS:-24}`, `shm_size: ${SHM_SIZE:-2g}`. Defaults pensados para el equipo de referencia (96 GB, 28 hilos), dejando 16 GB y 4 hilos al escritorio.
- Bind mounts con `:z` (SELinux): `./audios:/app/audios:z`, `./prompts:/app/prompts:z`.
- Volúmenes nombrados: `whisper-cache:/root/.cache/huggingface`, `ollama-models:/root/.ollama`, `cuda-cache:/root/.nv`.
- Sin `ports` (Ollama solo escucha en `127.0.0.1` dentro del contenedor), sin `restart`, sin healthcheck: es un job.

### `run-gpu.sh`
- Respaldo equivalente con `podman run --rm --device nvidia.com/gpu=all --security-opt=label=disable`, los mismos volúmenes, `--env-file .env` si existe y los mismos límites `--memory`/`--cpus`/`--shm-size` leídos de `.env`. `set -euo pipefail`.

### `preflight.py`
Se ejecuta antes de arrancar Ollama. Cada chequeo imprime `[OK]` o `[FALLA]` con la causa y la acción sugerida. Termina con código 1 ante la primera falla bloqueante.
1. **GPU visible:** `nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader,nounits`. Si falla: indicar `nvidia-ctk cdi list`, regenerar CDI (`sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml`) y reiniciar el host tras actualizarlo.
2. **Piso:** `memory.total >= MIN_VRAM_MIB`, `driver_version` mayor ≥ `MIN_DRIVER`, `compute_cap >= MIN_COMPUTE_CAP`. Con varias GPUs se evalúa la de índice `GPU_INDEX`.
3. **VRAM libre:** advertencia (no falla) si la memoria libre es menor a 10240 MiB, indicando qué la ocupa según `nvidia-smi`.
4. **Parámetros seguros:** `COMPUTE_TYPE` debe ser `float16`, porque `int8` falla con `CUBLAS_STATUS_NOT_SUPPORTED` en Blackwell; si vale otra cosa y `compute_cap >= 12.0`, abortar. `NUM_CTX_MAP <= NUM_CTX_REDUCE <= 65536`. `OLLAMA_KV_CACHE_TYPE` debe ser `f16`, `q8_0` o `q4_0`, y si no es `f16` exige `OLLAMA_FLASH_ATTENTION=1`.
5. **Escritura:** crear y borrar un archivo temporal en `/app/audios`, `/root/.cache/huggingface`, `/root/.ollama` y `/root/.nv`.
6. **Offline:** si `HF_HUB_OFFLINE=1`, verificar que el modelo Whisper esté en la caché; si no, abortar.
7. Imprimir el resumen de la configuración efectiva: GPU, VRAM, driver, modelos, contextos, límites de RAM y CPU (lee `/sys/fs/cgroup/memory.max` y `cpu.max`).

### `entrypoint.sh`
- `set -euo pipefail`. Siembra de prompts (igual que hoy). `python3 /app/preflight.py`. `ollama serve &`. Espera a `/api/tags` con 60 intentos de 1 s y error explícito al agotarse (hoy es un `until` sin timeout). `ollama pull "${LLM_MODEL}"`. Smoke test: una llamada a `/api/generate` con `format` igual a un esquema mínimo `{"ok": boolean}`, `temperature: 0` y `num_predict: 32`; validar que la respuesta parsee como JSON. Si falla, abortar antes del batch. `exec python3 /app/app.py`.

### `schema.py`
- Modelos Pydantic v2 en español:
  - `Tarea {descripcion: str, responsable: str | None, fecha_limite: str | None}`
  - `Minuta {titulo: str, resumen_ejecutivo: str, temas: list[str], decisiones: list[str], tareas: list[Tarea], bloqueos: list[str], preguntas_abiertas: list[str], etiquetas: list[str]}`
  - `MinutaParcial`: los mismos campos salvo `titulo`, con `resumen` en lugar de `resumen_ejecutivo`.
- Función que exporta `Model.model_json_schema()` para el parámetro `format` de Ollama, y `render_markdown(minuta) -> str`. Los campos vacíos se omiten en el Markdown; `responsable`/`fecha_limite` nulos se muestran como "sin asignar"/"sin fecha".
- Regla para el modelo, incluida en las instrucciones: no inventar responsables ni fechas; si no se mencionan, `null`.

### `app.py`
- Conservar: descubrimiento de archivos, extensiones soportadas, extracción de audio de video con ffmpeg (WAV 16 kHz mono), resolución de plantilla por sufijo `__tipo`, saltar audios con minuta no vacía, liberación de Whisper antes de la fase 2, resumen final y `sys.exit(1)` si hubo fallos.
- Cambios:
  - `WhisperModel(..., device="cuda", compute_type=COMPUTE_TYPE, cpu_threads=WHISPER_CPU_THREADS)`.
  - `transcribe(..., vad_filter=VAD_ENABLED, vad_parameters={"min_silence_duration_ms": VAD_MIN_SILENCE_MS})`, `beam_size=WHISPER_BEAM_SIZE`, `condition_on_previous_text=False` (reduce alucinaciones en bucle).
  - Guardar `<stem>_transcripcion.txt` con líneas `[hh:mm:ss] texto`. Si ya existe y no está vacío, reutilizarlo sin cargar Whisper; si ningún pendiente necesita transcripción, no cargar Whisper.
  - Saltar un audio solo si existe `<stem>_notas.json` válido según `Minuta`.
  - La plantilla `.md` se usa como instrucciones de sistema (enfoque por tipo de reunión). La forma de salida la impone el esquema, no la plantilla.
  - Payload de Ollama: `format` (JSON Schema), `stream: false`, `think: THINK`, `keep_alive: OLLAMA_KEEP_ALIVE`, `options: {num_ctx, num_predict: RESPONSE_TOKENS, temperature: 0, num_thread: NUM_THREAD si no está vacío, num_gpu: NUM_GPU si no está vacío}`. Mantener el reintento sin `think` ante un 400.
  - Map-Reduce según la sección 3. Registrar en el log el número de bloques y el tiempo de cada fase.
  - Respuesta inválida (no parsea o no valida): 1 reintento; luego error con nombre de archivo y causa. El batch continúa; no se escriben archivos vacíos ni parciales (escribir a `.tmp` y renombrar).
  - Eliminar la ruta que guardaba el campo `thinking` como minuta.

### `prompts/*.md.example`
- Reescribir las cuatro plantillas como instrucciones de enfoque (qué priorizar en un standup, una retro, una reunión con cliente o una reunión general), en español, sin pedir formato Markdown ni encabezados: el formato lo define el esquema.

### `.env.example`
- Todas las variables de la sección 6, comentadas por grupo (Modelos, Contexto, Recursos, Preflight, Offline), con el default y una línea de explicación.

### `.gitignore`
- Agregar `.env`, `audios/*` con excepción `!audios/.gitkeep`, `*_transcripcion.txt`, `*_notas.json`, `*_notas.md`, `*.tmp`. Conservar `prompts/*.md` (los reales son personales; solo se versionan los `.example`).

## 6. Variables de entorno

| Variable | Default | Descripción |
|---|---|---|
| `LLM_MODEL` | `qwen3.5:9b` | Modelo de Ollama. Si se cambia, recalcular el presupuesto de VRAM (pesos + KV ≤ ~13 GB). |
| `WHISPER_MODEL` | `large-v3` | Modelo de faster-whisper. `large-v3-turbo` es la alternativa más rápida. |
| `COMPUTE_TYPE` | `float16` | **No cambiar en Blackwell:** `int8` falla con `CUBLAS_STATUS_NOT_SUPPORTED`. El preflight lo bloquea. |
| `LANGUAGE` | `es` | Idioma de transcripción. |
| `PROMPT_TEMPLATE` | `general` | Plantilla por defecto cuando el archivo no lleva sufijo `__tipo`. |
| `WHISPER_BEAM_SIZE` | `5` | Ancho de haz de decodificación. |
| `WHISPER_CPU_THREADS` | `8` | Hilos de CPU para VAD y preprocesamiento. |
| `VAD_ENABLED` | `true` | Filtra silencios antes de transcribir. |
| `VAD_MIN_SILENCE_MS` | `500` | Silencio mínimo para cortar segmento. |
| `NUM_CTX_MAP` | `8192` | Contexto por bloque en la fase Map. |
| `NUM_CTX_REDUCE` | `16384` | Contexto de la llamada única o de Reduce. Hasta 32768 entra en 16 GB con `q8_0`. |
| `MAP_CHUNK_TOKENS` | `5000` | Tamaño de bloque estimado (caracteres/4). |
| `MAP_OVERLAP_TOKENS` | `300` | Solapamiento entre bloques. |
| `RESPONSE_TOKENS` | `4096` | Tokens reservados para la salida (`num_predict`). |
| `THINK` | `false` | Razonamiento del modelo. Con `true` sube la latencia y el consumo de contexto. |
| `NUM_GPU` | *(vacío)* | Capas del LLM en GPU; vacío = automático. Bajarlo fuerza offload a RAM. |
| `NUM_THREAD` | *(vacío)* | Hilos de CPU de Ollama para capas en CPU; vacío = automático. Sugerido con offload: `20` (núcleos físicos). |
| `OLLAMA_FLASH_ATTENTION` | `1` | Requisito para cuantizar el KV cache. |
| `OLLAMA_KV_CACHE_TYPE` | `q8_0` | Reduce el KV cache a ~la mitad frente a `f16` con pérdida despreciable. |
| `OLLAMA_KEEP_ALIVE` | `5m` | Tiempo que el LLM queda cargado entre llamadas del batch. |
| `MEM_LIMIT` | `80g` | Tope de RAM del contenedor (incluye el offload de capas). Ajustar a la RAM del equipo menos 16 GB. |
| `CPUS` | `24` | Tope de CPU del contenedor. Ajustar a los hilos del equipo menos 4. |
| `SHM_SIZE` | `2g` | `/dev/shm` del contenedor. |
| `GPU_INDEX` | `0` | GPU que evalúa el preflight. |
| `MIN_VRAM_MIB` | `15360` | Piso de VRAM del proyecto (16 GB). **No bajar:** el presupuesto de la sección 3 asume 16 GB. |
| `MIN_DRIVER` | `570` | Driver mínimo para CUDA 12.8. |
| `MIN_COMPUTE_CAP` | `8.0` | Capacidad de cómputo mínima. |
| `HF_HUB_OFFLINE` | `0` | `1` = no descargar de Hugging Face (requiere caché poblada). |
| `HF_HUB_DISABLE_TELEMETRY` | `1` | Sin telemetría. |

## 7. Restricciones técnicas innegociables

1. **Imagen base `nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04`.** Es el piso para sm_120 y trae cuDNN 9, que espera ctranslate2 4.x. CUDA 13 rompe ctranslate2.
2. **`COMPUTE_TYPE=float16`.** `int8` está confirmado como fallido en este equipo (`CUBLAS_STATUS_NOT_SUPPORTED`).
3. **GPU por CDI con `label=disable`; nada de `deploy.resources...count: all`.** Es el mecanismo soportado por Podman rootless en Bluefin; sin `label=disable`, SELinux bloquea el dispositivo.
4. **Bind mounts con `:z`.** Sin la etiqueta, SELinux devuelve `Permission denied` aunque los permisos Unix estén bien.
5. **No instalar nada en el host** (sin `rpm-ostree`, `dnf` ni drivers). Bluefin es inmutable; el driver y el toolkit los trae la imagen del host.
6. **Pesos en volúmenes nombrados, nunca en la imagen.** Una imagen con pesos supera los 10 GB y se invalida en cada rebuild.
7. **Whisper y el LLM nunca coexisten en GPU.** Es lo que mantiene el pico en ~9 GB.
8. **Versiones con `==` y Ollama pineado por `OLLAMA_VERSION`.** Sin pines la build no es reproducible.
9. **Ollama no se publica fuera del contenedor.** No tiene autenticación.
10. **Sin PyTorch en esta iteración.** Evita el riesgo de wheels sin kernels sm_120; VAD de faster-whisper usa ONNX en CPU.
11. **Mantener los nombres `Dockerfile` y `docker-compose.yml`.** Podman los lee sin cambios.

## 8. Plan de verificación

**V1 — El host y Podman ven la GPU** (antes de construir)
```bash
nvidia-smi && nvidia-ctk --version && nvidia-ctk cdi list
podman run --rm --device nvidia.com/gpu=all --security-opt=label=disable nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi
```
Esperado: "NVIDIA GeForce RTX 5060 Ti", driver ≥ 570 y "CUDA Version" ≥ 12.8, en el host y en el contenedor; `cdi list` incluye `nvidia.com/gpu=all`.

**V2 — Build**
```bash
cp .env.example .env && podman compose build
```
Esperado: build exitoso; `podman images` muestra la imagen por debajo de 6 GB.

**V3 — El servicio ve la GPU**
```bash
podman compose run --rm --entrypoint nvidia-smi meeting-notes
```
Esperado: la misma tabla que en V1. Si falla, corregir la sintaxis de `devices`/`security_opt` o usar `./run-gpu.sh`.

**V4 — ctranslate2 ve la GPU**
```bash
podman compose run --rm --entrypoint python3 meeting-notes -c "import ctranslate2; print(ctranslate2.get_cuda_device_count(), ctranslate2.get_supported_compute_types('cuda'))"
```
Esperado: `1` y un conjunto que incluye `float16`.

**V5 — Preflight**
```bash
podman compose run --rm --entrypoint python3 meeting-notes /app/preflight.py
MIN_VRAM_MIB=999999 podman compose run --rm --entrypoint python3 meeting-notes /app/preflight.py; echo $?
COMPUTE_TYPE=int8 podman compose run --rm --entrypoint python3 meeting-notes /app/preflight.py; echo $?
```
Esperado: la primera, todo `[OK]` y el resumen con límites de RAM/CPU iguales a `.env`; la segunda y la tercera, `[FALLA]` con la causa y código `1`.

**V6 — Corrida completa**
Colocar en `audios/` un audio corto (`prueba.mp3`, 2–3 min) y uno largo (`larga__standup.mp4`, ≥ 60 min).
```bash
podman compose run --rm meeting-notes
```
Esperado: smoke test OK; para cada archivo existen `_transcripcion.txt`, `_notas.json` (valida contra `Minuta`) y `_notas.md`; el largo registra en el log "Map: N bloques" con N ≥ 2 y una fase Reduce; resumen final "2 exitoso(s), 0 con error".

**V7 — Uso real de GPU y presupuesto**
Durante V6, en otra terminal:
```bash
watch -n 1 nvidia-smi
podman exec -it <contenedor> ollama ps
```
Esperado: pico de VRAM ≤ 11 GB; utilización de GPU > 0 en ambas fases; `ollama ps` muestra `100% GPU`. Durante la fase 2 no debe haber memoria de Whisper residente.

**V8 — Persistencia y reanudación**
```bash
podman compose down; podman compose run --rm meeting-notes
```
Esperado: no se vuelven a descargar pesos de Whisper ni de Ollama; los dos audios se saltan por tener `_notas.json` válido. Si se borra solo `prueba_notas.json`, se regenera sin cargar Whisper (reusa la transcripción).

**V9 — Fallos manejados**
Agregar un `corrupto.mp3` (bytes aleatorios) junto a un audio válido.
Esperado: error con nombre de archivo y causa; el válido se procesa; no quedan `.json`, `.md` ni `.tmp` del corrupto; código de salida `1`.

## 9. Documentación esperada

Reescribir `README.md` en español con:
- Qué hace el proyecto y el flujo en una línea (VAD → transcripción → extracción estructurada Map-Reduce → JSON + Markdown).
- Requisitos: Bluefin con driver NVIDIA open ≥ 570, `nvidia-container-toolkit`, especificación CDI, Podman; GPU ≥ 16 GB. Comandos de V1.
- Cómo configurar (`cp .env.example .env`), construir, correr y usar el respaldo `run-gpu.sh`.
- Cómo ajustar `MEM_LIMIT`, `CPUS` y `NUM_THREAD` a otro equipo, y cómo usar offload con `NUM_GPU` para un modelo más grande.
- Tabla completa de variables de entorno.
- Formato de salida: ejemplo de `_notas.json` y explicación de cada campo.
- Notas técnicas: CUDA 12.8 y sm_120, por qué `float16`, por qué CDI + `label=disable`, por qué un solo contenedor, presupuesto de VRAM.
- Problemas típicos: `unresolvable CDI devices nvidia.com/gpu=all` (regenerar CDI); GPU invisible tras actualizar el host o `Driver/library version mismatch` (reiniciar); `Permission denied` en `audios/` (`:z`); el preflight falla por VRAM ocupada por el escritorio.

## 10. Fuera de alcance

- Diarización de hablantes (pyannote/WhisperX): requiere PyTorch cu128, `HF_TOKEN` y licencia; va en un prompt posterior.
- Memoria histórica (SQLite FTS5 + embeddings): etapa posterior, una vez que el JSON de minutas esté estable.
- Separar Ollama en otro contenedor, exponer una API, UI web, healthchecks o arranque con Quadlet/systemd.
- Soporte para Windows/WSL2, Docker Desktop, múltiples GPUs simultáneas o ejecución solo en CPU.
- Sincronización de tareas con Kanboard u otros sistemas.
- Tests automatizados, CI y métricas: la validación es el plan de la sección 8.
