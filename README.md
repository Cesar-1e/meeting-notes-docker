# meeting-notes-docker

Job batch local que toma los audios y videos de `audios/` y genera, para cada uno, una **minuta
estructurada** (JSON validado + Markdown). Todo corre en **un solo contenedor** con GPU NVIDIA:
[faster-whisper](https://github.com/SYSTRAN/faster-whisper) para transcribir y
[Ollama](https://ollama.com) para extraer la minuta.

**Flujo:** VAD (Silero, CPU) → transcripción (Whisper `large-v3`, GPU) → extracción estructurada
(LLM local, llamada única o Map-Reduce) → `<nombre>_notas.json` + `<nombre>_notas.md`.

Antes de procesar, un **preflight** valida el equipo y aborta en segundos con un diagnóstico si no
cumple el piso de hardware.

## Estructura

```
meeting-notes-docker/
├── Dockerfile            # nvidia/cuda:12.8.0-cudnn-runtime + Python + Ollama pineado
├── docker-compose.yml    # servicio, GPU por CDI, límites de RAM/CPU, volúmenes
├── entrypoint.sh         # prompts → preflight → ollama serve → pull → smoke test → app.py
├── preflight.py          # chequeos de GPU, driver, parámetros, escritura y modo offline
├── app.py                # el pipeline (batch sobre audios/)
├── schema.py             # modelos Pydantic de la minuta + render a Markdown
├── requirements.txt      # dependencias con ==
├── run-gpu.sh            # respaldo con podman run directo
├── .env.example          # todas las variables, comentadas
├── prompts/              # instrucciones de enfoque por tipo de reunión (*.md.example)
├── audios/               # entrada (audios/videos) y salida (transcripciones y minutas)
└── docs/prompts/         # especificaciones de implementación
```

## Requisitos

- **Bluefin** (Fedora Atomic) con el driver **NVIDIA open ≥ 570** (mínimo para CUDA 12.8) y
  `nvidia-container-toolkit`, ambos provistos por la imagen del host. No se instala nada en el host.
- **Especificación CDI** generada en `/etc/cdi/nvidia.yaml` (expone `nvidia.com/gpu=all`).
- **Podman** rootless con `podman compose`.
- **GPU NVIDIA con ≥ 16 GB de VRAM** (piso: 15360 MiB), compute capability ≥ 8.0.

No hay soporte para Windows/WSL2, Docker Desktop ni ejecución sin GPU.

Equipo de referencia (validado): RTX 5060 Ti 16 GB (Blackwell, sm_120), i7-14700KF (28 hilos),
96 GB DDR5, driver **620.73.04**, Podman 6.2.1, proveedor de compose docker-compose v5.8.1.

### Verificar el host (V1)

```bash
nvidia-smi && nvidia-ctk --version && nvidia-ctk cdi list
podman run --rm --device nvidia.com/gpu=all --security-opt=label=disable \
  docker.io/nvidia/cuda:12.8.0-base-ubuntu22.04 nvidia-smi
```

Tenés que ver tu GPU, un driver ≥ 570 y "CUDA Version" ≥ 12.8 en el host **y** en el contenedor,
y `cdi list` tiene que incluir `nvidia.com/gpu=all`.

## Uso

```bash
# 1. Configuración (opcional: sin .env aplican los defaults)
cp .env.example .env

# 2. Build
podman compose build

# 3. Dejá audios o videos en ./audios/ (mp3, wav, m4a, ogg, flac, mp4, mkv)

# 4. Corré el batch
podman compose run --rm meeting-notes
```

En la primera corrida se descargan Whisper `large-v3` (~3 GB) y `qwen3.5:9b` (~6 GB) a los
volúmenes `meeting-notes-whisper-cache` y `meeting-notes-ollama-models`; las siguientes no
descargan nada. Los kernels CUDA compilados se guardan en `meeting-notes-cuda-cache`.

Por cada `audios/<nombre>.<ext>` quedan:

| Archivo | Contenido |
|---|---|
| `<nombre>_transcripcion.txt` | Transcripción con marcas `[hh:mm:ss] texto`. Permite reanudar sin re-transcribir. |
| `<nombre>_notas.json` | Minuta estructurada validada (fuente de verdad). |
| `<nombre>_notas.md` | Minuta renderizada desde el JSON. |

Las corridas son **incrementales**:

- Un audio se salta solo si tiene un `_notas.json` válido. Si falta el `.md`, se regenera desde el JSON.
- Si existe `_transcripcion.txt`, se reutiliza; si ningún archivo sin minuta necesita transcripción, Whisper
  ni se carga. Para regenerar solo la minuta, borrá el `_notas.json`; para re-transcribir, borrá
  también el `_transcripcion.txt`.
- Un archivo que falla (audio corrupto, JSON inválido tras el reintento, error de Ollama) no corta el
  batch: se informa con nombre y causa, no deja archivos parciales (se escribe a `.tmp` y se
  renombra) y el job termina con código `1`.

Los logs de Ollama van a `/tmp/ollama.log` dentro del contenedor (se muestran las últimas líneas
si Ollama falla al arrancar o en el smoke test).

### Respaldo: `run-gpu.sh`

Si el proveedor de compose no resuelve el dispositivo CDI, `run-gpu.sh` hace lo mismo con
`podman run` directo: misma imagen (`localhost/meeting-notes:latest`), mismos volúmenes, `.env` y
límites de RAM/CPU/shm. Las variables del shell tienen prioridad sobre `.env`.

```bash
./run-gpu.sh                                        # batch (construye la imagen si falta)
./run-gpu.sh --build                                # reconstruye y corre
./run-gpu.sh --entrypoint nvidia-smi                # opciones extra para podman run
./run-gpu.sh --entrypoint python3 -- /app/preflight.py   # tras --: argumentos del contenedor
```

## Tipos de reunión (prompts)

Cada tipo de reunión tiene un archivo `prompts/<tipo>.md` con **instrucciones de enfoque** (qué
priorizar en un standup, una retro, una reunión con cliente o una general). Se usan como
instrucciones de sistema del LLM; **la forma de la salida la impone el esquema JSON**, no la
plantilla, así que no hace falta pedir encabezados ni Markdown.

Solo se versionan los `prompts/*.md.example`; los `.md` reales son personales y están en
`.gitignore`. En cada arranque, el entrypoint crea los `<tipo>.md` que falten copiándolos de su
`.md.example`. Para volver al ejemplo original, borrá tu `.md`.

Selección de plantilla:

1. **Sufijo en el nombre:** `daily-2026-07-11__standup.mp3` → `prompts/standup.md`.
2. **Default:** sin sufijo se usa `PROMPT_TEMPLATE` (default `general`).
3. **Fallback:** si la plantilla no existe, aviso y `prompts/general.md`.

Para agregar un tipo, creá `prompts/<tipo>.md` y nombrá el audio `loquesea__<tipo>.<ext>`.
`./prompts` está montado como volumen: no hace falta reconstruir la imagen.

## Ajustar a otro equipo

Los defaults están pensados para el equipo de referencia (96 GB, 28 hilos), dejando 16 GB y 4 hilos
al escritorio. En otro equipo:

- **`MEM_LIMIT`** = RAM total − 16 GB (ej. 64 GB → `48g`). Incluye la RAM que usa el offload de capas.
- **`CPUS`** = hilos del equipo − 4 (ej. 16 hilos → `12`).
- **`NUM_THREAD`**: vacío = automático. Si usás offload, poné la cantidad de **núcleos físicos**
  (i7-14700KF: `20`).

El preflight muestra los límites efectivos leídos del cgroup (`memory.max`, `cpu.max`), así
confirmás que `.env` se aplicó.

### Modelos más grandes con offload a RAM

Si un modelo no entra en VRAM, Ollama pone en la GPU las capas que caben y el resto corre en CPU
usando la RAM del contenedor. Es más lento, pero funciona:

```bash
LLM_MODEL=qwen3.5:27b NUM_THREAD=20 podman compose run --rm meeting-notes
```

Con **`NUM_GPU`** forzás cuántas capas van a la GPU (bajarlo libera VRAM a costa de velocidad).
Mirá `ollama ps` durante la corrida (`podman exec -it <contenedor> ollama ps`): la columna
`PROCESSOR` muestra el reparto GPU/CPU. Si cambiás de modelo, recalculá el presupuesto de VRAM
(pesos + KV cache ≤ ~13 GB para quedarte en 100 % GPU).

## Variables de entorno

| Variable | Default | Descripción |
|---|---|---|
| **Modelos** | | |
| `LLM_MODEL` | `qwen3.5:9b` | Modelo de Ollama. Si se cambia, recalcular el presupuesto de VRAM (pesos + KV ≤ ~13 GB). |
| `WHISPER_MODEL` | `large-v3` | Modelo de faster-whisper. `large-v3-turbo` es la alternativa más rápida. |
| `COMPUTE_TYPE` | `float16` | **No cambiar en Blackwell:** `int8` falla con `CUBLAS_STATUS_NOT_SUPPORTED`. El preflight lo bloquea. |
| `LANGUAGE` | `es` | Idioma de transcripción. |
| `PROMPT_TEMPLATE` | `general` | Plantilla por defecto cuando el archivo no lleva sufijo `__tipo`. |
| `WHISPER_BEAM_SIZE` | `5` | Ancho de haz de decodificación. |
| `WHISPER_CPU_THREADS` | `8` | Hilos de CPU para VAD y preprocesamiento. |
| `VAD_ENABLED` | `true` | Filtra silencios antes de transcribir. |
| `VAD_MIN_SILENCE_MS` | `500` | Silencio mínimo para cortar segmento. |
| **Contexto** | | |
| `NUM_CTX_MAP` | `8192` | Contexto por bloque en la fase Map. |
| `NUM_CTX_REDUCE` | `16384` | Contexto de la llamada única o de Reduce. Hasta 32768 entra en 16 GB con `q8_0`. |
| `MAP_CHUNK_TOKENS` | `5000` | Tamaño de bloque estimado (caracteres/4). |
| `MAP_OVERLAP_TOKENS` | `300` | Solapamiento entre bloques. |
| `RESPONSE_TOKENS` | `4096` | Tokens reservados para la salida (`num_predict`). |
| `THINK` | `false` | Razonamiento del modelo. Con `true` sube la latencia y el consumo de contexto. |
| **Recursos** | | |
| `NUM_GPU` | *(vacío)* | Capas del LLM en GPU; vacío = automático. Bajarlo fuerza offload a RAM. |
| `NUM_THREAD` | *(vacío)* | Hilos de CPU de Ollama para capas en CPU; vacío = automático. Sugerido con offload: `20` (núcleos físicos). |
| `OLLAMA_FLASH_ATTENTION` | `1` | Requisito para cuantizar el KV cache. |
| `OLLAMA_KV_CACHE_TYPE` | `q8_0` | Reduce el KV cache a ~la mitad frente a `f16` con pérdida despreciable. |
| `OLLAMA_KEEP_ALIVE` | `5m` | Tiempo que el LLM queda cargado entre llamadas del batch. |
| `MEM_LIMIT` | `80g` | Tope de RAM del contenedor (incluye el offload de capas). Ajustar a la RAM del equipo menos 16 GB. |
| `CPUS` | `24` | Tope de CPU del contenedor. Ajustar a los hilos del equipo menos 4. |
| `SHM_SIZE` | `2g` | `/dev/shm` del contenedor. |
| **Preflight** | | |
| `GPU_INDEX` | `0` | GPU que evalúa el preflight. |
| `MIN_VRAM_MIB` | `15360` | Piso de VRAM del proyecto (16 GB). **No bajar:** el presupuesto de VRAM asume 16 GB. |
| `MIN_DRIVER` | `570` | Driver mínimo para CUDA 12.8. |
| `MIN_COMPUTE_CAP` | `8.0` | Capacidad de cómputo mínima. |
| **Offline** | | |
| `HF_HUB_OFFLINE` | `0` | `1` = no descargar de Hugging Face (requiere caché poblada). |
| `HF_HUB_DISABLE_TELEMETRY` | `1` | Sin telemetría. |

Variables internas (rara vez hace falta tocarlas): `AUDIO_DIR` y `OUTPUT_DIR` (`/app/audios`),
`PROMPTS_DIR` (`/app/prompts`).

Cualquier variable se puede sobrescribir para una corrida puntual; el shell tiene prioridad
sobre `.env`:

```bash
LLM_MODEL=llama3.1:8b PROMPT_TEMPLATE=retro podman compose run --rm meeting-notes
```

## Formato de salida

Ejemplo de `<nombre>_notas.json`:

```json
{
  "titulo": "Daily sprint 14: exportación a Excel pasa a prioridad uno",
  "resumen_ejecutivo": "El equipo repasó el avance del sprint 14. Se decidió adelantar la exportación a Excel pedida por el cliente al miércoles 16 y mover el refactor de notificaciones al sprint 15. Quedan dos bloqueos en staging: credenciales de la pasarela y espacio en disco.",
  "temas": [
    "Laura terminó la integración del módulo de pagos y sigue con pruebas de integración en staging",
    "Diego corrigió el bug de montos duplicados en el reporte de ventas"
  ],
  "decisiones": [
    "La exportación a Excel pasa a prioridad uno y se entrega el miércoles 16",
    "Los backups de staging de más de 30 días se pueden borrar"
  ],
  "tareas": [
    {"descripcion": "Conseguir las credenciales de staging de la pasarela", "responsable": "Martín", "fecha_limite": "jueves"},
    {"descripcion": "Chequeo automático de variables de entorno en el pipeline", "responsable": "Andrés", "fecha_limite": null}
  ],
  "bloqueos": [
    "Laura no tiene credenciales de staging de la pasarela de pagos"
  ],
  "preguntas_abiertas": [
    "¿El panel de administración debe soportar múltiples empresas?"
  ],
  "etiquetas": ["sprint 14", "pagos", "staging"]
}
```

| Campo | Contenido |
|---|---|
| `titulo` | Título breve y descriptivo de la reunión. |
| `resumen_ejecutivo` | 3 a 5 oraciones para alguien que no estuvo: propósito y resultado. |
| `temas` | Temas tratados, una frase autocontenida por elemento. |
| `decisiones` | Acuerdos firmes (no ideas que solo se mencionaron). |
| `tareas` | Compromisos: `descripcion`, `responsable` y `fecha_limite`. Si no se mencionan, `null` (en el Markdown: "sin asignar" / "sin fecha"); el modelo tiene prohibido inventarlos. `fecha_limite` es texto libre tal como se dijo. Si el modelo responde `"N/A"`, `"sin fecha"`, `"ninguno"` o similar, la validación lo normaliza a `null`. |
| `bloqueos` | Impedimentos concretos que frenan el trabajo. |
| `preguntas_abiertas` | Lo que quedó sin resolver o pendiente de confirmar. |
| `etiquetas` | Palabras clave cortas de los temas. |

En el `.md` las secciones vacías se omiten y las tareas se muestran como checklist (`- [ ]`).

## Cómo funciona

1. **`entrypoint.sh`** siembra los prompts, corre `preflight.py` (aborta con código 1 si falla),
   arranca `ollama serve` (solo en `127.0.0.1` dentro del contenedor), espera hasta 60 s, hace
   `ollama pull` idempotente (si no hay red pero el modelo está en el volumen, sigue) y un **smoke
   test** de salida estructurada con un esquema `{"ok": boolean}`. Recién entonces lanza `app.py`.
2. **Fase 1 — Transcripción:** faster-whisper `large-v3` en `float16` con `vad_filter` (Silero VAD
   en CPU), `beam_size=5` y `condition_on_previous_text=False` (evita alucinaciones en bucle).
   Los videos se convierten antes a WAV 16 kHz mono con ffmpeg. Se transcribe todo lo pendiente
   y Whisper se descarga de la GPU (`del model; gc.collect()`).
3. **Fase 2 — Extracción estructurada** con `format=<JSON Schema>`, `temperature: 0` y validación
   Pydantic (1 reintento si la respuesta no valida):
   - Si la transcripción (caracteres/4) cabe en `NUM_CTX_REDUCE − RESPONSE_TOKENS`: **una sola
     llamada** con el esquema `Minuta`.
   - Si no: **Map** — bloques de `MAP_CHUNK_TOKENS` con `MAP_OVERLAP_TOKENS` de solapamiento,
     cortados en límites de segmento, cada uno con `num_ctx=NUM_CTX_MAP` → `MinutaParcial`.
     **Reduce** — los parciales se consolidan con `num_ctx=NUM_CTX_REDUCE` en una `Minuta` sin
     duplicados. Si los parciales no entran juntos en un solo Reduce, se consolidan por grupos
     consecutivos y se repite sobre el resultado (`Reduce nivel N` en el log); cada nivel reduce la
     cantidad de parciales, así que n parciales nunca requieren más de n llamadas.
   - En Map, la salida de cada bloque se acota a lo que queda libre de `NUM_CTX_MAP`
     (como mínimo 1024 tokens) para que el bloque y su respuesta compartan el contexto sin desbordarlo.
4. Se escriben `_notas.md` y `_notas.json` (vía `.tmp` + renombrado).

## Notas técnicas

- **CUDA 12.8 y sm_120:** la imagen base es `nvidia/cuda:12.8.0-cudnn-runtime-ubuntu22.04`. CUDA
  12.8 es la primera versión con soporte para Blackwell (sm_120) y la imagen trae cuDNN 9, que es lo
  que espera ctranslate2 4.x. CUDA 13 rompe ctranslate2. En el `FROM` se usa el nombre completo
  (`docker.io/...`) porque Podman no resuelve nombres cortos sin una TTY.
- **Por qué `float16`:** en Blackwell, `int8` falla con `CUBLAS_STATUS_NOT_SUPPORTED`. El preflight
  bloquea cualquier otro `COMPUTE_TYPE` en GPUs con compute capability ≥ 12.0.
- **Por qué CDI + `label=disable`:** es el mecanismo soportado por Podman rootless en Bluefin para
  exponer la GPU (`nvidia.com/gpu=all`); sin `label=disable`, SELinux bloquea el acceso a los
  dispositivos `/dev/nvidia*`. El bloque `deploy.resources.reservations.devices` de Docker no aplica.
- **Por qué `:z` en los bind mounts:** con SELinux en enforcing, sin la etiqueta el contenedor
  recibe `Permission denied` aunque los permisos Unix estén bien.
- **Por qué un solo contenedor:** es un batch de un usuario; separar Ollama agregaría coordinación de
  ciclos de vida sin beneficio, y la liberación de VRAM entre etapas ya la controla `app.py`. Ollama
  no se publica fuera del contenedor (no tiene autenticación).
- **Sin PyTorch:** el VAD de faster-whisper usa ONNX Runtime en CPU; así se evita el riesgo de
  wheels sin kernels sm_120.
- **Pesos en volúmenes, nunca en la imagen:** una imagen con pesos supera los 10 GB y se invalida
  en cada rebuild.
- **Tamaño de la imagen: ~6,9 GB.** La base `cudnn-runtime` ya ocupa ~4,5 GB y Ollama trae su
  propio runtime CUDA 12 (~1,5 GB, con cuBLAS en otra versión de parche que la de la base); en el
  build se eliminan los backends CUDA 13 y Vulkan de Ollama, que no se usan (−1,1 GB).
- **`init: true`:** un init mínimo es el PID 1 del contenedor, reenvía Ctrl+C / `podman stop` a
  Python y Ollama y recolecta procesos (sin él, `podman stop` termina en SIGKILL tras el timeout).
- **Versiones fijadas:** faster-whisper 1.2.1, ctranslate2 4.9.2 (CUDA 12 / cuDNN 9), requests
  2.34.2, pydantic 2.14.4; **Ollama 0.40.21** (`ARG OLLAMA_VERSION` en el `Dockerfile`).

### Presupuesto de VRAM

Whisper y el LLM **nunca coexisten en la GPU**: antes de cargar Whisper se descarga el LLM del smoke
test, y Whisper se libera antes de la fase 2.

| Fase | Componentes | Estimado |
|---|---|---|
| 1 — Transcripción | Whisper `large-v3` float16 ~3,5 GB + buffers ~1 GB + overhead CUDA ~1,5 GB | ~6 GB |
| 2 — Map (8K) | `qwen3.5:9b` Q4_K_M ~6 GB + KV 8K `q8_0` + overhead | ~8,2 GB |
| 2 — Única/Reduce (16K) | `qwen3.5:9b` ~6 GB + KV 16K `q8_0` ~1,3 GB + overhead ~1,5 GB | ~9 GB |
| 2 — Reduce con `NUM_CTX_REDUCE=32768` | | ~10,5 GB |

Con ~14,5 GB útiles (GNOME usa parte de la misma placa), el pico queda holgado.

Medido en el equipo de referencia con la configuración por defecto (`nvidia-smi` cada 0,5 s,
escritorio en reposo usando ~1,6 GB):

| Momento | VRAM total de la placa | Uso de GPU |
|---|---|---|
| Smoke test (LLM, se descarga al terminar) | 6,6 GB | — |
| Fase 1 — Whisper `large-v3` float16 | 5,7 GB (~4 GB del job) | 91–97 % |
| Fase 2 — `qwen3.5:9b`, `num_ctx=16384`, KV `q8_0` | 8,4 GB (~6,8 GB del job) | 91–94 % |

`ollama ps` reporta `5.9 GB  100% GPU  16384` durante la fase 2. Entre fases la VRAM vuelve al
nivel del escritorio: Whisper y el LLM no coinciden en ningún momento.

## Problemas típicos

**`Error: ... unresolvable CDI devices nvidia.com/gpu=all`**
La especificación CDI falta o quedó vieja. Regenerala y verificá:
```bash
sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml
nvidia-ctk cdi list
```

**La GPU desaparece tras actualizar el host, o `Failed to initialize NVML: Driver/library version mismatch`**
La imagen nueva del host trajo otro driver y el módulo cargado es el viejo: **reiniciá**. Si
persiste, regenerá la especificación CDI como arriba.

**`Permission denied` al leer o escribir en `audios/`**
Falta la etiqueta SELinux `:z` en el bind mount (ya está en `docker-compose.yml` y `run-gpu.sh`).
Si montaste a mano, agregala: `-v ./audios:/app/audios:z`.

**El preflight avisa poca VRAM libre o la corrida se queda sin memoria**
El escritorio (GNOME/Xwayland), el navegador u otro contenedor con Ollama están usando la GPU.
Mirá `nvidia-smi` en el host, cerrá lo que sobre y volvé a correr. Si no podés liberar, bajá
`NUM_CTX_REDUCE` o forzá offload parcial con `NUM_GPU`.

**El preflight falla con `[FALLA] COMPUTE_TYPE=int8 en una GPU Blackwell`**
Volvé a `COMPUTE_TYPE=float16`.

**`short-name resolution enforced but cannot prompt without a TTY`**
Usá nombres de imagen completos (`docker.io/nvidia/cuda:...`).

**Una minuta falla con "el LLM no devolvió un JSON válido tras 2 intentos"**
Normalmente la salida se cortó (`done_reason=length`): subí `RESPONSE_TOKENS` (y `NUM_CTX_REDUCE`
para dejarle lugar) o bajá `MAP_CHUNK_TOKENS`. La transcripción queda guardada, así que la próxima
corrida no vuelve a transcribir.
