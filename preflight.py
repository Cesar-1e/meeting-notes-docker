"""Preflight: valida el equipo y la configuración antes de arrancar Ollama.

Cada chequeo imprime [OK], [AVISO] o [FALLA] con la causa y la acción sugerida.
Ante la primera falla bloqueante termina con código 1.
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path


def env(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


GPU_INDEX = int(env("GPU_INDEX", "0"))
MIN_VRAM_MIB = int(env("MIN_VRAM_MIB", "15360"))
MIN_DRIVER = int(env("MIN_DRIVER", "570"))
MIN_COMPUTE_CAP = env("MIN_COMPUTE_CAP", "8.0")
FREE_VRAM_WARN_MIB = 10240

COMPUTE_TYPE = env("COMPUTE_TYPE", "float16")
NUM_CTX_MAP = int(env("NUM_CTX_MAP", "8192"))
NUM_CTX_REDUCE = int(env("NUM_CTX_REDUCE", "16384"))
MAP_CHUNK_TOKENS = int(env("MAP_CHUNK_TOKENS", "5000"))
MAP_OVERLAP_TOKENS = int(env("MAP_OVERLAP_TOKENS", "300"))
RESPONSE_TOKENS = int(env("RESPONSE_TOKENS", "4096"))
MAX_CTX = 65536
KV_CACHE_TYPE = env("OLLAMA_KV_CACHE_TYPE", "q8_0")
FLASH_ATTENTION = env("OLLAMA_FLASH_ATTENTION", "1")
HF_HUB_OFFLINE = env("HF_HUB_OFFLINE", "0")
WHISPER_MODEL = env("WHISPER_MODEL", "large-v3")
LLM_MODEL = env("LLM_MODEL", "qwen3.5:9b")

WRITABLE_DIRS = {
    "/app/audios": "Montá ./audios con la etiqueta SELinux ':z' (./audios:/app/audios:z) "
                   "y verificá que el directorio sea tuyo en el host.",
    "/root/.cache/huggingface": "Revisá el volumen nombrado whisper-cache (podman volume inspect).",
    "/root/.ollama": "Revisá el volumen nombrado ollama-models (podman volume inspect).",
    "/root/.nv": "Revisá el volumen nombrado cuda-cache (podman volume inspect).",
}


def ok(msg: str) -> None:
    print(f"[OK]     {msg}")


def warn(msg: str) -> None:
    print(f"[AVISO]  {msg}")


def fail(msg: str, action: str) -> None:
    print(f"[FALLA]  {msg}")
    print(f"         Acción: {action}")
    print("\nPreflight fallido: el equipo o la configuración no cumplen el piso del proyecto.")
    sys.exit(1)


def cap_tuple(value: str) -> tuple[int, int]:
    major, _, minor = value.strip().partition(".")
    return int(major), int(minor or 0)


def query_gpus() -> list[dict[str, str]]:
    fields = "index,name,memory.total,memory.used,memory.free,driver_version,compute_cap"
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20,
        )
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        out = None
        err = str(e)
    else:
        err = (out.stderr or out.stdout).strip()
    if out is None or out.returncode != 0 or not out.stdout.strip():
        fail(
            f"El contenedor no ve ninguna GPU NVIDIA ({err or 'nvidia-smi sin salida'}).",
            "En el host: 'nvidia-ctk cdi list' debe listar nvidia.com/gpu=all; si no, regenerá la "
            "especificación con 'sudo nvidia-ctk cdi generate --output=/etc/cdi/nvidia.yaml'. Si "
            "actualizaste la imagen del host, reiniciá. Corré el servicio con "
            "devices: nvidia.com/gpu=all y security_opt: label=disable (o ./run-gpu.sh).",
        )
    gpus = []
    for line in out.stdout.strip().splitlines():
        values = [v.strip() for v in line.split(",")]
        gpus.append(dict(zip(fields.split(","), values)))
    return gpus


def check_gpu() -> dict[str, str]:
    gpus = query_gpus()
    gpu = next((g for g in gpus if g["index"] == str(GPU_INDEX)), None)
    if gpu is None:
        fail(
            f"GPU_INDEX={GPU_INDEX} no existe (GPUs visibles: {', '.join(g['index'] for g in gpus)}).",
            "Ajustá GPU_INDEX en .env.",
        )
    ok(f"GPU visible: [{gpu['index']}] {gpu['name']}")

    total = int(float(gpu["memory.total"]))
    if total < MIN_VRAM_MIB:
        fail(
            f"VRAM total {total} MiB < piso {MIN_VRAM_MIB} MiB.",
            "Este proyecto requiere una GPU de 16 GB o más; el presupuesto de VRAM asume ese piso.",
        )
    ok(f"VRAM total: {total} MiB (piso {MIN_VRAM_MIB} MiB)")

    driver = gpu["driver_version"]
    if int(driver.split(".")[0]) < MIN_DRIVER:
        fail(
            f"Driver NVIDIA {driver} < {MIN_DRIVER} (mínimo para CUDA 12.8).",
            "Actualizá la imagen del host (rpm-ostree/bootc la trae con el driver) y reiniciá; "
            "no instales drivers a mano en Bluefin.",
        )
    ok(f"Driver NVIDIA: {driver} (mínimo {MIN_DRIVER})")

    cap = gpu["compute_cap"]
    if cap_tuple(cap) < cap_tuple(MIN_COMPUTE_CAP):
        fail(
            f"Compute capability {cap} < {MIN_COMPUTE_CAP}.",
            "La GPU es demasiado antigua para float16 eficiente con ctranslate2/Ollama.",
        )
    ok(f"Compute capability: {cap} (mínimo {MIN_COMPUTE_CAP})")

    free = int(float(gpu["memory.free"]))
    if free < FREE_VRAM_WARN_MIB:
        warn(
            f"VRAM libre {free} MiB < {FREE_VRAM_WARN_MIB} MiB "
            f"(en uso: {gpu['memory.used']} MiB). {describe_vram_users()}"
        )
    else:
        ok(f"VRAM libre: {free} MiB")
    return gpu


def describe_vram_users() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=20,
        ).stdout.strip()
    except (FileNotFoundError, subprocess.TimeoutExpired):
        out = ""
    if out:
        procs = "; ".join(
            f"{p.strip()} {m.strip()} MiB (pid {pid.strip()})"
            for pid, p, m in (line.split(",", 2) for line in out.splitlines())
        )
        return f"Procesos de cómputo: {procs}."
    return (
        "El contenedor no ve los procesos del host: corré 'nvidia-smi' en el host para ver qué "
        "la ocupa (GNOME/Xwayland, navegador, otro contenedor con Ollama) y cerralo si hace falta."
    )


def check_params(gpu: dict[str, str]) -> None:
    if COMPUTE_TYPE != "float16":
        if cap_tuple(gpu["compute_cap"]) >= (12, 0):
            fail(
                f"COMPUTE_TYPE={COMPUTE_TYPE} en una GPU Blackwell (compute {gpu['compute_cap']}).",
                "Usá COMPUTE_TYPE=float16: int8 falla con CUBLAS_STATUS_NOT_SUPPORTED en sm_120.",
            )
        warn(f"COMPUTE_TYPE={COMPUTE_TYPE}: el proyecto está validado solo con float16.")
    else:
        ok("COMPUTE_TYPE=float16")

    if not (NUM_CTX_MAP <= NUM_CTX_REDUCE <= MAX_CTX):
        fail(
            f"Contextos inválidos: NUM_CTX_MAP={NUM_CTX_MAP}, NUM_CTX_REDUCE={NUM_CTX_REDUCE}.",
            f"Debe cumplirse NUM_CTX_MAP <= NUM_CTX_REDUCE <= {MAX_CTX}.",
        )
    if RESPONSE_TOKENS >= NUM_CTX_REDUCE:
        fail(
            f"RESPONSE_TOKENS={RESPONSE_TOKENS} >= NUM_CTX_REDUCE={NUM_CTX_REDUCE}.",
            "Dejá lugar para la transcripción: RESPONSE_TOKENS debe ser menor que NUM_CTX_REDUCE.",
        )
    if not (0 <= MAP_OVERLAP_TOKENS < MAP_CHUNK_TOKENS):
        fail(
            f"MAP_OVERLAP_TOKENS={MAP_OVERLAP_TOKENS} no es menor que MAP_CHUNK_TOKENS={MAP_CHUNK_TOKENS}.",
            "El solapamiento debe ser menor que el tamaño de bloque.",
        )
    ok(f"Contextos: map={NUM_CTX_MAP}, reduce={NUM_CTX_REDUCE}, respuesta={RESPONSE_TOKENS}")

    if KV_CACHE_TYPE not in {"f16", "q8_0", "q4_0"}:
        fail(
            f"OLLAMA_KV_CACHE_TYPE={KV_CACHE_TYPE} no es válido.",
            "Usá f16, q8_0 o q4_0.",
        )
    if KV_CACHE_TYPE != "f16" and FLASH_ATTENTION != "1":
        fail(
            f"OLLAMA_KV_CACHE_TYPE={KV_CACHE_TYPE} requiere OLLAMA_FLASH_ATTENTION=1 "
            f"(vale '{FLASH_ATTENTION}').",
            "Poné OLLAMA_FLASH_ATTENTION=1 o volvé a OLLAMA_KV_CACHE_TYPE=f16.",
        )
    ok(f"KV cache: {KV_CACHE_TYPE}, flash attention={FLASH_ATTENTION}")


def check_writable() -> None:
    for path, action in WRITABLE_DIRS.items():
        try:
            Path(path).mkdir(parents=True, exist_ok=True)
            with tempfile.NamedTemporaryFile(dir=path, prefix=".preflight-", delete=True) as f:
                f.write(b"ok")
                f.flush()
        except OSError as e:
            fail(f"No se puede escribir en {path}: {e.strerror or e}.", action)
    ok("Escritura en audios/ y en los volúmenes de caché")


def check_offline() -> None:
    if HF_HUB_OFFLINE != "1":
        ok("HF_HUB_OFFLINE=0: los pesos de Whisper se descargan si faltan")
        return
    if Path(WHISPER_MODEL).is_dir():
        ok(f"HF_HUB_OFFLINE=1: Whisper desde directorio local {WHISPER_MODEL}")
        return
    try:
        from faster_whisper.utils import download_model

        path = download_model(WHISPER_MODEL, local_files_only=True)
    except Exception as e:  # noqa: BLE001 — cualquier error significa "no está en caché"
        fail(
            f"HF_HUB_OFFLINE=1 pero el modelo Whisper '{WHISPER_MODEL}' no está en la caché "
            f"({type(e).__name__}).",
            "Corré una vez con HF_HUB_OFFLINE=0 para poblar el volumen whisper-cache.",
        )
    ok(f"HF_HUB_OFFLINE=1: Whisper '{WHISPER_MODEL}' en caché ({path})")


def cgroup_summary() -> tuple[str, str]:
    mem = "sin límite"
    try:
        raw = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if raw != "max":
            mem = f"{int(raw) / 1024**3:.1f} GiB"
    except OSError:
        mem = "desconocido"
    cpu = f"sin límite ({os.cpu_count()} hilos visibles)"
    try:
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            cpu = f"{int(quota) / int(period):g} CPUs ({os.cpu_count()} hilos visibles)"
    except (OSError, ValueError):
        cpu = "desconocido"
    return mem, cpu


def shm_size() -> str:
    try:
        st = os.statvfs("/dev/shm")
        return f"{st.f_blocks * st.f_frsize / 1024**3:.1f} GiB"
    except OSError:
        return "desconocido"


def main() -> None:
    print("== Preflight ==")
    gpu = check_gpu()
    check_params(gpu)
    check_writable()
    check_offline()

    mem, cpu = cgroup_summary()
    num_gpu = os.environ.get("NUM_GPU", "").strip() or "auto"
    num_thread = os.environ.get("NUM_THREAD", "").strip() or "auto"
    print(
        "\n== Configuración efectiva ==\n"
        f"GPU:            [{gpu['index']}] {gpu['name']}, {gpu['memory.total']} MiB "
        f"({gpu['memory.free']} MiB libres), driver {gpu['driver_version']}, "
        f"compute {gpu['compute_cap']}\n"
        f"Whisper:        {WHISPER_MODEL} ({COMPUTE_TYPE}), beam={env('WHISPER_BEAM_SIZE', '5')}, "
        f"cpu_threads={env('WHISPER_CPU_THREADS', '8')}, VAD={env('VAD_ENABLED', 'true')} "
        f"({env('VAD_MIN_SILENCE_MS', '500')} ms)\n"
        f"LLM:            {LLM_MODEL}, think={env('THINK', 'false')}, "
        f"keep_alive={env('OLLAMA_KEEP_ALIVE', '5m')}, num_gpu={num_gpu}, num_thread={num_thread}\n"
        f"Contexto:       map={NUM_CTX_MAP} (bloques de {MAP_CHUNK_TOKENS}, solape {MAP_OVERLAP_TOKENS}), "
        f"reduce={NUM_CTX_REDUCE}, respuesta={RESPONSE_TOKENS}, KV={KV_CACHE_TYPE}\n"
        f"RAM (cgroup):   {mem}\n"
        f"CPU (cgroup):   {cpu}\n"
        f"/dev/shm:       {shm_size()}\n"
    )
    print("Preflight OK.\n")


if __name__ == "__main__":
    main()
