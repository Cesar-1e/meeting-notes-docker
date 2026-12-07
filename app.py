"""Pipeline batch: audios/ → VAD + transcripción (faster-whisper) → minuta estructurada (Ollama).

Fase 1 transcribe todo lo pendiente con Whisper en GPU y guarda `<stem>_transcripcion.txt`.
Whisper se descarga de la GPU y recién entonces la Fase 2 extrae la minuta con el LLM
(llamada única o Map-Reduce según el largo) y escribe `<stem>_notas.json` + `<stem>_notas.md`.
"""

from __future__ import annotations

import gc
import json
import os
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import requests
from pydantic import BaseModel, ValidationError

from schema import REGLAS_EXTRACCION, Minuta, MinutaParcial, json_schema, render_markdown


def env_str(name: str, default: str) -> str:
    value = os.environ.get(name, "").strip()
    return value or default


def env_int(name: str, default: int) -> int:
    return int(env_str(name, str(default)))


def env_bool(name: str, default: bool) -> bool:
    return env_str(name, "true" if default else "false").lower() in {"1", "true", "yes", "si", "sí"}


AUDIO_DIR = env_str("AUDIO_DIR", "/app/audios")
OUTPUT_DIR = env_str("OUTPUT_DIR", "/app/audios")
PROMPTS_DIR = env_str("PROMPTS_DIR", "/app/prompts")
OLLAMA_HOST = env_str("OLLAMA_HOST", "http://127.0.0.1:11434")
if not OLLAMA_HOST.startswith("http"):
    OLLAMA_HOST = f"http://{OLLAMA_HOST}"

# Modelos
LLM_MODEL = env_str("LLM_MODEL", "qwen3.5:9b")
WHISPER_MODEL = env_str("WHISPER_MODEL", "large-v3")
COMPUTE_TYPE = env_str("COMPUTE_TYPE", "float16")
LANGUAGE = env_str("LANGUAGE", "es")
PROMPT_TEMPLATE = env_str("PROMPT_TEMPLATE", "general")
WHISPER_BEAM_SIZE = env_int("WHISPER_BEAM_SIZE", 5)
WHISPER_CPU_THREADS = env_int("WHISPER_CPU_THREADS", 8)
VAD_ENABLED = env_bool("VAD_ENABLED", True)
VAD_MIN_SILENCE_MS = env_int("VAD_MIN_SILENCE_MS", 500)

# Contexto
NUM_CTX_MAP = env_int("NUM_CTX_MAP", 8192)
NUM_CTX_REDUCE = env_int("NUM_CTX_REDUCE", 16384)
MAP_CHUNK_TOKENS = env_int("MAP_CHUNK_TOKENS", 5000)
MAP_OVERLAP_TOKENS = env_int("MAP_OVERLAP_TOKENS", 300)
RESPONSE_TOKENS = env_int("RESPONSE_TOKENS", 4096)
THINK = env_bool("THINK", False)

# Recursos del LLM
NUM_GPU = os.environ.get("NUM_GPU", "").strip()
NUM_THREAD = os.environ.get("NUM_THREAD", "").strip()
OLLAMA_KEEP_ALIVE = env_str("OLLAMA_KEEP_ALIVE", "5m")
OLLAMA_TIMEOUT_S = 1800  # una llamada con offload a CPU puede tardar varios minutos

VIDEO_EXTENSIONS = {".mp4", ".mkv"}
AUDIO_EXTENSIONS = {".mp3", ".wav", ".m4a", ".ogg", ".flac"} | VIDEO_EXTENSIONS

CHARS_PER_TOKEN = 4
# Piso de tokens de salida para un bloque Map cuando el bloque ocupa casi todo NUM_CTX_MAP.
MIN_MAP_RESPONSE_TOKENS = 1024


@dataclass
class Job:
    audio_path: Path
    template_path: Path
    transcript_path: Path
    json_path: Path
    md_path: Path


# ---------------------------------------------------------------------------
# Utilidades
# ---------------------------------------------------------------------------

def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN


def fmt_ts(seconds: float) -> str:
    s = int(seconds)
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def atomic_write(path: Path, content: str) -> None:
    """Escribe en `<path>.tmp` y renombra: nunca deja archivos parciales."""
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(content, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def load_valid_minuta(path: Path) -> Minuta | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        return Minuta.model_validate_json(path.read_text(encoding="utf-8"))
    except (ValidationError, ValueError, OSError):
        return None


def resolve_template(audio_path: Path) -> Path:
    """Plantilla de enfoque para un audio.

    1. Sufijo __<tipo> en el nombre (ej. reunion__standup.mp3).
    2. Variable PROMPT_TEMPLATE.
    3. Fallback a general.md si la resuelta no existe.
    """
    stem = audio_path.stem
    template_name = stem.rsplit("__", 1)[1] if "__" in stem else PROMPT_TEMPLATE
    template_path = Path(PROMPTS_DIR) / f"{template_name}.md"
    if not template_path.exists():
        print(f"  WARNING: plantilla '{template_path.name}' no existe, usando 'general.md'")
        template_path = Path(PROMPTS_DIR) / "general.md"
    return template_path


# ---------------------------------------------------------------------------
# Fase 1: transcripción
# ---------------------------------------------------------------------------

def extract_audio(video_path: Path, tmp_dir: str) -> Path:
    """Extrae la pista de audio de un video a WAV 16 kHz mono con ffmpeg."""
    wav_path = Path(tmp_dir) / f"{video_path.stem}.wav"
    result = subprocess.run(
        ["ffmpeg", "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", str(wav_path)],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        stderr_tail = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else ""
        raise RuntimeError(f"ffmpeg falló extrayendo audio: {stderr_tail}")
    return wav_path


def transcribe(model, audio_path: Path) -> str:
    """Transcribe con VAD y devuelve líneas `[hh:mm:ss] texto`."""
    kwargs = {}
    if VAD_ENABLED:
        kwargs["vad_parameters"] = {"min_silence_duration_ms": VAD_MIN_SILENCE_MS}
    segments, info = model.transcribe(
        str(audio_path),
        language=LANGUAGE,
        beam_size=WHISPER_BEAM_SIZE,
        condition_on_previous_text=False,
        vad_filter=VAD_ENABLED,
        **kwargs,
    )
    lines = []
    for seg in segments:
        text = seg.text.strip()
        if text:
            lines.append(f"[{fmt_ts(seg.start)}] {text}")
    if VAD_ENABLED and info.duration:
        voiced = info.duration_after_vad if info.duration_after_vad is not None else info.duration
        print(f"  VAD: {fmt_ts(info.duration)} de audio → {fmt_ts(voiced)} con voz")
    return "\n".join(lines)


def run_transcription(jobs: list[Job]) -> list[Job]:
    """Transcribe los jobs que no tienen transcripción. Devuelve los que fallaron."""
    from faster_whisper import WhisperModel  # import diferido: no se carga si no hace falta

    print(
        f"Cargando Whisper '{WHISPER_MODEL}' (device=cuda, compute_type={COMPUTE_TYPE}, "
        f"cpu_threads={WHISPER_CPU_THREADS})..."
    )
    model = WhisperModel(
        WHISPER_MODEL, device="cuda", compute_type=COMPUTE_TYPE, cpu_threads=WHISPER_CPU_THREADS
    )
    print("Modelo cargado.\n")

    failed: list[Job] = []
    phase_start = time.time()
    try:
        for i, job in enumerate(jobs, start=1):
            print(f"[{i}/{len(jobs)}] Transcribiendo {job.audio_path.name}")
            try:
                start = time.time()
                if job.audio_path.suffix.lower() in VIDEO_EXTENSIONS:
                    with tempfile.TemporaryDirectory() as tmp_dir:
                        print("  Video detectado, extrayendo audio con ffmpeg...")
                        transcript = transcribe(model, extract_audio(job.audio_path, tmp_dir))
                else:
                    transcript = transcribe(model, job.audio_path)
                if not transcript.strip():
                    raise RuntimeError("la transcripción quedó vacía (¿audio sin voz o ilegible?)")
                atomic_write(job.transcript_path, transcript + "\n")
                print(
                    f"  Transcripción: {time.time() - start:.1f}s, {len(transcript)} caracteres "
                    f"→ {job.transcript_path.name}\n"
                )
            except Exception as e:
                print(f"  ERROR transcribiendo {job.audio_path.name}: {type(e).__name__}: {e}\n")
                failed.append(job)
    finally:
        # Whisper y el LLM nunca coexisten en la GPU.
        del model
        gc.collect()
        print(f"Fase 1 (transcripción): {time.time() - phase_start:.1f}s. Whisper descargado de la GPU.\n")
    return failed


# ---------------------------------------------------------------------------
# Fase 2: extracción estructurada con Ollama
# ---------------------------------------------------------------------------

def unload_llm() -> None:
    """Descarga el LLM de la GPU (p. ej. tras el smoke test) antes de cargar Whisper."""
    try:
        requests.post(
            f"{OLLAMA_HOST}/api/generate", json={"model": LLM_MODEL, "keep_alive": 0}, timeout=60
        )
        for _ in range(30):
            loaded = requests.get(f"{OLLAMA_HOST}/api/ps", timeout=10).json().get("models") or []
            if not loaded:
                return
            time.sleep(1)
        print("  WARNING: el LLM sigue cargado en GPU antes de la transcripción")
    except requests.RequestException as e:
        print(f"  WARNING: no se pudo verificar la descarga del LLM: {e}")


def ollama_json(
    system: str,
    prompt: str,
    model_cls: type[BaseModel],
    num_ctx: int,
    num_predict: int,
) -> BaseModel:
    """Llama a Ollama con `format` = JSON Schema y valida con Pydantic (1 reintento)."""
    options: dict = {"num_ctx": num_ctx, "num_predict": num_predict, "temperature": 0}
    if NUM_THREAD:
        options["num_thread"] = int(NUM_THREAD)
    if NUM_GPU:
        options["num_gpu"] = int(NUM_GPU)

    payload = {
        "model": LLM_MODEL,
        "system": system,
        "prompt": prompt,
        "format": json_schema(model_cls),
        "stream": False,
        "think": THINK,
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "options": options,
    }

    last_error = ""
    for attempt in (1, 2):
        if attempt == 2:
            payload["prompt"] = (
                f"{prompt}\n\nATENCIÓN: la respuesta anterior no fue válida ({last_error}). "
                "Devolvé un único objeto JSON completo que cumpla exactamente el esquema."
            )
        response = requests.post(f"{OLLAMA_HOST}/api/generate", json=payload, timeout=OLLAMA_TIMEOUT_S)
        # Los modelos sin razonamiento rechazan el parámetro `think`; reintentar sin él.
        if response.status_code == 400 and "think" in response.text.lower() and "think" in payload:
            payload.pop("think")
            response = requests.post(f"{OLLAMA_HOST}/api/generate", json=payload, timeout=OLLAMA_TIMEOUT_S)
        response.raise_for_status()
        data = response.json()

        text = (data.get("response") or "").strip()
        try:
            if not text:
                raise ValueError(f"respuesta vacía (done_reason={data.get('done_reason')})")
            return model_cls.model_validate_json(text)
        except (ValidationError, ValueError) as e:
            last_error = str(e).splitlines()[0][:300]
            if data.get("done_reason") == "length":
                last_error += " — se agotaron los tokens de salida (subí RESPONSE_TOKENS o el contexto)"
            print(f"  WARNING: intento {attempt}/2 inválido: {last_error}")

    raise RuntimeError(f"el LLM no devolvió un JSON válido tras 2 intentos: {last_error}")


def build_system(template: str, tarea: str) -> str:
    return f"{template.strip()}\n\n{tarea}\n\n{REGLAS_EXTRACCION}"


TAREA_UNICA = (
    "Tu tarea: a partir de la transcripción completa de la reunión, extraé la minuta estructurada. "
    "`titulo` es un título breve y descriptivo; `resumen_ejecutivo` tiene de 3 a 5 oraciones."
)
TAREA_MAP = (
    "Tu tarea: la transcripción está dividida en bloques. Recibís UN bloque; extraé solo lo que "
    "aparece en ese bloque. `resumen` tiene de 2 a 4 oraciones sobre lo tratado en el bloque."
)
TAREA_REDUCE = (
    "Tu tarea: recibís minutas parciales (JSON) de bloques consecutivos de la MISMA reunión, en orden. "
    "Consolidalas en una sola minuta: fusioná elementos repetidos o equivalentes (los bloques se "
    "solapan), conservá todos los elementos distintos, y si una tarea aparece con y sin responsable "
    "o fecha, quedate con la versión que los tiene. `titulo` es un título breve y descriptivo de "
    "toda la reunión; `resumen_ejecutivo` tiene de 3 a 5 oraciones."
)
TAREA_REDUCE_PARCIAL = (
    "Tu tarea: recibís minutas parciales (JSON) de bloques consecutivos de la MISMA reunión, en orden. "
    "Consolidalas en una sola minuta parcial sin duplicados (los bloques se solapan); `resumen` tiene "
    "de 3 a 5 oraciones."
)


def split_chunks(transcript: str) -> list[str]:
    """Divide en bloques de ~MAP_CHUNK_TOKENS con ~MAP_OVERLAP_TOKENS de solapamiento,
    cortando siempre en límites de segmento (líneas)."""
    lines = [ln for ln in transcript.splitlines() if ln.strip()]
    max_chars = MAP_CHUNK_TOKENS * CHARS_PER_TOKEN
    overlap_chars = MAP_OVERLAP_TOKENS * CHARS_PER_TOKEN

    chunks: list[str] = []
    start = 0
    while start < len(lines):
        end, size = start, 0
        while end < len(lines) and (end == start or size + len(lines[end]) + 1 <= max_chars):
            size += len(lines[end]) + 1
            end += 1
        chunks.append("\n".join(lines[start:end]))
        if end >= len(lines):
            break
        # Retroceder desde `end` hasta cubrir el solapamiento, sin volver al inicio del bloque.
        next_start, back = end, 0
        while next_start - 1 > start and back < overlap_chars:
            next_start -= 1
            back += len(lines[next_start]) + 1
        start = next_start
    return chunks


def render_partials(group: list[MinutaParcial]) -> str:
    return "\n\n".join(
        f"Minuta parcial del bloque {i}:\n{p.model_dump_json()}" for i, p in enumerate(group, start=1)
    )


def merge_partials(template: str, group: list[MinutaParcial], final: bool):
    """Una llamada al LLM que consolida `group` en una Minuta (final) o en una MinutaParcial."""
    system = build_system(template, TAREA_REDUCE if final else TAREA_REDUCE_PARCIAL)
    model_cls = Minuta if final else MinutaParcial
    return ollama_json(system, render_partials(group), model_cls, NUM_CTX_REDUCE, RESPONSE_TOKENS)


def reduce_partials(template: str, partials: list[MinutaParcial]) -> Minuta:
    """Consolida los parciales en la Minuta final.

    Si no entran juntos en NUM_CTX_REDUCE, se consolidan por grupos consecutivos y se repite
    sobre el resultado. Cada nivel reduce estrictamente la cantidad de parciales (algún grupo
    tiene 2 o más), así que el proceso siempre termina.
    """
    budget = NUM_CTX_REDUCE - RESPONSE_TOKENS
    overhead = estimate_tokens(build_system(template, TAREA_REDUCE)) + 50

    def fits(group: list[MinutaParcial]) -> bool:
        return overhead + estimate_tokens(render_partials(group)) <= budget

    level = 0
    while len(partials) > 1 and not fits(partials):
        level += 1
        groups: list[list[MinutaParcial]] = [[]]
        for p in partials:
            if groups[-1] and not fits(groups[-1] + [p]):
                groups.append([p])
            else:
                groups[-1].append(p)
        if all(len(g) == 1 for g in groups):
            # Cada parcial casi llena el presupuesto: de a pares, aunque excedan un poco.
            groups = [partials[i:i + 2] for i in range(0, len(partials), 2)]
            print(
                "  AVISO: cada parcial casi llena NUM_CTX_REDUCE; se consolida de a pares "
                "(subí NUM_CTX_REDUCE o bajá MAP_CHUNK_TOKENS)"
            )
        if len(groups) == 1:
            break  # un único grupo: directo a la consolidación final, sin paso intermedio
        print(
            f"  Reduce nivel {level}: {len(partials)} parciales no entran juntos; "
            f"consolidando en {len(groups)} grupos"
        )
        partials = [merge_partials(template, g, final=False) if len(g) > 1 else g[0] for g in groups]

    return merge_partials(template, partials, final=True)


def extract_minuta(template: str, transcript: str) -> Minuta:
    single_system = build_system(template, TAREA_UNICA)
    single_prompt = f"Transcripción de la reunión:\n{transcript}"
    prompt_tokens = estimate_tokens(single_system) + estimate_tokens(single_prompt)

    if prompt_tokens <= NUM_CTX_REDUCE - RESPONSE_TOKENS:
        print(f"  Llamada única: ~{prompt_tokens} tokens de entrada, num_ctx={NUM_CTX_REDUCE}")
        start = time.time()
        minuta = ollama_json(single_system, single_prompt, Minuta, NUM_CTX_REDUCE, RESPONSE_TOKENS)
        print(f"  Extracción: {time.time() - start:.1f}s")
        return minuta

    chunks = split_chunks(transcript)
    print(
        f"  Map: {len(chunks)} bloques (~{prompt_tokens} tokens de entrada > "
        f"{NUM_CTX_REDUCE - RESPONSE_TOKENS} disponibles en una sola llamada)"
    )
    map_system = build_system(template, TAREA_MAP)
    partials: list[MinutaParcial] = []
    start = time.time()
    for i, chunk in enumerate(chunks, start=1):
        prompt = f"Bloque {i} de {len(chunks)} de la transcripción:\n{chunk}"
        used = estimate_tokens(map_system) + estimate_tokens(prompt)
        # El bloque y su respuesta comparten NUM_CTX_MAP: la salida se acota a lo que queda.
        num_predict = max(MIN_MAP_RESPONSE_TOKENS, min(RESPONSE_TOKENS, NUM_CTX_MAP - used))
        t = time.time()
        partials.append(ollama_json(map_system, prompt, MinutaParcial, NUM_CTX_MAP, num_predict))
        print(f"    Bloque {i}/{len(chunks)}: ~{used} tokens, {time.time() - t:.1f}s")
    print(f"  Map: {time.time() - start:.1f}s")

    start = time.time()
    print(f"  Reduce: consolidando {len(partials)} parciales, num_ctx={NUM_CTX_REDUCE}")
    minuta = reduce_partials(template, partials)
    print(f"  Reduce: {time.time() - start:.1f}s")
    return minuta


# ---------------------------------------------------------------------------
# Batch
# ---------------------------------------------------------------------------

def main() -> None:
    audio_dir = Path(AUDIO_DIR)
    output_dir = Path(OUTPUT_DIR)
    output_dir.mkdir(parents=True, exist_ok=True)

    audio_files = sorted(
        p
        for p in audio_dir.iterdir()
        if p.is_file() and not p.name.startswith(".") and p.suffix.lower() in AUDIO_EXTENSIONS
    )
    if not audio_files:
        print(f"No se encontraron audios en {audio_dir}. Nada que hacer.")
        return

    pending: list[Job] = []
    for p in audio_files:
        json_path = output_dir / f"{p.stem}_notas.json"
        md_path = output_dir / f"{p.stem}_notas.md"
        minuta = load_valid_minuta(json_path)
        if minuta is not None:
            if not md_path.exists() or md_path.stat().st_size == 0:
                atomic_write(md_path, render_markdown(minuta))
                print(f"Saltando {p.name}: {json_path.name} válido (se regeneró {md_path.name})")
            else:
                print(f"Saltando {p.name}: ya existe {json_path.name} válido")
            continue
        if json_path.exists():
            print(f"Reprocesando {p.name}: {json_path.name} vacío o inválido")
        pending.append(
            Job(
                audio_path=p,
                template_path=Path(),
                transcript_path=output_dir / f"{p.stem}_transcripcion.txt",
                json_path=json_path,
                md_path=md_path,
            )
        )

    skipped = len(audio_files) - len(pending)
    if not pending:
        print(f"Los {skipped} archivo(s) ya tienen su minuta. Nada que hacer.")
        return

    total = len(pending)
    print(
        f"Encontrados {len(audio_files)} archivo(s) en {audio_dir}: "
        f"{total} sin minuta (se procesan ahora), {skipped} ya con minuta\n"
    )

    failed: list[Job] = []

    # Fase 1: transcribir solo lo que no tiene transcripción reutilizable.
    to_transcribe = []
    for job in pending:
        tp = job.transcript_path
        if tp.exists() and tp.stat().st_size > 0:
            print(f"Reutilizando transcripción de {job.audio_path.name}: {tp.name}")
        else:
            to_transcribe.append(job)
    if to_transcribe:
        print(f"\n== Fase 1: transcripción de {len(to_transcribe)} archivo(s) ==\n")
        unload_llm()
        failed += run_transcription(to_transcribe)
    else:
        print("Todas las transcripciones están disponibles: no se carga Whisper.\n")

    # Fase 2: extracción estructurada.
    jobs = [j for j in pending if j not in failed]
    print(f"== Fase 2: extracción estructurada de {len(jobs)} archivo(s) con {LLM_MODEL} ==\n")
    phase_start = time.time()
    ok = 0
    for i, job in enumerate(jobs, start=1):
        print(f"[{i}/{len(jobs)}] Minuta de {job.audio_path.name}")
        try:
            job.template_path = resolve_template(job.audio_path)
            print(f"  Plantilla: {job.template_path.name}")
            template = job.template_path.read_text(encoding="utf-8")
            transcript = job.transcript_path.read_text(encoding="utf-8").strip()
            if not transcript:
                raise RuntimeError(f"{job.transcript_path.name} está vacío")

            minuta = extract_minuta(template, transcript)
            # El .md primero: si existe el .json, el .md ya está completo.
            atomic_write(job.md_path, render_markdown(minuta))
            atomic_write(
                job.json_path,
                json.dumps(minuta.model_dump(mode="json"), ensure_ascii=False, indent=2) + "\n",
            )
            print(f"  OK: {job.json_path.name} + {job.md_path.name}\n")
            ok += 1
        except requests.RequestException as e:
            print(f"  ERROR llamando a Ollama para {job.audio_path.name}: {e}\n")
            failed.append(job)
        except Exception as e:
            print(f"  ERROR procesando {job.audio_path.name}: {type(e).__name__}: {e}\n")
            failed.append(job)
    print(f"Fase 2 (extracción): {time.time() - phase_start:.1f}s\n")

    print(f"Listo: {ok} minuta(s) generada(s), {len(failed)} con error.")
    if failed:
        print("Con error: " + ", ".join(j.audio_path.name for j in failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
