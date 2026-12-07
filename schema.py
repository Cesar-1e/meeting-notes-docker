"""Esquema de la minuta estructurada.

`Minuta` es la fuente de verdad (`<nombre>_notas.json`); `MinutaParcial` es lo que
devuelve cada bloque en la fase Map. Los JSON Schema que se mandan a Ollama en el
parámetro `format` salen de estos modelos, y el Markdown se renderiza desde el JSON.
"""

from __future__ import annotations

import copy
from typing import Any

from pydantic import BaseModel, ConfigDict, field_validator


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


# Marcadores que el modelo a veces usa en lugar de null.
_SIN_DATO = {"", "n/a", "na", "null", "none", "ninguno", "ninguna", "no especificado",
             "no especificada", "no mencionado", "no mencionada", "sin asignar", "sin fecha",
             "desconocido", "-", "—"}


class Tarea(_Base):
    descripcion: str
    responsable: str | None
    fecha_limite: str | None

    @field_validator("responsable", "fecha_limite")
    @classmethod
    def _normalizar_vacios(cls, v: str | None) -> str | None:
        if v is None:
            return None
        v = v.strip()
        return None if v.lower().strip(".") in _SIN_DATO else v


class Minuta(_Base):
    titulo: str
    resumen_ejecutivo: str
    temas: list[str]
    decisiones: list[str]
    tareas: list[Tarea]
    bloqueos: list[str]
    preguntas_abiertas: list[str]
    etiquetas: list[str]


class MinutaParcial(_Base):
    resumen: str
    temas: list[str]
    decisiones: list[str]
    tareas: list[Tarea]
    bloqueos: list[str]
    preguntas_abiertas: list[str]
    etiquetas: list[str]


# Reglas comunes a todas las llamadas al LLM. La plantilla del tipo de reunión
# define el enfoque; la forma de la salida la impone el esquema.
REGLAS_EXTRACCION = """\
Reglas de extracción (obligatorias):
- Respondé únicamente con un objeto JSON que cumpla el esquema indicado, en español.
- Basate solo en lo que se dice en la transcripción; no agregues información externa.
- No inventes responsables ni fechas: si no se mencionan explícitamente, usá null.
- Si una categoría no tiene contenido en la reunión, devolvé una lista vacía.
- Cada elemento de una lista debe ser una frase concreta y autocontenida, sin repetir otros elementos.
- Las etiquetas son palabras clave cortas (1 a 3 palabras) que describen los temas de la reunión.
"""


def _inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Reemplaza los `$ref` a `$defs` por su definición.

    Ollama convierte el esquema en una gramática; un esquema autocontenido y sin
    referencias es el caso más robusto.
    """
    defs = schema.get("$defs", {})

    def resolve(node: Any) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref")
            if isinstance(ref, str) and ref.startswith("#/$defs/"):
                return resolve(copy.deepcopy(defs[ref.split("/")[-1]]))
            return {k: resolve(v) for k, v in node.items() if k != "$defs"}
        if isinstance(node, list):
            return [resolve(item) for item in node]
        return node

    return resolve(schema)


def json_schema(model: type[BaseModel]) -> dict[str, Any]:
    """JSON Schema del modelo, listo para el parámetro `format` de Ollama."""
    return _inline_refs(model.model_json_schema())


def _lista(titulo: str, items: list[str]) -> list[str]:
    if not items:
        return []
    return [f"## {titulo}", "", *(f"- {item}" for item in items), ""]


def render_markdown(minuta: Minuta) -> str:
    """Renderiza la minuta a Markdown. Las secciones vacías se omiten."""
    lineas: list[str] = [f"# {minuta.titulo.strip() or 'Minuta de reunión'}", ""]

    if minuta.etiquetas:
        lineas += [" ".join(f"`{e}`" for e in minuta.etiquetas), ""]

    if minuta.resumen_ejecutivo.strip():
        lineas += ["## Resumen ejecutivo", "", minuta.resumen_ejecutivo.strip(), ""]

    lineas += _lista("Temas tratados", minuta.temas)
    lineas += _lista("Decisiones", minuta.decisiones)

    if minuta.tareas:
        lineas += ["## Tareas", ""]
        for t in minuta.tareas:
            responsable = t.responsable or "sin asignar"
            fecha = t.fecha_limite or "sin fecha"
            lineas.append(
                f"- [ ] {t.descripcion} — **Responsable:** {responsable} · **Fecha:** {fecha}"
            )
        lineas.append("")

    lineas += _lista("Bloqueos", minuta.bloqueos)
    lineas += _lista("Preguntas abiertas", minuta.preguntas_abiertas)

    return "\n".join(lineas).rstrip() + "\n"
