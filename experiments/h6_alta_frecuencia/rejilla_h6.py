"""Rejilla temporal causal con aritmética racional exacta (H6).

Sustituye a la selección flotante de `predicciones.sampled_frames` cuando se
derivan muestras de una caché ya extraída: el error de acumulación flotante
del intervalo (1e9/30 no es representable) retenía frames extra en bordes
exactos de rejilla (fuentes POS uniformes a 60/120 FPS).

Semántica (idéntica en intención a la original, sin flotantes):
- Rejilla desde 0 con paso exacto `intervalo = 1e9 / fps` (Fraction).
- Se conserva el primer frame con `timestamp_ns + 1/2 >= punto_de_rejilla`
  (tolerancia de medio nanosegundo para timestamps enteros redondeados).
- Tras conservar, la rejilla avanza más allá de ese timestamp (con la misma
  tolerancia), así que cada slot produce como máximo un frame y ningún slot
  se reutiliza. Sin interpolar ni repetir frames; sin usar reloj de proceso.
"""

from fractions import Fraction
from typing import Any, Iterable, Iterator, Sequence

_TOL = Fraction(1, 2)  # medio nanosegundo, exacto


def intervalo_exact(fps) -> Fraction:
    """Paso de rejilla en nanosegundos como fracción exacta."""
    return Fraction(1_000_000_000, 1) / Fraction(str(fps))


def indices_seleccionados(timestamps_ns: Sequence[int], fps) -> list[int]:
    """Posiciones seleccionadas por la rejilla entera sobre una lista de ts."""
    intervalo = intervalo_exact(fps)
    seleccion = []
    k = 0
    anterior = None
    for pos, ts in enumerate(timestamps_ns):
        if isinstance(ts, bool) or not isinstance(ts, int) or ts < 0:
            raise ValueError("timestamp debe ser entero no negativo")
        if anterior is not None and ts <= anterior:
            raise ValueError("los timestamps deben ser estrictamente crecientes")
        anterior = ts
        ts_tol = Fraction(ts) + _TOL
        if ts_tol >= k * intervalo:
            seleccion.append(pos)
            while k * intervalo <= ts_tol:
                k += 1
    return seleccion


def sampled_frames_entera(
    frames: Iterable[tuple[int, int, Any]], *, sample_fps
) -> Iterator[tuple[int, int, Any]]:
    """Como sampled_frames (causal, sin interpolar) pero con rejilla racional."""
    intervalo = intervalo_exact(sample_fps)
    k = 0
    prev_ts = None
    prev_idx = None
    for frame_index, timestamp_ns, frame in frames:
        if isinstance(frame_index, bool) or not isinstance(frame_index, int) or frame_index < 0:
            raise ValueError("frame_index debe ser entero no negativo")
        if isinstance(timestamp_ns, bool) or not isinstance(timestamp_ns, int) or timestamp_ns < 0:
            raise ValueError("timestamp_ns debe ser entero no negativo")
        if prev_ts is not None and timestamp_ns <= prev_ts:
            raise ValueError("los timestamps originales deben ser estrictamente crecientes")
        if prev_idx is not None and frame_index <= prev_idx:
            raise ValueError("los índices originales deben ser estrictamente crecientes")
        prev_ts, prev_idx = timestamp_ns, frame_index
        ts_tol = Fraction(timestamp_ns) + _TOL
        if ts_tol >= k * intervalo:
            yield frame_index, timestamp_ns, frame
            while k * intervalo <= ts_tol:
                k += 1


def seleccionar_registros(records: Sequence[dict], fps) -> list[dict]:
    """Subconjunto de registros [{frame_index, timestamp_ns, ...}] por rejilla.

    fps=None devuelve todos los registros (frecuencia máxima de la maestra).
    """
    if fps is None:
        return list(records)
    ts = [int(r["timestamp_ns"]) for r in records]
    return [records[i] for i in indices_seleccionados(ts, fps)]
