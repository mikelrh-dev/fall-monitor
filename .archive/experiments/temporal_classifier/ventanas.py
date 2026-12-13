"""Causal windows over per-track histories with weak event-level labels.

Methodology contract (see README.md):

* A window ending at ``fin_ns`` only contains observations with
  ``event_ns <= fin_ns``. No future observation ever enters a window.
* The only label available today is the *event* label (``fall`` /
  ``not_fallen``). Accepting a window inherits that event label weakly:
  most windows of a fall event are not themselves a fall (multiple-instance
  learning setup). Nothing here invents a fall instant.
* ``mixed`` events are excluded by default from the binary problem.
* Groups for splitting are the event's ``subject``/``group`` metadata, so
  future training can keep related sequences together (see
  ``clasificadores.comprobar_sin_fugas``). Official splits are not touched.
"""

from __future__ import annotations

from dataclasses import dataclass

from .caracteristicas import ObservacionPose, extraer_caracteristicas_track


@dataclass(frozen=True)
class VentanaTemporal:
    """One causal window of one track of one event."""

    event_id: str
    track_id: int
    inicio_ns: int
    fin_ns: int
    duracion_solicitada_s: float
    duracion_real_s: float
    etiqueta_evento: str
    sujeto: str
    grupo: str
    dataset: str
    indices: tuple[int, ...]


ETIQUETAS_BINARIAS = {"fall": 1, "not_fallen": 0}


def generar_ventanas(
    observaciones_por_track,
    *,
    evento,
    duraciones_s=(2.0, 4.0, 8.0),
    paso_s: float = 1.0,
    min_obs: int = 3,
    excluir_mixed: bool = True,
) -> list[VentanaTemporal]:
    """Generate causal windows for every track of one event.

    ``evento`` must provide ``event_id``, ``label``, ``subject``, ``group``
    and ``dataset`` (the same metadata the prediction cache headers carry).
    """
    etiqueta = str(evento.get("label", ""))
    if excluir_mixed and etiqueta not in ETIQUETAS_BINARIAS:
        return []
    if paso_s <= 0:
        raise ValueError("paso_s debe ser positivo")

    ventanas: list[VentanaTemporal] = []
    for track_id in sorted(observaciones_por_track):
        ordenadas = sorted(
            observaciones_por_track[track_id], key=lambda o: o.event_ns
        )
        if not ordenadas:
            continue
        for duracion in duraciones_s:
            duracion_ns = int(round(float(duracion) * 1e9))
            ultimo_fin_s: float | None = None
            for indice_fin, observacion in enumerate(ordenadas):
                fin_s = observacion.event_ns / 1e9
                if ultimo_fin_s is not None and fin_s - ultimo_fin_s < paso_s:
                    continue
                inicio_ns = observacion.event_ns - duracion_ns
                indices = tuple(
                    i
                    for i, candidata in enumerate(ordenadas[: indice_fin + 1])
                    if inicio_ns < candidata.event_ns <= observacion.event_ns
                )
                if len(indices) < min_obs:
                    continue
                ultimo_fin_s = fin_s
                ventanas.append(
                    VentanaTemporal(
                        event_id=str(evento["event_id"]),
                        track_id=int(track_id),
                        inicio_ns=inicio_ns,
                        fin_ns=observacion.event_ns,
                        duracion_solicitada_s=float(duracion),
                        duracion_real_s=(
                            ordenadas[indices[-1]].event_ns
                            - ordenadas[indices[0]].event_ns
                        )
                        / 1e9,
                        etiqueta_evento=etiqueta,
                        sujeto=str(evento.get("subject", "")),
                        grupo=str(evento.get("group", "")),
                        dataset=str(evento.get("dataset", "")),
                        indices=indices,
                    )
                )
    return ventanas


def extraer_filas_ventanas(
    observaciones_por_track,
    *,
    evento,
    ajustes_postura=None,
    **kwargs_generacion,
):
    """Build aligned ``(filas, y_debil, grupos, ventanas)`` for a future fit.

    ``y_debil`` repeats the event label on every window (weak supervision);
    ``grupos`` carries the subject so splits can be group-aware. This helper
    only extracts features — it does not train anything.
    """
    etiqueta = str(evento.get("label", ""))
    if etiqueta not in ETIQUETAS_BINARIAS:
        return [], [], [], []
    ventanas = generar_ventanas(observaciones_por_track, evento=evento, **kwargs_generacion)
    ordenadas_por_track = {
        track_id: sorted(observaciones, key=lambda o: o.event_ns)
        for track_id, observaciones in observaciones_por_track.items()
    }
    filas = []
    y_debil = []
    grupos = []
    for ventana in ventanas:
        historial = ordenadas_por_track[ventana.track_id]
        subconjunto = [historial[i] for i in ventana.indices]
        filas.append(
            extraer_caracteristicas_track(
                subconjunto, ajustes_postura=ajustes_postura
            )
        )
        y_debil.append(ETIQUETAS_BINARIAS[etiqueta])
        grupos.append(ventana.sujeto or ventana.event_id)
    return filas, y_debil, grupos, ventanas
