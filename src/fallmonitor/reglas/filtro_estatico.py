"""Filtro minimo de detecciones estaticas de baja confianza (fantasmas).

Observa las detecciones YA asociadas por el tracker del motor (por
``track_id``) y decide, por pista, si siguen admitiendose hacia el detector
de caidas y el visor. Tiene dos propiedades deliberadas:

- Actua a la entrada del motor (las detecciones suprimidas no crean contexto
  de caida ni llegan a permanencia/dibujo), no solo anula la caida.
- Es reversible: si la confianza sube, el centro se desplaza o el aspecto
  deja de ser de pie, la pista se readmite en el mismo fotograma.

La inmovilidad por si sola nunca suprime: exige conjuntamente edad minima,
centro casi fijo, confianza media baja y aspecto de pie.

La sospecha se hereda entre track_ids por proximidad espacial de la caja:
en camara el tracker cambia de identificador sobre el mismo objeto
estatico (al entrar/salir se reinterpreta la ropa), y sin herencia cada
ID nuevo escapaba a la supresion acumulada. Las estadisticas inactivas se
conservan durante `retention_ns` y un track nuevo en el mismo sitio las
adopta; la liberacion por movimiento/confianza/aspecto no cambia.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field


@dataclass
class _Stats:
    first_ns: int
    n: int = 0
    det_sum: float = 0.0
    aspect_sum: float = 0.0
    height_sum: float = 0.0
    suppressed: bool = False
    recientes: deque = field(default_factory=deque)
    last_ns: int = 0
    cx: float = 0.0
    cy: float = 0.0
    activo: bool = True


class FiltroEstaticoPistas:
    """Supresion reversible de pistas estaticas de baja confianza."""

    # Misma plausibilidad de "misma cosa en el mismo sitio" que la
    # herencia episodica del motor: centro a <=0,75 alturas y alturas
    # comparables (ratio >= 0,5).
    _HERENCIA_DIST_REL_MAX = 0.75
    _HERENCIA_HEIGHT_RATIO_MIN = 0.5

    def __init__(
        self,
        *,
        enabled: bool = False,
        min_dur_ns: int = 400_000_000,
        max_range_rel: float = 0.10,
        max_det_mean: float = 0.72,
        max_aspect: float = 1.0,
        retention_ns: int = 15_000_000_000,
        range_window_ns: int = 2_000_000_000,
    ) -> None:
        self._enabled = bool(enabled)
        self._min_dur_ns = int(min_dur_ns)
        self._max_range_rel = float(max_range_rel)
        self._max_det_mean = float(max_det_mean)
        self._max_aspect = float(max_aspect)
        self._retention_ns = max(0, int(retention_ns))
        self._range_window_ns = max(0, int(range_window_ns))
        self._stats: dict[int, _Stats] = {}
        self.suppressed_total = 0

    @property
    def activo(self) -> bool:
        """True si el filtro está activo para este track."""
        return self._enabled

    def reset(self) -> None:
        """Reinicia el estado del filtro (memoria de tracks)."""
        self._stats.clear()
        self.suppressed_total = 0

    def _rango_rel(self, st: _Stats, event_ns: int) -> float:
        """Rango del centro en la ventana reciente, normalizado por altura.

        Historico de por vida bloqueaba la supresion para siempre si el
        track nacia moviendose; con ventana reciente, un objeto que se
        queda quieto vuelve a parecer estatico a los `range_window_ns`.
        """
        recientes = [(cx, cy, h) for ts, cx, cy, h in st.recientes
                     if 0 <= event_ns - ts <= self._range_window_ns]
        if not recientes:
            return 0.0
        mean_h = max(sum(h for _, _, h in recientes) / len(recientes), 1e-6)
        rango = max(
            max(cx for cx, _, _ in recientes) - min(cx for cx, _, _ in recientes),
            max(cy for _, cy, _ in recientes) - min(cy for _, cy, _ in recientes),
        )
        return rango / mean_h

    def visible(self, track_id: int, event_ns: int) -> bool:
        """Si el track debe dibujarse ya (sin retener detecciones fiables).

        Un track recien nacido con stats de sospecha (misma conjuncion que
        la supresion, pero aun sin edad para confirmar) se retiene solo en
        el dibujo hasta cumplir la edad minima o liberar por confianza
        media/movimiento/aspecto. El motor lo procesa desde el primer frame.

        Ademas, todo track con menos de 3 observaciones y confianza media
        baja no se dibuja aun, sea cual sea su aspecto: los fantasmas de
        1-2 frames con caja ancha (aspecto >= 1) escapaban a la conjuncion
        anterior y parpadeaban un frame. Es solo dibujo: la admision al
        motor (`actualizar`) no cambia, asi que una persona real de baja
        confianza inicial se incorpora al dibujo a lo sumo 2 frames mas
        tarde y una fiable (>= umbral) se dibuja al instante.
        """
        if not self._enabled:
            return True
        st = self._stats.get(track_id)
        if st is None or st.suppressed:
            return False
        det_mean = st.det_sum / st.n
        if st.n < 3 and det_mean < self._max_det_mean:
            return False
        if event_ns - st.first_ns >= self._min_dur_ns:
            return True
        aspect_mean = st.aspect_sum / st.n
        rng = self._rango_rel(st, event_ns)
        return not (det_mean < self._max_det_mean and aspect_mean < self._max_aspect
                    and rng < self._max_range_rel)

    def resumen(self, track_id: int, event_ns: int) -> dict | None:
        """Stats que deciden la supresion de un track, para diagnostico.

        Solo lectura: permite ver en vivo que condicion de la conjuncion
        (confianza media, aspecto, rango reciente, edad) impide suprimir
        un fantasma persistente, en vez de adivinarlo.
        """
        if not self._enabled:
            return None
        st = self._stats.get(track_id)
        if st is None or st.n == 0:
            return None
        return {
            "n": st.n,
            "det_mean": st.det_sum / st.n,
            "aspect_mean": st.aspect_sum / st.n,
            "rango_rel": self._rango_rel(st, event_ns),
            "suprimido": st.suppressed,
            "edad_s": max(0, event_ns - st.first_ns) / 1e9,
        }

    def limpiar(self, active_ids, event_ns: int | None = None) -> None:
        """Marca inactivas las pistas ausentes; borra solo las caducadas.

        Sin `event_ns` conserva el borrado inmediato historico. Con
        `event_ns`, una pista inactiva se conserva hasta `retention_ns`
        desde su ultima observacion para que un ID nuevo en el mismo
        sitio pueda heredar su sospecha.
        """
        for tid in list(self._stats):
            st = self._stats[tid]
            st.activo = tid in active_ids
            if st.activo:
                continue
            if event_ns is None or event_ns - st.last_ns > self._retention_ns:
                del self._stats[tid]

    def _heredar(self, track_id: int, bbox, event_ns: int) -> _Stats | None:
        """Adopta las stats inactivas mas cercanas espacialmente, si las hay."""
        height_new = bbox[3] - bbox[1]
        if height_new <= 0:
            return None
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        best_tid: int | None = None
        best_rel = self._HERENCIA_DIST_REL_MAX
        for tid, old in list(self._stats.items()):
            if old.activo or event_ns - old.last_ns > self._retention_ns:
                continue
            mean_h = old.height_sum / max(old.n, 1)
            if mean_h <= 0:
                continue
            if min(height_new, mean_h) / max(height_new, mean_h) < self._HERENCIA_HEIGHT_RATIO_MIN:
                continue
            dist_rel = math.hypot(cx - old.cx, cy - old.cy) / max(height_new, mean_h)
            if dist_rel <= best_rel:
                best_rel = dist_rel
                best_tid = tid
        if best_tid is None:
            return None
        st = self._stats.pop(best_tid)
        self._stats[track_id] = st
        return st

    def actualizar(self, track_id: int, detection, event_ns: int) -> bool:
        """Actualiza stats con la observacion; True si se admite este frame."""
        if not self._enabled:
            return True
        bbox = detection.bbox
        w = max(bbox[2] - bbox[0], 1e-6)
        h = max(bbox[3] - bbox[1], 1e-6)
        cx = (bbox[0] + bbox[2]) / 2.0
        cy = (bbox[1] + bbox[3]) / 2.0
        st = self._stats.get(track_id)
        if st is None:
            st = self._heredar(track_id, bbox, event_ns)
            if st is None:
                st = _Stats(first_ns=event_ns)
                self._stats[track_id] = st
        st.activo = True
        st.last_ns = event_ns
        st.cx = cx
        st.cy = cy
        st.n += 1
        st.det_sum += float(detection.confidence)
        st.aspect_sum += w / h
        st.height_sum += h
        st.recientes.append((event_ns, cx, cy, h))
        while st.recientes and event_ns - st.recientes[0][0] > self._range_window_ns:
            st.recientes.popleft()
        det_mean = st.det_sum / st.n
        aspect_mean = st.aspect_sum / st.n
        rng = self._rango_rel(st, event_ns)
        if st.suppressed:
            if (det_mean >= self._max_det_mean or rng >= self._max_range_rel
                    or aspect_mean >= self._max_aspect):
                st.suppressed = False
                return True
            return False
        if event_ns - st.first_ns >= self._min_dur_ns:
            if rng < self._max_range_rel and det_mean < self._max_det_mean and aspect_mean < self._max_aspect:
                st.suppressed = True
                self.suppressed_total += 1
                return False
        return True
