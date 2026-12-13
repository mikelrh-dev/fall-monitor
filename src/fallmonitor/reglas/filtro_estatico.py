"""Filtro minimo de detecciones estaticas de baja confianza (fantasmas).

Observa las detecciones YA asociadas por el tracker del motor (por
``track_id``) y decide, por pista, si siguen admitiendose hacia el detector
de caidas y el visor. Nace de la supresion estatica historica del motor
acumulativo, con dos diferencias deliberadas:

- Actua a la entrada del motor (las detecciones suprimidas no crean contexto
  de caida ni llegan a permanencia/dibujo), no solo anula la caida.
- Es reversible: si la confianza sube, el centro se desplaza o el aspecto
  deja de ser de pie, la pista se readmite en el mismo fotograma.

La inmovilidad por si sola nunca suprime: exige conjuntamente edad minima,
centro casi fijo, confianza media baja y aspecto de pie.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass
class _Stats:
    first_ns: int
    n: int = 0
    det_sum: float = 0.0
    aspect_sum: float = 0.0
    height_sum: float = 0.0
    min_cx: float = math.inf
    max_cx: float = -math.inf
    min_cy: float = math.inf
    max_cy: float = -math.inf
    suppressed: bool = False


class FiltroEstaticoPistas:
    """Supresion reversible de pistas estaticas de baja confianza."""

    def __init__(
        self,
        *,
        enabled: bool = False,
        min_dur_ns: int = 400_000_000,
        max_range_rel: float = 0.10,
        max_det_mean: float = 0.72,
        max_aspect: float = 1.0,
    ) -> None:
        self._enabled = bool(enabled)
        self._min_dur_ns = int(min_dur_ns)
        self._max_range_rel = float(max_range_rel)
        self._max_det_mean = float(max_det_mean)
        self._max_aspect = float(max_aspect)
        self._stats: dict[int, _Stats] = {}
        self.suppressed_total = 0

    @property
    def activo(self) -> bool:
        return self._enabled

    def reset(self) -> None:
        self._stats.clear()
        self.suppressed_total = 0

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
        mean_h = max(st.height_sum / st.n, 1e-6)
        rng = max(st.max_cx - st.min_cx, st.max_cy - st.min_cy) / mean_h
        return not (det_mean < self._max_det_mean and aspect_mean < self._max_aspect
                    and rng < self._max_range_rel)

    def limpiar(self, active_ids) -> None:
        for tid in [t for t in self._stats if t not in active_ids]:
            del self._stats[tid]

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
            st = _Stats(first_ns=event_ns)
            self._stats[track_id] = st
        st.n += 1
        st.det_sum += float(detection.confidence)
        st.aspect_sum += w / h
        st.height_sum += h
        st.min_cx = min(st.min_cx, cx); st.max_cx = max(st.max_cx, cx)
        st.min_cy = min(st.min_cy, cy); st.max_cy = max(st.max_cy, cy)
        det_mean = st.det_sum / st.n
        aspect_mean = st.aspect_sum / st.n
        # Rango del centro en px normalizado por la altura media (misma
        # metrica que la supresion estatica historica): estable frente a
        # cambios de tamano de la caja, a diferencia de la diagonal.
        mean_h = max(st.height_sum / st.n, 1e-6)
        rng = max(st.max_cx - st.min_cx, st.max_cy - st.min_cy) / mean_h
        if st.suppressed:
            if (det_mean >= self._max_det_mean or rng >= self._max_range_rel
                    or aspect_mean >= self._max_aspect):
                st.suppressed = False
                return True  # liberada este frame: no reevaluar supresion ya
            return False
        if event_ns - st.first_ns >= self._min_dur_ns:
            if rng < self._max_range_rel and det_mean < self._max_det_mean and aspect_mean < self._max_aspect:
                st.suppressed = True
                self.suppressed_total += 1
                return False
        return True
