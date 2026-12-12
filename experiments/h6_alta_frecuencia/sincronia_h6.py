"""Lógica temporal de sincronía (pura, sobre series de postura estabilizada).

Funciones de diagnóstico/variantes H6 (sin motor): operan sobre listas
[(timestamp_ns, postura)] en orden temporal de un mismo track.

- `aceptada_por_estabilizada`: una confirmación del detector solo se acepta
  cuando la postura ESTABILIZADA lleva ≥persistencia en LYING (el reloj de
  confirmación corre sobre la misma señal que fija el estado). Si aún no
  persistió, se acepta en la primera muestra posterior (≤espera_max) en que
  el spell la cumpla; si nunca, no se acepta. Un hueco >hueco_max_ns o una
  muestra no-LYING (incl. UNKNOWN) reinicia el spell.
- `recuperacion_erecta_sostenida`: existe recuperación física si tras
  confirmar hay una muestra erecta (STANDING/SITTING) en el plazo y su
  ventana de 500 ms está observada (última muestra ≥t+400ms, gaps ≤250ms),
  sin LYING y con ≥50 % de muestras erectas. UNKNOWN nunca acredita;
  sin cobertura no se acredita (censura).
"""

from typing import Sequence

ERECTA = {"STANDING", "SITTING"}


def _duracion_spell_hasta(posturas, idx, hueco_max_ns):
    """Duración (ns) del spell LYING que termina en la muestra idx (0 si no)."""
    if posturas[idx][1] != "LYING":
        return 0
    inicio = posturas[idx][0]
    j = idx
    while j > 0:
        t_prev, p_prev = posturas[j - 1]
        if p_prev != "LYING":
            break
        if posturas[j][0] - t_prev > hueco_max_ns:
            break
        inicio = t_prev
        j -= 1
    return posturas[idx][0] - inicio


def aceptada_por_estabilizada(posturas, confirm_ts, *, persistencia_ns=62_500_000,
                              espera_max_ns=1_000_000_000, hueco_max_ns=350_000_000):
    """(aceptada: bool, ts_aceptacion: int|None) según spell estabilizado."""
    if not posturas:
        return False, None
    ultimo = None
    for i, (ts, _p) in enumerate(posturas):
        if ts <= confirm_ts:
            ultimo = i
        if ts >= confirm_ts:
            break
    if ultimo is None:
        return False, None
    if _duracion_spell_hasta(posturas, ultimo, hueco_max_ns) >= persistencia_ns:
        return True, confirm_ts
    for i in range(ultimo + 1, len(posturas)):
        ts = posturas[i][0]
        if ts > confirm_ts + espera_max_ns:
            break
        if _duracion_spell_hasta(posturas, i, hueco_max_ns) >= persistencia_ns:
            return True, ts
    return False, None


def recuperacion_erecta_sostenida(posturas, confirm_ts, *, plazo_ns=1_000_000_000,
                                  ventana_ns=500_000_000, cobertura_min_ns=400_000_000,
                                  gap_max_ns=250_000_000):
    """True si hay recuperación erecta sostenida observable en el plazo."""
    for t_post, postura in posturas:
        if t_post <= confirm_ts:
            continue
        if t_post > confirm_ts + plazo_ns:
            break
        if postura not in ERECTA:
            continue
        ventana = [(t, p) for t, p in posturas if t_post <= t <= t_post + ventana_ns]
        if not ventana or ventana[-1][0] < t_post + cobertura_min_ns:
            continue  # sin cobertura suficiente: no acreditar
        if any(p == "LYING" for _, p in ventana):
            continue
        if any(b[0] - a[0] > gap_max_ns for a, b in zip(ventana, ventana[1:])):
            continue  # hueco sin observación dentro de la ventana
        positivas = sum(1 for _, p in ventana if p in ERECTA)
        if positivas / len(ventana) < 0.5:
            continue
        return True
    return False
