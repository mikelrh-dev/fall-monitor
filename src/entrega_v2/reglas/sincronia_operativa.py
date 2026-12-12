"""Predicados temporales de sincronía operativa (C2/C3, funciones puras).

Operan sobre series de postura estabilizada [(ts_ns, Posture)] de un track:
- `expira_por_unknown`: un candidato no debe acreditar continuidad física a
  través de una racha UNKNOWN más larga que el umbral (la incertidumbre no
  es continuidad ni recuperación). Con umbral 0 el predicado nunca expira
  por esta vía (equivalencia con el comportamiento actual desactivado).
- `track_adulto`: madurez de un track por EDAD temporal, no por conteo de
  frames (equivalente a cualquier tasa de muestreo).
Sin estado: el consumidor decide qué hacer con el veredicto.
"""


def expira_por_unknown(posturas, inicio_candidato_ns, confirm_ts, *, umbral_ns=500_000_000):
    """True si hay una racha UNKNOWN >umbral entre inicio y confirmación."""
    if umbral_ns <= 0:
        return False
    inicio_racha = None
    ultimo_unknown = None
    for ts, postura in posturas:
        if ts < inicio_candidato_ns or ts > confirm_ts:
            continue
        if postura == "UNKNOWN":
            if inicio_racha is None:
                inicio_racha = ts
            ultimo_unknown = ts
        else:
            if inicio_racha is not None and ultimo_unknown - inicio_racha > umbral_ns:
                return True
            inicio_racha = None
            ultimo_unknown = None
    # Racha aún abierta al confirmar: su duración acreditada llega a confirm_ts.
    return bool(inicio_racha is not None and confirm_ts - inicio_racha > umbral_ns)


def track_adulto(primera_obs_ns: int, ahora_ns: int, *, min_age_ns: int) -> bool:
    """True si el track lleva observándose al menos min_age_ns (tiempo real)."""
    return ahora_ns - primera_obs_ns >= min_age_ns
