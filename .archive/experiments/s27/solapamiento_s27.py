"""S27/F3 (S-E): solapamiento TP x FP por fuente, erguido previo y racha (T63).

Análisis puramente tabular sobre el diagnóstico causal S26 ya verificado
(``experiments/s25_motor/salidas/diagnostico_c2_s26.json``, 181 eventos
seleccionados: 53 TP_control, 47 FP_C2, 41 FN_C2, 40 TN_control). Sin
motor, sin replay y sin caché: solo se leen campos de resumen de los
eventos TP_control y FP_C2.

Objetivo (S-E de ``docs/PROPUESTAS_ESTRUCTURALES_S26.md``): cuantificar en
qué medida los FP confirmados bajo C2 comparten fuente de activación
recumbente, ausencia de erguido previo y racha estabilizada corta con TP
reales, para decidir si una confirmación efectiva mayor condicionada por
esos campos tiene margen antes de tocar ``src/``.

Campos usados (todos de ``eventos[].resumen``):

- ``activacion_confirmante_source``: fuente del detector
  (``activation_source``) en la primera traza ``activado`` del track que
  confirma; el glue la selecciona, no la inventa.
- ``confirmacion_previo_erecto_estabilizado``: **derivado en el glue**
  (``analizar_casos_o2.py``): ``any`` fila estabilizada STANDING/SITTING del
  track confirmante con ``frame_position`` anterior a la primera posición
  candidata de ese track (o a la confirmación si no hubo candidata);
  ``None`` solo si no hay fila confirmante.
- ``confirmacion_racha_lying_estabilizado_frames``: **derivado en el
  glue**: filas estabilizadas LYING consecutivas hacia atrás desde la
  posición de confirmación en el track confirmante.
- ``confirmacion_frames_lying_estabilizado_previos``: **derivado**:
  posición de confirmación menos posición de la primera fila estabilizada
  LYING previa del track; es un span de posiciones, no continuidad.
- ``estabilizado_lying_longest_frames`` / ``estabilizado_lying_total_frames``:
  resumen O2 de runs estabilizados LYING sumando todos los tracks del
  evento (longitud del run mayor y suma de runs).

Honestidad del proxy (exposición != pérdida): alargar la confirmación solo
pierde un TP si el LYING estabilizado no persiste más allá del umbral
extendido. Con los campos disponibles no se sabe si el run que confirma
continúa después de la confirmación (los runs no llevan posición en el
resumen), así que se reportan dos cotas:

- ``en_riesgo_seguro`` (optimista para la supervivencia): no existe ningún
  run estabilizado LYING lo bastante largo en todo el evento
  (``longest < racha + k``); la confirmación extendida no puede alcanzarse.
- ``posible_retraso``: existe un run largo en algún lugar del evento, pero
  puede no continuar tras la confirmación; el coste exacto de TP solo lo
  puede medir el replay de T64.

La cota estricta alternativa usa ``estabilizado_lying_total_frames``
(suma de todos los tracks): si ``total < racha + k`` la pérdida también es
segura aunque el run largo sea de otro track. ``k`` es el número de frames
estabilizados LYING adicionales exigidos (1 y 2: 125 ms y 250 ms a 8 FPS,
frente a ``lying_confirmation_ns`` = 62,5 ms en C2).

Ejecutar desde la raíz del repositorio:

    python -B experiments/s27/solapamiento_s27.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]

ENTRADA_JSON = (
    ROOT / "experiments" / "s25_motor" / "salidas" / "diagnostico_c2_s26.json"
)
SALIDA_JSON = ROOT / "experiments" / "s27" / "salidas" / "solapamiento_s27.json"

TP = "TP_control"
FP = "FP_C2"
CLASES_ANALIZADAS = (TP, FP)

# Totales del diagnóstico S26 verificado; solo se usan si el JSON no trae
# agregados propios (en ese caso un desajuste aborta con salida distinta de 0).
TP_TOTAL_FALLBACK = 53
FP_TOTAL_FALLBACK = 47

# Frames estabilizados LYING adicionales exigidos por la confirmación extendida.
K_VALORES: tuple[int, ...] = (1, 2)

SUBSETS: tuple[str, ...] = ("R1", "R2", "R3", "R4", "R1b", "R2b", "R3b", "R4b")

DESCRIPCION_SUBSETS: Mapping[str, str] = {
    "R1": "fuente confirmante = recumbent",
    "R2": "sin erguido estabilizado previo (previo_erecto = False)",
    "R3": "recumbent O sin erguido previo",
    "R4": "recumbent Y sin erguido previo",
    "R1b": "R1 Y racha estabilizada <= 1",
    "R2b": "R2 Y racha estabilizada <= 1",
    "R3b": "R3 Y racha estabilizada <= 1",
    "R4b": "R4 Y racha estabilizada <= 1",
}

_ORDEN_PREVIO = {"True": 0, "False": 1, "None": 2}
_ORDEN_RACHA = {"0": 0, "1": 1, ">=2": 2, "sin_dato": 3}


# ---------------------------------------------------------------------------
# Lectura de campos
# ---------------------------------------------------------------------------


def _resumen(evento: Mapping[str, Any]) -> Mapping[str, Any]:
    resumen = evento.get("resumen")
    return resumen if isinstance(resumen, Mapping) else {}


def _entero(valor: Any) -> int | None:
    if isinstance(valor, bool) or valor is None:
        return None
    if isinstance(valor, (int, float)):
        return int(valor)
    return None


def fuente_confirmante(evento: Mapping[str, Any]) -> str | None:
    valor = _resumen(evento).get("activacion_confirmante_source")
    return str(valor) if valor is not None else None


def previo_erecto(evento: Mapping[str, Any]) -> bool | None:
    valor = _resumen(evento).get("confirmacion_previo_erecto_estabilizado")
    if valor is True or valor is False:
        return valor
    return None


def racha_confirmante(evento: Mapping[str, Any]) -> int | None:
    return _entero(_resumen(evento).get("confirmacion_racha_lying_estabilizado_frames"))


def categoria_racha(valor: Any) -> str:
    entero = _entero(valor)
    if entero is None:
        return "sin_dato"
    if entero == 0:
        return "0"
    if entero == 1:
        return "1"
    return ">=2"


def categoria_previo(valor: Any) -> str:
    if valor is True:
        return "True"
    if valor is False:
        return "False"
    return "None"


def _categoria_fuente(valor: Any) -> str:
    return str(valor) if valor is not None else "sin_dato"


# ---------------------------------------------------------------------------
# Tabla cruzada
# ---------------------------------------------------------------------------


def tabla_cruzada(eventos: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Cross-tab TP_control x FP_C2 por fuente x previo_erecto x categoría de racha.

    Cada celda lleva los recuentos y las tasas dentro de su clase
    (tp / total TP, fp / total FP) más la precisión de la celda
    ``fp / (fp + tp)`` (proporción de FP entre los eventos expuestos).
    """
    eventos = list(eventos)
    total_tp = sum(1 for e in eventos if e.get("clase_s26") == TP)
    total_fp = sum(1 for e in eventos if e.get("clase_s26") == FP)
    contador: dict[tuple[str, str, str], dict[str, int]] = {}
    for evento in eventos:
        clase = evento.get("clase_s26")
        if clase not in CLASES_ANALIZADAS:
            continue
        clave = (
            _categoria_fuente(fuente_confirmante(evento)),
            categoria_previo(previo_erecto(evento)),
            categoria_racha(racha_confirmante(evento)),
        )
        celda = contador.setdefault(clave, {"tp": 0, "fp": 0})
        if clase == TP:
            celda["tp"] += 1
        else:
            celda["fp"] += 1

    def orden(clave: tuple[str, str, str]) -> tuple[Any, ...]:
        fuente, previo, racha = clave
        return (fuente, _ORDEN_PREVIO[previo], _ORDEN_RACHA[racha])

    celdas = []
    for fuente, previo, racha in sorted(contador, key=orden):
        tp = contador[(fuente, previo, racha)]["tp"]
        fp = contador[(fuente, previo, racha)]["fp"]
        celdas.append(
            {
                "fuente": fuente,
                "previo_erecto": previo,
                "racha": racha,
                "tp": tp,
                "fp": fp,
                "tasa_tp": round(tp / total_tp, 10) if total_tp else None,
                "tasa_fp": round(fp / total_fp, 10) if total_fp else None,
                "precision_celda": round(fp / (fp + tp), 10) if (fp + tp) else None,
            }
        )
    return {"total_tp": total_tp, "total_fp": total_fp, "celdas": celdas}


# ---------------------------------------------------------------------------
# Subsets candidatos
# ---------------------------------------------------------------------------


def es_subset(nombre: str, evento: Mapping[str, Any]) -> bool:
    """Membership in the candidate restricted subsets R1-R4 and racha variants."""
    if nombre not in SUBSETS:
        raise ValueError(f"subset desconocido: {nombre!r}")
    base_nombre = nombre[:-1] if nombre.endswith("b") else nombre
    recumbente = fuente_confirmante(evento) == "recumbent"
    sin_previo = previo_erecto(evento) is False
    if base_nombre == "R1":
        pertenece = recumbente
    elif base_nombre == "R2":
        pertenece = sin_previo
    elif base_nombre == "R3":
        pertenece = recumbente or sin_previo
    else:
        pertenece = recumbente and sin_previo
    if nombre.endswith("b"):
        racha = racha_confirmante(evento)
        return pertenece and racha is not None and racha <= 1
    return pertenece


def clasificar_riesgo_tp(resumen: Mapping[str, Any], k: int) -> dict[str, Any]:
    """Classify one TP (or FP) event under the extended-confirmation proxy.

    ``k`` = extra consecutive stabilized LYING frames required. The
    optimistic continuity bound is the longest stabilized lying run in the
    event; ``cota_estricta_total`` repeats the check with the total frames.
    """
    racha = _entero(resumen.get("confirmacion_racha_lying_estabilizado_frames"))
    longest = _entero(resumen.get("estabilizado_lying_longest_frames")) or 0
    total = _entero(resumen.get("estabilizado_lying_total_frames"))
    previos = _entero(resumen.get("confirmacion_frames_lying_estabilizado_previos"))
    umbral = racha + k if racha is not None else None
    if racha is None:
        grupo = "sin_dato"
    elif racha >= 2:
        grupo = "no_expuesto"
    elif longest < umbral:
        grupo = "en_riesgo_seguro"
    else:
        grupo = "posible_retraso"
    return {
        "grupo": grupo,
        "k": k,
        "racha": racha,
        "umbral": umbral,
        "continuidad_optimista": longest,
        "total_frames": total,
        "frames_previos": previos,
        "cota_estricta_total": (
            None
            if racha is None or total is None
            else (racha <= 1 and total < umbral)
        ),
    }


def _resumen_riesgo(eventos: Sequence[Mapping[str, Any]], k: int) -> dict[str, Any]:
    grupos: dict[str, list[str]] = {
        "en_riesgo_seguro": [],
        "posible_retraso": [],
        "sin_dato": [],
        "no_expuesto": [],
    }
    estricta: list[str] = []
    for evento in eventos:
        salida = clasificar_riesgo_tp(_resumen(evento), k)
        grupos[salida["grupo"]].append(str(evento.get("event_id")))
        if salida["cota_estricta_total"] is True:
            estricta.append(str(evento.get("event_id")))
    return {
        "seguro": len(grupos["en_riesgo_seguro"]),
        "posible_retraso": len(grupos["posible_retraso"]),
        "sin_dato": len(grupos["sin_dato"]),
        "no_expuesto": len(grupos["no_expuesto"]),
        "cota_estricta_total": len(estricta),
        "ids_seguro": sorted(grupos["en_riesgo_seguro"]),
    }


def evaluar_subset(
    eventos: Iterable[Mapping[str, Any]],
    nombre: str,
    k_valores: Sequence[int] = K_VALORES,
) -> dict[str, Any]:
    """Exposure of one candidate subset on the TP and FP sides."""
    eventos = list(eventos)
    total_tp = sum(1 for e in eventos if e.get("clase_s26") == TP)
    total_fp = sum(1 for e in eventos if e.get("clase_s26") == FP)
    tp_eventos = [
        e
        for e in eventos
        if e.get("clase_s26") == TP and es_subset(nombre, e)
    ]
    fp_eventos = [
        e
        for e in eventos
        if e.get("clase_s26") == FP and es_subset(nombre, e)
    ]
    tp = len(tp_eventos)
    fp = len(fp_eventos)
    tp_riesgo = {f"k{k}": _resumen_riesgo(tp_eventos, k) for k in k_valores}
    fp_removibles = {f"k{k}": _resumen_riesgo(fp_eventos, k) for k in k_valores}
    return {
        "id": nombre,
        "descripcion": DESCRIPCION_SUBSETS[nombre],
        "tp": tp,
        "fp": fp,
        "tp_pct": round(100.0 * tp / total_tp, 10) if total_tp else None,
        "fp_pct": round(100.0 * fp / total_fp, 10) if total_fp else None,
        "precision_celda": round(fp / (fp + tp), 10) if (fp + tp) else None,
        "tp_ids": sorted(str(e.get("event_id")) for e in tp_eventos),
        "fp_ids": sorted(str(e.get("event_id")) for e in fp_eventos),
        "tp_riesgo": tp_riesgo,
        "fp_removibles": fp_removibles,
    }


# ---------------------------------------------------------------------------
# Ranking y recomendación
# ---------------------------------------------------------------------------


def _diferencia_exposicion(evaluacion: Mapping[str, Any]) -> float:
    return (evaluacion.get("fp_pct") or 0.0) - (evaluacion.get("tp_pct") or 0.0)


def ranking_subsets(evaluaciones: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Rank subsets by FP-TP exposure gap and by cell precision, mark dominance.

    A domina a B si expone al menos tanto FP (fp_pct >=) y como mucho tanto
    TP (tp_pct <=), con al menos un eje estricto.
    """
    por_id = {str(e["id"]): e for e in evaluaciones}
    orden_exposicion = sorted(
        por_id, key=lambda i: (-_diferencia_exposicion(por_id[i]), i)
    )
    orden_precision = sorted(
        por_id,
        key=lambda i: (-(por_id[i].get("precision_celda") or 0.0), i),
    )
    dominadores: dict[str, list[str]] = {}
    no_dominados: list[str] = []
    for nombre in orden_exposicion:
        actual = por_id[nombre]
        peores = []
        for otro_nombre in orden_exposicion:
            if otro_nombre == nombre:
                continue
            otro = por_id[otro_nombre]
            fp_mejor = (otro.get("fp_pct") or 0.0) >= (actual.get("fp_pct") or 0.0)
            tp_mejor = (otro.get("tp_pct") or 0.0) <= (actual.get("tp_pct") or 0.0)
            estricto = (
                (otro.get("fp_pct") or 0.0) > (actual.get("fp_pct") or 0.0)
                or (otro.get("tp_pct") or 0.0) < (actual.get("tp_pct") or 0.0)
            )
            if fp_mejor and tp_mejor and estricto:
                peores.append(otro_nombre)
        dominadores[nombre] = peores
        if not peores:
            no_dominados.append(nombre)

    grupos: dict[tuple[float, float], list[str]] = {}
    for nombre in por_id:
        clave = (
            round(por_id[nombre].get("fp_pct") or 0.0, 6),
            round(por_id[nombre].get("tp_pct") or 0.0, 6),
        )
        grupos.setdefault(clave, []).append(nombre)
    equivalencias = sorted(
        (sorted(ids) for ids in grupos.values() if len(ids) > 1),
        key=lambda ids: ids[0],
    )
    return {
        "por_exposicion_diferencial": orden_exposicion,
        "por_precision_celda": orden_precision,
        "no_dominados": no_dominados,
        "dominados": {
            nombre: ids for nombre, ids in dominadores.items() if ids
        },
        "equivalencias_exposicion": equivalencias,
    }


def recomendar(
    ranking: Mapping[str, Any], evaluaciones: Sequence[Mapping[str, Any]]
) -> dict[str, Any]:
    """Pick the non-dominated variants to implement as flags in T64."""
    por_id = {str(e["id"]): e for e in evaluaciones}
    no_dominados = list(ranking["no_dominados"])
    principales = no_dominados[:2]
    gated = next(
        (i for i in (principales[0] + "b",) if i in no_dominados), None
    )
    if gated is None:
        gated = next((i for i in no_dominados if i.endswith("b")), None)

    def _tasa(nombre: str) -> str:
        return (
            f"{por_id[nombre]['fp_pct']:.1f}% FP vs "
            f"{por_id[nombre]['tp_pct']:.1f}% TP"
        )

    motivo = (
        f"Se mantienen los no dominados en el plano exposición "
        f"(FP_rate, TP_rate): {', '.join(no_dominados)}. "
        f"{principales[0]} es el de mayor diferencia FP-TP ({_tasa(principales[0])})"
    )
    if len(principales) > 1:
        motivo += (
            f"; {principales[1]} es la alternativa más estrecha no dominada "
            f"({_tasa(principales[1])})"
        )
    motivo += (
        ". El proxy de riesgo no sabe si el run estabilizado continúa tras la "
        "confirmación: el coste exacto de TP lo mide el replay de T64."
    )
    if gated is not None:
        motivo += (
            f" Si el flag necesita el gate de racha <= 1, la variante es "
            f"{gated} ({_tasa(gated)}): reduce la exposición TP y conserva "
            f"los FP removibles bajo la cota optimista."
        )
    return {
        "principales": principales,
        "variante_con_gate_racha": gated,
        "declarados_no_dominados": no_dominados,
        "motivo": motivo,
        "coste_tp_exacto": (
            "replay completo en T64: el proxy solo acota; exposición != pérdida"
        ),
    }


# ---------------------------------------------------------------------------
# Verificación de totales
# ---------------------------------------------------------------------------


def verificar_totales(
    eventos: Iterable[Mapping[str, Any]], agregados: Mapping[str, Any]
) -> dict[str, Any]:
    """Recompute TP/FP totals and compare them with the JSON's own aggregates.

    Sin agregados se usan los totales fijados (53/47) con un comentario; un
    desajuste siempre lanza ``ValueError`` para abortar con salida != 0.
    """
    eventos = list(eventos)
    tp = sum(1 for e in eventos if e.get("clase_s26") == TP)
    fp = sum(1 for e in eventos if e.get("clase_s26") == FP)
    agregados = agregados or {}
    tp_esperado = None
    fp_esperado = None
    try:
        tp_esperado = int(
            agregados["controles_medianas"]["TP_control"]["n_eventos"]
        )
    except (KeyError, TypeError, ValueError):
        tp_esperado = None
    try:
        fuentes_fp = agregados["fp_por_fuente_activacion_confirmante"]
        if isinstance(fuentes_fp, Mapping):
            fp_esperado = int(sum(int(v) for v in fuentes_fp.values()))
    except (KeyError, TypeError, ValueError):
        fp_esperado = None
    fuente_esperados = (
        "agregados" if tp_esperado is not None and fp_esperado is not None else "fallback"
    )
    if tp_esperado is None:
        tp_esperado = TP_TOTAL_FALLBACK
    if fp_esperado is None:
        fp_esperado = FP_TOTAL_FALLBACK
    if tp != tp_esperado or fp != fp_esperado:
        raise ValueError(
            f"totales recomputados TP={tp}/FP={fp} != esperados "
            f"TP={tp_esperado}/FP={fp_esperado} (fuente: {fuente_esperados})"
        )

    cruces: dict[str, Any] = {}
    categorias = agregados.get("fp_por_categoria")
    if isinstance(categorias, Mapping):
        fp_eventos = [e for e in eventos if e.get("clase_s26") == FP]
        checks = {
            "activacion_recumbent": sum(
                1 for e in fp_eventos if fuente_confirmante(e) == "recumbent"
            ),
            "confirmacion_run_estabilizado_breve_racha_menor_o_igual_1": sum(
                1
                for e in fp_eventos
                if racha_confirmante(e) is not None
                and racha_confirmante(e) <= 1
            ),
            "confirmacion_sin_erecto_estabilizado_previo": sum(
                1 for e in fp_eventos if previo_erecto(e) is False
            ),
        }
        for nombre, recomputado in checks.items():
            if nombre in categorias and int(categorias[nombre]) != recomputado:
                raise ValueError(
                    f"agregado fp_por_categoria[{nombre!r}]="
                    f"{categorias[nombre]} != recomputado {recomputado}"
                )
            cruces[nombre] = {
                "recomputado": recomputado,
                "agregado": categorias.get(nombre),
            }
    return {
        "tp_control": tp,
        "fp_c2": fp,
        "esperados": {"tp_control": tp_esperado, "fp_c2": fp_esperado},
        "fuente_esperados": fuente_esperados,
        "cruces_fp_por_categoria": cruces,
    }


# ---------------------------------------------------------------------------
# Payload y main
# ---------------------------------------------------------------------------


def metadata_payload() -> dict[str, Any]:
    return {
        "campos_usados": {
            "fuente_confirmante": (
                "resumen.activacion_confirmante_source: activation_source del "
                "detector en la primera traza 'activado' del track confirmante "
                "(seleccionada por el glue)"
            ),
            "previo_erecto_estabilizado": (
                "resumen.confirmacion_previo_erecto_estabilizado: DERIVADO en el "
                "glue (analizar_casos_o2.py): any fila estabilizada STANDING/SITTING "
                "del track confirmante anterior a la primera posición candidata "
                "(o a la confirmación si no hubo candidata); None solo sin fila confirmante"
            ),
            "racha_lying_estabilizado": (
                "resumen.confirmacion_racha_lying_estabilizado_frames: DERIVADO en "
                "el glue: filas estabilizadas LYING consecutivas hacia atrás desde "
                "la confirmación en el track confirmante"
            ),
            "frames_lying_previos": (
                "resumen.confirmacion_frames_lying_estabilizado_previos: DERIVADO: "
                "span de posiciones hasta la primera fila LYING previa del track; "
                "no es continuidad"
            ),
            "longest_lying_estabilizado": (
                "resumen.estabilizado_lying_longest_frames: resumen O2, run "
                "estabilizado LYING más largo sumando todos los tracks del evento"
            ),
            "total_lying_estabilizado": (
                "resumen.estabilizado_lying_total_frames: resumen O2, suma de runs "
                "estabilizados LYING de todos los tracks"
            ),
        },
        "proxy_riesgo": {
            "k_valores": list(K_VALORES),
            "definicion": (
                "expuesto = racha <= 1; continuidad_optimista = longest estabilizado "
                "del evento; en_riesgo_seguro si longest < racha + k (ningún run lo "
                "bastante largo en el evento: la confirmación extendida no se alcanza); "
                "posible_retraso si longest >= racha + k (puede continuar tras la "
                "confirmación o no: replay); cota_estricta_total repite con total frames"
            ),
            "k_justificacion": (
                "k=1/k=2 son +1/+2 frames estabilizados LYING (125/250 ms a 8 FPS) "
                "frente a lying_confirmation_ns=62,5 ms en C2; la rejilla mínima "
                "observada entre confirmaciones es 125 ms"
            ),
        },
        "caveats": [
            (
                "exposición != pérdida: alargar la confirmación solo pierde un evento "
                "si el LYING estabilizado no persiste más allá del umbral extendido"
            ),
            (
                "los runs del resumen no llevan posición temporal: no se puede saber "
                "si el run largo continúa tras la confirmación; el coste exacto de TP "
                "lo mide el replay de T64"
            ),
            (
                "previo_erecto y racha son derivados del glue a partir de filas "
                "estabilizadas, no campos del detector; se etiquetan como derivados"
            ),
            (
                "la celda mide solapamiento en la caché train de la caché definitiva "
                "bajo C2; no es una métrica de campo ni por evento de vídeo"
            ),
        ],
    }


def construir_payload(diagnostico: Mapping[str, Any]) -> dict[str, Any]:
    eventos = list(diagnostico.get("eventos") or [])
    agregados = diagnostico.get("agregados") or {}
    totales = verificar_totales(eventos, agregados)
    tabla = tabla_cruzada(eventos)
    evaluaciones = [evaluar_subset(eventos, nombre) for nombre in SUBSETS]
    ranking = ranking_subsets(evaluaciones)
    recomendacion = recomendar(ranking, evaluaciones)
    return {
        "schema_version": 1,
        "tarea": (
            "S27/T63 (F3 pasó 1): solapamiento TP x FP por fuente x erguido previo "
            "x racha para S-E"
        ),
        "fuente": {
            "fichero": ENTRADA_JSON.relative_to(ROOT).as_posix(),
            "cache_definitiva_id": diagnostico.get("cache_definitiva_id"),
            "split": diagnostico.get("split"),
        },
        "metadata": metadata_payload(),
        "totales": totales,
        "tabla_cruzada": tabla,
        "subsets": evaluaciones,
        "ranking": ranking,
        "recomendacion": recomendacion,
    }


def _argumentos(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="S27/T63: solapamiento TP x FP (S-E) desde el diagnóstico S26."
    )
    parser.add_argument("--entrada", type=Path, default=ENTRADA_JSON)
    parser.add_argument("--salida", type=Path, default=SALIDA_JSON)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _argumentos(argv)
    diagnostico = json.loads(args.entrada.read_text(encoding="utf-8"))
    try:
        payload = construir_payload(diagnostico)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )

    totales = payload["totales"]
    print(
        f"Totales OK ({totales['fuente_esperados']}): "
        f"TP_control={totales['tp_control']} FP_C2={totales['fp_c2']}"
    )
    print("Celdas con más de un evento:")
    for celda in payload["tabla_cruzada"]["celdas"]:
        if celda["tp"] + celda["fp"] > 1:
            print(
                f"  {celda['fuente']:18s} previo={celda['previo_erecto']:5s} "
                f"racha={celda['racha']:8s} TP={celda['tp']:2d} FP={celda['fp']:2d} "
                f"precision_celda={celda['precision_celda']}"
            )
    print("Subsets (FP exp. / TP exp. / precision celda):")
    for evaluacion in payload["subsets"]:
        riesgo = evaluacion["tp_riesgo"]["k1"]
        removibles = evaluacion["fp_removibles"]["k1"]
        print(
            f"  {evaluacion['id']:4s} FP={evaluacion['fp']:2d} "
            f"({evaluacion['fp_pct']:.1f}%) TP={evaluacion['tp']:2d} "
            f"({evaluacion['tp_pct']:.1f}%) prec={evaluacion['precision_celda']:.3f} "
            f"| k1 TP riesgo={riesgo['seguro']} retraso={riesgo['posible_retraso']} "
            f"FP removibles={removibles['seguro']}"
        )
    print(
        "Ranking exposición: "
        + ", ".join(payload["ranking"]["por_exposicion_diferencial"])
    )
    print("No dominados: " + ", ".join(payload["ranking"]["no_dominados"]))
    print(
        "Recomendación T64: "
        + ", ".join(payload["recomendacion"]["principales"])
        + f" (gate racha: {payload['recomendacion']['variante_con_gate_racha']})"
    )
    print(f"JSON: {args.salida}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
