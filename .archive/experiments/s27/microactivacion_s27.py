"""S27/F2 (S-C): micro-experimentos de activación sobre C2.

Rejilla mínima justificada en ``docs/PROPUESTAS_ESTRUCTURALES_S26.md``
(sección S-C): 3 x 2 x 2 sobre ``fall.recumbent_min_descent_ratio``
(0,05/0,1/0,2), ``fall.min_descent_ratio`` (0,005/0,02) y
``fall.min_shoulder_speed_ratio_per_s`` (0,2/0,5), con todo lo demás en
C2. C2 es hoy ``configs/visor_prueba.json`` (verificado:
``lying_trunk_min_deg=25``, ``lying_bbox_aspect_min=0.8``,
``min_motion_window_ns=100000000``; ``min_shoulder_speed_ratio_per_s`` no
está en el fichero y toma el valor por defecto 0,35). El overlay se aplica
con ``configuracion_con_overlay`` sobre ese visor, así que la referencia
C2 es el overlay ``{}``.

Se reproducen los 670 eventos train de la caché definitiva
(e66d211f…a1213) en modo solo lectura por el motor real del visor,
reutilizando la maquinaria de replay de ``barrido_o4`` (``_evaluar_configuracion``,
``_inicializar_worker``): criterio primario = CUALQUIER frame del evento con
``update.fall.event`` no nulo (la parada temprana no cambia ninguna
métrica), etiquetas de las cabeceras de caché y ``mixed`` excluido de la
confusión. Se evalúan 13 replays (12 micro-experimentos + el ancla C2) en
paralelo sobre configuraciones (``--workers``, defecto 4). El ancla C2 se
evalúa primero y debe reproducir exactamente TP352/FP47/FN41/TN212
(mixed18); si no, se aborta con salida distinta de cero sin escribir
salidas (mismo comportamiento que ``barrido_o4``). Los errores de replay se
registran en la salida y nunca se ocultan (la ejecución termina con código
distinto de cero si hay alguno).

Puerta S25 (O5, ``gate_detector``): FP pooled <= 60 Y ganancia neta de TP
discordantes >= 8 Y límite inferior del IC95 (bootstrap por grupos) del
delta de recall > 0; aquí se exige en G1 (grupo de cabecera) y G2 (actor
estricto de FallVision). Sin selección anidada: cada configuración se
evalúa tal cual contra C2. Clasificación de cada configuración:
``supported`` si supera G1 y G2; si no, ``dominated`` si otra
configuración la domina (>= recall y >= precisión, estricto en al menos
un eje); si no, ``exploratory``.

Ejecutar desde la raíz del repositorio con los hilos BLAS fijados a 1
para que los procesos worker no sobre-suscriban la CPU:

    $env:PYTHONPATH='src;scripts'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    python -B experiments/s27/microactivacion_s27.py --workers 4
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

from experiments.s25_motor.barrido_o4 import (  # noqa: E402
    CACHE_DEFINITIVA_ID,
    CACHE_ROOT,
    N_EVENTOS_ESPERADOS,
    SPLIT,
    _evaluar_configuracion,
    _inicializar_worker,
    calcular_metricas,
    config_id_para_overlay,
)
from experiments.s25_motor.trazar_cache_tracks import configuracion_con_overlay  # noqa: E402
from experiments.s25_motor.validacion_agrupada_o5 import (  # noqa: E402
    FP_PRESUPUESTO_TOTAL,
    N_RESAMPLES_BOOTSTRAP,
    SEMILLA,
    bootstrap_por_grupos,
    clave_g2,
    discordantes,
)

SALIDA_JSON = (
    ROOT / "experiments" / "s27" / "salidas" / "microactivacion_s27.json"
)
SALIDA_CSV = ROOT / "experiments" / "s27" / "salidas" / "microactivacion_s27.csv"

# Ancla C2 (overlay {}): métricas congeladas del visor actual.
ANCLA_ESPERADA = {"tp": 352, "fp": 47, "fn": 41, "tn": 212, "mixed": 18}

# Rejilla S-C: un único eje por knob, todo lo demás en C2.
RECUMBENT_VALORES: tuple[float, ...] = (0.05, 0.1, 0.2)
DESCENT_VALORES: tuple[float, ...] = (0.005, 0.02)
SHOULDER_VALORES: tuple[float, ...] = (0.2, 0.5)

CAMPOS_REJILLA: tuple[str, ...] = (
    "recumbent_min_descent_ratio",
    "min_descent_ratio",
    "min_shoulder_speed_ratio_per_s",
)

# Puerta S25 (O5): FP pooled <= 60, neto TP >= 8, IC95 recall > 0.
GATE_FP_MAX = FP_PRESUPUESTO_TOTAL
GATE_NET_TP_MIN = 8

DEFINICION_DOMINANCIA = (
    "A domina a B si recall(A) >= recall(B) y precision(A) >= precision(B) "
    "y al menos un eje es estricto; empates exactos no son dominancia"
)
DEFINICION_CLASE = (
    "supported si supera la puerta S25 en G1 y G2; si no, dominated si "
    "otra configuracion la domina; si no, exploratory"
)


def etiqueta_overlay(overlay: Mapping[str, Any]) -> str:
    """Short stable label: ``C2`` for the anchor, knob values otherwise."""
    if not overlay:
        return "C2"
    fall = overlay["fall"]
    return (
        f"rec{fall['recumbent_min_descent_ratio']}"
        f"_min{fall['min_descent_ratio']}"
        f"_sh{fall['min_shoulder_speed_ratio_per_s']}"
    )


def _config_desde_overlay(
    orden: int, overlay: Mapping[str, Any]
) -> dict[str, Any]:
    campos = [f"fall.{campo}" for campo in CAMPOS_REJILLA]
    if not overlay:
        knob: Any = None
        valor: Any = None
    else:
        knob = "+".join(campos)
        valor = [overlay["fall"][campo] for campo in CAMPOS_REJILLA]
    return {
        "orden": orden,
        "config_id": config_id_para_overlay(overlay),
        "etiqueta": etiqueta_overlay(overlay),
        "knob": knob,
        "valor": valor,
        "overlay": overlay,
    }


def generar_configuraciones() -> list[dict[str, Any]]:
    """Ancla C2 first (overlay {}), then the 12 grid overlays in product order."""
    configuraciones = [_config_desde_overlay(0, {})]
    for recumbente, descenso, hombro in product(
        RECUMBENT_VALORES, DESCENT_VALORES, SHOULDER_VALORES
    ):
        overlay = {
            "fall": {
                "recumbent_min_descent_ratio": recumbente,
                "min_descent_ratio": descenso,
                "min_shoulder_speed_ratio_per_s": hombro,
            }
        }
        configuraciones.append(
            _config_desde_overlay(len(configuraciones), overlay)
        )
    return configuraciones


CONFIGURACIONES = generar_configuraciones()


def verificar_ancla(metricas: Mapping[str, Any] | None) -> bool:
    """True iff the C2 replay reproduces every frozen anchor count."""
    if metricas is None:
        return False
    return all(metricas.get(clave) == valor for clave, valor in ANCLA_ESPERADA.items())


def clasificar_dominancia(
    metricas_por_id: Mapping[str, Mapping[str, float]],
) -> dict[str, dict[str, Any]]:
    """Pareto dominance over (recall, precision) for each configuration.

    ``dominada_por`` lists every dominator in sorted id order; exact ties
    dominate nobody.
    """
    ids = sorted(metricas_por_id)
    resultado: dict[str, dict[str, Any]] = {}
    for identificador in ids:
        propias = metricas_por_id[identificador]
        dominadores: list[str] = []
        for otro in ids:
            if otro == identificador:
                continue
            ajenas = metricas_por_id[otro]
            if (
                ajenas["recall"] >= propias["recall"]
                and ajenas["precision"] >= propias["precision"]
                and (
                    ajenas["recall"] > propias["recall"]
                    or ajenas["precision"] > propias["precision"]
                )
            ):
                dominadores.append(otro)
        resultado[identificador] = {
            "dominada": bool(dominadores),
            "dominada_por": dominadores,
            "frontera": not dominadores,
        }
    return resultado


def clasificar_configuracion(pasa_gate: bool, dominada: bool) -> str:
    """supported > dominated > exploratory (see DEFINICION_CLASE)."""
    if pasa_gate:
        return "supported"
    if dominada:
        return "dominated"
    return "exploratory"


def eventos_incrementales(
    etiquetas: Sequence[str],
    referencia: Sequence[bool],
    configuracion: Sequence[bool],
    event_ids: Sequence[str],
) -> dict[str, list[str]]:
    """Per-event TP/FP deltas of a config versus C2 (mixed excluded)."""
    if not (
        len(etiquetas)
        == len(referencia)
        == len(configuracion)
        == len(event_ids)
    ):
        raise ValueError(
            "etiquetas, referencia, configuracion y event_ids deben "
            "tener la misma longitud"
        )
    resultado: dict[str, list[str]] = {
        "recuperados_tp": [],
        "perdidos_tp": [],
        "nuevos_fp": [],
        "fp_removidos": [],
    }
    for etiqueta, ref, pred, event_id in zip(
        etiquetas, referencia, configuracion, event_ids
    ):
        if etiqueta == "mixed":
            continue
        if etiqueta == "fall":
            if pred and not ref:
                resultado["recuperados_tp"].append(event_id)
            elif ref and not pred:
                resultado["perdidos_tp"].append(event_id)
        elif etiqueta == "not_fallen":
            if pred and not ref:
                resultado["nuevos_fp"].append(event_id)
            elif ref and not pred:
                resultado["fp_removidos"].append(event_id)
        else:
            raise ValueError(f"etiqueta desconocida: {etiqueta!r}")
    return resultado


def evaluar_puerta(
    nombre: str,
    metricas: Mapping[str, Any],
    grupos: Sequence[str],
    y_true: Sequence[bool | None],
    prediccion: Sequence[bool],
    referencia: Sequence[bool],
    indices_anotados: Sequence[int],
) -> dict[str, Any]:
    """S25/O5 detector gate for one grouping, vs the C2 reference."""
    disc = discordantes(y_true, prediccion, referencia, indices_anotados)
    boot = bootstrap_por_grupos(
        grupos,
        y_true,
        prediccion,
        referencia,
        indices_anotados,
        n_resamples=N_RESAMPLES_BOOTSTRAP,
        semilla=SEMILLA,
    )
    limite_inferior = boot["ci95_delta_recall"][0]
    criterios = {
        "fp_pooled_le_60": {
            "valor": metricas["fp"],
            "umbral": f"<= {GATE_FP_MAX}",
            "pasa": metricas["fp"] <= GATE_FP_MAX,
        },
        "net_tp_gain_ge_8": {
            "valor": disc["net_tp_gain"],
            "umbral": f">= {GATE_NET_TP_MIN}",
            "pasa": disc["net_tp_gain"] >= GATE_NET_TP_MIN,
        },
        "ci95_recall_delta_lo_gt_0": {
            "valor_limite_inferior": limite_inferior,
            "umbral": "> 0",
            "pasa": limite_inferior is not None and limite_inferior > 0.0,
        },
    }
    return {
        "agrupacion": nombre,
        "discordantes_vs_c2": disc,
        "bootstrap_grupos": boot,
        "criterios": criterios,
        "pasa": all(criterio["pasa"] for criterio in criterios.values()),
    }


def cargar_cabeceras(rutas: Sequence[Path]) -> dict[str, dict[str, Any]]:
    """event_id -> header (first line) of every cache file; duplicates fail."""
    cabeceras: dict[str, dict[str, Any]] = {}
    for ruta in rutas:
        with Path(ruta).open(encoding="utf-8") as fichero:
            primera = fichero.readline()
        header = json.loads(primera)
        event_id = str(header["event_id"])
        if event_id in cabeceras:
            raise ValueError(f"event_id duplicado en la caché: {event_id}")
        cabeceras[event_id] = header
    return cabeceras


def campos_c2_usados() -> dict[str, Any]:
    """Effective C2 settings (visor config) that this experiment consumes."""
    ajustes = configuracion_con_overlay({})
    return {
        "posture.lying_trunk_min_deg": ajustes.posture.lying_trunk_min_deg,
        "posture.lying_bbox_aspect_min": ajustes.posture.lying_bbox_aspect_min,
        "posture.keypoint_confidence_threshold": (
            ajustes.posture.keypoint_confidence_threshold
        ),
        "tracking.max_gap_ns": ajustes.tracking.max_gap_ns,
        "stabilization.confirmation_ns": ajustes.stabilization.confirmation_ns,
        "fall.min_motion_window_ns": ajustes.fall.min_motion_window_ns,
        "fall.lying_confirmation_ns": ajustes.fall.lying_confirmation_ns,
        "fall.min_descent_ratio": ajustes.fall.min_descent_ratio,
        "fall.min_shoulder_speed_ratio_per_s": (
            ajustes.fall.min_shoulder_speed_ratio_per_s
        ),
        "fall.recumbent_min_descent_ratio": (
            ajustes.fall.recumbent_min_descent_ratio
        ),
        "fall.recumbent_activation_enabled": (
            ajustes.fall.recumbent_activation_enabled
        ),
        "fall.motion_activation_mode": ajustes.fall.motion_activation_mode,
        "fall.require_posture_cue": ajustes.fall.require_posture_cue,
    }


def construir_payload_o5(
    configuraciones: Sequence[Mapping[str, Any]],
    predicciones_por_id: Mapping[str, Sequence[bool]],
    metricas_por_id: Mapping[str, Mapping[str, Any]],
    event_ids: Sequence[str],
) -> dict[str, Any]:
    """``predicciones_por_config``-style payload consumable by O5.

    Same shape O5's ``cargar_datos`` reads (metadata.event_ids,
    metadata.fuente_por_config with stage/overlay/metricas and the per-config
    boolean vectors). Extract it to a file and point O5's
    ``PREDICCIONES_PATH`` at it to consume it.
    """
    fuente: dict[str, dict[str, Any]] = {}
    predicciones: dict[str, list[bool]] = {}
    for config in configuraciones:
        config_id = config["config_id"]
        if config_id not in predicciones_por_id or config_id not in metricas_por_id:
            continue
        fuente[config_id] = {
            "stage": "S27_microactivacion",
            "overlay": dict(config["overlay"]),
            "metricas": dict(metricas_por_id[config_id]),
        }
        predicciones[config_id] = [bool(valor) for valor in predicciones_por_id[config_id]]
    return {
        "metadata": {
            "descripcion": (
                "Predicciones por evento de S27/F2 (S-C) en formato "
                "predicciones_por_config de O5; la referencia es C2 "
                "(overlay {}) y no la baseline congelada de S25."
            ),
            "cache_id": CACHE_DEFINITIVA_ID,
            "cache_root": str(CACHE_ROOT),
            "split": SPLIT,
            "n_eventos": len(event_ids),
            "event_ids": list(event_ids),
            "n_configuraciones": len(predicciones),
            "fuente_por_config": fuente,
        },
        "predicciones": predicciones,
    }


def _escribir_csv(ruta: Path, filas: Sequence[Mapping[str, Any]]) -> None:
    columnas = [
        "orden",
        "etiqueta",
        "config_id",
        "overlay",
        "tp",
        "fp",
        "fn",
        "tn",
        "mixed",
        "precision",
        "recall",
        "specificity",
        "f1",
        "f2",
        "gate_g1",
        "gate_g2",
        "gate_g1_y_g2",
        "clase_pareto",
        "dominada_por",
        "n_recuperados_tp",
        "n_perdidos_tp",
        "n_nuevos_fp",
        "n_fp_removidos",
        "duracion_s",
        "error",
    ]
    with ruta.open("w", newline="", encoding="utf-8") as fichero:
        escritor = csv.DictWriter(fichero, fieldnames=columnas)
        escritor.writeheader()
        for fila in filas:
            metricas = fila.get("metricas") or {}
            gate = fila.get("gate")
            incremental = fila.get("incremental_vs_c2") or {}
            pareto = fila.get("pareto") or {}
            escritor.writerow(
                {
                    "orden": fila["orden"],
                    "etiqueta": fila["etiqueta"],
                    "config_id": fila["config_id"],
                    "overlay": json.dumps(
                        fila["overlay"], sort_keys=True, ensure_ascii=False
                    ),
                    "tp": metricas.get("tp", ""),
                    "fp": metricas.get("fp", ""),
                    "fn": metricas.get("fn", ""),
                    "tn": metricas.get("tn", ""),
                    "mixed": metricas.get("mixed", ""),
                    "precision": metricas.get("precision", ""),
                    "recall": metricas.get("recall", ""),
                    "specificity": metricas.get("specificity", ""),
                    "f1": metricas.get("f1", ""),
                    "f2": metricas.get("f2", ""),
                    "gate_g1": "" if gate is None else gate["G1"]["pasa"],
                    "gate_g2": "" if gate is None else gate["G2"]["pasa"],
                    "gate_g1_y_g2": "" if gate is None else gate["pasa_G1_y_G2"],
                    "clase_pareto": pareto.get("clase") or "",
                    "dominada_por": " ".join(
                        identificador[:8]
                        for identificador in pareto.get("dominada_por") or []
                    ),
                    "n_recuperados_tp": len(incremental.get("recuperados_tp", [])),
                    "n_perdidos_tp": len(incremental.get("perdidos_tp", [])),
                    "n_nuevos_fp": len(incremental.get("nuevos_fp", [])),
                    "n_fp_removidos": len(incremental.get("fp_removidos", [])),
                    "duracion_s": fila["duracion_s"],
                    "error": fila["error"] or "",
                }
            )


def _imprimir_resumen(filas: Sequence[Mapping[str, Any]], duracion: float, workers: int) -> None:
    validas = [fila for fila in filas if fila["metricas"] is not None and fila["rol"] != "ancla_C2"]
    print("--- S27/F2 (S-C) micro-activación sobre C2 ---")
    for fila in filas:
        metricas = fila["metricas"]
        if metricas is None:
            print(f"{fila['etiqueta']:<28} ERROR: {fila['error']}")
            continue
        incremental = fila["incremental_vs_c2"]
        clase = fila["pareto"]["clase"]
        gate = fila["gate"]
        print(
            f"{fila['etiqueta']:<28} TP{metricas['tp']}/FP{metricas['fp']}/"
            f"FN{metricas['fn']}/TN{metricas['tn']} "
            f"F1={metricas['f1']:.4f} F2={metricas['f2']:.4f} "
            f"rec+{len(incremental['recuperados_tp'])}/"
            f"perd-{len(incremental['perdidos_tp'])}/"
            f"fp+{len(incremental['nuevos_fp'])} "
            f"G1={'PASS' if gate['G1']['pasa'] else 'fail'} "
            f"G2={'PASS' if gate['G2']['pasa'] else 'fail'} "
            f"[{clase}]"
        )
    for clave in ("f1", "f2"):
        mejores = sorted(validas, key=lambda fila: -fila["metricas"][clave])[:3]
        texto = ", ".join(
            f"{fila['etiqueta']} ({fila['metricas'][clave]:.4f})" for fila in mejores
        )
        print(f"Mejores por {clave.upper()}: {texto}")
    print(f"Duración total: {duracion:.1f} s (workers={workers})")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "S27/F2 (S-C): 12 micro-experimentos de activación sobre C2 "
            "(3x2x2 de recumbent_min_descent_ratio x min_descent_ratio x "
            "min_shoulder_speed_ratio_per_s) más el ancla C2, replayed "
            "sobre la caché definitiva train. Ejecutar con "
            "OMP_NUM_THREADS=1 y MKL_NUM_THREADS=1 para no sobre-suscribir "
            "la CPU entre workers."
        )
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="procesos en paralelo sobre configuraciones (defecto: 4)",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers debe ser >= 1")

    cache_dir = CACHE_ROOT / CACHE_DEFINITIVA_ID / SPLIT
    rutas = sorted(cache_dir.rglob("*.jsonl"))
    if len(rutas) != N_EVENTOS_ESPERADOS:
        print(
            f"ERROR: se esperaban {N_EVENTOS_ESPERADOS} eventos en {cache_dir} "
            f"y hay {len(rutas)}; microactivación abortada.",
            file=sys.stderr,
        )
        return 1

    configuraciones = CONFIGURACIONES
    inicio_total = time.perf_counter()
    pool = ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_inicializar_worker,
        initargs=(rutas,),
    )
    try:
        futuros = [
            pool.submit(_evaluar_configuracion, config)
            for config in configuraciones
        ]
        resultado_ancla = futuros[0].result()
        if not verificar_ancla(resultado_ancla.get("metricas")):
            for futuro in futuros[1:]:
                futuro.cancel()
            pool.shutdown(wait=False, cancel_futures=True)
            print(
                "ERROR: el ancla C2 (overlay {}) no reproduce el ancla "
                f"esperada {ANCLA_ESPERADA}; observado "
                f"{resultado_ancla.get('metricas')} "
                f"(error={resultado_ancla.get('error')}). "
                "Microactivación abortada sin escribir salidas.",
                file=sys.stderr,
            )
            return 1
        resultados = [resultado_ancla] + [
            futuro.result() for futuro in futuros[1:]
        ]
    finally:
        pool.shutdown(wait=True)
    duracion_total = time.perf_counter() - inicio_total

    ancla_id = configuraciones[0]["config_id"]
    por_id = {resultado["config_id"]: resultado for resultado in resultados}

    event_ids = list(resultados[0]["event_ids"])
    for resultado in resultados:
        if (
            resultado["error"] is None
            and list(resultado["event_ids"]) != event_ids
        ):
            print(
                "ERROR: los event_ids difieren entre configuraciones; "
                "microactivación abortada sin escribir salidas.",
                file=sys.stderr,
            )
            return 1

    cabeceras = cargar_cabeceras(rutas)
    if set(cabeceras) != set(event_ids):
        print(
            "ERROR: las cabeceras de la caché no cubren los event_ids del "
            "replay; microactivación abortada sin escribir salidas.",
            file=sys.stderr,
        )
        return 1
    etiquetas = [str(cabeceras[event_id].get("label") or "") for event_id in event_ids]
    datasets = [
        str(cabeceras[event_id].get("dataset") or "unknown")
        for event_id in event_ids
    ]
    try:
        grupos_g1 = [str(cabeceras[event_id]["group"]) for event_id in event_ids]
        claves_g2 = [
            clave_g2(event_id, dataset, grupo)
            for event_id, dataset, grupo in zip(event_ids, datasets, grupos_g1)
        ]
    except (KeyError, ValueError) as exc:
        print(
            f"ERROR: no se pudieron construir los grupos G1/G2: "
            f"{type(exc).__name__}: {exc}. Microactivación abortada sin "
            "escribir salidas.",
            file=sys.stderr,
        )
        return 1

    y_true: list[bool | None] = []
    for etiqueta in etiquetas:
        if etiqueta == "fall":
            y_true.append(True)
        elif etiqueta == "not_fallen":
            y_true.append(False)
        elif etiqueta == "mixed":
            y_true.append(None)
        else:
            print(
                f"ERROR: etiqueta desconocida en cabecera: {etiqueta!r}; "
                "microactivación abortada sin escribir salidas.",
                file=sys.stderr,
            )
            return 1
    indices_anotados = [indice for indice, y in enumerate(y_true) if y is not None]
    conteos = {
        "n_fall": sum(1 for y in y_true if y is True),
        "n_not_fallen": sum(1 for y in y_true if y is False),
        "n_mixed_excluidos": sum(1 for y in y_true if y is None),
        "n_anotados": len(indices_anotados),
    }
    ancla_metricas = por_id[ancla_id]["metricas"]
    if (
        conteos["n_fall"] != ancla_metricas["tp"] + ancla_metricas["fn"]
        or conteos["n_not_fallen"] != ancla_metricas["fp"] + ancla_metricas["tn"]
        or conteos["n_mixed_excluidos"] != ancla_metricas["mixed"]
    ):
        print(
            "ERROR: los conteos de etiquetas de cabecera no concuerdan con "
            f"el ancla C2 ({conteos} vs {ancla_metricas}); microactivación "
            "abortada sin escribir salidas.",
            file=sys.stderr,
        )
        return 1

    predicciones_por_id: dict[str, list[bool] | None] = {}
    for config in configuraciones:
        resultado = por_id[config["config_id"]]
        if resultado["metricas"] is None:
            predicciones_por_id[config["config_id"]] = None
        else:
            predicciones_por_id[config["config_id"]] = [
                bool(resultado["predicciones_evento"][event_id])
                for event_id in event_ids
            ]
    prediccion_ancla = predicciones_por_id[ancla_id]
    assert prediccion_ancla is not None

    metricas_por_id = {
        config["config_id"]: por_id[config["config_id"]]["metricas"]
        for config in configuraciones
        if por_id[config["config_id"]]["metricas"] is not None
    }
    dominancia = clasificar_dominancia(metricas_por_id)

    gates_por_id: dict[str, dict[str, Any] | None] = {}
    for config in configuraciones:
        config_id = config["config_id"]
        metricas = por_id[config_id]["metricas"]
        prediccion = predicciones_por_id[config_id]
        if metricas is None or prediccion is None:
            gates_por_id[config_id] = None
            continue
        gate_g1 = evaluar_puerta(
            "G1 (grupo de cabecera de caché)",
            metricas,
            grupos_g1,
            y_true,
            prediccion,
            prediccion_ancla,
            indices_anotados,
        )
        gate_g2 = evaluar_puerta(
            "G2 (actor estricto, sensibilidad)",
            metricas,
            claves_g2,
            y_true,
            prediccion,
            prediccion_ancla,
            indices_anotados,
        )
        gates_por_id[config_id] = {
            "G1": gate_g1,
            "G2": gate_g2,
            "pasa_G1_y_G2": gate_g1["pasa"] and gate_g2["pasa"],
        }

    filas: list[dict[str, Any]] = []
    for config in configuraciones:
        config_id = config["config_id"]
        resultado = por_id[config_id]
        prediccion = predicciones_por_id[config_id]
        gate = gates_por_id[config_id]
        pareja_dominancia = dominancia.get(config_id)
        pareto = (
            {
                "dominada": pareja_dominancia["dominada"],
                "dominada_por": pareja_dominancia["dominada_por"],
                "frontera": pareja_dominancia["frontera"],
            }
            if pareja_dominancia is not None
            else {"dominada": None, "dominada_por": [], "frontera": None}
        )
        clase = (
            clasificar_configuracion(gate["pasa_G1_y_G2"], pareto["dominada"])
            if gate is not None
            else None
        )
        filas.append(
            {
                "orden": resultado["orden"],
                "etiqueta": config["etiqueta"],
                "rol": "ancla_C2" if config_id == ancla_id else "microexperimento",
                "config_id": config_id,
                "overlay": config["overlay"],
                "metricas": resultado["metricas"],
                "por_dataset": resultado["por_dataset"],
                "predicciones_evento": prediccion,
                "incremental_vs_c2": (
                    None
                    if prediccion is None
                    else eventos_incrementales(
                        etiquetas, prediccion_ancla, prediccion, event_ids
                    )
                ),
                "gate": gate,
                "pareto": {**pareto, "clase": clase},
                "duracion_s": resultado["duracion_s"],
                "error": resultado["error"],
            }
        )

    n_errores = sum(1 for resultado in resultados if resultado["error"] is not None)
    payload = {
        "metadata": {
            "descripcion": (
                "S27/F2 (S-C): 12 micro-experimentos de activación sobre C2 "
                "(rejilla 3x2x2) más el ancla C2, replayed sobre la caché "
                "definitiva train; puerta S25 G1+G2, clasificación Pareto."
            ),
            "cache_id": CACHE_DEFINITIVA_ID,
            "cache_root": str(CACHE_ROOT),
            "split": SPLIT,
            "n_eventos": len(rutas),
            "event_ids": event_ids,
            "etiquetas_evento": etiquetas,
            "conteos": conteos,
            "criterio_prediccion": (
                "ANY frame con update.fall.event is not None (parada "
                "temprana: el criterio es monótono en el evento); mixed "
                "excluido de la confusión"
            ),
            "ancla_c2": {
                "overlay": {},
                "config_id": ancla_id,
                "esperado": dict(ANCLA_ESPERADA),
                "observado": ancla_metricas,
                "reproduce": True,
            },
            "rejilla": {
                "knobs": [f"fall.{campo}" for campo in CAMPOS_REJILLA],
                "valores": {
                    "fall.recumbent_min_descent_ratio": list(RECUMBENT_VALORES),
                    "fall.min_descent_ratio": list(DESCENT_VALORES),
                    "fall.min_shoulder_speed_ratio_per_s": list(SHOULDER_VALORES),
                },
                "n_configuraciones_rejilla": 12,
                "n_replays": len(configuraciones),
                "resto": "C2 (configs/visor_prueba.json) aplicado con overlay",
            },
            "c2_campos_visor": campos_c2_usados(),
            "gate_s25": {
                "fuente": (
                    "S25/O5 gate_detector: FP pooled <= 60 AND net TP gain "
                    ">= 8 AND límite inferior IC95 delta recall > 0; aquí "
                    "se exige en G1 y G2"
                ),
                "fp_max": GATE_FP_MAX,
                "net_tp_min": GATE_NET_TP_MIN,
                "requiere_G1_y_G2": True,
                "nota": (
                    "sin selección anidada: cada configuración se evalúa "
                    "tal cual contra C2 (pooled = todas sus predicciones)"
                ),
            },
            "bootstrap": {
                "n_resamples": N_RESAMPLES_BOOTSTRAP,
                "semilla": SEMILLA,
                "metodo": "O5 bootstrap_por_grupos (percentil IC95 por grupos)",
            },
            "pareto": {
                "definicion_dominancia": DEFINICION_DOMINANCIA,
                "definicion_clase": DEFINICION_CLASE,
            },
            "duracion_total_s": duracion_total,
            "workers": args.workers,
            "entorno": {
                "PYTHONPATH": os.environ.get("PYTHONPATH"),
                "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
                "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
                "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            },
            "n_errores": n_errores,
        },
        "pareto": {
            "frontera": [
                fila["config_id"]
                for fila in filas
                if fila["pareto"]["frontera"] is True
            ],
            "clases": {
                fila["config_id"]: fila["pareto"]["clase"] for fila in filas
            },
        },
        "resultados": filas,
        "predicciones_por_config": construir_payload_o5(
            configuraciones,
            {
                config_id: vector
                for config_id, vector in predicciones_por_id.items()
                if vector is not None
            },
            metricas_por_id,
            event_ids,
        ),
    }

    SALIDA_JSON.parent.mkdir(parents=True, exist_ok=True)
    SALIDA_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8"
    )
    _escribir_csv(SALIDA_CSV, filas)

    ancla = por_id[ancla_id]["metricas"]
    print(
        f"Ancla C2 OK: TP{ancla['tp']}/FP{ancla['fp']}/FN{ancla['fn']}"
        f"/TN{ancla['tn']}/mixed{ancla['mixed']}"
    )
    _imprimir_resumen(filas, duracion_total, args.workers)
    print(f"Configuraciones evaluadas: {len(resultados)} (errores: {n_errores})")
    print(f"JSON: {SALIDA_JSON}")
    print(f"CSV: {SALIDA_CSV}")

    if n_errores:
        for resultado in resultados:
            if resultado["error"] is not None:
                print(
                    f"ERROR: replay fallido en {resultado['config_id']}: "
                    f"{resultado['error']}",
                    file=sys.stderr,
                )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
