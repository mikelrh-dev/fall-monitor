"""Offline calibration of *permanence* geometry criteria on the train cache.

Isolated experiment: it replays the frozen shadow multi-track engine once
per event and feeds the same tracks to several permanence variants that
only change the geometric FLOOR criteria (thresholds, bilateral per-side
evidence, or multi-pathway rules). The deployed system is not modified:
variants subclass/reuse the current evaluator and timers read-only, and
the shadow fall detector's decisions are only observed, never altered.

Evaluation is by complete episodes, not frame counts: per variant we count
permanence alerts in fall events with enough observable lying time
(shadow-LYING span as proxy, >= persistence), false alerts in scored
not_fallen events, credited time and time-to-alert (proxy: from the first
shadow-LYING frame of the alerting track). Surface scenarios come only
from metadata already in the cache headers (FallVision group naming
b/c/s = bed/chair/standing, verified against the original dataset in the
project logbook L52; MCFD ``chute##`` = mat falls). Everything else is
reported as ``sin_etiqueta_superficie`` — no surface labels are invented.

Run (CPU, single thread, low priority)::

    python experiments/permanencia/calibrar_permanencia.py
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import statistics
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluar_reglas_cacheadas as cacheadas  # noqa: E402

from entrega_v2.contracts import State  # noqa: E402
from entrega_v2.reglas.permanencia import FloorTimer  # noqa: E402
from entrega_v2.reglas.permanencia_multi import (  # noqa: E402
    PermanenciaMultiTrack,
    _ContextoTrack,
)
from entrega_v2.reglas.postura import (  # noqa: E402
    GeometryCriteria,
    GeometryEvaluator,
    trunk_angle_from_vertical_deg,
)
from entrega_v2.reglas.rasgos_pose import extract_pose_features  # noqa: E402
from motor_prueba import crear_motor_prueba  # noqa: E402

CACHE_ID = "b2c1b714c9664fb466d63c0454589ae4d30a14e0470eca5e36310f883724eb96"
PERSISTENCIA_S = 3.0  # persistencia demo de los visores


def _prioridad_baja() -> None:
    if sys.platform != "win32":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


def _criterios(tronco_max_deg: float, aspecto_min: float) -> GeometryCriteria:
    return GeometryCriteria(
        min_trunk_keypoint_conf=0.5,
        min_leg_keypoint_conf=0.5,
        box_aspect_min=aspecto_min,
        trunk_angle_max_deg=tronco_max_deg,
        min_leg_extension_deg=160.0,
        min_association_iou=0.3,
    )


class _EvaluadorBilateral(GeometryEvaluator):
    """FLOOR si cualquier lado fiable supera el umbral (como la sombra)."""

    umbral_tronco_deg = 35.0
    aspecto_minimo = 0.4

    def _postura(self, deteccion):
        rasgos = extract_pose_features(
            deteccion,
            confidence_threshold=self._criteria.min_trunk_keypoint_conf,
        )
        aspecto = rasgos.bbox_aspect_ratio
        if aspecto is not None and aspecto >= self.aspecto_minimo:
            for lado in (rasgos.left, rasgos.right):
                if (
                    lado.shoulder is not None
                    and lado.hip is not None
                    and lado.trunk_angle_deg is not None
                    and lado.trunk_angle_deg >= self.umbral_tronco_deg
                ):
                    return State.FLOOR, None
        return super()._postura(deteccion)


class _EvaluadorBilateralIntermedio(_EvaluadorBilateral):
    umbral_tronco_deg = 45.0
    aspecto_minimo = 0.8


class _EvaluadorMultiviaAspecto(GeometryEvaluator):
    """Actual, o bien aspecto muy ancho con tronco moderado (perspectiva elevada)."""

    def _postura(self, deteccion):
        resultado_actual = super()._postura(deteccion)
        if resultado_actual[0] is State.FLOOR:
            return resultado_actual
        aspecto = deteccion.width / deteccion.height if deteccion.height else 0.0
        tronco = trunk_angle_from_vertical_deg(
            deteccion, self._criteria.min_trunk_keypoint_conf
        )
        if aspecto >= 1.6 and tronco is not None and tronco > 35.0:
            return State.FLOOR, None
        return resultado_actual


class _EvaluadorMultiviaCompleta(_EvaluadorMultiviaAspecto):
    """Actual, o vía de aspecto elevado, o cualquier lado ≥50° con aspecto ≥0,8."""

    def _postura(self, deteccion):
        resultado = super()._postura(deteccion)
        if resultado[0] is State.FLOOR:
            return resultado
        aspecto = deteccion.width / deteccion.height if deteccion.height else 0.0
        if aspecto >= 0.8:
            rasgos = extract_pose_features(
                deteccion,
                confidence_threshold=self._criteria.min_trunk_keypoint_conf,
            )
            for lado in (rasgos.left, rasgos.right):
                if (
                    lado.shoulder is not None
                    and lado.hip is not None
                    and lado.trunk_angle_deg is not None
                    and lado.trunk_angle_deg >= 50.0
                ):
                    return State.FLOOR, None
        return resultado


class _PermanenciaVariante(PermanenciaMultiTrack):
    """PermanenciaMultiTrack con la clase de evaluador de la variante."""

    def __init__(self, criterios, clase_evaluador, **kwargs):
        super().__init__(criterios, **kwargs)
        self._clase_evaluador = clase_evaluador

    def _contexto(self, track_id: int, event_ns: int) -> _ContextoTrack:
        contexto = self._contextos.get(track_id)
        if contexto is None:
            contexto = _ContextoTrack(
                evaluador=self._clase_evaluador(self._criterios),
                temporizador=FloorTimer(
                    persistence_s=self._persistence_s,
                    rearm_s=self._rearm_s,
                    max_gap_s=self._max_gap_s,
                    tolerar_huecos=self._tolerar_huecos,
                ),
                ultima_vez_ns=event_ns,
            )
            self._contextos[track_id] = contexto
        return contexto


def _variantes() -> list[tuple[str, type, GeometryCriteria]]:
    base = GeometryEvaluator
    return [
        ("actual_60_1.1", base, _criterios(60.0, 1.1)),
        ("intermedia_45_0.8", base, _criterios(45.0, 0.8)),
        ("intermedia_40_0.6", base, _criterios(40.0, 0.6)),
        ("sombra_media_35_0.4", base, _criterios(35.0, 0.4)),
        ("bilateral_sombra_35_0.4", _EvaluadorBilateral, _criterios(60.0, 1.1)),
        ("bilateral_intermedia_45_0.8", _EvaluadorBilateralIntermedio, _criterios(60.0, 1.1)),
        ("multivia_aspecto", _EvaluadorMultiviaAspecto, _criterios(60.0, 1.1)),
        ("multivia_completa", _EvaluadorMultiviaCompleta, _criterios(60.0, 1.1)),
    ]


def escenario(header: dict) -> str:
    """Escenario solo desde el `group` de la cabecera (sin inventar superficies)."""
    grupo = str(header.get("group", ""))
    dataset = str(header.get("dataset", "unknown"))
    if dataset == "fallvision":
        for prefijo, nombre in (
            ("f_raw_b", "caida_desde_cama"),
            ("f_raw_c", "caida_desde_silla"),
            ("f_raw_s", "caida_de_pie"),
            ("nf_raw_b", "sin_caida_intencional_cama"),
            ("nf_raw_c", "sin_caida_intencional_silla"),
            ("nf_raw_s", "sin_caida_actividades_de_pie"),
        ):
            if grupo.startswith(prefijo):
                return nombre
        return "fallvision_sin_tipo"
    if dataset == "mcfd" and grupo.startswith("chute"):
        return "mcfd_colchoneta"
    return "sin_etiqueta_superficie"


def _percentil(valores, fracción: float):
    if not valores:
        return None
    ordenados = sorted(valores)
    indice = min(len(ordenados) - 1, int(round(fracción * (len(ordenados) - 1))))
    return ordenados[indice]


def calibrar(cache_root: Path, cache_id: str, limite: int | None = None) -> dict:
    variantes = _variantes()
    archivos = sorted((cache_root / cache_id / "train").rglob("*.jsonl"))
    if limite is not None:
        archivos = archivos[:limite]

    # Estado por variante y evento.
    por_variante: dict[str, dict] = {
        nombre: {
            "eventos": [],
            "tiempos_alerta_proxy": [],
        }
        for nombre, _, _ in variantes
    }
    metricas_sombra = {"tp": 0, "fp": 0, "fn": 0, "tn": 0, "mixed": 0}

    for ruta in archivos:
        header, frames = cacheadas._read_event_cache(
            ruta, cache_id=cache_id, split="train"
        )
        label = str(header.get("label", ""))
        motor = crear_motor_prueba()
        gestores = {
            nombre: _PermanenciaVariante(
                criterios,
                clase_evaluador,
                persistence_s=PERSISTENCIA_S,
                rearm_s=2.0,
                max_gap_s=0.5,
                tolerar_huecos=True,
            )
            for nombre, clase_evaluador, criterios in variantes
        }
        estados = {
            nombre: {
                "alerta": False,
                "acreditado_max": 0.0,
                "primer_lying_por_track": {},
                "lying_frames": 0,
                "lying_floor": 0,
                "motivos_en_lying": Counter(),
            }
            for nombre, _, _ in variantes
        }
        predicho_sombra = False
        primer_lying_por_track: dict[int, int] = {}
        span_lying_por_track: dict[int, list[int]] = {}

        for frame in frames:
            ts = int(frame["timestamp_ns"])
            detecciones = tuple(
                cacheadas._detection_from_record(record)
                for record in frame.get("detections", [])
            )
            update = motor.update(
                detecciones, event_ns=ts, session_id=str(header["event_id"])
            )
            if update.fall.event is not None:
                predicho_sombra = True
            for track in update.tracks:
                if track.raw_posture is not None and track.raw_posture.posture.value == "LYING":
                    primer_lying_por_track.setdefault(track.track_id, ts)
                    rango = span_lying_por_track.setdefault(track.track_id, [ts, ts])
                    rango[1] = ts
            for nombre, gestor in gestores.items():
                resultados = gestor.actualizar(
                    update.tracks, event_ns=ts, session_id=str(header["event_id"])
                )
                estado = estados[nombre]
                for track in update.tracks:
                    resultado = resultados.get(track.track_id)
                    if resultado is None:
                        continue
                    estado["acreditado_max"] = max(
                        estado["acreditado_max"],
                        resultado.actualizacion.credited_ns / 1e9,
                    )
                    if resultado.actualizacion.alert is not None and not estado["alerta"]:
                        estado["alerta"] = True
                        inicio_track = primer_lying_por_track.get(track.track_id)
                        if inicio_track is not None:
                            por_variante[nombre]["tiempos_alerta_proxy"].append(
                                (ts - inicio_track) / 1e9
                            )
                    if (
                        track.raw_posture is not None
                        and track.raw_posture.posture.value == "LYING"
                    ):
                        estado["lying_frames"] += 1
                        if resultado.observacion.state.value == "FLOOR":
                            estado["lying_floor"] += 1
                        else:
                            estado["motivos_en_lying"][
                                resultado.observacion.reason or resultado.observacion.state.value
                            ] += 1

        span_lying_max_s = 0.0
        for inicio, fin in span_lying_por_track.values():
            span_lying_max_s = max(span_lying_max_s, (fin - inicio) / 1e9)
        eventos_totales = len(frames)

        if label == "mixed":
            metricas_sombra["mixed"] += 1
        elif label == "fall" and predicho_sombra:
            metricas_sombra["tp"] += 1
        elif label == "fall":
            metricas_sombra["fn"] += 1
        elif label == "not_fallen" and predicho_sombra:
            metricas_sombra["fp"] += 1
        elif label == "not_fallen":
            metricas_sombra["tn"] += 1

        for nombre, _, _ in variantes:
            estado = estados[nombre]
            por_variante[nombre]["eventos"].append(
                {
                    "event_id": str(header["event_id"]),
                    "dataset": str(header.get("dataset", "unknown")),
                    "escenario": escenario(header),
                    "label": label,
                    "predicho_sombra": predicho_sombra,
                    "alerta_permanencia": estado["alerta"],
                    "acreditado_max_s": round(estado["acreditado_max"], 3),
                    "frames_evento": eventos_totales,
                    "span_lying_sombra_max_s": round(span_lying_max_s, 3),
                    "lying_frames": estado["lying_frames"],
                    "lying_floor_frames": estado["lying_floor"],
                    "motivos_no_floor_en_lying": dict(
                        estado["motivos_en_lying"].most_common()
                    ),
                }
            )

    def tasas(eventos, condicion):
        subconjunto = [e for e in eventos if condicion(e)]
        alertas = sum(1 for e in subconjunto if e["alerta_permanencia"])
        return alertas, len(subconjunto)

    resumen_variantes = {}
    for nombre, datos in por_variante.items():
        eventos = datos["eventos"]
        es_tp = lambda e: e["label"] == "fall" and e["predicho_sombra"]  # noqa: E731
        es_tp_evaluable = lambda e: es_tp(e) and e["span_lying_sombra_max_s"] >= PERSISTENCIA_S  # noqa: E731
        es_fall_todos = lambda e: e["label"] == "fall"  # noqa: E731
        es_no_caida = lambda e: e["label"] == "not_fallen"  # noqa: E731
        alertas_eval, n_eval = tasas(eventos, es_tp_evaluable)
        alertas_tp, n_tp = tasas(eventos, es_tp)
        alertas_fall, n_fall = tasas(eventos, es_fall_todos)
        alertas_no, n_no = tasas(eventos, es_no_caida)
        rescatos_sin_sombra = sum(
            1
            for e in eventos
            if e["label"] == "fall" and not e["predicho_sombra"] and e["alerta_permanencia"]
        )
        tiempos = datos["tiempos_alerta_proxy"]
        resumen_variantes[nombre] = {
            "alertas_tp_evaluables": alertas_eval,
            "tp_evaluables": n_eval,
            "tasa_alerta_tp_evaluable": alertas_eval / n_eval if n_eval else None,
            "alertas_tp_todos": alertas_tp,
            "tp_todos": n_tp,
            "tasa_alerta_tp_todos": alertas_tp / n_tp if n_tp else None,
            "alertas_fall_todos": alertas_fall,
            "fall_todos": n_fall,
            "alertas_perm_sin_sombra_en_fall": rescatos_sin_sombra,
            "falsas_alertas_no_caida": alertas_no,
            "no_caida_puntuados": n_no,
            "tasa_falsa_alerta": alertas_no / n_no if n_no else None,
            "acreditado_cero_en_tp_eval": sum(
                1
                for e in eventos
                if es_tp_evaluable(e) and e["acreditado_max_s"] == 0
            ),
            "tiempo_hasta_alerta_proxy_mediana_s": (
                round(statistics.median(tiempos), 3) if tiempos else None
            ),
            "tiempo_hasta_alerta_proxy_p90_s": (
                round(_percentil(tiempos, 0.9), 3) if tiempos else None
            ),
        }

    def desglose(nombre, clave):
        grupos: dict[str, dict] = defaultdict(lambda: {"alertas": 0, "total": 0})
        for e in por_variante[nombre]["eventos"]:
            if e["label"] == "fall" and e["predicho_sombra"] and e["span_lying_sombra_max_s"] >= PERSISTENCIA_S:
                g = grupos[e[clave]]
                g["total"] += 1
                g["alertas"] += 1 if e["alerta_permanencia"] else 0
        return {
            grupo: {**valores, "tasa": valores["alertas"] / valores["total"] if valores["total"] else None}
            for grupo, valores in sorted(grupos.items())
        }

    claves_destacadas = [
        "actual_60_1.1",
        "intermedia_45_0.8",
        "sombra_media_35_0.4",
        "bilateral_sombra_35_0.4",
        "multivia_completa",
    ]
    return {
        "schema_version": 1,
        "split": "train",
        "cache_id": cache_id,
        "persistencia_s": PERSISTENCIA_S,
        "metricas_sombra_congeladas": metricas_sombra,
        "nota_denominadores": (
            "TP evaluable = TP de la sombra con span LYING (proxy) >= persistencia; "
            "sin span suficiente el evento no puede alertar y no cuenta como FN de permanencia."
        ),
        "variantes": resumen_variantes,
        "por_dataset_tp_evaluable": {
            nombre: desglose(nombre, "dataset") for nombre in claves_destacadas
        },
        "por_escenario_tp_evaluable": {
            nombre: desglose(nombre, "escenario") for nombre in claves_destacadas
        },
        "eventos_por_variante": {
            nombre: datos["eventos"] for nombre, datos in por_variante.items()
        },
    }


def escribir_informe(informe: dict, ruta: Path) -> None:
    lineas = [
        "# Calibración offline de la geometría de permanencia (train)",
        "",
        "Experimento aislado: no modifica la configuración funcional. Todas las variantes",
        "comparten el mismo replay sombra congelado y la misma permanencia multi-track",
        "con persistencia de 3 s (demo de los visores). «Evaluable» = TP de la sombra con",
        "span `LYING` (proxy) ≥ 3 s; sin tiempo observable suficiente no hay alerta posible.",
        "Escenarios solo donde el `group` de la caché los codifica (FallVision b/c/s, MCFD chute);",
        "el resto figura como `sin_etiqueta_superficie`.",
        "",
        "## Resumen por variante",
        "",
        "| Variante | Alertas TP evaluables | Tasa | Alertas TP todos | Falsas alertas (no-caída) | Tasa FA | Mediana t-alerta proxy |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for nombre, r in informe["variantes"].items():
        lineas.append(
            f"| `{nombre}` | {r['alertas_tp_evaluables']}/{r['tp_evaluables']} "
            f"| {r['tasa_alerta_tp_evaluable']:.3f} | {r['alertas_tp_todos']}/{r['tp_todos']} "
            f"| {r['falsas_alertas_no_caida']}/{r['no_caida_puntuados']} "
            f"| {r['tasa_falsa_alerta']:.3f} | {r['tiempo_hasta_alerta_proxy_mediana_s']} s |"
        )
    lineas += ["", "## TP evaluables con alerta por dataset", ""]
    for nombre, por_dataset in informe["por_dataset_tp_evaluable"].items():
        celdas = " · ".join(
            f"{ds}: {v['alertas']}/{v['total']}"
            for ds, v in por_dataset.items()
            if v["total"]
        )
        lineas.append(f"- `{nombre}` — {celdas}")
    lineas += ["", "## TP evaluables con alerta por escenario (solo donde hay etiqueta)", ""]
    for nombre, por_escenario in informe["por_escenario_tp_evaluable"].items():
        celdas = " · ".join(
            f"{esc}: {v['alertas']}/{v['total']}"
            for esc, v in por_escenario.items()
            if v["total"] and esc != "sin_etiqueta_superficie"
        )
        lineas.append(f"- `{nombre}` — {celdas}")
    lineas += [
        "",
        "Detalle por evento y variante en el JSON de `salidas/`.",
        "Las métricas de la sombra reproducidas en este replay están en el mismo JSON",
        "(`metricas_sombra_congeladas`) y corresponden a la caché evaluada en esta ejecución.",
        "",
    ]
    ruta.write_text("\n".join(lineas), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Calibra offline criterios geometricos de permanencia sobre la cache train."
    )
    parser.add_argument("--cache-root", type=Path, default=ROOT / "artifacts" / "prediction_cache")
    parser.add_argument("--cache-id", default=CACHE_ID)
    parser.add_argument("--salida-json", type=Path, default=ROOT / "experiments" / "permanencia" / "salidas" / "calibracion_train.json")
    parser.add_argument("--salida-md", type=Path, default=ROOT / "experiments" / "permanencia" / "INFORME_CALIBRACION.md")
    parser.add_argument("--limite", type=int, default=None)
    args = parser.parse_args(argv)

    _prioridad_baja()
    informe = calibrar(args.cache_root, args.cache_id, limite=args.limite)
    args.salida_json.parent.mkdir(parents=True, exist_ok=True)
    args.salida_json.write_text(
        json.dumps(informe, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    escribir_informe(informe, args.salida_md)
    m = informe["metricas_sombra_congeladas"]
    print(
        f"sombra: TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']} mixed={m['mixed']}"
    )
    for nombre, r in informe["variantes"].items():
        print(
            f"{nombre}: TP_eval {r['alertas_tp_evaluables']}/{r['tp_evaluables']} "
            f"FA {r['falsas_alertas_no_caida']}/{r['no_caida_puntuados']}"
        )
    print(f"json={args.salida_json}")
    print(f"md={args.salida_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
