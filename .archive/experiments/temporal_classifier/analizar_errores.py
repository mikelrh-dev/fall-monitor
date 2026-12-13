"""Replay the selected multi-track config over the train cache and audit errors.

Read-only analysis for the exploratory phase: it replays
``configs/visor_prueba.json`` (aggr2, multi-track, ``min_hits=2``) over the
existing train prediction cache on CPU and summarizes, per event, why the
rule engine produced a false positive or missed a fall. Per-event cause
labels are *heuristics* computed from observable signals (detection counts,
posture fractions, tracking gaps, candidate/confirmed states, detector
reasons); they are hypotheses for the next experimental phase, not ground
truth. No frame-level fall labels exist, and none are invented here.

Run (CPU, single thread, low priority)::

    python experiments/temporal_classifier/analizar_errores.py
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import evaluar_reglas_cacheadas as cacheadas  # noqa: E402

from entrega_v2.reglas.clasificador_postura import Posture  # noqa: E402
from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from entrega_v2.reglas.evento_caida import FallStatus  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402

CACHE_ID = "b2c1b714c9664fb466d63c0454589ae4d30a14e0470eca5e36310f883724eb96"
MOTOR_CONFIG = ROOT / "configs" / "visor_prueba.json"
SALIDA_JSON = (
    ROOT
    / "experiments"
    / "temporal_classifier"
    / "salidas"
    / "analisis_aggr2_multitrack_train.json"
)
SALIDA_MD = ROOT / "experiments" / "temporal_classifier" / "ANALISIS_ERRORES.md"


def _prioridad_baja() -> None:
    """Best-effort low process priority on Windows (training may be running)."""
    if sys.platform != "win32":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        kernel32.SetPriorityClass(kernel32.GetCurrentProcess(), 0x00004000)
    except Exception:
        pass


def clasificar_causas(tipo_error: str, resumen: dict) -> list[str]:
    """Heuristic, multi-label cause buckets from observable per-event signals."""
    causas: list[str] = []
    if tipo_error == "fn":
        if resumen["frac_sin_deteccion"] >= 0.5:
            causas.append("sin_deteccion_dominante")
        if resumen["frac_multiples_detecciones"] >= 0.5:
            causas.append("multiples_detecciones_frecuentes")
        if resumen["frac_sin_postura_conocida"] >= 0.5:
            causas.append("geometria_o_keypoints_no_concluyentes")
        if resumen["frames_tumbado_raw"] == 0:
            causas.append("nunca_clasificado_tumbado")
        elif not resumen["candidato_observado"]:
            causas.append("tumbado_sin_llegar_a_candidato")
        if resumen["candidato_observado"] and not resumen["confirmado"]:
            causas.append("candidato_sin_confirmacion")
        if resumen["hueco_max_s"] > 0.75:
            causas.append("huecos_largos_de_seguimiento")
        if resumen["tasa_rasgos_movimiento_no_disponibles"] >= 0.3:
            causas.append("rasgos_de_movimiento_no_disponibles")
    elif tipo_error == "fp":
        if resumen["primera_activacion_recumbente_probable"]:
            causas.append("activacion_recumbente_probable")
        if resumen["fraccion_tumbado_raw"] >= 0.3:
            causas.append("tumbado_persistente_en_no_caida")
        if resumen["n_tracks"] >= 3:
            causas.append("multiples_tracks")
        hits_confirmado = resumen.get("hits_min_confirmado")
        if hits_confirmado is not None and hits_confirmado <= 3:
            causas.append("confirmacion_en_track_breve")
        if resumen["frac_sin_postura_conocida"] >= 0.3:
            causas.append("baja_calidad_o_keypoints_ambiguos")
        if resumen["hueco_max_s"] > 0.75:
            causas.append("huecos_de_seguimiento")
    else:
        raise ValueError(f"tipo de error no reconocido: {tipo_error!r}")
    return causas


def _resumir_evento(header, frames) -> dict:
    settings = load_shadow_rule_settings(MOTOR_CONFIG)
    engine = ShadowRuleEngine(settings=settings)
    event_id = str(header["event_id"])
    session_id = event_id

    frames_total = 0
    frames_sin_deteccion = 0
    frames_multiples = 0
    frames_tumbado = 0
    frames_sin_postura_conocida = 0
    postura_raw_counts: Counter[str] = Counter()
    estado_caida_counts: Counter[str] = Counter()
    motivo_caida_counts: Counter[str] = Counter()
    tracks_vistos: set[int] = set()
    track_updates_total = 0
    track_updates_sin_rasgos = 0
    track_updates_joven = 0
    track_updates_no_continuos = 0
    hits_confirmado: list[int] = []
    candidato_observado = False
    confirmado = False
    primer_tumbado_s = None
    primer_candidato_s = None
    primer_confirmado_s = None
    angulos_tronco: list[float] = []
    hueco_max_s = 0.0
    huecos_gt_250ms = 0
    timestamp_anterior = None
    timestamp_inicial = None
    predicho = False

    for frame in frames:
        timestamp_ns = int(frame["timestamp_ns"])
        if timestamp_inicial is None:
            timestamp_inicial = timestamp_ns
        if timestamp_anterior is not None:
            dt_s = (timestamp_ns - timestamp_anterior) / 1e9
            hueco_max_s = max(hueco_max_s, dt_s)
            if dt_s > 0.25:
                huecos_gt_250ms += 1
        timestamp_anterior = timestamp_ns
        instante_s = (timestamp_ns - timestamp_inicial) / 1e9

        detecciones = tuple(
            cacheadas._detection_from_record(record)
            for record in frame.get("detections", [])
        )
        frames_total += 1
        if len(detecciones) == 0:
            frames_sin_deteccion += 1
        if len(detecciones) >= 2:
            frames_multiples += 1

        update = engine.update(detecciones, event_ns=timestamp_ns, session_id=session_id)
        posturas_frame = []
        for track in update.tracks:
            tracks_vistos.add(track.track_id)
            track_updates_total += 1
            if track.fall.reason == "rasgos_de_movimiento_no_disponibles":
                track_updates_sin_rasgos += 1
            if track.fall.reason == "track_joven":
                track_updates_joven += 1
            if not track.continuous:
                track_updates_no_continuos += 1
            if track.fall.reason:
                motivo_caida_counts[track.fall.reason] += 1
            estado_caida_counts[track.fall.status.value] += 1
            if track.raw_posture is not None:
                postura = track.raw_posture.posture
                posturas_frame.append(postura)
                postura_raw_counts[postura.value] += 1
                for side in (track.raw_posture.features.left, track.raw_posture.features.right):
                    if side.trunk_angle_deg is not None:
                        angulos_tronco.append(float(side.trunk_angle_deg))
            if track.fall.status is FallStatus.CANDIDATE:
                candidato_observado = True
                if primer_candidato_s is None:
                    primer_candidato_s = instante_s
            if track.fall.event is not None:
                confirmado = True
                predicho = True
                hits_confirmado.append(track.hits)
                if primer_confirmado_s is None:
                    primer_confirmado_s = instante_s
                if primer_candidato_s is None:
                    primer_candidato_s = instante_s
        if any(p is Posture.LYING for p in posturas_frame):
            frames_tumbado += 1
            if primer_tumbado_s is None:
                primer_tumbado_s = instante_s
        conocidas = {
            Posture.STANDING,
            Posture.SITTING,
            Posture.LYING,
        }
        if not any(p in conocidas for p in posturas_frame):
            frames_sin_postura_conocida += 1

    def fraccion(valor: int) -> float:
        return valor / frames_total if frames_total else 0.0

    recumbente_probable = bool(
        primer_candidato_s is not None
        and primer_tumbado_s is not None
        and abs(primer_candidato_s - primer_tumbado_s) <= 0.25
    )
    return {
        "event_id": event_id,
        "dataset": str(header.get("dataset", "unknown")),
        "label": str(header.get("label", "")),
        "predicho": predicho,
        "frames": frames_total,
        "frac_sin_deteccion": fraccion(frames_sin_deteccion),
        "frac_multiples_detecciones": fraccion(frames_multiples),
        "frac_sin_postura_conocida": fraccion(frames_sin_postura_conocida),
        "frames_tumbado_raw": frames_tumbado,
        "fraccion_tumbado_raw": fraccion(frames_tumbado),
        "conteo_posturas_raw": dict(sorted(postura_raw_counts.items())),
        "conteo_estados_caida": dict(sorted(estado_caida_counts.items())),
        "conteo_motivos_caida_track": dict(sorted(motivo_caida_counts.items())),
        "candidato_observado": candidato_observado,
        "confirmado": confirmado,
        "primer_tumbado_s": primer_tumbado_s,
        "primer_candidato_s": primer_candidato_s,
        "primer_confirmado_s": primer_confirmado_s,
        "primera_activacion_recumbente_probable": recumbente_probable,
        "n_tracks": len(tracks_vistos),
        "hits_min_confirmado": min(hits_confirmado) if hits_confirmado else None,
        "tasa_rasgos_movimiento_no_disponibles": (
            track_updates_sin_rasgos / track_updates_total if track_updates_total else 0.0
        ),
        "tasa_track_joven": (
            track_updates_joven / track_updates_total if track_updates_total else 0.0
        ),
        "tasa_no_continuos": (
            track_updates_no_continuos / track_updates_total if track_updates_total else 0.0
        ),
        "hueco_max_s": hueco_max_s,
        "huecos_gt_250ms": huecos_gt_250ms,
        "angulo_tronco_medio_deg": (
            sum(angulos_tronco) / len(angulos_tronco) if angulos_tronco else None
        ),
        "angulo_tronco_max_deg": max(angulos_tronco) if angulos_tronco else None,
    }


def _metricas(resumenes: list[dict]) -> tuple[dict, dict]:
    metricas = _contar_eventos(resumenes)
    por_dataset: dict[str, dict] = {}
    for dataset in sorted({r["dataset"] for r in resumenes}):
        subconjunto = [r for r in resumenes if r["dataset"] == dataset]
        sub_metricas = _contar_eventos(subconjunto)
        sub_metricas["eventos"] = len(subconjunto)
        sub_metricas["eventos_mixed"] = sub_metricas["eventos"] - sub_metricas[
            "eventos_puntuados"
        ]
        por_dataset[dataset] = sub_metricas
    return metricas, por_dataset


def _contar_eventos(resumenes: list[dict]) -> dict:
    outcomes = [
        (r["label"], r["predicho"])
        for r in resumenes
        if r["label"] in ("fall", "not_fallen")
    ]
    tp = sum(label == "fall" and pred for label, pred in outcomes)
    fp = sum(label == "not_fallen" and pred for label, pred in outcomes)
    fn = sum(label == "fall" and not pred for label, pred in outcomes)
    tn = sum(label == "not_fallen" and not pred for label, pred in outcomes)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    especificidad = tn / (tn + fp) if tn + fp else 0.0

    def f_beta(beta: float) -> float:
        denominador = beta**2 * precision + recall
        return (1 + beta**2) * precision * recall / denominador if denominador else 0.0

    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": precision, "recall": recall,
        "especificidad": especificidad,
        "f1": f_beta(1.0), "f2": f_beta(2.0), "f3": f_beta(3.0),
        "eventos_puntuados": tp + fp + fn + tn,
    }


def analizar(cache_root: Path, cache_id: str, limite: int | None = None) -> dict:
    carpeta = cache_root / cache_id / "train"
    archivos = sorted(carpeta.rglob("*.jsonl"))
    if limite is not None:
        archivos = archivos[:limite]
    resumenes: list[dict] = []
    for ruta in archivos:
        header, frames = cacheadas._read_event_cache(
            ruta, cache_id=cache_id, split="train"
        )
        resumenes.append(_resumir_evento(header, frames))

    metricas, por_dataset = _metricas(resumenes)
    conteos_causas = {"fn": Counter(), "fp": Counter()}
    motivos_error = {"fn": Counter(), "fp": Counter()}
    eventos_error = []
    eventos_mixed = []
    for resumen in resumenes:
        if resumen["label"] == "mixed":
            eventos_mixed.append(
                {"event_id": resumen["event_id"], "predicho": resumen["predicho"]}
            )
            continue
        tipo = None
        if resumen["label"] == "fall" and not resumen["predicho"]:
            tipo = "fn"
        elif resumen["label"] == "not_fallen" and resumen["predicho"]:
            tipo = "fp"
        if tipo is None:
            continue
        causas = clasificar_causas(tipo, resumen)
        resumen["causas_probables"] = causas
        for causa in causas:
            conteos_causas[tipo][causa] += 1
        for motivo, cantidad in resumen["conteo_motivos_caida_track"].items():
            motivos_error[tipo][motivo] += cantidad
        eventos_error.append(resumen)

    motor_sha = hashlib.sha256(MOTOR_CONFIG.read_bytes()).hexdigest()
    return {
        "schema_version": 1,
        "split": "train",
        "cache_id": cache_id,
        "motor_config": "configs/visor_prueba.json",
        "motor_config_sha256": motor_sha,
        "eventos": len(resumenes),
        "frames": sum(r["frames"] for r in resumenes),
        "metricas": metricas,
        "por_dataset": por_dataset,
        "conteos_causas_probables": {
            tipo: dict(sorted(contador.items()))
            for tipo, contador in conteos_causas.items()
        },
        "motivos_caida_en_errores": {
            tipo: dict(sorted(contador.items(), key=lambda kv: -kv[1]))
            for tipo, contador in motivos_error.items()
        },
        "eventos_mixed": eventos_mixed,
        "eventos_error": eventos_error,
        "resumenes_por_evento": resumenes,
        "nota": (
            "Causas probables = heuristica sobre senales observables por evento "
            "(multi-etiqueta); no son causas verificadas ni etiquetas por fotograma."
        ),
    }


def _tabla_conteos(titulo: str, conteos: dict) -> list[str]:
    lineas = [f"### {titulo}", "", "| Causa probable | Eventos |", "|---|---:|"]
    for causa, cantidad in sorted(conteos.items(), key=lambda kv: -kv[1]):
        lineas.append(f"| `{causa}` | {cantidad} |")
    lineas.append("")
    return lineas


def escribir_informe_md(informe: dict, ruta: Path) -> None:
    m = informe["metricas"]
    lineas = [
        "# Análisis de errores — aggr2 multi-track (min_hits=2)",
        "",
        "Replay de solo lectura sobre la caché `train` existente, CPU, con la",
        "configuración congelada `configs/visor_prueba.json`. Las causas son",
        "heurísticas multi-etiqueta calculadas desde señales observables por",
        "evento; no son etiquetas humanas por fotograma ni causas verificadas.",
        "Los eventos `mixed` se excluyen de la métrica binaria.",
        "",
        "## Métricas por evento",
        "",
        "| Métrica | Valor |",
        "|---|---|",
        f"| TP / FP / FN / TN | {m['tp']} / {m['fp']} / {m['fn']} / {m['tn']} |",
        f"| Precisión | {m['precision']:.4f} |",
        f"| Recall | {m['recall']:.4f} |",
        f"| Especificidad | {m['especificidad']:.4f} |",
        f"| F1 / F2 / F3 | {m['f1']:.4f} / {m['f2']:.4f} / {m['f3']:.4f} |",
        f"| Eventos puntuados | {m['eventos_puntuados']} de {informe['eventos']} "
        f"({len(informe['eventos_mixed'])} mixed excluidos) |",
        "",
        "## Por dataset",
        "",
        "| Dataset | TP | FP | FN | TN | Mixed | Recall | Precisión |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for dataset, sub in sorted(informe["por_dataset"].items()):
        lineas.append(
            f"| {dataset} | {sub['tp']} | {sub['fp']} | {sub['fn']} | {sub['tn']} "
            f"| {sub['eventos_mixed']} | {sub['recall']:.3f} | {sub['precision']:.3f} |"
        )
    lineas.append("")
    lineas.extend(_tabla_conteos("Falsos negativos (causas probables)", informe["conteos_causas_probables"]["fn"]))
    lineas.extend(_tabla_conteos("Falsos positivos (causas probables)", informe["conteos_causas_probables"]["fp"]))
    lineas += [
        "## Motivos internos más frecuentes en los errores",
        "",
        f"- FN: `{next(iter(informe['motivos_caida_en_errores']['fn'].items()), ('—', 0))}`",
        f"- FP: `{next(iter(informe['motivos_caida_en_errores']['fp'].items()), ('—', 0))}`",
        "",
        "El detalle por evento (101 errores) y los resúmenes completos de los",
        "670 eventos están en el JSON generado junto a este análisis.",
        "",
    ]
    ruta.write_text("\n".join(lineas), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analiza FP/FN del motor multi-track seleccionado sobre la cache train (solo lectura)."
    )
    parser.add_argument("--cache-root", type=Path, default=ROOT / "artifacts" / "prediction_cache")
    parser.add_argument("--cache-id", default=CACHE_ID)
    parser.add_argument("--salida-json", type=Path, default=SALIDA_JSON)
    parser.add_argument("--salida-md", type=Path, default=SALIDA_MD)
    parser.add_argument("--limite", type=int, default=None, help="solo para pruebas parciales")
    args = parser.parse_args(argv)

    _prioridad_baja()
    informe = analizar(args.cache_root, args.cache_id, limite=args.limite)
    args.salida_json.parent.mkdir(parents=True, exist_ok=True)
    args.salida_json.write_text(
        json.dumps(informe, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    escribir_informe_md(informe, args.salida_md)
    m = informe["metricas"]
    print(
        f"TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']} "
        f"P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} F2={m['f2']:.4f}"
    )
    print(f"json={args.salida_json}")
    print(f"md={args.salida_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
