"""Auditoría metodológica H6.6 (H2/H3): sin barridos, solo diagnóstico.

Para cada confirmación (8_c010 y max_c010, motor C2 congelado) registra:
- H3 original: primer frame estabilizado !=LYING tras confirmar.
- H3 sostenida 500 ms: primer !=LYING que se mantiene >=500 ms sin volver a
  LYING (censurada si el track/clip termina antes).
- Oscilaciones posturales en los 2 s posteriores y frames hasta recuperar.
- H2: motivo de no-disponibilidad (sin spell LYING, sin altura, <2 velocidades,
  pico<=0) y cobertura por condición/fuente/etiqueta.
Candidatos visuales pareados: TP con rec_original@max<=0,1 s y rec@8>=1 s o
None. Extrae 3 fotogramas por caso desde el original (sin ffmpeg) para lectura.
"""

import csv
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / "experiments/regresion_36b",
          ROOT / "experiments/fp_cotidianas", HERE):
    sys.path.insert(0, str(p))

import ablacion as ab  # noqa: E402
import h1_h5 as h15  # noqa: E402
import replay_h6 as rh  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402

SALIDA = HERE / "salidas/auditoria_h6_6.json"
VIS_DIR = HERE / "salidas/auditoria_h6_6"


def reproducir_audit(evento, settings):
    engine = ShadowRuleEngine(settings=settings)
    historiales = {}
    confirmaciones = []
    for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
        update = engine.update(dets, event_ns=ts, session_id=evento["event_id"])
        for track in update.tracks:
            hist = historiales.get(track.track_id)
            if hist is None:
                hist = {"posturas": [], "serie": []}
                historiales[track.track_id] = hist
            det = track.detection
            cadera = h15.centro(det.keypoints, (11, 12))
            hist["serie"].append((ts, cadera[1] if cadera else None,
                                  det.bbox[3] - det.bbox[1]))
            if track.fall.event is not None and track.fall.candidate_trace is not None:
                confirmaciones.append({
                    "track": track.track_id,
                    "confirm_ts": track.fall.event.event_ns,
                    "fuente": track.fall.candidate_trace.activation_source,
                    "hist": hist})
            hist["posturas"].append((ts, track.stabilized_posture.posture.value))
    filas = []
    for conf in confirmaciones:
        posturas = conf["hist"]["posturas"]
        serie = conf["hist"]["serie"]
        cts = conf["confirm_ts"]
        # H3 original y sostenida.
        rec_orig = None
        rec_frames = None
        conteo = 0
        for t_post, postura in posturas:
            if t_post > cts:
                conteo += 1
                if postura != "LYING" and rec_orig is None:
                    rec_orig = (t_post - cts) / 1e9
                    rec_frames = conteo
        rec_sost = None
        for t_post, postura in posturas:
            if t_post <= cts or postura == "LYING":
                continue
            ventana = [(t, p) for t, p in posturas if t_post < t <= t_post + 500_000_000]
            if posturas and posturas[-1][0] < t_post + 500_000_000:
                continue  # censurada: no se puede verificar sostenida
            if all(p != "LYING" for _, p in ventana):
                rec_sost = (t_post - cts) / 1e9
                break
        # Oscilaciones en 2 s posteriores.
        linea = [p for t, p in posturas if cts < t <= cts + 2_000_000_000]
        oscil = sum(1 for a, b in zip(linea, linea[1:]) if a != b)
        # H2 motivos.
        idx = max((i for i, (t, _) in enumerate(posturas) if t <= cts), default=None)
        spell_start = None
        if idx is not None:
            j = idx
            while j >= 0 and posturas[j][1] == "LYING":
                spell_start = posturas[j][0]
                j -= 1
        altos = [alto for (ts_s, _y, alto), (_t, postura) in zip(serie, posturas)
                 if postura in ("STANDING", "SITTING")
                 and ts_s < (spell_start or cts)]
        altura = statistics.median(altos) if altos else None
        motivo = None
        ratio = None
        n_vels = 0
        if spell_start is None:
            motivo = "sin_spell_tumbado"
        elif not altura:
            motivo = "sin_altura"
        else:
            vels = h15.velocidad_en([(t, y) for t, y, _a in serie],
                                    spell_start - 1_000_000_000, spell_start, altura)
            if not vels:
                motivo = "sin_velocidades"
            elif not max(vels):
                motivo = "pico_cero"
            else:
                n_vels = len(vels)
                ratio = round(statistics.fmean(vels[-2:]) / max(vels), 4)
        filas.append({
            "event_id": evento["event_id"], "label": evento["label"],
            "dataset": evento["dataset"], "fuente": conf["fuente"],
            "track": conf["track"], "confirm_ts": cts,
            "rec_original_s": rec_orig, "rec_frames": rec_frames,
            "rec_sostenida500_s": rec_sost, "oscilaciones_2s": oscil,
            "h2_ratio": ratio, "h2_motivo_no_disponible": motivo, "h2_n_vels": n_vels,
        })
    return filas


def pct(vals, p):
    if not vals:
        return None
    vals = sorted(vals)
    return round(vals[min(len(vals) - 1, int(p * len(vals)))], 4)


def resumen_h3(filas, campo):
    mot = [f for f in filas if f["fuente"] != "recumbent"]
    tp = [f[campo] for f in mot if f["label"] == "fall" and f[campo] is not None]
    fp = [f[campo] for f in mot if f["label"] == "not_fallen" and f[campo] is not None]
    return {
        "frac_TP_rec_lt1s": round(sum(1 for v in tp if v <= 1.0) / len(tp), 4) if tp else None,
        "frac_FP_rec_lt1s": round(sum(1 for v in fp if v <= 1.0) / len(fp), 4) if fp else None,
        "n_TP_con_dato": len(tp), "n_FP_con_dato": len(fp),
        "auc_inversa": h15.auc_feature(mot, campo, -1),
    }


def main() -> int:
    inicio = time.perf_counter()
    with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
        ids = [f["event_id"] for f in csv.DictReader(fh)]
    fuentes = rh.cargar(rh.DERIVED_DIR, rh.DERIVED_ID, set(ids))
    settings = ab.variantes()["aggr2_visor"]
    informe = {"condiciones": {}}
    por_cond = {}
    for nombre, fps_obj in (("8_c010", 8.0), ("max_c010", None)):
        filas = []
        for eid in ids:
            header, frames = fuentes[eid]
            evento = rh.preparar(header, frames, fps_obj, 0.0)
            filas.extend(reproducir_audit(evento, settings))
        por_cond[nombre] = filas
        mot = [f for f in filas if f["fuente"] != "recumbent"]
        recs_tp = [f["rec_original_s"] for f in mot
                   if f["label"] == "fall" and f["rec_original_s"] is not None]
        cobertura_h2 = {}
        for fuente in sorted({f["fuente"] for f in filas}):
            sub = [f for f in filas if f["fuente"] == fuente]
            cobertura_h2[fuente] = {
                "filas": len(sub),
                "con_ratio": sum(1 for f in sub if f["h2_ratio"] is not None),
                "motivos": {m: sum(1 for f in sub if f["h2_motivo_no_disponible"] == m)
                            for m in ("sin_spell_tumbado", "sin_altura", "sin_velocidades", "pico_cero")},
            }
        informe["condiciones"][nombre] = {
            "confirmaciones": len(filas),
            "fuentes": {fu: sum(1 for f in filas if f["fuente"] == fu)
                        for fu in sorted({f["fuente"] for f in filas})},
            "H3_original": resumen_h3(filas, "rec_original_s"),
            "H3_sostenida500": resumen_h3(filas, "rec_sostenida500_s"),
            "rec_original_TP_motion_cuiles": {
                "p10": pct(recs_tp, .1), "p50": pct(recs_tp, .5), "p90": pct(recs_tp, .9),
                "frac_le33ms": round(sum(1 for v in recs_tp if v <= 0.033) / len(recs_tp), 4) if recs_tp else None,
                "frac_le100ms": round(sum(1 for v in recs_tp if v <= 0.1) / len(recs_tp), 4) if recs_tp else None,
                "frac_le250ms": round(sum(1 for v in recs_tp if v <= 0.25) / len(recs_tp), 4) if recs_tp else None,
            },
            "oscilaciones_2s_media_motion_TP": round(statistics.fmean(
                [f["oscilaciones_2s"] for f in mot if f["label"] == "fall"]), 3) if mot else None,
            "cobertura_H2": cobertura_h2,
            "H2_auc_todas": h15.auc_feature(filas, "h2_ratio", 1),
            "H2_auc_motion": h15.auc_feature(mot, "h2_ratio", 1),
        }
        print(f"{nombre}: {informe['condiciones'][nombre]}", flush=True)

    # Casos pareados visuales: TP rec@max<=0,1s y rec@8>=1s o None (1ª conf.).
    def primera(filas):
        out = {}
        for f in filas:
            out.setdefault(f["event_id"], f)
        return out
    p8, pmax = primera(por_cond["8_c010"]), primera(por_cond["max_c010"])
    candidatos = []
    for eid in sorted(set(p8) & set(pmax)):
        fm, f8 = pmax[eid], p8[eid]
        if fm["label"] != "fall":
            continue
        if fm["rec_original_s"] is not None and fm["rec_original_s"] <= 0.1 and (
                f8["rec_original_s"] is None or f8["rec_original_s"] >= 1.0):
            candidatos.append({"event_id": eid, "rec_max_s": fm["rec_original_s"],
                               "rec_8_s": f8["rec_original_s"], "confirm_ts_max": fm["confirm_ts"]})
    candidatos.sort(key=lambda c: (c["rec_max_s"], c["event_id"]))
    informe["casos_visual_rate"] = candidatos[:12]
    informe["n_casos_pareados_anomalos"] = len(candidatos)
    informe["segundos"] = round(time.perf_counter() - inicio, 1)
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"casos pareados anomalos: {len(candidatos)}; primeros: {candidatos[:5]}")
    print(f"escrito {SALIDA} en {informe['segundos']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
