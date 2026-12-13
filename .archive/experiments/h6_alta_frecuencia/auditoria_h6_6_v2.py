"""Auditoría v2 H3 (diagnóstico): recuperación física vs artefactos de definición.

Por confirmación registra la postura ESTABILIZADA en el instante de confirmar
y tres nociones de recuperación tras confirmar:
- original: primer frame !=LYING (incluye UNKNOWN; solo referencia v1).
- erecta: primer frame con evidencia positiva STANDING/SITTING.
- erecta_sostenida500: primer erecta cuyo entorno (t, t+500ms] tiene >=3
  muestras, cobertura hasta >=t+450ms, sin LYING y >=50 % erectas.
UNKNOWN = incertidumbre (nunca recuperación); huecos/fin de track = censura
(None), nunca tiempo acreditado. Sin modificar el motor; solo lectura.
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

SALIDA = HERE / "salidas/auditoria_h6_6_v2.json"
ERECTA = {"STANDING", "SITTING"}


def reproducir_v2(evento, settings):
    engine = ShadowRuleEngine(settings=settings)
    historiales = {}
    confirmaciones = []
    for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
        update = engine.update(dets, event_ns=ts, session_id=evento["event_id"])
        for track in update.tracks:
            hist = historiales.get(track.track_id)
            if hist is None:
                hist = {"posturas": []}
                historiales[track.track_id] = hist
            if track.fall.event is not None and track.fall.candidate_trace is not None:
                confirmaciones.append({
                    "track": track.track_id,
                    "confirm_ts": track.fall.event.event_ns,
                    "fuente": track.fall.candidate_trace.activation_source,
                    "postura_en_confirm": track.stabilized_posture.posture.value,
                    "hist": hist})
            hist["posturas"].append((ts, track.stabilized_posture.posture.value))
    filas = []
    for conf in confirmaciones:
        posturas = conf["hist"]["posturas"]
        cts = conf["confirm_ts"]
        posteriores = [(t, p) for t, p in posturas if t > cts]
        rec_orig = next(((t - cts) / 1e9 for t, p in posteriores if p != "LYING"), None)
        rec_erecta = next(((t - cts) / 1e9 for t, p in posteriores if p in ERECTA), None)
        rec_sost = None
        for t_post, postura in posteriores:
            if postura not in ERECTA:
                continue
            ventana = [(t, p) for t, p in posturas if t_post < t <= t_post + 500_000_000]
            if len(ventana) < 3 or ventana[-1][0] < t_post + 450_000_000:
                continue  # sin cobertura suficiente: no acreditar
            if any(p == "LYING" for _, p in ventana):
                continue
            positivas = sum(1 for _, p in ventana if p in ERECTA)
            if positivas / len(ventana) < 0.5:
                continue
            rec_sost = (t_post - cts) / 1e9
            break
        ventana2 = [(t, p) for t, p in posturas if cts < t <= cts + 2_000_000_000]
        frac_unknown = (round(sum(1 for _, p in ventana2 if p == "UNKNOWN") / len(ventana2), 4)
                        if ventana2 else None)
        gaps = [(b[0] - a[0]) / 1e6 for a, b in zip(ventana2, ventana2[1:])]
        oscil = sum(1 for a, b in zip([p for _, p in ventana2], [p for _, p in ventana2][1:]) if a != b)
        filas.append({
            "event_id": evento["event_id"], "label": evento["label"],
            "fuente": conf["fuente"], "confirm_ts": cts,
            "postura_en_confirm": conf["postura_en_confirm"],
            "rec_original_s": rec_orig, "rec_erecta_s": rec_erecta,
            "rec_erecta_sostenida500_s": rec_sost,
            "frac_unknown_2s": frac_unknown,
            "hueco_max_2s_ms": round(max(gaps), 1) if gaps else None,
            "oscilaciones_2s": oscil,
        })
    return filas


def bloque(filas, base):
    """base: subconjunto ya filtrado (p. ej. estabilizada==LYING en confirm)."""
    out = {}
    for campo in ("rec_original_s", "rec_erecta_s", "rec_erecta_sostenida500_s"):
        tp = [f[campo] for f in base if f["label"] == "fall" and f[campo] is not None]
        fp = [f[campo] for f in base if f["label"] == "not_fallen" and f[campo] is not None]
        out[campo] = {
            "frac_TP_lt1s": round(sum(1 for v in tp if v <= 1.0) / len(tp), 4) if tp else None,
            "frac_FP_lt1s": round(sum(1 for v in fp if v <= 1.0) / len(fp), 4) if fp else None,
            "n_TP": len(tp), "n_FP": len(fp),
            "auc_inversa": h15.auc_feature(base, campo, -1),
        }
    return out


def main() -> int:
    inicio = time.perf_counter()
    with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
        ids = [f["event_id"] for f in csv.DictReader(fh)]
    fuentes = rh.cargar(rh.DERIVED_DIR, rh.DERIVED_ID, set(ids))
    settings = ab.variantes()["aggr2_visor"]
    informe = {"condiciones": {}}
    for nombre, fps_obj in (("8_c010", 8.0), ("max_c010", None)):
        filas = []
        for eid in ids:
            header, frames = fuentes[eid]
            evento = rh.preparar(header, frames, fps_obj, 0.0)
            filas.extend(reproducir_v2(evento, settings))
        mot = [f for f in filas if f["fuente"] != "recumbent"]
        est_lying = [f for f in mot if f["postura_en_confirm"] == "LYING"]
        informe["condiciones"][nombre] = {
            "confirmaciones": len(filas),
            "motion_total": len(mot),
            "postura_en_confirm_motion": {
                p: sum(1 for f in mot if f["postura_en_confirm"] == p)
                for p in sorted({f["postura_en_confirm"] for f in mot})},
            "frac_motion_estabilizada_LYING_al_confirmar": round(len(est_lying) / len(mot), 4) if mot else None,
            "H3_todas_motion": bloque(filas, mot),
            "H3_solo_estabilizada_LYING": bloque(filas, est_lying),
            "frac_unknown_2s_media_motion": round(statistics.fmean(
                [f["frac_unknown_2s"] for f in mot if f["frac_unknown_2s"] is not None]), 4) if mot else None,
            "oscilaciones_2s_media_motion": round(statistics.fmean(
                [f["oscilaciones_2s"] for f in mot]), 3) if mot else None,
        }
        print(f"{nombre}: {json.dumps(informe['condiciones'][nombre], ensure_ascii=False)[:900]}", flush=True)
    informe["segundos"] = round(time.perf_counter() - inicio, 1)
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"escrito {SALIDA} en {informe['segundos']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
