"""Diagnostico de confirmaciones prematuras MCFD vs TP (cache15, secundario).

Por cada confirmacion con el perfil dedup registra: t, track, hits, bbox,
margen al borde (px y relativo), fraccion de keypoints >=0.5 y minima por
lado (hombro/cadera/rodilla/tobillo). Imprime cabecera de chute03 y las
confirmaciones de los eventos objetivo + percentiles de TP.
"""

import csv
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", HERE):
    sys.path.insert(0, str(p))

import replay_h6 as rh  # noqa: E402
from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402

CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
OBJETIVOS = {"mcfd__chute03_cam4", "mcfd__chute06_cam3", "mcfd__chute07_cam3",
             "mcfd__chute01_cam1", "gmdcsa24__Subject_1_Fall_07"}


def frac50(det):
    confs = [kp.confidence for kp in det.keypoints]
    return sum(1 for c in confs if c >= 0.5) / len(confs) if confs else 0.0


def min_lado(det):
    vals = []
    for idxs in ((5, 11, 13, 15), (6, 12, 14, 16)):
        vals.append(min(det.keypoints[i].confidence for i in idxs))
    return min(vals)


def main() -> int:
    settings = load_shadow_rule_settings(
        ROOT / "configs/candidata_h6_equilibrado_estatico_sentado_d005_agrupado_dedup_experimental.json")
    with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
        ids = [f["event_id"] for f in csv.DictReader(fh)]
    labels = {}
    with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
        for fila in csv.DictReader(fh):
            labels[fila["event_id"]] = fila["label"]
    fuentes = rh.cargar(HERE / "cache15" / CACHE15_ID / "train", CACHE15_ID, set(ids))
    h0, _ = fuentes["mcfd__chute03_cam4"]
    print("header chute03:", {k: h0.get(k) for k in sorted(h0) if k not in ("frames",)})
    registros = []
    for eid in ids:
        header, frames = fuentes[eid]
        evento = rh.preparar(header, frames, None, 0.0)
        ancho = header.get("image_width") or header.get("width") or 0
        alto = header.get("image_height") or header.get("height") or 0
        engine = ShadowRuleEngine(settings=settings)
        for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
            upd = engine.update(dets, event_ns=ts, session_id=eid)
            for tr in upd.tracks:
                if tr.fall.event is not None:
                    x1, y1, x2, y2 = tr.detection.bbox
                    margen = min(x1, y1, ancho - x2, alto - y2) if ancho else -1
                    reg = {"event_id": eid, "label": labels[eid], "t": round(ts / 1e9, 2),
                           "track": tr.track_id, "hits": tr.hits,
                           "bbox": [round(v) for v in (x1, y1, x2, y2)],
                           "margen_px": round(margen),
                           "frac50": round(frac50(tr.detection), 2),
                           "min_lado": round(min_lado(tr.detection), 2)}
                    registros.append(reg)
                    if eid in OBJETIVOS:
                        print(reg, flush=True)
    tp = [r for r in registros if r["label"] == "fall"]
    for clave in ("margen_px", "frac50", "min_lado", "hits"):
        vals = sorted(r[clave] for r in tp)
        if vals:
            n = len(vals)
            print(f"TP {clave}: p5={vals[n//20]} p25={vals[n//4]} mediana={vals[n//2]}")
    print(f"total confirmaciones TP: {len(tp)}; con margen<20px: "
          f"{sum(1 for r in tp if r['margen_px'] < 20)}; frac50<0.5: "
          f"{sum(1 for r in tp if r['frac50'] < 0.5)}; min_lado<0.15: "
          f"{sum(1 for r in tp if r['min_lado'] < 0.15)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
