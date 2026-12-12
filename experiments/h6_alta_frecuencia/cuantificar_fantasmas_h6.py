"""Cuantificación de tracks fantasma estáticos y efecto de suprimirlos (@15).

Replay equilibrado sobre cache15 registrando por track: duración, rango de
movimiento del centro (relativo a la altura de la caja), confianza mediana
de caja y confirmaciones. Criterio candidato a supresión en nacimiento:
duración>=2s + rango_rel<0,05 + conf_mediana<0,4. Se recalcula TP/FP del
evento ignorando confirmaciones de tracks que cumplen el criterio (y la
variante solo-estático) para medir daño/beneficio antes de implementar.
"""

import csv
import json
import statistics
import sys
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", ROOT / "experiments/regresion_36b", HERE):
    sys.path.insert(0, str(p))

import replay_h6 as rh  # noqa: E402
from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402

CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
SALIDA = HERE / "salidas/cuantificar_fantasmas_h6.json"


def main() -> int:
    inicio = time.perf_counter()
    with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
        ids = [f["event_id"] for f in csv.DictReader(fh)]
    fuentes = rh.cargar(HERE / "cache15" / CACHE15_ID / "train", CACHE15_ID, set(ids))
    visor = load_shadow_rule_settings(ROOT / "configs/visor_prueba.json")
    settings = replace(visor, fall=replace(visor.fall, recumbent_min_descent_ratio=0.3))

    eventos = []
    for eid in ids:
        header, frames = fuentes[eid]
        eventos.append(rh.preparar(header, frames, None, 0.0))

    detalle = []
    for evento in eventos:
        engine = ShadowRuleEngine(settings=settings)
        tracks = {}
        for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
            upd = engine.update(dets, event_ns=ts, session_id=evento["event_id"])
            for tr in upd.tracks:
                t = tracks.setdefault(tr.track_id, {
                    "ts": [], "cx": [], "cy": [], "altos": [], "confs": [], "confs_det": []})
                x1, y1, x2, y2 = tr.detection.bbox
                t["ts"].append(ts)
                t["cx"].append((x1 + x2) / 2)
                t["cy"].append((y1 + y2) / 2)
                t["altos"].append(y2 - y1)
                t["confs_det"].append(tr.detection.confidence)
                if tr.fall.event is not None:
                    t["confs"].append(ts)
        resumen_tracks = {}
        for tid, t in tracks.items():
            if not t["ts"]:
                continue
            alto_med = statistics.median(t["altos"]) if t["altos"] else 0.0
            rango_rel = (max(max(t["cx"]) - min(t["cx"]), max(t["cy"]) - min(t["cy"]))
                         / alto_med) if alto_med > 0 else 999.0
            resumen_tracks[tid] = {
                "dur_s": round((t["ts"][-1] - t["ts"][0]) / 1e9, 2),
                "rango_rel": round(rango_rel, 4),
                "conf_mediana": round(statistics.median(t["confs_det"]), 3),
                "n_confirmaciones": len(t["confs"]),
            }
        detalle.append({"event_id": evento["event_id"], "label": evento["label"],
                        "tracks": resumen_tracks})

    def califica(rt, solo_estatico=False):
        base = rt["dur_s"] >= 2.0 and rt["rango_rel"] < 0.10
        return base if solo_estatico else (base and rt["conf_mediana"] < 0.4)

    def confundir(cualifica):
        tp = fp = fn = tn = 0
        bloqueados = []
        for d in detalle:
            pred = any(rt["n_confirmaciones"] > 0 and not cualifica(rt)
                       for rt in d["tracks"].values())
            if d["label"] == "fall":
                tp += pred
                fn += not pred
                if not pred and any(rt["n_confirmaciones"] > 0 for rt in d["tracks"].values()):
                    bloqueados.append(d["event_id"])
            elif d["label"] == "not_fallen":
                fp += pred
                tn += not pred
        return {"TP": tp, "FP": fp, "FN": fn, "TN": tn}, bloqueados

    base_m, _ = confundir(lambda rt: False)
    estatico_m, bloq_e = confundir(lambda rt: califica(rt, solo_estatico=True))
    ambos_m, bloq_a = confundir(lambda rt: califica(rt, solo_estatico=False))
    n_tracks = sum(len(d["tracks"]) for d in detalle)
    n_cual_a = sum(1 for d in detalle for rt in d["tracks"].values() if califica(rt))
    n_cual_e = sum(1 for d in detalle for rt in d["tracks"].values()
                   if califica(rt, solo_estatico=True))
    informe = {
        "base_equilibrado": base_m,
        "suprimir_estatico_solo": estatico_m,
        "suprimir_estatico_y_baja_conf": ambos_m,
        "tracks_totales": n_tracks,
        "tracks_estaticos": n_cual_e,
        "tracks_estaticos_baja_conf": n_cual_a,
        "TP_perdidos_por_supresion_ambos": bloq_a,
        "TP_perdidos_por_supresion_solo_estatico": bloq_e,
        "detalle_fall07": [d for d in detalle
                           if d["event_id"] == "gmdcsa24__Subject_1_Fall_07"],
        "segundos": round(time.perf_counter() - inicio, 1),
    }
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in informe.items() if k != "detalle_fall07"}, indent=1))
    print("Fall_07:", json.dumps(informe["detalle_fall07"], ensure_ascii=False)[:700])
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
