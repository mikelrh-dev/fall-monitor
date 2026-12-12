"""H6.5: overlays acotados sobre la condición máxima corregida (30c010).

Máx. 5 variantes predeclaradas (sin rejillas): grouping opt-in (c2/shift20),
confirmación tumbado 250 ms y ratio recumbente 0,6 (candidatas previas,
recuperación selectiva), y conf adaptativa causal por flujo (≥0,25 inicia/
continúa sola; 0,10–0,25 solo si solapa IoU≥0,3 con una detección ≥0,25 del
frame anterior — nunca crea track nuevo débil). Sin tocar el motor activo.
Salida: salidas/overlays_h6.json con confusiones y discordantes vs baseline.
"""

import json
import sys
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / "experiments/regresion_36b", HERE):
    sys.path.insert(0, str(p))

import ablacion as ab  # noqa: E402
import replay_h6 as rh  # noqa: E402
from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402

SALIDA = HERE / "salidas/overlays_h6.json"


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    bb = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (aa + bb - inter) if aa + bb - inter > 0 else 0.0


def preparar_confadapt(evento):
    """Filtro causal sobre las detecciones ya preparadas (tuplas por frame)."""
    salida = []
    prev_alta = []
    for dets in evento["detecciones"]:
        altas = [d for d in dets if d.confidence >= 0.25]
        if prev_alta:
            extra = [d for d in dets if 0.10 <= d.confidence < 0.25
                     and max(iou(d.bbox, p.bbox) for p in prev_alta) >= 0.3]
        else:
            extra = []
        salida.append(tuple(altas + extra))
        prev_alta = altas
    copia = dict(evento)
    copia["detecciones"] = salida
    return copia


def confusion(filas):
    tp = sum(1 for f in filas if f["label"] == "fall" and f["predicted_any"])
    fn = sum(1 for f in filas if f["label"] == "fall" and not f["predicted_any"])
    fp = sum(1 for f in filas if f["label"] == "not_fallen" and f["predicted_any"])
    tn = sum(1 for f in filas if f["label"] == "not_fallen" and not f["predicted_any"])
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "episodios": sum(f.get("n_eventos_any", 0) for f in filas)}


def main() -> int:
    import csv as _csv
    with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
        ids = [f["event_id"] for f in _csv.DictReader(fh)]
    fuentes = rh.cargar(rh.DERIVED_DIR, rh.DERIVED_ID, set(ids))
    assert len(fuentes) == 670
    base_c2 = ab.variantes()["aggr2_visor"]
    base_shift = load_shadow_rule_settings(
        ROOT / "configs/candidata_s29_shift20_experimental.json")

    def con_grouping(s):
        return replace(s, tracking=replace(s.tracking, duplicate_grouping_enabled=True))

    def con_lying250(s):
        return replace(s, fall=replace(s.fall, lying_confirmation_ns=250_000_000))

    def con_ratio06(s):
        return replace(s, fall=replace(s.fall, recumbent_min_descent_ratio=0.6))

    variantes = {
        "c2_grouping_30c010": (con_grouping(base_c2), False),
        "c2_lying250_30c010": (con_lying250(base_c2), False),
        "c2_ratio06_30c010": (con_ratio06(base_c2), False),
        "c2_confadapt_30": (base_c2, True),
        "shift20_grouping_30c010": (con_grouping(base_shift), False),
    }
    # Baseline para discordantes: replay ya calculado (c2/shift20 @30c010).
    previo = json.loads((HERE / "salidas/replay_full_corregida.json").read_text(encoding="utf-8"))
    baselines = {
        "c2": {f["event_id"]: f for f in previo["filas"]["c2|maestra30_c010"]},
        "shift20": {f["event_id"]: f for f in previo["filas"]["shift20|maestra30_c010"]},
    }

    salida = {"variantes": {}}
    inicio = time.perf_counter()
    for nombre, (settings, confadapt) in variantes.items():
        filas = []
        for eid in ids:
            header, frames = fuentes[eid]
            evento = rh.preparar(header, frames, None, 0.0)
            if confadapt:
                evento = preparar_confadapt(evento)
            r = ab.reproducir(evento, settings)
            filas.append({"event_id": eid, "label": evento["label"], "dataset": evento["dataset"],
                          "predicted_any": bool(r["predicted_any"]),
                          "n_eventos_any": r.get("n_eventos_any", 0)})
        base_nombre = "c2" if nombre.startswith("c2") else "shift20"
        base = baselines[base_nombre]
        ganados = sum(1 for f in filas if f["label"] == "fall" and f["predicted_any"]
                      and not base[f["event_id"]]["predicted_any"])
        perdidos = sum(1 for f in filas if f["label"] == "fall" and not f["predicted_any"]
                       and base[f["event_id"]]["predicted_any"])
        fp_nuevos = sum(1 for f in filas if f["label"] == "not_fallen" and f["predicted_any"]
                        and not base[f["event_id"]]["predicted_any"])
        fp_evita = sum(1 for f in filas if f["label"] == "not_fallen" and not f["predicted_any"]
                       and base[f["event_id"]]["predicted_any"])
        conf = confusion(filas)
        salida["variantes"][nombre] = {
            "confusion": conf, "TP_ganados": ganados, "TP_perdidos": perdidos,
            "FP_nuevos": fp_nuevos, "FP_evitados": fp_evita, "filas": filas}
        print(f"{nombre}: {conf} TP+{ganados}/-{perdidos} FP+{fp_nuevos}/-{fp_evita} "
              f"({time.perf_counter() - inicio:.0f}s)", flush=True)
    salida["segundos"] = round(time.perf_counter() - inicio, 1)
    SALIDA.write_text(json.dumps(salida, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
