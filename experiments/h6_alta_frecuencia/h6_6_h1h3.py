"""H6.6: H1/H2/H3 a alta frecuencia con el MISMO código y criterios que a 8 FPS.

Reutiliza `reproducir` y `auc_feature` de experiments/fp_cotidianas/h1_h5.py
(mismos rasgos sobre trayectoria del motor, mismos umbrales predeclarados en
el ledger fp-cotidianas L9) sobre la caché corregida H6 en tres condiciones
emparejadas por evento: 8_c010, max_c010 (≤30 rejilla entera) y 8_f025.
La comparación pura de frecuencia es max_c010 vs 8_c010 (misma conf/fuente);
8_c010 vs 8_f025 aísla el efecto conf. Sin barridos nuevos ni tocar C2.
Criterios (idénticos a L9 original):
- H1 éxito: AUC recumbent descenso absoluto ≥0,75 pooled (y estable por folds).
- H2 éxito: AUC motion ratio desaceleración ≥0,70.
- H3 éxito: ≥60 % de FP motion recuperan <1 s y ≤5 % de TP recuperan <1 s.
Mejora atribuible a frecuencia: ΔAUC(max − 8_c010) ≥ +0,03 en la misma cohorte.
"""

import csv
import json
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

SALIDA = HERE / "salidas/h6_6_h1h3.json"
CONDICIONES = [
    ("8_c010", 8.0, 0.0),
    ("max_c010", None, 0.0),
    ("8_f025", 8.0, 0.25),
]


def auc_resumen(filas):
    rec = [f for f in filas if f["fuente"] == "recumbent"]
    mot = [f for f in filas if f["fuente"] != "recumbent"]
    out = {
        "H1_recumbent_abs": h15.auc_feature(rec, "h1_descenso_abs", 1),
        "H1_recumbent_torso": h15.auc_feature(rec, "h1_descenso_torso", 1),
        "H2_motion_ratio": h15.auc_feature(mot, "h2_ratio_desc", 1),
        "H3_motion_recuperacion_inv": h15.auc_feature(mot, "h3_recuperacion_s", -1),
        "H1_todas_abs": h15.auc_feature(filas, "h1_descenso_abs", 1),
        "H2_todas_ratio": h15.auc_feature(filas, "h2_ratio_desc", 1),
    }
    return out


def por_folds(filas):
    out = {}
    for fold in (0, 1):
        rec = [f for f in filas if f["fuente"] == "recumbent" and f["fold"] == fold]
        mot = [f for f in filas if f["fuente"] != "recumbent" and f["fold"] == fold]
        out[f"fold{fold}"] = {
            "H1_recumbent_abs": h15.auc_feature(rec, "h1_descenso_abs", 1),
            "H2_motion_ratio": h15.auc_feature(mot, "h2_ratio_desc", 1),
        }
    return out


def h3_regla(filas):
    def cuenta(sub):
        tp_rec = sum(1 for f in sub if f["label"] == "fall"
                     and f["h3_recuperacion_s"] is not None and f["h3_recuperacion_s"] <= 1.0)
        fp_rec = sum(1 for f in sub if f["label"] == "not_fallen"
                     and f["h3_recuperacion_s"] is not None and f["h3_recuperacion_s"] <= 1.0)
        return tp_rec, fp_rec
    mot = [f for f in filas if f["fuente"] != "recumbent"]
    tp_m = sum(1 for f in mot if f["label"] == "fall")
    fp_m = sum(1 for f in mot if f["label"] == "not_fallen")
    tp_rec, fp_rec = cuenta(mot)
    return {"motion_TP_recuperan_lt1s": tp_rec, "motion_TP_total": tp_m,
            "motion_FP_recuperan_lt1s": fp_rec, "motion_FP_total": fp_m,
            "frac_TP_recuperan": round(tp_rec / tp_m, 4) if tp_m else None,
            "frac_FP_recuperan": round(fp_rec / fp_m, 4) if fp_m else None,
            "todas_TP_perdidos_y_FP_evitados": list(cuenta(filas))}


def primera_por_evento(filas):
    out = {}
    for f in filas:
        out.setdefault(f["event_id"], f)
    return out


def main() -> int:
    inicio = time.perf_counter()
    folds = {}
    with (HERE / "folds_h6.csv").open(encoding="utf-8") as fh:
        for fila in csv.DictReader(fh):
            folds[fila["event_id"]] = int(fila["fold_g1"])
    with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
        ids = [f["event_id"] for f in csv.DictReader(fh)]
    fuentes = rh.cargar(rh.DERIVED_DIR, rh.DERIVED_ID, set(ids))
    assert len(fuentes) == 670
    settings = ab.variantes()["aggr2_visor"]

    informe = {"condiciones": {}}
    filas_por_cond = {}
    for nombre, fps_obj, conf_min in CONDICIONES:
        filas = []
        for eid in ids:
            header, frames = fuentes[eid]
            evento = rh.preparar(header, frames, fps_obj, conf_min)
            evento["fold"] = folds.get(eid, -1)
            filas.extend(h15.reproducir(evento, settings))
        filas_por_cond[nombre] = filas
        informe["condiciones"][nombre] = {
            "n_confirmaciones": len(filas),
            "auc": auc_resumen(filas),
            "por_folds_G1": por_folds(filas),
            "H3_regla_1s": h3_regla(filas),
        }
        print(f"{nombre}: confirmaciones={len(filas)} AUC={informe['condiciones'][nombre]['auc']}",
              flush=True)

    # Cohorte emparejada: primera confirmación por evento presente en ambas.
    p8 = primera_por_evento(filas_por_cond["8_c010"])
    pmax = primera_por_evento(filas_por_cond["max_c010"])
    comunes = sorted(set(p8) & set(pmax))
    def auc_pareado(campo, subset):
        a = [{**p8[e], "label": p8[e]["label"]} for e in comunes
             if (p8[e]["fuente"] == "recumbent") == (subset == "recumbent")]
        b = [{**pmax[e], "label": pmax[e]["label"]} for e in comunes
             if (p8[e]["fuente"] == "recumbent") == (subset == "recumbent")]
        # La fuente puede diferir entre condiciones; el subconjunto se fija por
        # la condición 8_c010 para que la cohorte sea idéntica en ambos brazos.
        return (h15.auc_feature(a, campo, 1), h15.auc_feature(b, campo, 1))

    pareado = {"n_eventos_comunes": len(comunes)}
    a1, b1 = auc_pareado("h1_descenso_abs", "recumbent")
    a2, b2 = auc_pareado("h2_ratio_desc", "motion")
    pareado["H1_recumbent"] = {"8_c010": a1, "max_c010": b1}
    pareado["H2_motion"] = {"8_c010": a2, "max_c010": b2}
    informe["pareado_primera_confirmacion"] = pareado
    informe["segundos"] = round(time.perf_counter() - inicio, 1)
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print("PAREADO", json.dumps(pareado, ensure_ascii=False))
    for nombre in filas_por_cond:
        print(f"H3 {nombre}:", informe["condiciones"][nombre]["H3_regla_1s"])
    print(f"escrito {SALIDA} en {informe['segundos']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
