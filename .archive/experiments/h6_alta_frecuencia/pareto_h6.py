"""Frontera de Pareto de todas las configuraciones evaluadas (solo JSON).

Grupos NO comparables entre sí (separados explícitamente):
- directa_c010: derivadas de la corregida (8/15/max, conf0,10) — comparables.
- historica_f025: e66d JPG y derivada@8 filtrada (ancla, otra fuente).
- sincronia_wrapper: contrafactuales de replay (V2/V3), no configs de motor.
- ml_scores: AUPRC de GRU/MIL, no son detectores de eventos comparables.
Ejes: TP (maximizar), FP (minimizar). Coste: frames/frecuencia y viabilidad
batch1 (p99 57 ms: viable ≤15 FPS). Permanencia de arnés donde existe.
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SALIDA = HERE / "salidas/pareto_h6.json"
FRAMES = {"8": 68_492, "15": 128_230, "max": 245_359}


def met(filas):
    tp = sum(1 for f in filas if f["label"] == "fall" and f["predicted_any"])
    fn = sum(1 for f in filas if f["label"] == "fall" and not f["predicted_any"])
    fp = sum(1 for f in filas if f["label"] == "not_fallen" and f["predicted_any"])
    rec = tp / (tp + fn) if tp + fn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"TP": tp, "FP": fp, "recall": round(rec, 4),
            "precision": round(prec, 4), "F1": round(f1, 4)}


def frente(filas_por_config):
    """Configs no dominadas en (TP max, FP min) dentro del grupo."""
    puntos = []
    for nombre, filas in filas_por_config.items():
        m = met(filas)
        puntos.append((nombre, m["TP"], m["FP"]))
    frente = []
    for nombre, tp, fp in puntos:
        dominado = any(tp2 >= tp and fp2 <= fp and (tp2 > tp or fp2 < fp)
                       for _n2, tp2, fp2 in puntos)
        if not dominado:
            frente.append({"config": nombre, "TP": tp, "FP": fp})
    return sorted(frente, key=lambda d: -d["TP"])


def main() -> int:
    repfull = json.loads((HERE / "salidas/replay_full_corregida.json").read_text(encoding="utf-8"))
    rep15 = json.loads((HERE / "salidas/replay15_h6.json").read_text(encoding="utf-8"))
    over = json.loads((HERE / "salidas/overlays_h6.json").read_text(encoding="utf-8"))
    stage1 = json.loads((HERE / "salidas/busqueda_stage1_h6.json").read_text(encoding="utf-8"))
    sinc = json.loads((HERE / "salidas/variantes_sincronia_h6.json").read_text(encoding="utf-8"))

    grupos = {
        "directa_c010": {
            "c2@8": repfull["filas"]["c2|maestra8_c010"],
            "c2@15": rep15["variantes"]["c2_15c010"]["filas"],
            "c2@max": repfull["filas"]["c2|maestra30_c010"],
            "shift20@8": repfull["filas"]["shift20|maestra8_c010"],
            "shift20@15(solo grouping via rep15)": rep15["variantes"]["shift20_grouping_15c010"]["filas"],
            "shift20@max": repfull["filas"]["shift20|maestra30_c010"],
            "c2_grouping@max": over["variantes"]["c2_grouping_30c010"]["filas"],
            "c2_lying250@max": over["variantes"]["c2_lying250_30c010"]["filas"],
            "c2_ratio06@max": over["variantes"]["c2_ratio06_30c010"]["filas"],
            "shift20_grouping@max": over["variantes"]["shift20_grouping_30c010"]["filas"],
        },
        "historica_f025": {
            "c2@8f025_derivada": repfull["filas"]["c2|maestra8_f025"],
            "c2_e66d_jpg": repfull["filas"]["c2|e66d_jpg_c025"],
            "shift20@8f025": repfull["filas"]["shift20|maestra8_f025"],
        },
    }
    # Stage1 @15 entra en directa_c010 con etiqueta de etapa.
    for nombre, filas in stage1["filas_por_config"].items():
        grupos["directa_c010"][f"stage1_{nombre}@15"] = filas
    # V1 (settings reales) es comparable como config de motor c010.
    for freq in ("8_c010", "max_c010"):
        v1 = sinc["variantes"][freq]["V1_condicional_no_erecta_previa"]
        grupos["directa_c010"][f"V1_condicional@{freq}"] = v1["filas"] \
            if "filas" in v1 else None
    grupos["directa_c010"] = {k: v for k, v in grupos["directa_c010"].items() if v}

    sinc_filas = {}
    for freq in ("8_c010", "max_c010"):
        for var in ("V1_condicional_no_erecta_previa", "V2_puerta_estabilizada",
                    "V3_supresion_recuperacion"):
            c = sinc["variantes"][freq][var]["confusion"]
            rec = c["TP"] / (c["TP"] + c["FN"]) if c["TP"] + c["FN"] else 0.0
            prec = c["TP"] / (c["TP"] + c["FP"]) if c["TP"] + c["FP"] else 0.0
            sinc_filas[f"{var}@{freq}"] = {
                "TP": c["TP"], "FP": c["FP"], "recall": round(rec, 4),
                "precision": round(prec, 4),
                "F1": round(2 * prec * rec / (prec + rec), 4) if prec + rec else 0.0}

    informe = {
        "grupos_comparables": {},
        "sincronia_wrapper_solo_referencia": sinc_filas,
        "coste_frames_por_frecuencia": FRAMES,
        "batch1_viable_hasta_fps": 15,
        "nota": "directa_c010 vs historica_f025 difieren en fuente (direct-video vs JPG) y conf (0,10 vs 0,25 filtrada/directa): no mezclar en una sola frontera.",
    }
    for grupo, configs in grupos.items():
        informe["grupos_comparables"][grupo] = {
            "metricas": {n: met(f) for n, f in configs.items()},
            "frente_pareto_TP_FP": frente(configs),
        }
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    for grupo, datos in informe["grupos_comparables"].items():
        print(f"[{grupo}] frente:")
        for p in datos["frente_pareto_TP_FP"]:
            print(f"  {p['config']}: TP{p['TP']} FP{p['FP']}")
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
