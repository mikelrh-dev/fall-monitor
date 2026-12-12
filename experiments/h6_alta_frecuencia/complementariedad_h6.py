"""C: complementariedad reglas↔ML con OOF YA existentes (sin entrenar nada).

Usa scores_outer de MIL S59 (angulos_caja, semilla 0, G1) y las filas del
ancla C2@8_f025 del replay H6. Análisis descriptivo exploratorio:
- Rescate: FN de reglas ordenados por score MIL (TP recuperados vs FP que
  costaría bajar el umbral sobre TN).
- Veto: FP de reglas ordenados por score MIL ascendente (FP evitables vs
  TP que se perderían sobre TP de reglas).
Los umbrales se barren sobre scores OOF externos: elegir un punto sobre
esta misma curva sería optimista; se reporta la curva completa y puntos
descriptivos (p. ej. coste +5 FP), sin fijar umbral operativo.
Contexto previo S32: la cascada ya fue marginal (1 FP eliminada = evento
sin ventanas con score 0 por construcción; memoria Engram 3717).
"""

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SALIDA = HERE / "salidas/complementariedad_h6.json"


def main() -> int:
    mil = json.loads((ROOT / "experiments/s59/salidas/mil_s59.json").read_text(encoding="utf-8"))
    run = mil["runs"]["angulos_caja|s0|g1|mil_max"]
    scores = run["scores_outer"]  # {event_id: float|None}
    rep = json.loads((HERE / "salidas/replay_full_corregida.json").read_text(encoding="utf-8"))
    filas = {f["event_id"]: f for f in rep["filas"]["c2|maestra8_f025"]}
    binarios = {e: f for e, f in filas.items() if f["label"] in ("fall", "not_fallen")}

    fn = [e for e, f in binarios.items()
          if f["label"] == "fall" and not f["predicted_any"]]
    fp = [e for e, f in binarios.items()
          if f["label"] == "not_fallen" and f["predicted_any"]]
    tp_r = [e for e, f in binarios.items()
            if f["label"] == "fall" and f["predicted_any"]]
    tn = [e for e, f in binarios.items()
          if f["label"] == "not_fallen" and not f["predicted_any"]]
    def sc(e):
        v = scores.get(e)
        return -1.0 if v is None else float(v)

    fn_ord = sorted(fn, key=lambda e: -sc(e))
    tn_ord = sorted(tn, key=lambda e: -sc(e))
    # Rescate: umbral en cada FN ordenado; FP costados = TN por encima.
    rescate = []
    for i, e in enumerate(fn_ord):
        umbral = sc(e)
        coste_fp = sum(1 for t in tn_ord if sc(t) >= umbral)
        rescate.append({"tras_recuperar_TP": i + 1, "umbral": umbral,
                        "FP_anadidos": coste_fp, "event_id": e})
    fp_ord = sorted(fp, key=lambda e: sc(e))
    tp_ord = sorted(tp_r, key=lambda e: sc(e))
    veto = []
    for i, e in enumerate(fp_ord):
        umbral = sc(e)
        coste_tp = sum(1 for t in tp_ord if sc(t) <= umbral)
        veto.append({"tras_vetar_FP": i + 1, "umbral": umbral,
                     "TP_perdidos": coste_tp, "event_id": e})
    def en(curva, campo_coste, coste_max):
        mejor = [c for c in curva if c[campo_coste] <= coste_max]
        return mejor[-1] if mejor else None

    informe = {
        "fuente_ml": "mil_s59 angulos_caja|s0|g1|mil_max scores_outer (OOF externo, sin reentrenar)",
        "ancla_reglas": "c2|maestra8_f025 replay H6 (merge)",
        "n_FN_reglas": len(fn), "n_FP_reglas": len(fp),
        "sin_score_FN": sum(1 for e in fn if scores.get(e) is None),
        "sin_score_FP": sum(1 for e in fp if scores.get(e) is None),
        "rescate_coste_mas5FP": en(rescate, "FP_anadidos", 5),
        "rescate_coste_mas10FP": en(rescate, "FP_anadidos", 10),
        "veto_sin_perder_TP": veto[0] if veto and veto[0]["TP_perdidos"] == 0 else None,
        "veto_coste_max1TP": en(veto, "TP_perdidos", 1),
        "primeros_FN_por_score": fn_ord[:10],
        "primeros_FP_por_score_asc": fp_ord[:10],
        "curva_rescate_completa": rescate,
        "curva_veto_completa": veto,
    }
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    for k in ("n_FN_reglas", "n_FP_reglas", "sin_score_FN", "sin_score_FP",
              "rescate_coste_mas5FP", "rescate_coste_mas10FP", "veto_sin_perder_TP",
              "veto_coste_max1TP"):
        print(k, informe[k])
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
