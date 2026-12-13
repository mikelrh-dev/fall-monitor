"""H6.8: métricas emparejadas, discordantes, bootstrap agrupado y puertas.

Lee salidas/replay_full_corregida.json. Comparaciones:
- pura frecuencia: maestra30_c010 vs maestra8_c010 (misma fuente/conf).
- frecuencia+conf vs ancla: maestra30_c010 vs maestra8_f025 (= e66d).
- puro conf a 8 FPS: maestra8_c010 vs maestra8_f025.
Bootstrap por grupo (G1 y G2 de folds_h6.csv), 10.000 réplicas, semilla fija.
Puertas predeclaradas (ledger S9): histórica y vía P0. Train = desarrollo
interno, nunca validación independiente.
"""

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

import numpy as np  # noqa: E402

REPLAY = HERE / "salidas/replay_full_corregida.json"
SALIDA = HERE / "salidas/metricas_h6.json"
SEMILLA_BOOT = 20261212
N_BOOT = 10000


def confusion(filas):
    tp = sum(1 for f in filas if f["label"] == "fall" and f["predicted_any"])
    fn = sum(1 for f in filas if f["label"] == "fall" and not f["predicted_any"])
    fp = sum(1 for f in filas if f["label"] == "not_fallen" and f["predicted_any"])
    tn = sum(1 for f in filas if f["label"] == "not_fallen" and not f["predicted_any"])
    mx = sum(1 for f in filas if f["label"] == "mixed" and f["predicted_any"])
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn, "mixed_pred": mx,
            "recall": round(tp / (tp + fn), 4) if tp + fn else None,
            "precision": round(tp / (tp + fp), 4) if tp + fp else None,
            "episodios_total": sum(f.get("n_eventos_any", 0) for f in filas)}


def discordantes(filas_a, filas_b):
    """Cambios de a -> b por clase."""
    ma = {f["event_id"]: f for f in filas_a}
    mb = {f["event_id"]: f for f in filas_b}
    out = Counter()
    detalle = []
    for eid in sorted(set(ma) & set(mb)):
        if ma[eid]["predicted_any"] != mb[eid]["predicted_any"]:
            clase = "TP_ganado" if mb[eid]["label"] == "fall" and mb[eid]["predicted_any"] else \
                    "TP_perdido" if mb[eid]["label"] == "fall" else \
                    "FP_nuevo" if mb[eid]["predicted_any"] else "FP_eliminado"
            out[clase] += 1
            detalle.append({"event_id": eid, "label": mb[eid]["label"],
                            "dataset": mb[eid]["dataset"], "cambio": clase})
    return dict(out), detalle


def bootstrap(filas_a_idx, filas_b_idx, grupos, semilla=SEMILLA_BOOT, n=N_BOOT):
    """IC95% pareado ΔTP/ΔFP/Δrecall remuestreando grupos (con reemplazo)."""
    rng = np.random.default_rng(semilla)
    unic = sorted(set(grupos))
    por_grupo = defaultdict(list)
    for i, g in enumerate(grupos):
        por_grupo[g].append(i)
    dtp = np.zeros(n); dfp = np.zeros(n); drec = np.zeros(n)
    pos_total = {g: sum(1 for i in idx if filas_b_idx[i]["label"] == "fall") for g, idx in por_grupo.items()}
    for r in range(n):
        elegidos = rng.choice(unic, size=len(unic), replace=True)
        tp_a = tp_b = fp_a = fp_b = pos = 0
        for g in elegidos:
            for i in por_grupo[g]:
                fa, fb = filas_a_idx[i], filas_b_idx[i]
                if fb["label"] == "fall":
                    pos += 1
                    tp_b += bool(fb["predicted_any"]); tp_a += bool(fa["predicted_any"])
                elif fb["label"] == "not_fallen":
                    fp_b += bool(fb["predicted_any"]); fp_a += bool(fa["predicted_any"])
        dtp[r] = tp_b - tp_a; dfp[r] = fp_b - fp_a
        drec[r] = (tp_b - tp_a) / pos if pos else 0.0
    def ic(v):
        return {"p2_5": round(float(np.percentile(v, 2.5)), 4),
                "p97_5": round(float(np.percentile(v, 97.5)), 4),
                "media": round(float(v.mean()), 4)}
    return {"dTP": ic(dtp), "dFP": ic(dfp), "dRecall": ic(drec)}


def main() -> int:
    datos = json.loads(REPLAY.read_text(encoding="utf-8"))
    filas_por = {k: v for k, v in datos["filas"].items()}
    folds = {}
    with (HERE / "folds_h6.csv").open(encoding="utf-8") as fh:
        for fila in csv.DictReader(fh):
            folds[fila["event_id"]] = fila
    inv = {r["event_id"]: r for r in json.loads(
        (HERE / "inventario_fuentes.json").read_text(encoding="utf-8"))["eventos"]}

    def estrato_fps(eid):
        r = inv.get(eid, {})
        fps = r.get("fps_cabecera") or r.get("fps_efectivo_csv") or 30
        return ">=29" if fps >= 29 else ("24-28" if fps >= 20 else "<20")

    informe = {"confusiones": {}, "discordantes": {}, "bootstrap": {}, "por_estrato": {},
               "por_dataset": {}, "puertas": {}}
    for settings in ("c2", "shift20"):
        for cond in ("maestra30_c010", "maestra8_c010", "maestra8_f025", "e66d_jpg_c025"):
            clave = f"{settings}|{cond}"
            informe["confusiones"][clave] = confusion(filas_por[clave])
        pares = {
            "frecuencia_pura_30_vs_8_c010": (f"{settings}|maestra8_c010", f"{settings}|maestra30_c010"),
            "frecuencia_conf_30_vs_8f025": (f"{settings}|maestra8_f025", f"{settings}|maestra30_c010"),
            "conf_pura_8c010_vs_8f025": (f"{settings}|maestra8_f025", f"{settings}|maestra8_c010"),
        }
        for nombre, (ca, cb) in pares.items():
            conteo, detalle = discordantes(filas_por[ca], filas_por[cb])
            por_est = {}
            for est in (">=29", "24-28", "<20"):
                sub = [d for d in detalle if estrato_fps(d["event_id"]) == est]
                por_est[est] = dict(Counter(d["cambio"] for d in sub))
            informe["discordantes"][f"{settings}|{nombre}"] = {
                "conteo": conteo, "n": len(detalle), "por_estrato_fps": por_est, "detalle": detalle}
        # Bootstrap agrupado G1 y G2 para frecuencia pura y vs ancla.
        for nombre, (ca, cb) in (("frecuencia_pura", pares["frecuencia_pura_30_vs_8_c010"]),
                                 ("vs_ancla", pares["frecuencia_conf_30_vs_8f025"])):
            fa = {f["event_id"]: f for f in filas_por[ca]}
            fb = {f["event_id"]: f for f in filas_por[cb]}
            ids = [e for e in fb if e in folds]
            for nivel, campo in (("G1", "group_g1"), ("G2", "group_g2")):
                informe["bootstrap"][f"{settings}|{nombre}|{nivel}"] = bootstrap(
                    [fa[e] for e in ids], [fb[e] for e in ids],
                    [folds[e][campo] for e in ids])
        # Por dataset y estrato para la condición máxima.
        clave_max = f"{settings}|maestra30_c010"
        por_ds = {}
        for ds in sorted({f["dataset"] for f in filas_por[clave_max]}):
            por_ds[ds] = confusion([f for f in filas_por[clave_max] if f["dataset"] == ds])
        informe["por_dataset"][clave_max] = por_ds
        por_est = {}
        for est in (">=29", "24-28", "<20"):
            por_est[est] = confusion([f for f in filas_por[clave_max]
                                      if estrato_fps(f["event_id"]) == est])
        informe["por_estrato"][clave_max] = por_est

    # Puertas (sin permanencia aqui; se evalua aparte con el arnes O6).
    for settings in ("c2", "shift20"):
        cand = informe["confusiones"][f"{settings}|maestra30_c010"]
        base = informe["confusiones"][f"{settings}|maestra8_f025"]
        informe["puertas"][settings] = {
            "historica_TP_ganancia>=8": cand["TP"] - base["TP"] >= 8,
            "historica_FP<=60": cand["FP"] <= 60,
            "historica_IC_dRecall_G1>0": informe["bootstrap"][f"{settings}|vs_ancla|G1"]["dRecall"]["p2_5"] > 0,
            "historica_IC_dRecall_G2>0": informe["bootstrap"][f"{settings}|vs_ancla|G2"]["dRecall"]["p2_5"] > 0,
            "P0_FP<=39": cand["FP"] <= 39,
            "P0_TP>=348": cand["TP"] >= 348,
            "delta_TP_vs_ancla": cand["TP"] - base["TP"],
            "delta_FP_vs_ancla": cand["FP"] - base["FP"],
        }
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    for k, v in informe["confusiones"].items():
        print(k, v)
    for k, v in informe["discordantes"].items():
        print(k, v["conteo"], "por estrato:", v["por_estrato_fps"])
    for k, v in informe["puertas"].items():
        print("PUERTAS", k, v)
    for k in ("c2|frecuencia_pura|G1", "c2|frecuencia_pura|G2", "c2|vs_ancla|G1", "c2|vs_ancla|G2"):
        print("BOOT", k, informe["bootstrap"][k])
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
