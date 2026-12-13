"""B: selección de frecuencia 8/15/max sobre replays ya existentes (solo JSON).

Sin inferencia ni replays nuevos: agrega TP/FP por dataset y por estrato de
FPS nativo para las configs con tripletas disponibles, discordantes entre
frecuencias por evento y tabla de celdas faltantes (explícitas, no inventadas).
"""

import json
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SALIDA = HERE / "salidas/analisis_frecuencias_h6.json"


def confusion(filas):
    tp = sum(1 for f in filas if f["label"] == "fall" and f["predicted_any"])
    fn = sum(1 for f in filas if f["label"] == "fall" and not f["predicted_any"])
    fp = sum(1 for f in filas if f["label"] == "not_fallen" and f["predicted_any"])
    tn = sum(1 for f in filas if f["label"] == "not_fallen" and not f["predicted_any"])
    rec = tp / (tp + fn) if tp + fn else 0.0
    prec = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"TP": tp, "FP": fp, "recall": round(rec, 4),
            "precision": round(prec, 4), "F1": round(f1, 4)}


def main() -> int:
    repfull = json.loads((HERE / "salidas/replay_full_corregida.json").read_text(encoding="utf-8"))
    rep15 = json.loads((HERE / "salidas/replay15_h6.json").read_text(encoding="utf-8"))
    over = json.loads((HERE / "salidas/overlays_h6.json").read_text(encoding="utf-8"))
    inv = {r["event_id"]: r for r in json.loads(
        (HERE / "inventario_fuentes.json").read_text(encoding="utf-8"))["eventos"]}

    def estrato(eid):
        r = inv.get(eid, {})
        fps = r.get("fps_cabecera") or r.get("fps_efectivo_csv") or 30
        return ">=29" if fps >= 29 else ("24-28" if fps >= 20 else "<20")

    series = {
        "c2": {"8_c010": repfull["filas"]["c2|maestra8_c010"],
               "15_c010": rep15["variantes"]["c2_15c010"]["filas"],
               "max_c010": repfull["filas"]["c2|maestra30_c010"]},
        "c2_ratio06": {"15_c010": rep15["variantes"]["c2_ratio06_15c010"]["filas"],
                       "max_c010": over["variantes"]["c2_ratio06_30c010"]["filas"]},
        "shift20_grouping": {"15_c010": rep15["variantes"]["shift20_grouping_15c010"]["filas"],
                             "max_c010": over["variantes"]["shift20_grouping_30c010"]["filas"]},
    }
    informe = {"series": {}, "faltantes": ["c2_ratio06@8_c010", "shift20_grouping@8_c010"]}
    for nombre, por_freq in series.items():
        bloque = {"global": {}, "por_dataset": {}, "por_estrato_fps": {}, "discordantes": {}}
        for freq, filas in por_freq.items():
            binarias = [f for f in filas if f["label"] in ("fall", "not_fallen")]
            bloque["global"][freq] = confusion(binarias)
            bloque["por_dataset"][freq] = {
                ds: confusion([f for f in binarias if f["dataset"] == ds])
                for ds in sorted({f["dataset"] for f in binarias})}
            bloque["por_estrato_fps"][freq] = {
                est: confusion([f for f in binarias if estrato(f["event_id"]) == est])
                for est in (">=29", "24-28", "<20")}
        freqs = sorted(por_freq)
        for a, b in zip(freqs, freqs[1:]):
            ma = {f["event_id"]: f for f in por_freq[a]}
            mb = {f["event_id"]: f for f in por_freq[b]}
            cambios = Counter()
            for eid in set(ma) & set(mb):
                if ma[eid]["predicted_any"] != mb[eid]["predicted_any"]:
                    lab = mb[eid]["label"]
                    clase = ("TP_ganado" if mb[eid]["predicted_any"] else "TP_perdido") \
                        if lab == "fall" else ("FP_nuevo" if mb[eid]["predicted_any"] else "FP_eliminado")
                    cambios[f"{clase}|{estrato(eid)}"] += 1
            bloque["discordantes"][f"{a}->{b}"] = dict(cambios)
        informe["series"][nombre] = bloque
        print(nombre, bloque["global"], bloque["discordantes"], flush=True)
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
