"""Bootstrap agrupado G1/G2 y discordantes para ratio06@15 (sin inferencia).

Reusa `bootstrap` y `discordantes` de metricas_h6.py sobre las filas ya
replayadas (replay15_h6.json + replay_full_corregida.json). Comparaciones:
ratio06@15 vs c2@15 (efecto ratio), vs c2@30max y vs c2@8_c010.
"""

import csv
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
for p in (HERE,):
    sys.path.insert(0, str(p))

from metricas_h6 import bootstrap, discordantes  # noqa: E402

SALIDA = HERE / "salidas/bootstrap15_h6.json"


def main() -> int:
    rep15 = json.loads((HERE / "salidas/replay15_h6.json").read_text(encoding="utf-8"))
    repfull = json.loads((HERE / "salidas/replay_full_corregida.json").read_text(encoding="utf-8"))
    folds = {}
    with (HERE / "folds_h6.csv").open(encoding="utf-8") as fh:
        for fila in csv.DictReader(fh):
            folds[fila["event_id"]] = fila

    def filas15(nombre):
        return rep15["variantes"][nombre]["filas"]

    def filas_full(clave):
        return repfull["filas"][clave]

    ratio15 = filas15("c2_ratio06_15c010")
    comparaciones = {
        "ratio06_15_vs_c2_15": (filas15("c2_15c010"), ratio15),
        "ratio06_15_vs_c2_max": (filas_full("c2|maestra30_c010"), ratio15),
        "ratio06_15_vs_c2_8c010": (filas_full("c2|maestra8_c010"), ratio15),
    }
    informe = {"discordantes": {}, "bootstrap": {}}
    for nombre, (fa_list, fb_list) in comparaciones.items():
        conteo, detalle = discordantes(fa_list, fb_list)
        informe["discordantes"][nombre] = {"conteo": conteo, "n": len(detalle),
                                           "detalle": detalle}
        print(nombre, conteo, flush=True)
        fa = {f["event_id"]: f for f in fa_list}
        fb = {f["event_id"]: f for f in fb_list}
        ids = [e for e in fb if e in folds and e in fa]
        for nivel, campo in (("G1", "group_g1"), ("G2", "group_g2")):
            informe["bootstrap"][f"{nombre}|{nivel}"] = bootstrap(
                [fa[e] for e in ids], [fb[e] for e in ids],
                [folds[e][campo] for e in ids])
            print(f"  {nivel}: {informe['bootstrap'][f'{nombre}|{nivel}']}", flush=True)
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
