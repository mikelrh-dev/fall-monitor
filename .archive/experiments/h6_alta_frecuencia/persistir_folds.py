"""H6.0/H6.7: persisten folds G1/G2 por evento con SHA256 (no regenerar).

G1 = columna `fold` persistida en las features S59 (mil_s43.cargar_features).
G2 = GroupKFold(5) sobre grupo estricto `g2`, calculado UNA vez aquí con
sklearn 1.9.1; a partir de ahora se lee este CSV, nunca se recalcula.
Verifica G1 contra evento_fold de secuencias_r2.npz si está disponible.
"""

import csv
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "experiments/s43"))
sys.path.insert(0, str(ROOT / "src"))

import mil_s43  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402
import sklearn  # noqa: E402


def main() -> int:
    datos = mil_s43.cargar_features()
    ds = mil_s43.construir_dataset(datos)
    ids = ds["orden_eventos"]
    g2_map = mil_s43._folds_g2(ds)

    # Verificación cruzada G1 vs secuencias_r2.npz (si existe).
    cruce = {}
    ruta_r2 = ROOT / "experiments/revision/salidas/secuencias_r2.npz"
    if ruta_r2.is_file():
        seq = np.load(ruta_r2, allow_pickle=True)
        ev_r2 = [str(x) for x in seq["eventos"]]
        fold_r2 = {e: int(f) for e, f in zip(ev_r2, seq["evento_fold"])}
        comunes = [e for e in ids if e in fold_r2]
        iguales = sum(1 for e in comunes if fold_r2[e] == ds["fold"][e])
        cruce = {"eventos_r2": len(ev_r2), "comunes": len(comunes),
                 "g1_iguales": iguales}

    salida = HERE / "folds_h6.csv"
    with salida.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["event_id", "label", "dataset", "group_g1", "group_g2", "fold_g1", "fold_g2"])
        for e in ids:
            w.writerow([e, "fall" if ds["y"][e] else "not_fallen", ds["dataset"][e],
                        ds["grupo"][e], ds["g2"][e], ds["fold"][e], g2_map[e]])
    sha = hashlib.sha256(salida.read_bytes()).hexdigest()
    meta = {"sklearn": sklearn.__version__, "n_eventos": len(ids),
            "folds_h6_sha256": sha, "cruce_r2": cruce,
            "nota": "G2 calculado una vez (GroupKFold 5, sklearn arriba); no regenerar."}
    (HERE / "folds_h6_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    from collections import Counter
    print(f"eventos={len(ids)} sha256={sha}")
    print("G1:", dict(Counter(ds['fold'][e] for e in ids)))
    print("G2:", dict(Counter(g2_map[e] for e in ids)))
    print("cruce R2:", cruce)
    # Auditoría de solapamiento de grupos por fold (debe ser 0).
    for nivel, mapa, gm in (("G1", ds["fold"], ds["grupo"]), ("G2", g2_map, ds["g2"])):
        solapes = 0
        for k in sorted(set(mapa.values())):
            test_g = {gm[e] for e in ids if mapa[e] == k}
            train_g = {gm[e] for e in ids if mapa[e] != k}
            solapes += len(test_g & train_g)
        print(f"{nivel}: solapes grupo train/test = {solapes}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
