#!/usr/bin/env python3
"""Copia keypoints l@1280 existentes a la estructura de splits_v3.

No ejecuta el modelo: reutiliza los CSV ya calculados y los coloca bajo el
split nuevo. Siembra datasets/manifests/keypoints_l1280_v3.csv con los eventos
copiados, para que extraer_keypoints.py solo procese los que faltan.

Uso:
    python src/experimentos/reubicar_keypoints_v3.py
    python src/experimentos/reubicar_keypoints_v3.py --apply
"""
from __future__ import annotations

import csv
import shutil
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from extraer_keypoints import rel_sin_dataset  # noqa: E402

V2 = ROOT / "datasets" / "manifests" / "splits_v2.csv"
V3 = ROOT / "datasets" / "manifests" / "splits_v3.csv"
ORIGEN = ROOT / "work" / "keypoints" / "keypoints_l1280"
DESTINO = ROOT / "work" / "keypoints" / "keypoints_l1280_v3"
MAN_ORIGEN = ROOT / "datasets" / "manifests" / "keypoints_l1280.csv"
MAN_DESTINO = ROOT / "datasets" / "manifests" / "keypoints_l1280_v3.csv"
COLS = ["event_id", "dataset", "split", "fps_muestreo", "duracion_s", "n_frames",
        "frames_con_pose", "pose_rate_real", "modelo", "imgsz", "conf"]


def leer(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def ruta(r: dict, split: str) -> Path:
    rel = rel_sin_dataset(r["frames_path"], r["dataset"])
    return DESTINO / r["dataset"] / split / rel.parent / f"{rel.name}_keypoints.csv"


def main(argv: list[str]) -> int:
    apply = "--apply" in argv
    v2 = {r["event_id"]: r for r in leer(V2)}
    v3 = leer(V3)
    man = {r["event_id"]: r for r in leer(MAN_ORIGEN)}

    copiados = 0
    faltan = Counter()
    filas_man = []
    for r in v3:
        viejo = v2[r["event_id"]]
        rel = rel_sin_dataset(r["frames_path"], r["dataset"])
        origen = ORIGEN / r["dataset"] / viejo["split"] / rel.parent / f"{rel.name}_keypoints.csv"
        destino = ruta(r, r["split"])
        if not origen.is_file():
            faltan[(r["dataset"], r["split"])] += 1
            continue
        if apply:
            destino.parent.mkdir(parents=True, exist_ok=True)
            if not destino.is_file():
                shutil.copy2(origen, destino)
        fila = dict(man.get(r["event_id"], {}))
        fila.update({"event_id": r["event_id"], "dataset": r["dataset"],
                     "split": r["split"]})
        filas_man.append(fila)
        copiados += 1

    if apply:
        with MAN_DESTINO.open("w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS)
            w.writeheader()
            for f in filas_man:
                w.writerow({c: f.get(c, "") for c in COLS})

    print(f"{'aplicado' if apply else 'simulacion'}: copiados {copiados}/{len(v3)}")
    print(f"faltan por extraer: {sum(faltan.values())}")
    for k, v in sorted(faltan.items()):
        print(f"  {k[0]:10} {k[1]:9} {v:5d}")
    if apply:
        print(f"manifiesto sembrado: {MAN_DESTINO.relative_to(ROOT)} ({len(filas_man)} filas)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
