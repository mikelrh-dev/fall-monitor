"""Corrige etiquetas fallvision del CSV por variante de ruta (f_raw/nf_raw)."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CSV = ROOT / "experiments/motor_simplificado/expansion120/seleccion80.csv"

with CSV.open(encoding="utf-8") as fh:
    filas = list(csv.DictReader(fh))
    campos = fh.fieldnames if hasattr(fh, "fieldnames") else list(filas[0])
with CSV.open(encoding="utf-8") as fh:
    reader = csv.DictReader(fh)
    campos = reader.fieldnames
    filas = list(reader)

corregidos = 0
for fila in filas:
    if fila["dataset"] != "fallvision":
        continue
    src = fila["src_rel"]
    nueva = "fall" if "f_raw" in src and "nf_raw" not in src else "not_fallen"
    if fila["label"] != nueva:
        fila["label"] = nueva
        corregidos += 1
with CSV.open("w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=campos)
    w.writeheader()
    w.writerows(filas)
print(f"etiquetas corregidas: {corregidos}")
