"""Diff por evento entre dos CSV de replay_diff.py."""

import csv
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

def cargar(ruta):
    with open(HERE / ruta, encoding="utf-8") as fh:
        return {r["event_id"]: r for r in csv.DictReader(fh)}

a = cargar(sys.argv[1])
b = cargar(sys.argv[2])
print("ganados (0->1):")
for k, v in b.items():
    if v["predicho"] != a[k]["predicho"] and v["predicho"] == "1":
        print(f"  {v['label']:10s} {k} n {a[k]['n_eventos']}->{v['n_eventos']}")
print("perdidos (1->0):")
for k, v in b.items():
    if v["predicho"] != a[k]["predicho"] and v["predicho"] == "0":
        print(f"  {v['label']:10s} {k} n {a[k]['n_eventos']}->{v['n_eventos']}")
solo_n = [k for k in a if a[k]["predicho"] == b[k]["predicho"] and a[k]["n_eventos"] != b[k]["n_eventos"]]
print(f"mismo_predicho_distinto_n: {len(solo_n)}")
for k in solo_n:
    print(f"  {b[k]['label']:10s} {k} n {a[k]['n_eventos']}->{b[k]['n_eventos']}")
