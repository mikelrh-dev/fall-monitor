import json
from pathlib import Path

d = json.loads(Path("experiments/h6_alta_frecuencia/salidas/trazas_eventos_h6.json").read_text(encoding="utf-8"))
frames = d["h6_equilibrado"]["gmdcsa24__Subject_1_ADL_04"]["frames_detalle_muestreados"]


def fmt(x):
    return "/".join("None" if v is None else f"{v:.0f}" for v in (x["tronco"], x["cadera"], x["rodilla"], x["muslo"]))


for f in frames:
    for det in f["dets"]:
        print(f"frame{f['frame']} t={f['ts']/1e9:.2f}s conf={det['conf']} izq[T/C/R/M]={fmt(det['izq'])} der[T/C/R/M]={fmt(det['der'])}")
