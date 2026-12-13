"""Seleccion estratificada 80 videos (pose-fall-monitor/data) -> 56 dev + 24 holdout.

Universo: solo datasets del train670 (GMDCSA24, fallvision, le2i, mcfd, edf)
con etiqueta derivable sin inventar: directorio Fall/ADL (GMDCSA), manifiesto
train670 (fallvision/le2i), construccion chute/edf = caida. Excluye los 40
actuales del visor. Semilla fija 20261212; split estratificado 70/30.
"""

import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(r"C:\Users\mikel\Documents\pose-fall-monitor\data")
H6 = ROOT / "experiments/h6_alta_frecuencia"
OUT = ROOT / "experiments/motor_simplificado/expansion120"
SEED = 20261212

# Etiquetas desde el manifiesto train670.
labels = {}
fv_code_label = {}
le2i_label = {}
with (H6 / "manifest_train670.csv").open(encoding="utf-8") as fh:
    for fila in csv.DictReader(fh):
        eid = fila["event_id"]
        labels[eid] = fila["label"]
        if eid.startswith("fallvision__"):
            code = eid.split("__")[-1]
            fv_code_label[code] = fila["label"]
            fv_code_label[code.removesuffix("_resized")] = fila["label"]
        if eid.startswith("le2i__"):
            le2i_label[eid.removeprefix("le2i__")] = fila["label"]

# Eventos actuales de los 40 (excluir).
actuales = set()
with (ROOT / "data/manifests/diagnostico_train.csv").open(encoding="utf-8") as fh:
    for fila in csv.DictReader(fh):
        actuales.add(fila["event_id"])


def universo():
    items = []
    # GMDCSA24: Subject_N/{ADL,Fall}/NN.mp4
    for f in (SRC / "GMDCSA24").rglob("*.mp4"):
        parts = f.relative_to(SRC / "GMDCSA24").parts
        if len(parts) != 3 or parts[1] not in ("ADL", "Fall"):
            continue
        sujeto, kind_dir, nombre = parts
        num = f.stem
        eid = f"gmdcsa24__{sujeto}_{kind_dir}_{num}"
        if eid in actuales:
            continue
        items.append({
            "dataset": "gmdcsa24", "kind": kind_dir.lower(),
            "label": "fall" if kind_dir == "Fall" else "not_fallen",
            "src": str(f.relative_to(SRC)), "event_key": eid,
            "priority": 0 if sujeto in ("Subject_2", "Subject_4") else 1,
        })
    # mcfd: chuteNN/camK.mp4 (caidas)
    for f in (SRC / "mcfd").rglob("*.mp4"):
        parts = f.relative_to(SRC / "mcfd").parts
        if len(parts) != 2:
            continue
        chute, cam = parts[0], f.stem
        eid = f"mcfd__{chute}_{cam}"
        if eid in actuales:
            continue
        try:
            num_chute = int(chute.removeprefix("chute"))
        except ValueError:
            continue
        items.append({
            "dataset": "mcfd", "kind": "fall", "label": "fall",
            "src": str(f.relative_to(SRC)), "event_key": eid,
            "priority": 0 if num_chute >= 9 else 1,
        })
    # edf: sujeto/viewK/rgb/*.mp4 (caidas)
    for f in (SRC / "edf").rglob("*.mp4"):
        parts = f.relative_to(SRC / "edf").parts
        if len(parts) != 4:
            continue
        sujeto, vista = parts[0], parts[1]
        eid = f"edf__{sujeto}_{vista}_rgb"
        if any(f"{sujeto}_{vista}" in a for a in actuales):
            continue
        items.append({
            "dataset": "edf", "kind": "fall", "label": "fall",
            "src": str(f.relative_to(SRC)), "event_key": eid, "priority": 0,
        })
    # fallvision: nombres de codigo planos; etiqueta via manifiesto.
    for f in (SRC / "fallvision").rglob("*.mp4"):
        code = f.stem
        label = fv_code_label.get(code)
        if label is None or label == "mixed":
            continue
        eid = f"fallvision__{code}"
        if any(code in a or a.endswith(code) for a in actuales):
            continue
        items.append({
            "dataset": "fallvision", "kind": code[2] if len(code) > 2 else "?",
            "label": label, "src": str(f.relative_to(SRC)),
            "event_key": eid, "priority": 0 if code[0] in "BS" else 1,
        })
    # le2i: Room/video_N.mp4 con etiqueta de manifiesto.
    for f in (SRC / "le2i").rglob("*.mp4"):
        parts = f.relative_to(SRC / "le2i").parts
        if len(parts) != 2:
            continue
        room, nombre = parts[0], f.stem
        key = f"{room}_{nombre}"
        label = le2i_label.get(key)
        if label is None or label == "mixed":
            continue
        eid = f"le2i__{key}"
        if eid in actuales:
            continue
        items.append({
            "dataset": "le2i", "kind": "fall" if label == "fall" else "adl",
            "label": label, "src": str(f.relative_to(SRC)),
            "event_key": eid, "priority": 1,
        })
    return items


CUOTAS = {  # (dataset, grupo) -> n ; grupo = kind salvo fallvision por letra
    ("gmdcsa24", "fall"): 8, ("gmdcsa24", "adl"): 8,
    ("mcfd", "fall"): 16,
    ("edf", "fall"): 7,
    ("le2i", "fall"): 6, ("le2i", "adl"): 6,
}


def clave_grupo(item):
    if item["dataset"] == "fallvision":
        code = item["src"].split("\\")[-1].split("/")[0]
        return (item["dataset"], code[0])  # B/C/S...
    return (item["dataset"], item["kind"])


CUOTAS_FV = {"B": 11, "C": 9, "S": 9}


def main() -> int:
    rng = random.Random(SEED)
    items = universo()
    grupos = {}
    for it in items:
        grupos.setdefault(clave_grupo(it), []).append(it)
    seleccion = []
    for clave, pool in sorted(grupos.items()):
        if clave[0] == "fallvision":
            cuota = CUOTAS_FV.get(clave[1], 0)
        else:
            cuota = CUOTAS.get(clave, 0)
        if cuota == 0:
            continue
        pool_sorted = sorted(pool, key=lambda x: (x["priority"], x["src"]))
        elegidos = pool_sorted[:cuota] if len(pool_sorted) <= cuota else rng.sample(pool_sorted, cuota)
        # split estratificado 70/30 dentro del grupo elegido
        rng.shuffle(elegidos)
        corte = round(len(elegidos) * 0.7)
        for i, it in enumerate(elegidos):
            it = dict(it)
            it["split"] = "dev" if i < corte else "holdout"
            it["local_name"] = it["src"].replace("\\", "__").replace("/", "__")
            seleccion.append(it)
    OUT.mkdir(parents=True, exist_ok=True)
    salidas = OUT / "seleccion80.csv"
    with salidas.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "kind", "label", "split", "event_key", "src_rel", "local_name"])
        w.writeheader()
        for it in sorted(seleccion, key=lambda x: (x["dataset"], x["split"], x["src"])):
            w.writerow({"dataset": it["dataset"], "kind": it["kind"], "label": it["label"],
                        "split": it["split"], "event_key": it["event_key"],
                        "src_rel": it["src"], "local_name": it["local_name"]})
    from collections import Counter
    print("seleccionados:", len(seleccion))
    print(Counter((s["dataset"], s["split"]) for s in seleccion))
    print(Counter((s["dataset"], s["label"]) for s in seleccion))
    print(f"escrito {salidas}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
