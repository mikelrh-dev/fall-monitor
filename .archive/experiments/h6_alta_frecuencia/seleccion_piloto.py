"""H6.1: selección determinista del piloto (~48), predeclarada antes de extraer.

Orden dentro de cada estrato: SHA256(event_id). Categorías solo de diagnósticos
existentes (ablación aggr2/C2 y casos R4 nombrados); actividad no etiquetada
se marca 'desconocida', nunca se inventa. Mixed fuera del piloto binario.
"""

import csv
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]

abl = json.loads((ROOT / "experiments/regresion_36b/salidas/ablacion_36b.json").read_text(encoding="utf-8"))
filas = {f["event_id"]: f for f in abl["variantes"]["aggr2_visor"]["filas"]}
inv = {r["event_id"]: r for r in json.loads((HERE / "inventario_fuentes.json").read_text(encoding="utf-8"))["eventos"]}


def orden(ids):
    return sorted(ids, key=lambda x: hashlib.sha256(x.encode()).hexdigest())


def fps(eid):
    r = inv.get(eid, {})
    return r.get("fps_cabecera") or r.get("fps_efectivo_csv") or 0


seleccion = []  # (event_id, estrato, razon)


def anadir(eid, estrato, razon):
    assert eid in filas, eid
    assert all(s[0] != eid for s in seleccion), eid
    seleccion.append((eid, estrato, razon))


# --- fall: 24 ---
anadir("fallvision__f_raw_b_1__B_D_0001", "fall_cama_TP_nombrado", "TP caída desde cama (diagnóstico previo)")
anadir("fallvision__f_raw_b_1__B_D_0002", "fall_cama_TP_nombrado", "TP caída desde cama (diagnóstico previo)")
for actor in ("jianjun", "jinhui", "peter"):
    anadir(f"edf__{actor}_view1_rgb_{actor}_view1_rgb", "fall_edf_TP_nombrado", "TP EDF transición larga (diagnóstico previo)")
anadir("fallvision__f_raw_c_2__C_N_104", "fall_FN_pose_nombrado", "FN: selección box-conf descartó mejor pose (R4)")
anadir("fallvision__f_raw_c_2__C_N_116_resized", "fall_FN_pose_nombrado", "FN nombrado R4 multipersona/pose")

fn_por_ds = {"fallvision": 4, "le2i": 2, "mcfd": 1}
for ds, k in fn_por_ds.items():
    pool = orden([e for e, f in filas.items() if f["label"] == "fall" and not f["predicted_any"]
                  and f["dataset"] == ds and all(s[0] != e for s in seleccion)])
    for eid in pool[:k]:
        anadir(eid, "fall_FN_hash", f"FN C2/aggr2 estrato {ds} (orden SHA256)")

tp_pool = orden([e for e, f in filas.items() if f["label"] == "fall" and f["predicted_any"]
                 and all(s[0] != e for s in seleccion)])
altos = [e for e in tp_pool if fps(e) > 30.5]
for eid in altos[:2]:  # contraste de rejilla >30 FPS nativos
    anadir(eid, "fall_TP_control_fps_alto", "TP control con FPS nativo >30 (contraste rejilla maestra)")
resto = orden([e for e in tp_pool if all(s[0] != e for s in seleccion)])
for eid in resto[:8]:
    anadir(eid, "fall_TP_control_hash", "TP control representativo (orden SHA256)")

# --- not_fallen: 24 ---
anadir("fallvision__nf_raw_b_1__B_N_121_resized", "nf_FP_cotidiano_nombrado", "FP acostarse en cama (auditoría visual previa)")
anadir("fallvision__nf_raw_b_1__B_N_141_resized", "nf_FP_cotidiano_nombrado", "FP acostarse en cama (auditoría visual previa)")
anadir("gmdcsa24__Subject_1_ADL_04", "nf_FP_cotidiano_nombrado", "FP actividad cotidiana GMDCSA24 (auditoría visual previa)")
anadir("fallvision__nf_raw_c_1__C_D_0025", "nf_FP_cotidiano_nombrado", "FP flexión confundida con tumbado (auditoría visual previa)")
anadir("fallvision__nf_raw_b_3__B_M_102", "nf_FP_R4_nombrado", "FP nombrado R4 (multipart/persona)")

fp_pool = orden([e for e, f in filas.items() if f["label"] == "not_fallen" and f["predicted_any"]
                 and all(s[0] != e for s in seleccion)])
for eid in fp_pool[:7]:
    anadir(eid, "nf_FP_hash", "FP C2/aggr2 adicional (orden SHA256)")

tn_cuotas = {"fallvision": 4, "GMDCSA24": 3, "le2i": 2, "urfall": 3}
for ds, k in tn_cuotas.items():
    pool = orden([e for e, f in filas.items() if f["label"] == "not_fallen" and not f["predicted_any"]
                  and f["dataset"] == ds and all(s[0] != e for s in seleccion)])
    for eid in pool[:k]:
        anadir(eid, "nf_TN_control_hash", f"TN control estrato {ds} (orden SHA256)")

n_fall = sum(1 for _, s, _ in seleccion if s.startswith("fall"))
n_nf = sum(1 for _, s, _ in seleccion if s.startswith("nf"))
print(f"seleccionados: {len(seleccion)} (fall={n_fall}, not_fallen={n_nf})")
assert n_fall == 24 and n_nf == 24, (n_fall, n_nf)

salida = HERE / "manifest_piloto48.csv"
with salida.open("w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["event_id", "dataset", "label", "pred_aggr2_c2", "fps_nativo_cabecera", "estrato_piloto", "razon_inclusion", "categoria_actividad"])
    for eid, estrato, razon in seleccion:
        f = filas[eid]
        w.writerow([eid, f["dataset"], f["label"], f["predicted_any"], round(fps(eid), 2), estrato, razon, "desconocida"])
        print(f"{eid} | {f['dataset']} {f['label']} pred={f['predicted_any']} fps={fps(eid):.1f} | {estrato}")
sha = hashlib.sha256(salida.read_bytes()).hexdigest()
print(f"manifest_piloto48.csv sha256={sha}")
(HERE / "manifest_piloto48.sha256").write_text(sha + "\n", encoding="utf-8")
