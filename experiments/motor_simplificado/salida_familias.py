"""Trayectorias de descenso alrededor del primer LYING estabilizado, por familia."""

import json
import re
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXP = ROOT / "experiments/motor_simplificado/expansion120"
ARCHIVOS = [EXP / "trazas_dev_774.jsonl", EXP / "trazas_dev_774b.jsonl",
            EXP / "trazas_fallvision_worker.jsonl"]
TARGETS = {
    "Office__video_8": "FN",
    "Office__video_13": "TP",
    "ADL__04": "TN-lying-largo",
    "C_N_108": "TN-lying-largo",
    "B_N_121": "FP-recumbente",
    "ADL__06": "FP-voluntario",
    "B_D_0008": "TP-recumbente",
    "C_D_0026": "TP-recumbente",
    "B_M_06": "TP",
    "Fall__17": "TP",
}
sesiones = defaultdict(list)
for ruta in ARCHIVOS:
    if not ruta.exists():
        continue
    for linea in ruta.read_text(encoding="utf-8").splitlines():
        if not linea.strip():
            continue
        reg = json.loads(linea)
        if reg.get("kind") == "session_start":
            continue
        ses = re.sub(r"-vuelta-\d+$", "", reg["session"])
        if any(t in ses for t in TARGETS):
            sesiones[(ses, reg["track"])].append(reg)

def resumen(sesion, track, regs):
    regs.sort(key=lambda r: r["ts_ns"])
    tag = next(v for k, v in TARGETS.items() if k in sesion)
    n_lying_est = sum(1 for r in regs if r.get("est") == "LYING")
    eventos = sum(1 for r in regs if r.get("event"))
    print(f"\n{tag:16s} track={track} n={len(regs)} estLYING={n_lying_est} eventos={eventos} sesion={sesion[-60:]}")
    if n_lying_est == 0:
        return
    t_est_lying = next(r["ts_ns"] / 1e9 for r in regs if r.get("est") == "LYING")
    t_raw_lying = next((r["ts_ns"] / 1e9 for r in regs if r.get("raw") == "LYING"), None)
    antes = [r for r in regs if r["ts_ns"] / 1e9 < t_est_lying]
    ultimo_up = next((r for r in reversed(antes) if r.get("raw") in ("STANDING", "SITTING")), None)
    primero_lying = next(r for r in regs if r.get("est") == "LYING")
    if ultimo_up is not None:
        dt = t_est_lying - ultimo_up["ts_ns"] / 1e9
        alto = ultimo_up["bbox"][3] - ultimo_up["bbox"][1]
        desc = (primero_lying["hip_y"] - ultimo_up["hip_y"]) / alto if alto else 0
        desc_sh = (primero_lying["shoulder_y"] - ultimo_up["shoulder_y"]) / alto if alto else 0
        print(f"  ultimo_upright_raw t={ultimo_up['ts_ns']/1e9:.2f} raw={ultimo_up['raw']} "
              f"dt_a_estLYING={dt:.2f}s desc_cadera={desc:.2f} ({desc/dt if dt else 0:.2f}/s) "
              f"desc_hombro={desc_sh:.2f}")
    print(f"  primer_rawLYING={t_raw_lying} primer_estLYING={t_est_lying:.2f} "
          f"hip_y={primero_lying['hip_y']:.0f} trunk_deg={primero_lying.get('trunk_deg')}")
    ventana = [r for r in regs if abs(r["ts_ns"] / 1e9 - t_est_lying) <= 1.0]
    trunks = [r["trunk_deg"] for r in ventana if r.get("trunk_deg") is not None]
    if trunks:
        print(f"  trunk_deg mediano +-1s: {statistics.median(trunks):.1f}")
    n_cand = 0; ultimo_cancel = None; prev = "NORMAL"
    for r in regs:
        if r["ts_ns"] / 1e9 > t_est_lying:
            break
        if r["status"] == "CANDIDATE" and prev != "CANDIDATE":
            n_cand += 1
        if prev == "CANDIDATE" and r["status"] == "NORMAL":
            ultimo_cancel = (r["ts_ns"] / 1e9, r.get("reason"))
        prev = r["status"]
    print(f"  candidatas_antes={n_cand} ultimo_cancel={ultimo_cancel}")

# un track por sesion: el de mas estLYING (desempate: eventos)
por_sesion = defaultdict(list)
for (ses, track), regs in sesiones.items():
    por_sesion[ses].append((track, regs))
for ses, opciones in sorted(por_sesion.items()):
    track, regs = max(opciones, key=lambda op: (
        sum(1 for r in op[1] if r.get("est") == "LYING"),
        sum(1 for r in op[1] if r.get("event"))))
    if sum(1 for r in regs if r.get("est") == "LYING") >= 5:
        resumen(ses, track, regs)
