"""Equivalencia viewer↔replay: mismos perfiles, misma caché, mismas decisiones.

Por el camino exacto del visor cacheado15 (_iter_cache_frames sobre
cache15/f2d423dc… + crear_motor_prueba(perfil)) se reproduce la predicción
por evento de los 48 del piloto en 4 perfiles y se compara con lo ya
replayado en H6 (replay15/stage1). Sin fallback: si falta un fichero o el
header no valida, falla ruidosamente.
"""

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(p))

import probar_web as pw  # noqa: E402
from motor_prueba import crear_motor_prueba  # noqa: E402

SALIDA = HERE / "salidas/equivalencia_cache15_h6.json"


def esperado():
    rep15 = json.loads((HERE / "salidas/replay15_h6.json").read_text(encoding="utf-8"))
    stage1 = json.loads((HERE / "salidas/busqueda_stage1_h6.json").read_text(encoding="utf-8"))
    esp = {
        "c2": {f["event_id"]: f["predicted_any"]
               for f in rep15["variantes"]["c2_15c010"]["filas"]},
        "h6_sensible": {f["event_id"]: f["predicted_any"]
                        for f in rep15["variantes"]["shift20_grouping_15c010"]["filas"]},
        "h6_equilibrado": {f["event_id"]: f["predicted_any"]
                           for f in stage1["filas_por_config"]["ratio0.3_lying62.5ms"]},
        "h6_conservador": {f["event_id"]: f["predicted_any"]
                           for f in stage1["filas_por_config"]["ratio0.6_lying125ms"]},
    }
    return esp


def main() -> int:
    with (HERE / "manifest_piloto48.csv").open(encoding="utf-8") as fh:
        ids = [f["event_id"] for f in csv.DictReader(fh)]
    eventos15 = {e["event_id"]: e for e in pw.cargar_eventos_cache15()}
    esp = esperado()
    informe = {"por_perfil": {}}
    for perfil in ("c2", "h6_equilibrado", "h6_conservador", "h6_sensible"):
        ok = 0
        diffs = []
        for eid in ids:
            _header, frames = pw._iter_cache_frames(
                eventos15[eid]["ruta_cache"], cache_id=pw.CACHE15_ID)
            motor = crear_motor_prueba(perfil=perfil) if perfil != "c2" \
                else crear_motor_prueba()
            pred = False
            for ts in sorted(frames):
                _fi, dets = frames[ts]
                upd = motor.update(dets, event_ns=ts, session_id=f"cache-{eid}")
                if any(tr.fall.event is not None for tr in upd.tracks):
                    pred = True
            if pred == esp[perfil][eid]:
                ok += 1
            else:
                diffs.append({"event_id": eid, "visor": pred,
                              "replay_h6": esp[perfil][eid]})
        informe["por_perfil"][perfil] = {"acuerdos": ok, "total": len(ids), "diffs": diffs}
        print(f"{perfil}: {ok}/{len(ids)} acuerdos diffs={diffs}", flush=True)
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
