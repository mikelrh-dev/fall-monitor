"""Sonda: reproducir offline el camino exacto del visor cacheado en ADL_04."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(p))

import probar_web as pw  # noqa: E402
from motor_prueba import crear_motor_prueba  # noqa: E402


def main() -> int:
    evs = pw.cargar_eventos_cache()
    ev = [e for e in evs if e["event_id"] == "gmdcsa24__Subject_1_ADL_04"][0]
    print("ruta_cache:", ev["ruta_cache"])
    _header, frames = pw._iter_cache_frames(ev["ruta_cache"])
    print("frames:", len(frames), "ts min/max:", min(frames), max(frames))
    motor = crear_motor_prueba()
    eventos = []
    estados = {}
    for ts in sorted(frames):
        _fi, dets = frames[ts]
        upd = motor.update(dets, event_ns=ts, session_id=f"cache-{ev['event_id']}")
        for tr in upd.tracks:
            estados[tr.fall.status.value] = estados.get(tr.fall.status.value, 0) + 1
            if tr.fall.event is not None:
                eventos.append((ts, tr.track_id,
                                tr.fall.candidate_trace.activation_source
                                if tr.fall.candidate_trace else None))
    print("confirmaciones:", eventos)
    print("estados track-frame:", estados)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
