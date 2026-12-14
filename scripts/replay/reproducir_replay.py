"""Reproduce una sesión grabada por `grabar_replay` sobre el motor actual.

Usa la factoría de perfiles existente (`motor_prueba.crear_motor_prueba`):
por defecto el perfil de la cabecera de la sesión; `--perfil` lo sustituye
para comparar configuraciones sobre exactamente las mismas detecciones.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RAIZ_ENTREGA = Path(__file__).resolve().parents[2]
for _ruta in (RAIZ_ENTREGA / "src", RAIZ_ENTREGA / "scripts"):
    if str(_ruta) not in sys.path:
        sys.path.insert(0, str(_ruta))

from grabar_replay import deteccion_desde_dict  # noqa: E402
from motor_prueba import crear_motor_prueba  # noqa: E402


def leer_sesion(ruta) -> dict:
    lineas = Path(ruta).read_text(encoding="utf-8").strip().splitlines()
    if not lineas:
        raise ValueError(f"sesión vacía: {ruta}")
    cabecera = json.loads(lineas[0])
    frames = [json.loads(linea) for linea in lineas[1:]]
    return {"cabecera": cabecera, "frames": frames}


def reproducir_sesion(ruta, *, perfil=None) -> dict:
    sesion = leer_sesion(ruta)
    cabecera = sesion["cabecera"]
    engine = crear_motor_prueba(perfil=perfil or cabecera.get("perfil", "motor_simple_v1"))
    nombre = Path(cabecera.get("fuente", "sesion")).stem
    eventos = []
    for frame in sesion["frames"]:
        dets = [deteccion_desde_dict(d) for d in frame["detections"]]
        upd = engine.update(
            dets,
            event_ns=int(frame["timestamp_ns"]),
            session_id=nombre,
        )
        for tr in upd.tracks:
            if tr.fall.event is not None:
                eventos.append(
                    {
                        "timestamp_ns": int(frame["timestamp_ns"]),
                        "track_id": tr.track_id,
                    }
                )
    return {
        "episodios": len(eventos),
        "eventos": eventos,
        "frames": len(sesion["frames"]),
        "perfil": perfil or cabecera.get("perfil"),
        "cabecera": cabecera,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Reproduce una sesión grabada sobre el motor.")
    parser.add_argument("ruta", type=Path)
    parser.add_argument("--perfil", default=None)
    parser.add_argument("--salida", type=Path, default=None)
    args = parser.parse_args()
    resultado = reproducir_sesion(args.ruta, perfil=args.perfil)
    resumen = {k: v for k, v in resultado.items() if k != "cabecera"}
    if args.salida:
        args.salida.write_text(json.dumps(resultado, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(resumen, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
