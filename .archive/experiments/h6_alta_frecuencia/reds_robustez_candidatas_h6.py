"""RED sintéticos + robustez temporal para las candidatas @15 (sin tocar tests).

Settings candidatas sobre la base visor (C2): ratio0,3@62,5ms y
ratio0,6@125ms. Se evalúan las mismas 5 secuencias sintéticas de
red_sinteticos_ratio06 y la trayectoria de control muestreada a 8/15/30 con
hueco y jitter (reutilizando test_robustez_temporal_h6.muestrear).
"""

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", HERE):
    sys.path.insert(0, str(p))

import tests.test_regresion_cama_36b117d as t  # noqa: E402
from red_sinteticos_ratio06 import SECUENCIAS  # noqa: E402
from test_robustez_temporal_h6 import muestrear  # noqa: E402
from entrega_v2.reglas.evento_caida import FallDetector  # noqa: E402

SALIDA = HERE / "salidas/reds_robustez_candidatas_h6.json"


def contar(fall_settings, muestras):
    detector = FallDetector(**asdict(fall_settings))
    return len(t.eventos(t.ejecutar(detector, muestras)))


def main() -> int:
    visor = t.VISOR
    candidatas = {
        "ratio03_lying62": replace(visor, recumbent_min_descent_ratio=0.3),
        "ratio06_lying125": replace(visor, recumbent_min_descent_ratio=0.6,
                                    lying_confirmation_ns=125_000_000),
    }
    informe = {}
    for nombre, settings in candidatas.items():
        informe[nombre] = {
            "red_sinteticos_eventos": {seq: contar(settings, muestras)
                                       for seq, muestras in SECUENCIAS.items()},
            "robustez": {},
        }
        for fps in (8, 15, 30):
            informe[nombre]["robustez"][f"caida_{fps}fps"] = contar(settings, muestrear(fps))
        informe[nombre]["robustez"]["hueco_30fps"] = contar(
            settings, muestrear(30, hueco_ms=(250, 1450)))
        informe[nombre]["robustez"]["jitter_30fps"] = contar(
            settings, muestrear(30, jitter_ms=20))
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(informe, indent=1))
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
