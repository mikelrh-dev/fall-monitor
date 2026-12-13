"""Comprobación RED sintéticos vs ratio06 (sin modificar los tests originales).

Importa los helpers/secuencias de tests/test_regresion_cama_36b117d.py y
ejecuta las 5 secuencias (4 voluntarias + caída real de control) con el
detector C2 (visor) y con C2+recumbent_min_descent_ratio=0,6. Diferencia
explícita: estos RED son sintéticos a nivel FallDetector; los eventos
reales del replay son otra evidencia (no se mezclan).
"""

import json
import sys
from dataclasses import asdict, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(p))

from entrega_v2.reglas.clasificador_postura import Posture  # noqa: E402
from entrega_v2.reglas.evento_caida import FallDetector  # noqa: E402
import tests.test_regresion_cama_36b117d as t  # noqa: E402

SECUENCIAS = {
    "rodando_en_cama_ya_tumbado": t.secuencia_rodando_en_cama(),
    "sentarse_y_tumbarse_en_cama": t.secuencia_sentarse_y_tumbarse(),
    "tumbado_voluntario_en_sofa": [
        t.muestra(0, Posture.SITTING, 480, tronco_deg=15.0, altura_px=520.0),
        t.muestra(200, Posture.LYING, 522, tronco_deg=88.0, altura_px=340.0),
        t.muestra(300, Posture.LYING, 526, tronco_deg=88.0, altura_px=340.0),
        t.muestra(400, Posture.LYING, 530, tronco_deg=88.0, altura_px=340.0),
    ],
    "flexion_confundida_tumbado": [
        t.muestra(0, Posture.STANDING, 300, hombro_y=100, tronco_deg=10.0, altura_px=800.0),
        t.muestra(200, Posture.LYING, 320, hombro_y=120, tronco_deg=25.0, altura_px=750.0),
        t.muestra(300, Posture.LYING, 322, hombro_y=122, tronco_deg=25.0, altura_px=750.0),
        t.muestra(400, Posture.LYING, 324, hombro_y=124, tronco_deg=25.0, altura_px=750.0),
    ],
    "caida_real_al_suelo_CONTROL": [
        t.muestra(0, Posture.STANDING, 300, hombro_y=100, tronco_deg=10.0, altura_px=800.0),
        t.muestra(300, Posture.LYING, 650, hombro_y=470, tronco_deg=78.0, altura_px=260.0),
    ] + [
        t.muestra(tt, Posture.LYING, 652, hombro_y=472, tronco_deg=78.0, altura_px=260.0)
        for tt in range(400, 900, 100)
    ],
}


def main() -> int:
    visor = t.VISOR
    ratio06 = replace(visor, recumbent_min_descent_ratio=0.6)
    informe = {}
    for nombre, fall_settings in (("c2_visor", visor), ("c2_ratio06", ratio06)):
        informe[nombre] = {}
        for nombre_seq, muestras in SECUENCIAS.items():
            detector = FallDetector(**asdict(fall_settings))
            actualizaciones = t.ejecutar(detector, muestras)
            informe[nombre][nombre_seq] = len(t.eventos(actualizaciones))
    salida = HERE / "salidas/red_sinteticos_ratio06.json"
    salida.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(informe, indent=1))
    print(f"escrito {salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
