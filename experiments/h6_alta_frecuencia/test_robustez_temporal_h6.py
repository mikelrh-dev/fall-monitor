"""Robustez temporal del detector a nivel FallDetector (sintético, sin motor).

Secuencias definidas en tiempo continuo y muestreadas a 8/15/30 FPS:
- caída de control (descenso grande + LYING sostenido) debe confirmar a
  las tres tasas (invariante deseada).
- hueco de observación de 1,2 s durante la transición: no debe acreditar
  continuidad a través del hueco (sin confirmación basada en el vacío).
- jitter determinista de ±20 ms: la caída de control sigue confirmando.
Caracterización honesta: si una invariante falla, el test lo muestra.
"""

import sys
import unittest
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src"):
    sys.path.insert(0, str(p))

from entrega_v2.reglas.clasificador_postura import Posture  # noqa: E402
from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from entrega_v2.reglas.evento_caida import FallDetector  # noqa: E402
import tests.test_regresion_cama_36b117d as t  # noqa: E402

VISOR = load_shadow_rule_settings(ROOT / "configs/visor_prueba.json").fall


def trayectoria_caida(t_ms):
    """Postura/hip en t (ms): erguido hasta 300, caída 300-600, tumbado tras."""
    if t_ms < 300:
        return Posture.STANDING, 300.0, 100.0, 10.0, 800.0
    if t_ms < 600:
        f = (t_ms - 300) / 300.0
        return Posture.LYING, 300 + 350 * f, 100 + 370 * f, 10 + 68 * f, 800 - 540 * f
    return Posture.LYING, 650.0, 470.0, 78.0, 260.0


def muestrear(fps, hasta_ms=2000, hueco_ms=None, jitter_ms=0):
    muestras = []
    paso = round(1000 / fps)
    k = 0
    while k * paso <= hasta_ms:
        base = k * paso
        t_ms = base + (17 if (jitter_ms and k % 2) else (-13 if jitter_ms else 0))
        t_ms = max(0, min(t_ms, hasta_ms))
        if hueco_ms is None or not (hueco_ms[0] <= t_ms <= hueco_ms[1]):
            postura, hip, hombro, tronco, altura = trayectoria_caida(base)
            muestras.append(t.muestra(t_ms, postura, hip, hombro_y=hombro,
                                      tronco_deg=tronco, altura_px=altura))
        k += 1
    return muestras


def n_eventos(muestras):
    detector = FallDetector(**asdict(VISOR))
    return len(t.eventos(t.ejecutar(detector, muestras)))


class RobustezTemporalTest(unittest.TestCase):
    def test_caida_confirma_a_8_15_30_fps(self):
        for fps in (8, 15, 30):
            with self.subTest(fps=fps):
                self.assertEqual(n_eventos(muestrear(fps)), 1)

    def test_hueco_no_acredita_continuidad(self):
        # Hueco durante la caída: solo queda el tramo tumbado tras el hueco.
        muestras = muestrear(30, hueco_ms=(250, 1450))
        self.assertEqual(n_eventos(muestras), 0)

    def test_jitter_20ms_conserva_confirmacion(self):
        self.assertEqual(n_eventos(muestrear(30, jitter_ms=20)), 1)


if __name__ == "__main__":
    unittest.main()
