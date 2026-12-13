"""Tests de cableado de correcciones (mecanismos reales del motor, opt-in).

Verde esperado ahora: con el flag apagado el comportamiento es idéntico al
actual (equivalencia); con el flag encendido se cumple la invariante del
RED correspondiente. Sin modificar los 4 RED cotidianos originales.
"""

import sys
import unittest
from dataclasses import asdict, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", HERE):
    sys.path.insert(0, str(p))

from entrega_v2.reglas.clasificador_postura import Posture  # noqa: E402
from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from entrega_v2.reglas.evento_caida import FallDetector  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402
import tests.test_regresion_cama_36b117d as t  # noqa: E402
from test_correccion_red_h6 import deteccion, puntos_erectos, puntos_lying  # noqa: E402

VISOR = load_shadow_rule_settings(ROOT / "configs/visor_prueba.json")
MS = 1_000_000


def secuencia_s5():
    muestras = [
        t.muestra(0, Posture.STANDING, 300, hombro_y=100, tronco_deg=10.0, altura_px=800.0),
        t.muestra(100, Posture.LYING, 650, hombro_y=470, tronco_deg=78.0, altura_px=260.0),
    ]
    muestras += [t.muestra(ms, Posture.UNKNOWN, 652, hombro_y=472,
                           tronco_deg=78.0, altura_px=260.0)
                 for ms in range(200, 1800, 100)]
    muestras += [t.muestra(ms, Posture.LYING, 654, hombro_y=472,
                           tronco_deg=78.0, altura_px=260.0)
                 for ms in (1800, 1900, 2000)]
    return muestras


class ExpiracionCableadaTest(unittest.TestCase):
    def test_con_expiry_no_confirma_tras_unknown_largo(self):
        fall = replace(VISOR.fall, candidate_unknown_expiry_ns=500 * MS)
        detector = FallDetector(**asdict(fall))
        self.assertEqual(t.eventos(t.ejecutar(detector, secuencia_s5())), [])

    def test_sin_expiry_confirma_como_hoy_equivalencia(self):
        detector = FallDetector(**asdict(VISOR.fall))
        self.assertEqual(len(t.eventos(t.ejecutar(detector, secuencia_s5()))), 1)


class PrimariaCableadaTest(unittest.TestCase):
    def _primaria(self, settings):
        engine = ShadowRuleEngine(settings=settings)
        grande = deteccion(puntos_lying(escala=2.4, conf=0.2), (0.0, 0.0, 380.0, 160.0))
        pequena = deteccion(puntos_lying(despl_x=500.0, escala=0.9),
                            (500.0, 0.0, 640.0, 90.0))
        update = None
        for i in range(12):
            update = engine.update([grande, pequena], event_ns=i * 100 * MS,
                                   session_id="cableado-s3")
        return update.tracking.detection.bbox

    def test_default_area_elige_grande_como_hoy(self):
        self.assertEqual(self._primaria(VISOR), (0.0, 0.0, 380.0, 160.0))

    def test_pose_quality_elige_pequena_buena(self):
        settings = replace(VISOR, tracking=replace(
            VISOR.tracking, primary_selection="pose_quality"))
        self.assertEqual(self._primaria(settings), (500.0, 0.0, 640.0, 90.0))


class EdadTemporalCableadaTest(unittest.TestCase):
    def _primer_evento(self, settings):
        engine = ShadowRuleEngine(settings=settings)
        erecto = deteccion(puntos_erectos(), (0.0, 0.0, 100.0, 180.0))
        tumbado = deteccion(puntos_lying(despl_y=100.0), (0.0, 100.0, 180.0, 180.0))
        eventos = []
        for i in range(30):
            det = erecto if i < 10 else tumbado
            update = engine.update([det], event_ns=i * 33 * MS, session_id="cableado-c3")
            for track in update.tracks:
                if track.fall.event is not None:
                    eventos.append(track.fall.event.event_ns)
        return eventos[0] if eventos else None

    def test_edad_minima_retrasa_la_confirmacion(self):
        sin_edad = self._primer_evento(VISOR)
        con_edad = self._primer_evento(replace(VISOR, tracking=replace(
            VISOR.tracking, multi_track_min_age_ns=250 * MS)))
        self.assertIsNotNone(sin_edad)
        self.assertIsNotNone(con_edad)
        # La puerta de edad retrasa la alimentación del detector: nunca
        # confirma antes de edad mínima + persistencia de confirmación, y
        # en esta secuencia confirma estrictamente más tarde que por hits.
        self.assertGreaterEqual(con_edad, 250 * MS + 62_500_000)
        self.assertGreater(con_edad, sin_edad)


if __name__ == "__main__":
    unittest.main()
