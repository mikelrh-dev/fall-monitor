"""REDs de corrección arquitectónica (fase previa a implementar; namespace H6).

Cada test codifica una invariante deseada de los hallazgos S1/S3/S4/S5 de
AUDITORIA_ARQUITECTURA_REGLAS.md ejecutándola contra el código ACTUAL:
deben FALLAR hoy (rojo) y pasar tras la fase de corrección. No modifican
los tests originales de tests/ (los 4 RED cotidianos siguen como están).
Ejecutar: python -m unittest discover -s experiments/h6_alta_frecuencia -p "test_correccion_red_h6.py" -v
"""

import sys
import unittest
from dataclasses import asdict, replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(p))

from entrega_v2.contracts import Detection, Keypoint  # noqa: E402
from entrega_v2.reglas.clasificador_postura import Posture  # noqa: E402
from entrega_v2.reglas.configuracion import (  # noqa: E402
    FallRuleSettings,
    load_shadow_rule_settings,
)
from entrega_v2.reglas.evento_caida import FallDetector  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402
import tests.test_regresion_cama_36b117d as t  # noqa: E402

VISOR = load_shadow_rule_settings(ROOT / "configs/visor_prueba.json")


def deteccion(puntos, bbox, conf=0.9):
    return Detection(bbox=bbox, confidence=conf,
                     keypoints=tuple(Keypoint(x, y, c) for x, y, c in puntos))


def puntos_lying(despl_x=0.0, despl_y=0.0, escala=1.0, conf=0.9):
    base = [(20, 50), (70, 50), (110, 50), (150, 50)]
    pts = [(50.0, 10.0, conf) for _ in range(17)]
    for idx, (x, y) in zip((5, 11, 13, 15), base):
        pts[idx] = (despl_x + x * escala, despl_y + y * escala, conf)
    for idx, (x, y) in zip((6, 12, 14, 16), base):
        pts[idx] = (despl_x + x * escala, despl_y + y * escala, conf)
    return pts


def puntos_erectos(conf=0.9):
    pts = [(50.0, 10.0, conf) for _ in range(17)]
    for idx, (x, y) in zip((5, 11, 13, 15), ((50, 20), (50, 70), (50, 120), (50, 170))):
        pts[idx] = (x, y, conf)
    for idx, (x, y) in zip((6, 12, 14, 16), ((50, 20), (50, 70), (50, 120), (50, 170))):
        pts[idx] = (x, y, conf)
    return pts


class S1ConfirmacionSobreEstabilizadaTest(unittest.TestCase):
    """S1: no confirmar antes de que la estabilizada persista LYING 62,5 ms."""

    def test_no_confirma_sobre_cruda_antes_de_estabilizar(self):
        engine = ShadowRuleEngine(settings=VISOR)
        erecto = deteccion(puntos_erectos(), (0.0, 0.0, 100.0, 180.0))
        tumbado = deteccion(puntos_lying(despl_y=100.0), (0.0, 100.0, 180.0, 180.0))
        eventos = []
        # Erguido en 0/33 ms; tumbado desde 66 ms cada 33 ms (8 frames).
        for i, det in enumerate([erecto, erecto] + [tumbado] * 8):
            update = engine.update([det], event_ns=i * 33_000_000, session_id="s1")
            for track in update.tracks:
                if track.fall.event is not None:
                    eventos.append(track.fall.event.event_ns)
        if eventos:
            primero_tumbado = 66_000_000
            # Estabilizada asienta a >=66+125=191 ms; +62,5 de persistencia.
            self.assertGreaterEqual(
                eventos[0], primero_tumbado + 187_500_000,
                f"confirmó a los {eventos[0] / 1e6:.0f} ms sobre la cruda")
        else:
            self.fail("la secuencia de caída sintética ni siquiera confirmó")


class S3PrimariaPorCalidadTest(unittest.TestCase):
    """S3: la primaria entre tracks empatados debe ser la de mejor pose."""

    def test_primaria_es_la_de_mejor_pose_no_la_mayor_caja(self):
        engine = ShadowRuleEngine(settings=VISOR)
        grande_mala = deteccion(puntos_lying(escala=2.4, conf=0.2),
                                (0.0, 0.0, 380.0, 160.0), conf=0.9)
        pequena_buena = deteccion(puntos_lying(despl_x=500.0, despl_y=0.0, escala=0.9),
                                  (500.0, 0.0, 640.0, 90.0), conf=0.9)
        update = None
        for i in range(12):
            update = engine.update([grande_mala, pequena_buena],
                                   event_ns=i * 100_000_000, session_id="s3")
        primaria = update.tracking.detection
        self.assertIsNotNone(primaria)
        self.assertEqual(primaria.bbox, pequena_buena.bbox,
                         "la primaria debería ser la pequeña de alta calidad, no la grande")


class S4ConteoMuestrasIndependienteDeTasaTest(unittest.TestCase):
    """S4: transition_sequence no debe depender del conteo de muestras."""

    def _tiempo_confirmacion(self, fps):
        settings = FallRuleSettings(
            transition_sequence_enabled=True,
            transition_min_lying_samples=8,
            transition_min_lying_span_ns=125_000_000,
            require_posture_cue=False,
            motion_activation_mode="single_vertical_cue",
            min_descent_ratio=0.01, min_trunk_rotation_deg=5.0,
            min_compression_ratio=0.05, min_motion_window_ns=100_000_000,
            lying_confirmation_ns=62_500_000)
        detector = FallDetector(**asdict(settings))
        paso = round(1000 / fps)
        muestras = [t.muestra(0, Posture.STANDING, 300, hombro_y=100,
                              tronco_deg=10.0, altura_px=800.0)]
        for ms in range(paso, 2000, paso):
            hip = 650 if ms >= paso else 300
            muestras.append(t.muestra(ms, Posture.LYING, hip,
                                      hombro_y=470, tronco_deg=78.0, altura_px=260.0))
        actualizaciones = t.ejecutar(detector, muestras)
        eventos = t.eventos(actualizaciones)
        return eventos[0].event.event_ns / 1e6 if eventos else None

    def test_confirmacion_invariante_a_la_tasa(self):
        t30 = self._tiempo_confirmacion(30)
        t8 = self._tiempo_confirmacion(8)
        self.assertIsNotNone(t30)
        self.assertIsNotNone(t8)
        self.assertLessEqual(abs(t30 - t8), 200,
                             f"confirmación depende de la tasa: 30fps={t30}ms 8fps={t8}ms")


class S5ContinuidadNoAcreditadaTrasUnknownTest(unittest.TestCase):
    """S5: UNKNOWN prolongado no debe conservar la continuidad acreditada."""

    def test_unknown_largo_caduca_el_candidato(self):
        detector = FallDetector(**asdict(VISOR.fall))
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
        eventos = t.eventos(t.ejecutar(detector, muestras))
        self.assertEqual(eventos, [],
                         "confirmó apoyándose en continuidad previa a 1,5 s de UNKNOWN")


if __name__ == "__main__":
    unittest.main()
