"""Regresiones de la auditoría 36b117d: tumbarse voluntario no es una caída.

Secuencias sintéticas a nivel de `FallDetector` (sin cámara ni YOLO): la
postura ya viene clasificada en cada `MotionSample`, como la entrega el
motor sombra. La configuración de visor (`configs/visor_prueba.json`, la
selección aggr2 introducida en 36b117d) confirma hoy estos episodios
voluntarios; estos tests fijan el comportamiento deseado tras la ablación
de la Fase 3 (T3/T4 del logbook odd/tasks/auditoria-regresion-36b117d.md).
"""

import unittest
from dataclasses import asdict
from pathlib import Path

from fallmonitor.reglas.clasificador_postura import Posture
from fallmonitor.reglas.configuracion import (
    FallRuleSettings,
    load_shadow_rule_settings,
)
from fallmonitor.reglas.evento_caida import FallDetector, FallStatus, MotionSample

RAIZ = Path(__file__).resolve().parents[1]
VISOR = load_shadow_rule_settings(RAIZ / "configs" / "visor_prueba.json").fall


def muestra(t_ms, posture, hip_y, *, hombro_y=None, tronco_deg=85.0,
            altura_px=300.0, torso_px=200.0):
    return MotionSample(
        event_ns=t_ms * 1_000_000,
        session_id="regresion-cama",
        posture=posture,
        hip_y=float(hip_y),
        shoulder_y=float(hip_y - 80 if hombro_y is None else hombro_y),
        trunk_angle_deg=float(tronco_deg),
        person_height_px=float(altura_px),
        torso_length_px=float(torso_px),
    )


def ejecutar(detector, muestras):
    return [detector.update(m) for m in muestras]


def eventos(actualizaciones):
    return [a for a in actualizaciones if a.event is not None]


def detector_visor():
    return FallDetector(**asdict(VISOR))


def detector_conservador():
    return FallDetector(**asdict(FallRuleSettings()))


def secuencia_rodando_en_cama():
    # Ya tumbado: la cadera desciende 30 px/fotograma (0,15 del torso).
    return [muestra(t, Posture.LYING, 300 + 30 * (t // 100)) for t in range(0, 600, 100)]


def secuencia_sentarse_y_tumbarse():
    # Sentado en la cama y tumbarse: descenso de cadera del 8 % de la altura.
    return [
        muestra(0, Posture.SITTING, 500, tronco_deg=20.0, altura_px=500.0),
        muestra(200, Posture.LYING, 540, tronco_deg=85.0, altura_px=320.0),
        muestra(300, Posture.LYING, 545, tronco_deg=85.0, altura_px=320.0),
        muestra(400, Posture.LYING, 548, tronco_deg=85.0, altura_px=320.0),
    ]


class RegresionCamaTest(unittest.TestCase):
    def test_ya_tumbado_en_cama_rodando_no_confirma(self):
        actualizaciones = ejecutar(detector_visor(), secuencia_rodando_en_cama())
        self.assertEqual(eventos(actualizaciones), [])

    def test_sentarse_y_tumbarse_en_cama_no_confirma(self):
        actualizaciones = ejecutar(detector_visor(), secuencia_sentarse_y_tumbarse())
        self.assertEqual(eventos(actualizaciones), [])

    def test_tumbado_voluntario_en_sofa_no_confirma(self):
        secuencia = [
            muestra(0, Posture.SITTING, 480, tronco_deg=15.0, altura_px=520.0),
            muestra(200, Posture.LYING, 522, tronco_deg=88.0, altura_px=340.0),
            muestra(300, Posture.LYING, 526, tronco_deg=88.0, altura_px=340.0),
            muestra(400, Posture.LYING, 530, tronco_deg=88.0, altura_px=340.0),
        ]
        actualizaciones = ejecutar(detector_visor(), secuencia)
        self.assertEqual(eventos(actualizaciones), [])

    def test_flexion_confundida_con_tumbado_no_confirma(self):
        secuencia = [
            muestra(0, Posture.STANDING, 300, hombro_y=100, tronco_deg=10.0,
                    altura_px=800.0),
            muestra(200, Posture.LYING, 320, hombro_y=120, tronco_deg=25.0,
                    altura_px=750.0),
            muestra(300, Posture.LYING, 322, hombro_y=122, tronco_deg=25.0,
                    altura_px=750.0),
            muestra(400, Posture.LYING, 324, hombro_y=124, tronco_deg=25.0,
                    altura_px=750.0),
        ]
        for nombre, detector in (
            ("visor", detector_visor()),
            ("conservador", detector_conservador()),
        ):
            with self.subTest(configuracion=nombre):
                self.assertEqual(eventos(ejecutar(detector, secuencia)), [])

    def test_conservador_no_confirma_tumbado_en_cama(self):
        # Pin del comportamiento previo a 36b117d: con los defaults de código
        # estas mismas secuencias voluntarias nunca activan un candidato.
        for secuencia in (secuencia_rodando_en_cama(), secuencia_sentarse_y_tumbarse()):
            actualizaciones = ejecutar(detector_conservador(), secuencia)
            self.assertEqual(eventos(actualizaciones), [])

    def test_caida_real_al_suelo_si_confirma(self):
        secuencia = [
            muestra(0, Posture.STANDING, 300, hombro_y=100, tronco_deg=10.0,
                    altura_px=800.0),
            muestra(300, Posture.LYING, 650, hombro_y=470, tronco_deg=78.0,
                    altura_px=260.0),
        ] + [
            muestra(t, Posture.LYING, 652, hombro_y=472, tronco_deg=78.0,
                    altura_px=260.0)
            for t in range(400, 900, 100)
        ]
        for nombre, detector in (
            ("visor", detector_visor()),
            ("conservador", detector_conservador()),
        ):
            with self.subTest(configuracion=nombre):
                actualizaciones = ejecutar(detector, secuencia)
                confirmadas = eventos(actualizaciones)
                self.assertEqual(len(confirmadas), 1)
                self.assertIs(confirmadas[0].status, FallStatus.CONFIRMED)


class TrazaEvidenciaTest(unittest.TestCase):
    """La traza expone la evidencia temporal sin cambiar decisiones."""

    def test_caida_desde_erguido_expone_prior_upright(self):
        secuencia = [
            muestra(0, Posture.STANDING, 300, hombro_y=100, tronco_deg=10.0,
                    altura_px=800.0),
            muestra(300, Posture.LYING, 650, hombro_y=470, tronco_deg=78.0,
                    altura_px=260.0),
        ] + [
            muestra(t, Posture.LYING, 652, hombro_y=472, tronco_deg=78.0,
                    altura_px=260.0)
            for t in range(400, 900, 100)
        ]
        actualizaciones = ejecutar(detector_conservador(), secuencia)
        traza = eventos(actualizaciones)[0].candidate_trace
        self.assertIsNotNone(traza)
        self.assertTrue(traza.prior_upright_observed)
        self.assertIsNotNone(traza.since_upright_ns)
        self.assertGreaterEqual(traza.since_upright_ns, 0)
        self.assertIsNotNone(traza.lying_continuity_ns)
        self.assertGreaterEqual(traza.lying_continuity_ns, 0)

    def test_recumbent_sin_erguido_expone_sin_prior_upright(self):
        actualizaciones = ejecutar(detector_visor(), secuencia_rodando_en_cama())
        traza = eventos(actualizaciones)[0].candidate_trace
        self.assertIsNotNone(traza)
        self.assertEqual(traza.activation_source, "recumbent")
        self.assertFalse(traza.prior_upright_observed)
        self.assertIsNone(traza.since_upright_ns)
        self.assertIsNotNone(traza.lying_continuity_ns)


if __name__ == "__main__":
    unittest.main()
