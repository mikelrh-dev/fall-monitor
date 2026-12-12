"""Tests del nucleo simple (motor_simple) con secuencias sinteticas."""

import unittest
from pathlib import Path

from entrega_v2.contracts import Detection, Keypoint
from entrega_v2.reglas.configuracion import (
    FallRuleSettings,
    PostureRuleSettings,
    ShadowRuleSettings,
    StabilizationRuleSettings,
    TrackingRuleSettings,
)
from entrega_v2.reglas.evento_caida import FallStatus
from entrega_v2.reglas.motor_simple import SimpleRuleEngine

DT = 66_666_667


def _det(bbox, puntos):
    pts = [(50.0, 50.0, 0.9)] * 17
    for idx, (x, y) in puntos.items():
        pts[idx] = (float(x), float(y), 0.9)
    return Detection(
        bbox=tuple(float(v) for v in bbox),
        confidence=0.9,
        keypoints=tuple(Keypoint(*p) for p in pts),
    )


def de_pie():
    return _det(
        (0, 0, 100, 180),
        {5: (50, 20), 6: (60, 20), 11: (50, 70), 12: (60, 70),
         13: (50, 120), 14: (60, 120), 15: (50, 170), 16: (60, 170)},
    )


def tumbado(hip_y):
    return _det(
        (0, hip_y - 40, 190, hip_y + 40),
        {5: (20, hip_y), 6: (30, hip_y), 11: (70, hip_y), 12: (80, hip_y),
         13: (120, hip_y), 14: (130, hip_y), 15: (170, hip_y), 16: (180, hip_y)},
    )


def settings():
    return ShadowRuleSettings(
        posture=PostureRuleSettings(
            keypoint_confidence_threshold=0.15,
            lying_trunk_min_deg=25.0,
            lying_bbox_aspect_min=0.8,
        ),
        tracking=TrackingRuleSettings(
            multi_track_enabled=True,
            multi_track_min_hits=2,
            max_gap_ns=750_000_000,
            min_iou=0.05,
            bootstrap_selection_mode="dominant",
            bootstrap_dominance_ratio=1.05,
            episode_inheritance_enabled=True,
        ),
        stabilization=StabilizationRuleSettings(
            confirmation_ns=125_000_000, max_gap_ns=750_000_000
        ),
        fall=FallRuleSettings(
            min_motion_window_ns=100_000_000,
            max_motion_window_ns=1_200_000_000,
            max_gap_ns=750_000_000,
            min_descent_ratio=0.05,
            min_shoulder_speed_ratio_per_s=0.35,
            recumbent_min_descent_ratio=0.3,
            lying_confirmation_ns=250_000_000,
            candidate_timeout_ns=4_000_000_000,
            candidate_recovery_tolerance_ns=750_000_000,
            recovery_ns=2_000_000_000,
        ),
    )


def correr(engine, detecciones):
    eventos = []
    estados = []
    for i, det in enumerate(detecciones):
        upd = engine.update([det], event_ns=i * DT, session_id="clip")
        for tr in upd.tracks:
            estados.append(tr.fall.status)
            if tr.fall.event is not None:
                eventos.append(tr.track_id)
    return eventos, estados


class MotorSimpleTest(unittest.TestCase):
    def test_caida_desde_de_pie_confirma_una_sola_vez(self):
        engine = SimpleRuleEngine(settings=settings())
        secuencia = [de_pie()] * 10 + [tumbado(140)] * 25
        eventos, estados = correr(engine, secuencia)
        self.assertEqual(len(eventos), 1)
        self.assertIn(FallStatus.CONFIRMED, estados)

    def test_descenso_lento_voluntario_no_confirma(self):
        engine = SimpleRuleEngine(settings=settings())
        secuencia = [de_pie()] * 10
        # Acostarse en 2 s con rotacion gradual del tronco: hombro
        # (50,20)->(20,80), cadera (50,70)->(70,80); descenso total
        # de cadera pequeno y velocidad de hombro por debajo de umbral.
        for paso in range(30):
            frac = (paso + 1) / 30
            secuencia.append(_det(
                (0, 0, 190, 180),
                {5: (50 - 30 * frac, 20 + 60 * frac),
                 6: (60 - 30 * frac, 20 + 60 * frac),
                 11: (50 + 20 * frac, 70 + 10 * frac),
                 12: (60 + 20 * frac, 70 + 10 * frac),
                 13: (50 + 70 * frac, 120 - 40 * frac),
                 14: (60 + 70 * frac, 120 - 40 * frac),
                 15: (50 + 120 * frac, 170 - 90 * frac),
                 16: (60 + 120 * frac, 170 - 90 * frac)},
            ))
        secuencia += [tumbado(80)] * 10
        eventos, _ = correr(engine, secuencia)
        self.assertEqual(eventos, [])

    def test_ya_tumbado_desde_el_inicio_no_confirma(self):
        engine = SimpleRuleEngine(settings=settings())
        eventos, estados = correr(engine, [tumbado(140)] * 25)
        self.assertEqual(eventos, [])
        self.assertNotIn(FallStatus.CONFIRMED, estados)

    def test_recumbente_temprano_bajo_unknown_confirma(self):
        # Caida ya tumbada al nacer el track (estilo chute05): la cruda
        # pasa de hip_y=80 a 140 entre muestras; la estabilizada aun
        # no ha asentado LYING y aun asi debe activar y confirmar.
        engine = SimpleRuleEngine(settings=settings())
        secuencia = [tumbado(80)] * 4 + [tumbado(140)] * 12
        eventos, estados = correr(engine, secuencia)
        self.assertEqual(len(eventos), 1)
        self.assertIn(FallStatus.CONFIRMED, estados)

    def test_recuperacion_exige_erguido_sostenido(self):
        engine = SimpleRuleEngine(settings=settings())
        secuencia = [de_pie()] * 10 + [tumbado(140)] * 20 + [de_pie()] * 45
        eventos, estados = correr(engine, secuencia)
        self.assertEqual(len(eventos), 1)
        # Tras >2 s erguido sostenido vuelve a NORMAL (rearme).
        self.assertEqual(estados[-1], FallStatus.NORMAL)


class BatReversibleSimpleTest(unittest.TestCase):
    def test_bat_simple_default_y_reversible(self):
        texto = (
            Path(__file__).resolve().parents[1]
            / "lanzadores"
            / "probar_web_simple.bat"
        ).read_text(encoding="utf-8")
        self.assertIn("--perfil motor_simple_v1", texto)
        self.assertIn(r"--pesos models\best.pt", texto)
        self.assertIn("--dispositivo cuda", texto)
        # %* al final: --perfil c2 / acumulativo revierte el default.
        linea_pct = [l for l in texto.splitlines() if "%*" in l][-1]
        self.assertTrue(linea_pct.rstrip().endswith("%*"), linea_pct)


if __name__ == "__main__":
    unittest.main()
