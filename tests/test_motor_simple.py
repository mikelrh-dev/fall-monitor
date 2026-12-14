"""Tests del nucleo simple (motor_simple) con secuencias sinteticas."""

import unittest
from dataclasses import replace
from pathlib import Path

from fallmonitor.contracts import Detection, Keypoint
from fallmonitor.reglas.configuracion import (
    FallRuleSettings,
    PostureRuleSettings,
    ShadowRuleSettings,
    StabilizationRuleSettings,
    TrackingRuleSettings,
    load_shadow_rule_settings,
)
from fallmonitor.reglas.tipos_evento import FallStatus
from fallmonitor.reglas.motor_simple import SimpleRuleEngine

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


def tumbado_flexionado():
    # Tumbado con las rodillas flexionadas (~103 deg): la cruda es LYING
    # (tronco horizontal) pero la rodilla flexionada habilita el veto.
    return _det(
        (0, 100, 190, 220),
        {5: (20, 140), 6: (30, 140), 11: (70, 140), 12: (80, 140),
         13: (120, 180), 14: (130, 180), 15: (170, 140), 16: (180, 140)},
    )


def sentado():
    # Sentado en silla: tronco vertical, muslos horizontales, rodillas
    # flexionadas y pies apoyados.
    return _det(
        (0, 0, 160, 180),
        {5: (50, 50), 6: (60, 50), 11: (50, 110), 12: (60, 110),
         13: (110, 115), 14: (120, 115), 15: (110, 175), 16: (120, 175)},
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


def settings_veto():
    base = settings()
    return replace(base, fall=replace(base.fall, sitting_veto_enabled=True))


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

    def test_veto_sentado_cancela_el_evento_al_quedar_sentado(self):
        # Caida confirmada con rodilla flexionada que acaba sentada de
        # forma sostenida: el veto retiene y cancela el evento.
        engine = SimpleRuleEngine(settings=settings_veto())
        secuencia = [de_pie()] * 10 + [tumbado_flexionado()] * 6 + [sentado()] * 30
        eventos, _ = correr(engine, secuencia)
        self.assertEqual(eventos, [])

    def test_veto_sentado_no_cancela_si_permanece_tumbado(self):
        # La misma confirmacion permanece tumbada: el evento se emite
        # diferido al cumplirse la ventana del veto.
        engine = SimpleRuleEngine(settings=settings_veto())
        secuencia = [de_pie()] * 10 + [tumbado_flexionado()] * 40
        eventos, _ = correr(engine, secuencia)
        self.assertEqual(len(eventos), 1)

    def test_flush_emite_el_evento_retenido_al_cerrar_la_secuencia(self):
        # La secuencia termina dentro de la ventana del veto (aun no
        # vence ni se cancela): el flush de cierre lo emite.
        engine = SimpleRuleEngine(settings=settings_veto())
        secuencia = [de_pie()] * 10 + [tumbado_flexionado()] * 6
        eventos, _ = correr(engine, secuencia)
        self.assertEqual(eventos, [])
        flushed = engine.flush_sitting_veto()
        self.assertEqual(len(flushed), 1)
        self.assertIsNotNone(flushed[0].fall.event)


def desconocida():
    # Esqueleto con confianza insuficiente: cruda UNKNOWN, sin rasgos.
    base = _det(
        (0, 0, 100, 180),
        {5: (50, 20), 6: (60, 20), 11: (50, 70), 12: (60, 70),
         13: (50, 120), 14: (60, 120), 15: (50, 170), 16: (60, 170)},
    )
    return Detection(
        bbox=base.bbox,
        confidence=0.9,
        keypoints=tuple(Keypoint(p.x, p.y, 0.1) for p in base.keypoints),
    )


class CoherenciaTemporalTest(unittest.TestCase):
    def test_unknown_no_aporta_evidencia_de_caida(self):
        # Evidencia real: 2 frames LYING (66 ms). UNKNOWN 0,66 s no debe
        # acreditarse: tras el hueco hacen falta 2 frames LYING mas
        # (66+66 ms reales >= 125 ms) y la confirmacion llega en el 2º.
        engine = SimpleRuleEngine(settings=settings())
        secuencia = (
            [de_pie()] * 10 + [tumbado(140)] * 2 + [desconocida()] * 10
            + [tumbado(140)] * 5
        )
        eventos_idx = []
        for i, det in enumerate(secuencia):
            upd = engine.update([det], event_ns=i * DT, session_id="clip")
            for tr in upd.tracks:
                if tr.fall.event is not None:
                    eventos_idx.append(i)
        # indices: 0-9 de pie, 10-11 LYING, 12-21 ausente, 22-26 LYING.
        # Acumula 66 ms antes del hueco; el hueco no aporta nada y tras
        # reanudar hacen falta 3 frames mas (66+66+66 >= 250 ms con el
        # umbral del test): confirma en el indice 25, nunca en el 22.
        self.assertEqual(eventos_idx, [25])

    def test_candidata_sobrevive_hueco_unknown_y_confirma_al_volver_lying(self):
        # Caida por fases con hueco UNKNOWN de 2 s a mitad (Office_8 real):
        # la candidata activada no debe morir por pose_no_fiable durante
        # el hueco si aun esta dentro de candidate_timeout; al volver
        # LYING fresca sostenida confirma. UNKNOWN nunca acredita tiempo.
        engine = SimpleRuleEngine(settings=settings())
        secuencia = (
            [de_pie()] * 10 + [tumbado(140)] * 3 + [desconocida()] * 30
            + [tumbado(140)] * 12
        )
        eventos, estados = correr(engine, secuencia)
        self.assertEqual(len(eventos), 1)
        self.assertIn(FallStatus.CONFIRMED, estados)

    def test_candidata_en_hueco_unknown_largo_caduca_por_timeout(self):
        # Frontera del fix anterior (sonda del verificador): con un hueco
        # UNKNOWN de 5,3 s la candidata pausa pero caduca por
        # candidate_timeout (4 s) antes de volver LYING: 0 eventos.
        engine = SimpleRuleEngine(settings=settings())
        secuencia = (
            [de_pie()] * 10 + [tumbado(140)] * 3 + [desconocida()] * 80
            + [tumbado(140)] * 12
        )
        eventos, _estados = correr(engine, secuencia)
        self.assertEqual(eventos, [])

    def test_unknown_no_aporta_recuperacion(self):
        engine = SimpleRuleEngine(settings=settings())
        secuencia = (
            [de_pie()] * 10 + [tumbado(140)] * 20
            + [desconocida()] * 0 + [de_pie()] * 18
            + [desconocida()] * 10 + [de_pie()] * 5
        )
        eventos, estados = correr(engine, secuencia)
        self.assertEqual(len(eventos), 1)
        # Acuerdo erguido real: 18+5 frames = 1,53 s < 2 s: sigue latcheado.
        self.assertEqual(estados[-1], FallStatus.CONFIRMED)

    def test_herencia_no_transfiere_entre_tamanos_distintos(self):
        from fallmonitor.reglas.motor_simple import _SimpleContext
        from fallmonitor.reglas.seguimiento_postura import PostureStabilizer

        engine = SimpleRuleEngine(settings=settings())
        ctx = _SimpleContext(stabilizer=PostureStabilizer())
        ctx.last_bbox = (0.0, 0.0, 100.0, 100.0)
        engine._graveyard[7] = (1_000_000_000, ctx)
        # Mismo centro pero altura triple (otra persona): no hereda.
        self.assertIsNone(
            engine._inherit(
                (-100.0, -100.0, 200.0, 200.0), event_ns=2_000_000_000
            )
        )
        self.assertIn(7, engine._graveyard)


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


class HuecoToleranciaTest(unittest.TestCase):
    """Un hueco de 900 ms no debe matar una caida en curso (T3 v2)."""

    def _settings_tol(self, gap_ns):
        s = settings()
        return replace(
            s,
            tracking=replace(s.tracking, max_gap_ns=gap_ns),
            stabilization=replace(s.stabilization, max_gap_ns=gap_ns),
        )

    def _eventos_con_hueco(self, gap_ns):
        engine = SimpleRuleEngine(settings=self._settings_tol(gap_ns))
        eventos = 0
        t = 0
        for _ in range(6):
            engine.update([de_pie()], event_ns=t, session_id="clip")
            t += DT
        t += 900_000_000  # hueco sin frames (stall de captura/proceso)
        for _ in range(25):
            upd = engine.update([tumbado(140)], event_ns=t, session_id="clip")
            t += DT
            eventos += sum(1 for tr in upd.tracks if tr.fall.event is not None)
        return eventos

    def test_hueco_900ms_confirma_con_tolerancia_1000(self):
        self.assertEqual(self._eventos_con_hueco(1_000_000_000), 1)

    def test_perfil_v1_usa_tolerancia_1000_solo_en_tracking_y_estabilizacion(self):
        raiz = Path(__file__).resolve().parents[1]
        s = load_shadow_rule_settings(
            raiz / "configs" / "motor_simple_v1_experimental.json"
        )
        self.assertEqual(s.tracking.max_gap_ns, 1_000_000_000)
        self.assertEqual(s.stabilization.max_gap_ns, 1_000_000_000)
        # La ablacion T3 mostro que las tolerancias de candidata no aportan:
        # se quedan en 750 ms (subirlas costaba +1 FP sin recuperar caidas).
        self.assertEqual(s.fall.pose_gap_tolerance_ns, 750_000_000)
        self.assertEqual(s.fall.max_gap_ns, 750_000_000)


if __name__ == "__main__":
    unittest.main()
