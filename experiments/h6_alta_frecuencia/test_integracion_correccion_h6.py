"""Integración aislada de componentes de corrección (sin tocar el motor).

- Pipeline real (dobles de tests/test_app.py) con resolución de perfiles.
- elegir_primaria aplicado a los tracks REALES de ShadowRuleEngine (S3).
- expira_por_unknown sobre la secuencia S5 alimentando un FallDetector
  real con settings del visor (el detector confirma; el adaptador filtra).
Nada de esto modifica src/entrega_v2/reglas/{motor_sombra,evento_caida,
configuracion}.py: son adaptadores de consumo opt-in.
"""

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", HERE):
    sys.path.insert(0, str(p))

from entrega_v2.app import Pipeline  # noqa: E402
from entrega_v2.pose import PoseAdapter  # noqa: E402
from entrega_v2.reglas import FloorTimer, GeometryEvaluator  # noqa: E402
from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from entrega_v2.reglas.evento_caida import FallDetector  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402
from entrega_v2.reglas.seleccion_primaria import elegir_primaria  # noqa: E402
from entrega_v2.reglas.sincronia_operativa import expira_por_unknown  # noqa: E402
from entrega_v2.source import FrameSource  # noqa: E402
import tests.test_app as tapp  # noqa: E402
import tests.test_regresion_cama_36b117d as t  # noqa: E402
from entrega_v2.reglas.clasificador_postura import Posture  # noqa: E402
from test_correccion_red_h6 import deteccion, puntos_lying  # noqa: E402

MS = 1_000_000
VISOR = load_shadow_rule_settings(ROOT / "configs/visor_prueba.json")


def pipeline_con(backend, reloj, **kw):
    fuente = FrameSource(lambda: backend, clock_ns=reloj,
                         max_frame_age_ns=200 * MS, session_id="prueba")
    return Pipeline(
        source=fuente,
        pose=PoseAdapter(tapp.ModeloPoseFalso([tapp.deteccion_tumbado()])),
        geometry=GeometryEvaluator(tapp.criterios_sinteticos()),
        timer=FloorTimer(persistence_s=1.0, rearm_s=2.0, max_gap_s=0.2),
        conf=0.25, imgsz=1280, device="cpu", clock_ns=reloj,
        session_id="prueba", **kw)


class PipelinePerfilesTest(unittest.TestCase):
    def test_sin_motor_no_hay_perfil_resuelto(self):
        pipe = pipeline_con(tapp.BackendFalso([]), tapp.RelojFalso())
        self.assertIsNone(pipe.perfil_resuelto)

    def test_app_por_defecto_defaults_declarados(self):
        pipe = pipeline_con(tapp.BackendFalso([]), tapp.RelojFalso(),
                            enable_shadow_rules=True)
        self.assertEqual(pipe.perfil_resuelto.fuente, "defaults-declarados:app")
        self.assertEqual(pipe.perfil_resuelto.settings.fall.lying_confirmation_ns,
                         500_000_000)

    def test_perfil_c2_explicito_sin_imponer_en_default(self):
        pipe = pipeline_con(tapp.BackendFalso([]), tapp.RelojFalso(),
                            enable_shadow_rules=True, shadow_perfil="c2")
        self.assertIn("visor_prueba", pipe.perfil_resuelto.fuente)
        self.assertEqual(pipe.perfil_resuelto.settings.fall.lying_confirmation_ns,
                         62_500_000)


class PrimariaAdaptadorTest(unittest.TestCase):
    def test_pose_quality_sobre_tracks_reales(self):
        engine = ShadowRuleEngine(settings=VISOR)
        grande = deteccion(puntos_lying(escala=2.4, conf=0.2), (0.0, 0.0, 380.0, 160.0))
        pequena = deteccion(puntos_lying(despl_x=500.0, escala=0.9),
                            (500.0, 0.0, 640.0, 90.0))
        update = None
        for i in range(12):
            update = engine.update([grande, pequena], event_ns=i * 100 * MS,
                                   session_id="s3-adaptador")
        tracks = list(update.tracks)
        self.assertEqual(len(tracks), 2)
        idx_area = elegir_primaria(tracks, modo="area")
        idx_quality = elegir_primaria(tracks, modo="pose_quality")
        self.assertEqual(tracks[idx_area].detection.bbox, grande.bbox)
        self.assertEqual(tracks[idx_quality].detection.bbox, pequena.bbox)


class ExpiracionAdaptadorTest(unittest.TestCase):
    def test_predicado_filtra_confirmacion_tras_unknown_largo(self):
        detector = FallDetector(**VISOR.fall.__dict__)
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
        serie = [(m.event_ns, m.posture.value) for m in muestras]
        confirmo = None
        inicio = None
        for m in muestras:
            upd = detector.update(m)
            if upd.candidate_trace is not None and inicio is None:
                inicio = upd.candidate_trace.candidate_start_ns
            if upd.event is not None and confirmo is None:
                confirmo = upd.event.event_ns
        self.assertIsNotNone(confirmo)  # el detector actual sí confirma
        self.assertTrue(expira_por_unknown(
            serie, inicio if inicio is not None else 100 * MS, confirmo,
            umbral_ns=500 * MS))


if __name__ == "__main__":
    unittest.main()
