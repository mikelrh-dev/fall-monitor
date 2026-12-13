"""Tests de componentes de corrección implementados (C1/C2/C3/C5, namespace).

Verde esperado: equivalencias por defecto, selección por calidad en la
primaria (función pura), expiración por UNKNOWN y madurez por tiempo.
Los RED comportamentales del motor siguen en test_correccion_red_h6.py
(cableado del motor diferido a la fase siguiente, sin tocar WIP ajeno).
"""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts"):
    sys.path.insert(0, str(p))

from entrega_v2.contracts import Detection, Keypoint  # noqa: E402
from entrega_v2.reglas.configuracion import ShadowRuleSettings  # noqa: E402
from entrega_v2.reglas.evento_caida import FallStatus  # noqa: E402
from entrega_v2.reglas.resolucion_perfiles import PERFILES, resolver_perfil  # noqa: E402
from entrega_v2.reglas.seleccion_primaria import calidad_pose, elegir_primaria  # noqa: E402
from entrega_v2.reglas.sincronia_operativa import expira_por_unknown, track_adulto  # noqa: E402

MS = 1_000_000


def deteccion(bbox, conf_puntos):
    pts = tuple(Keypoint(50.0, 50.0, conf_puntos) for _ in range(17))
    return Detection(bbox=bbox, confidence=0.9, keypoints=pts)


def actualizacion(detection, status):
    return SimpleNamespace(detection=detection,
                           fall=SimpleNamespace(status=status))


class ResolucionPerfilesTest(unittest.TestCase):
    def test_app_defaults_declarados_no_c2(self):
        resuelto = resolver_perfil("app")
        self.assertEqual(resuelto.settings, ShadowRuleSettings())
        self.assertEqual(resuelto.settings.fall.lying_confirmation_ns, 500_000_000)
        self.assertIn("app", resuelto.fuente)

    def test_perfil_desconocido_falla_sin_fallback(self):
        with self.assertRaises(ValueError):
            resolver_perfil("visor", "no_existe")

    def test_allowlist_espeja_motor_prueba(self):
        import scripts.motor_prueba as mp
        self.assertEqual(PERFILES, mp.PERFILES)


class SeleccionPrimariaTest(unittest.TestCase):
    def test_calidad_ordena_antes_que_area_en_modo_quality(self):
        grande_mala = actualizacion(deteccion((0.0, 0.0, 380.0, 160.0), 0.2),
                                    FallStatus.CANDIDATE)
        pequena_buena = actualizacion(deteccion((500.0, 0.0, 640.0, 90.0), 0.9),
                                      FallStatus.CANDIDATE)
        self.assertEqual(elegir_primaria([grande_mala, pequena_buena], modo="area"), 0)
        self.assertEqual(
            elegir_primaria([grande_mala, pequena_buena], modo="pose_quality"), 1)

    def test_rango_confirmado_domina_sobre_calidad(self):
        confirmada_mala = actualizacion(deteccion((0.0, 0.0, 380.0, 160.0), 0.2),
                                        FallStatus.CONFIRMED)
        candidata_buena = actualizacion(deteccion((500.0, 0.0, 640.0, 90.0), 0.9),
                                        FallStatus.CANDIDATE)
        self.assertEqual(
            elegir_primaria([candidata_buena, confirmada_mala], modo="pose_quality"), 1)

    def test_calidad_en_rango(self):
        self.assertGreater(calidad_pose(deteccion((0, 0, 10, 10), 0.9)),
                           calidad_pose(deteccion((0, 0, 10, 10), 0.2)))


class SincroniaOperativaTest(unittest.TestCase):
    def serie_unknown_largo(self):
        posturas = [(0, "STANDING"), (100 * MS, "LYING")]
        posturas += [(ms * MS, "UNKNOWN") for ms in range(200, 1800, 100)]
        posturas += [(1800 * MS, "LYING"), (1900 * MS, "LYING")]
        return posturas

    def test_expira_tras_unknown_largo(self):
        self.assertTrue(expira_por_unknown(
            self.serie_unknown_largo(), 100 * MS, 1900 * MS, umbral_ns=500 * MS))

    def test_no_expira_con_unknown_breve(self):
        posturas = [(0, "STANDING"), (100 * MS, "LYING"), (200 * MS, "UNKNOWN"),
                    (300 * MS, "LYING"), (400 * MS, "LYING")]
        self.assertFalse(expira_por_unknown(
            posturas, 100 * MS, 400 * MS, umbral_ns=500 * MS))

    def test_umbral_cero_nunca_expira_por_esta_via(self):
        self.assertFalse(expira_por_unknown(
            self.serie_unknown_largo(), 100 * MS, 1900 * MS, umbral_ns=0))

    def test_madurez_por_tiempo_no_por_conteo(self):
        self.assertTrue(track_adulto(0, 250 * MS, min_age_ns=250 * MS))
        self.assertFalse(track_adulto(0, 249 * MS, min_age_ns=250 * MS))


if __name__ == "__main__":
    unittest.main()
