"""Tests for O6 permanence guard helpers (S25/T43).

Pure-helper tests: fake informe event lists only, no cache replay,
no YOLO, no GPU.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from experiments.s25_motor.permanencia_o6 import (
    CONFIGURACIONES_DETECTOR,
    extraer_conjunto_fijo,
    generar_variantes_bilaterales,
    resumir_eventos,
    superficie_desde_evento,
    veredicto_guarda,
)


class ConjuntoFijoTest(unittest.TestCase):
    def test_extrae_solo_fall_predicho_con_span_suficiente(self):
        eventos = [
            {"event_id": "b", "label": "fall", "predicho_sombra": True,
             "span_lying_sombra_max_s": 3.0},
            {"event_id": "a", "label": "fall", "predicho_sombra": True,
             "span_lying_sombra_max_s": 10.0},
            {"event_id": "c", "label": "fall", "predicho_sombra": True,
             "span_lying_sombra_max_s": 2.9},
            {"event_id": "d", "label": "fall", "predicho_sombra": False,
             "span_lying_sombra_max_s": 9.0},
            {"event_id": "e", "label": "not_fallen", "predicho_sombra": True,
             "span_lying_sombra_max_s": 9.0},
        ]
        self.assertEqual(extraer_conjunto_fijo(eventos), ["a", "b"])


class GuardaTest(unittest.TestCase):
    def test_pasa_en_194_193_y_192_y_falla_en_191(self):
        for alertas in (194, 193, 192):
            veredicto = veredicto_guarda(alertas)
            self.assertTrue(veredicto["pasa_guarda"], alertas)
            self.assertEqual(veredicto["umbral_guarda"], 192)
            self.assertEqual(veredicto["baseline_definitiva"], 194)
            self.assertEqual(veredicto["referencia_provisional"], 193)
        veredicto = veredicto_guarda(191)
        self.assertFalse(veredicto["pasa_guarda"])
        self.assertEqual(veredicto["delta_vs_194"], -3)
        self.assertEqual(veredicto["delta_vs_193"], -2)


class SuperficieTest(unittest.TestCase):
    def test_tokens_nf_raw_b_c_s(self):
        self.assertEqual(
            superficie_desde_evento("fallvision__nf_raw_b_1__x", "fallvision"),
            "cama",
        )
        self.assertEqual(
            superficie_desde_evento("fallvision__nf_raw_c_1__x", "fallvision"),
            "silla",
        )
        self.assertEqual(
            superficie_desde_evento("fallvision__nf_raw_s_1__x", "fallvision"),
            "de_pie",
        )

    def test_otros_caen_por_dataset(self):
        self.assertEqual(superficie_desde_evento("urfall__adl-1", "urfall"), "urfall")
        self.assertEqual(superficie_desde_evento("edom__x", "edom"), "edom")


class VariantesBilateralesTest(unittest.TestCase):
    def test_rejilla_9_con_la_actual_incluida(self):
        variantes = generar_variantes_bilaterales()
        self.assertEqual(len(variantes), 9)
        combos = {(v["trunk_deg"], v["aspect_min"]) for v in variantes}
        self.assertEqual(
            combos,
            {(t, a) for t in (30.0, 35.0, 40.0) for a in (0.4, 0.6, 0.8)},
        )
        self.assertIn((35.0, 0.4), combos)
        nombres = [v["nombre"] for v in variantes]
        self.assertEqual(len(set(nombres)), 9)
        for variante in variantes:
            self.assertEqual(variante["criterios"].trunk_angle_max_deg, 60.0)
            self.assertEqual(variante["criterios"].box_aspect_min, 1.1)


class ConfiguracionesDetectorTest(unittest.TestCase):
    def test_las_cinco_predeclaradas(self):
        nombres = [c["nombre"] for c in CONFIGURACIONES_DETECTOR]
        self.assertEqual(nombres, ["BASE", "C1", "C2", "C3", "C4"])
        self.assertEqual(CONFIGURACIONES_DETECTOR[0]["overlay"], {})
        self.assertEqual(
            CONFIGURACIONES_DETECTOR[1]["overlay"],
            {"posture": {"lying_trunk_min_deg": 20, "lying_bbox_aspect_min": 0.8}},
        )
        self.assertEqual(
            CONFIGURACIONES_DETECTOR[2]["overlay"],
            {
                "posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.8},
                "fall": {"min_motion_window_ns": 100000000},
            },
        )


class ResumenTest(unittest.TestCase):
    def test_resumen_fijo_propio_y_falsas(self):
        eventos = [
            {"event_id": "fijo1", "dataset": "fallvision", "label": "fall",
             "predicho_sombra": True, "span_lying_sombra_max_s": 5.0,
             "alerta_permanencia": True, "acreditado_max_s": 3.0},
            {"event_id": "fijo2", "dataset": "edf", "label": "fall",
             "predicho_sombra": True, "span_lying_sombra_max_s": 5.0,
             "alerta_permanencia": False, "acreditado_max_s": 1.0},
            {"event_id": "nf1", "dataset": "fallvision", "label": "not_fallen",
             "predicho_sombra": False, "span_lying_sombra_max_s": 0.0,
             "alerta_permanencia": True, "acreditado_max_s": 3.0},
            {"event_id": "fallvision__nf_raw_b_9__x", "dataset": "fallvision",
             "label": "not_fallen", "predicho_sombra": False,
             "span_lying_sombra_max_s": 0.0,
             "alerta_permanencia": True, "acreditado_max_s": 4.0},
            {"event_id": "fn1", "dataset": "edf", "label": "fall",
             "predicho_sombra": False, "span_lying_sombra_max_s": 0.0,
             "alerta_permanencia": False, "acreditado_max_s": 0.0},
        ]
        resumen = resumir_eventos(eventos, {"fijo1", "fijo2"})
        self.assertEqual(
            resumen["detector"], {"tp": 2, "fp": 0, "fn": 1, "tn": 2, "mixed": 0}
        )
        self.assertEqual(resumen["conjunto_fijo"]["alertas"], 1)
        self.assertEqual(resumen["conjunto_fijo"]["alerting_ids"], ["fijo1"])
        self.assertEqual(resumen["propio_evaluable"]["alertas"], 1)
        self.assertEqual(resumen["propio_evaluable"]["n"], 2)
        self.assertEqual(resumen["falsas_alertas"]["total"], 2)
        self.assertEqual(resumen["falsas_alertas"]["por_dataset"], {"fallvision": 2})
        self.assertEqual(resumen["falsas_alertas"]["por_superficie"]["cama"], 1)
        self.assertEqual(resumen["falsas_alertas"]["por_superficie"]["fallvision"], 1)
        self.assertEqual(
            resumen["conjunto_fijo"]["mediana_acreditado_s_alertantes"], 3.0
        )


if __name__ == "__main__":
    unittest.main()
