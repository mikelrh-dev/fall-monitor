"""Tests for S27/F3 (S-E) TPxFP overlap measurement (T63).

Pure tabular helpers over synthetic event dicts: no cache, no replay,
no file I/O beyond in-code fixtures.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from experiments.s27.solapamiento_s27 import (  # noqa: E402
    SUBSETS,
    categoria_previo,
    categoria_racha,
    clasificar_riesgo_tp,
    construir_payload,
    es_subset,
    evaluar_subset,
    ranking_subsets,
    tabla_cruzada,
    verificar_totales,
)

TP = "TP_control"
FP = "FP_C2"


def evento(
    clase,
    event_id,
    fuente="single_vertical_cue",
    previo=True,
    racha=1,
    longest=None,
    total=None,
    previos=None,
):
    """Synthetic event carrying only the summary fields this analysis uses."""
    return {
        "clase_s26": clase,
        "event_id": event_id,
        "resumen": {
            "activacion_confirmante_source": fuente,
            "confirmacion_previo_erecto_estabilizado": previo,
            "confirmacion_racha_lying_estabilizado_frames": racha,
            "estabilizado_lying_longest_frames": longest,
            "estabilizado_lying_total_frames": total,
            "confirmacion_frames_lying_estabilizado_previos": previos,
        },
    }


class CategoriaRachaTest(unittest.TestCase):
    def test_categorias(self):
        self.assertEqual(categoria_racha(None), "sin_dato")
        self.assertEqual(categoria_racha(0), "0")
        self.assertEqual(categoria_racha(1), "1")
        self.assertEqual(categoria_racha(2), ">=2")
        self.assertEqual(categoria_racha(36), ">=2")


class CategoriaPrevioTest(unittest.TestCase):
    def test_categorias(self):
        self.assertEqual(categoria_previo(True), "True")
        self.assertEqual(categoria_previo(False), "False")
        self.assertEqual(categoria_previo(None), "None")


class TablaCruzadaTest(unittest.TestCase):
    def setUp(self):
        self.eventos = [
            evento(TP, "tp_a", fuente="recumbent", previo=True, racha=0),
            evento(TP, "tp_b", fuente="recumbent", previo=False, racha=1),
            evento(TP, "tp_c", fuente="single_vertical_cue", previo=True, racha=5),
            evento(FP, "fp_d", fuente="recumbent", previo=False, racha=1),
            evento(FP, "fp_e", fuente="single_vertical_cue", previo=True, racha=None),
            evento(FP, "fp_f", fuente="single_vertical_cue", previo=True, racha=5),
        ]
        self.tabla = tabla_cruzada(self.eventos)
        self.celdas = {
            (c["fuente"], c["previo_erecto"], c["racha"]): c
            for c in self.tabla["celdas"]
        }

    def test_totales_por_clase(self):
        self.assertEqual(self.tabla["total_tp"], 3)
        self.assertEqual(self.tabla["total_fp"], 3)

    def test_celda_tp_sola(self):
        celda = self.celdas[("recumbent", "True", "0")]
        self.assertEqual((celda["tp"], celda["fp"]), (1, 0))
        self.assertAlmostEqual(celda["tasa_tp"], 1 / 3)
        self.assertAlmostEqual(celda["tasa_fp"], 0.0)
        self.assertAlmostEqual(celda["precision_celda"], 0.0)

    def test_celda_mixta(self):
        celda = self.celdas[("recumbent", "False", "1")]
        self.assertEqual((celda["tp"], celda["fp"]), (1, 1))
        self.assertAlmostEqual(celda["tasa_tp"], 1 / 3)
        self.assertAlmostEqual(celda["tasa_fp"], 1 / 3)
        self.assertAlmostEqual(celda["precision_celda"], 0.5)

    def test_celda_fp_sola_sin_dato(self):
        celda = self.celdas[("single_vertical_cue", "True", "sin_dato")]
        self.assertEqual((celda["tp"], celda["fp"]), (0, 1))
        self.assertAlmostEqual(celda["precision_celda"], 1.0)

    def test_celda_racha_larga(self):
        celda = self.celdas[("single_vertical_cue", "True", ">=2")]
        self.assertEqual((celda["tp"], celda["fp"]), (1, 1))

    def test_orden_estable_de_celdas(self):
        claves = [
            (c["fuente"], c["previo_erecto"], c["racha"]) for c in self.tabla["celdas"]
        ]
        self.assertEqual(
            claves,
            [
                ("recumbent", "True", "0"),
                ("recumbent", "False", "1"),
                ("single_vertical_cue", "True", ">=2"),
                ("single_vertical_cue", "True", "sin_dato"),
            ],
        )


class SubsetsTest(unittest.TestCase):
    def test_ocho_subsets(self):
        self.assertEqual(
            SUBSETS, ("R1", "R2", "R3", "R4", "R1b", "R2b", "R3b", "R4b")
        )

    def test_pertenencia(self):
        e1 = evento(TP, "e1", fuente="recumbent", previo=True, racha=1)
        e2 = evento(TP, "e2", fuente="single_vertical_cue", previo=False, racha=0)
        e3 = evento(FP, "e3", fuente="recumbent", previo=False, racha=2)
        e4 = evento(FP, "e4", fuente="single_vertical_cue", previo=True, racha=None)
        casos = [
            (e1, {"R1": True, "R2": False, "R3": True, "R4": False,
                  "R1b": True, "R2b": False, "R3b": True, "R4b": False}),
            (e2, {"R1": False, "R2": True, "R3": True, "R4": False,
                  "R1b": False, "R2b": True, "R3b": True, "R4b": False}),
            (e3, {"R1": True, "R2": True, "R3": True, "R4": True,
                  "R1b": False, "R2b": False, "R3b": False, "R4b": False}),
            (e4, {"R1": False, "R2": False, "R3": False, "R4": False,
                  "R1b": False, "R2b": False, "R3b": False, "R4b": False}),
            (evento(TP, "e5", fuente="recumbent", previo=False, racha=1),
             {"R1": True, "R2": True, "R3": True, "R4": True,
              "R1b": True, "R2b": True, "R3b": True, "R4b": True}),
        ]
        for ev, esperado in casos:
            for nombre, valor in esperado.items():
                with self.subTest(event_id=ev["event_id"], subset=nombre):
                    self.assertEqual(es_subset(nombre, ev), valor)

    def test_evaluar_subset_cuenta_y_lista_ids(self):
        eventos = [
            evento(TP, "tp_1", fuente="recumbent", previo=False, racha=1),
            evento(TP, "tp_2", fuente="recumbent", previo=True, racha=5),
            evento(TP, "tp_3", fuente="single_vertical_cue", previo=True, racha=0),
            evento(FP, "fp_1", fuente="recumbent", previo=False, racha=0),
            evento(FP, "fp_2", fuente="single_vertical_cue", previo=False, racha=1),
            evento(FP, "fp_3", fuente="single_vertical_cue", previo=True, racha=2),
        ]
        r1 = evaluar_subset(eventos, "R1")
        self.assertEqual(r1["tp"], 2)
        self.assertEqual(r1["fp"], 1)
        self.assertEqual(r1["tp_ids"], ["tp_1", "tp_2"])
        self.assertEqual(r1["fp_ids"], ["fp_1"])
        self.assertAlmostEqual(r1["tp_pct"], 100.0 * 2 / 3)
        self.assertAlmostEqual(r1["fp_pct"], 100.0 * 1 / 3)
        self.assertAlmostEqual(r1["precision_celda"], 1 / 3)
        r4 = evaluar_subset(eventos, "R4")
        self.assertEqual(r4["tp_ids"], ["tp_1"])
        self.assertEqual(r4["fp_ids"], ["fp_1"])


class RiesgoTest(unittest.TestCase):
    def _resumen(self, racha, longest, total=None, previos=None):
        return {
            "confirmacion_racha_lying_estabilizado_frames": racha,
            "estabilizado_lying_longest_frames": longest,
            "estabilizado_lying_total_frames": total,
            "confirmacion_frames_lying_estabilizado_previos": previos,
        }

    def test_no_expuesto(self):
        self.assertEqual(
            clasificar_riesgo_tp(self._resumen(2, 0), k=1)["grupo"], "no_expuesto"
        )

    def test_sin_dato(self):
        self.assertEqual(
            clasificar_riesgo_tp(self._resumen(None, 5), k=1)["grupo"], "sin_dato"
        )

    def test_racha_corta_sin_run_largo_es_riesgo_seguro(self):
        salida = clasificar_riesgo_tp(self._resumen(1, 0, total=0), k=1)
        self.assertEqual(salida["grupo"], "en_riesgo_seguro")
        self.assertTrue(salida["cota_estricta_total"])

    def test_run_justo_suficiente_para_k2(self):
        self.assertEqual(
            clasificar_riesgo_tp(self._resumen(1, 2), k=1)["grupo"],
            "posible_retraso",
        )
        self.assertEqual(
            clasificar_riesgo_tp(self._resumen(1, 2), k=2)["grupo"],
            "en_riesgo_seguro",
        )

    def test_run_largo_es_posible_retraso(self):
        salida = clasificar_riesgo_tp(self._resumen(0, 7, total=20), k=2)
        self.assertEqual(salida["grupo"], "posible_retraso")
        self.assertFalse(salida["cota_estricta_total"])

    def test_cota_estricta_indeterminada_sin_total(self):
        salida = clasificar_riesgo_tp(self._resumen(0, 7), k=2)
        self.assertIsNone(salida["cota_estricta_total"])

    def test_cota_total_con_fragmentacion(self):
        # longest=5 (otro run) pero solo 1 frame estabilizado en total.
        salida = clasificar_riesgo_tp(self._resumen(1, 5, total=1), k=2)
        self.assertEqual(salida["grupo"], "posible_retraso")
        self.assertTrue(salida["cota_estricta_total"])

    def test_longest_ausente_cuenta_como_cero(self):
        resumen = self._resumen(1, None)
        self.assertEqual(
            clasificar_riesgo_tp(resumen, k=1)["grupo"], "en_riesgo_seguro"
        )


class RankingTest(unittest.TestCase):
    def setUp(self):
        self.evaluaciones = [
            {"id": "A", "fp_pct": 50.0, "tp_pct": 20.0, "precision_celda": 0.6},
            {"id": "B", "fp_pct": 30.0, "tp_pct": 10.0, "precision_celda": 0.7},
            {"id": "C", "fp_pct": 40.0, "tp_pct": 30.0, "precision_celda": 0.5},
            {"id": "D", "fp_pct": 10.0, "tp_pct": 20.0, "precision_celda": 0.3},
        ]
        self.ranking = ranking_subsets(self.evaluaciones)

    def test_orden_por_exposicion_diferencial(self):
        self.assertEqual(self.ranking["por_exposicion_diferencial"], ["A", "B", "C", "D"])

    def test_orden_por_precision(self):
        self.assertEqual(self.ranking["por_precision_celda"], ["B", "A", "C", "D"])

    def test_no_dominados(self):
        self.assertEqual(self.ranking["no_dominados"], ["A", "B"])

    def test_dominados(self):
        self.assertEqual(self.ranking["dominados"]["C"], ["A"])
        self.assertEqual(self.ranking["dominados"]["D"], ["A", "B"])

    def test_equivalencias_exposicion(self):
        evaluaciones = [
            {"id": "X", "fp_pct": 20.0, "tp_pct": 10.0, "precision_celda": 0.6},
            {"id": "Y", "fp_pct": 20.0, "tp_pct": 10.0, "precision_celda": 0.6},
            {"id": "Z", "fp_pct": 5.0, "tp_pct": 1.0, "precision_celda": 0.8},
        ]
        ranking = ranking_subsets(evaluaciones)
        self.assertEqual(ranking["equivalencias_exposicion"], [["X", "Y"]])


class RecomendacionTest(unittest.TestCase):
    def test_variante_gate_racha_sigue_al_primario(self):
        from experiments.s27.solapamiento_s27 import recomendar

        evaluaciones = [
            {"id": "R3", "fp_pct": 50.0, "tp_pct": 30.0, "precision_celda": 0.55},
            {"id": "R1", "fp_pct": 30.0, "tp_pct": 20.0, "precision_celda": 0.55},
            {"id": "R3b", "fp_pct": 20.0, "tp_pct": 15.0, "precision_celda": 0.53},
            {"id": "R1b", "fp_pct": 10.0, "tp_pct": 5.0, "precision_celda": 0.5},
        ]
        ranking = ranking_subsets(evaluaciones)
        salida = recomendar(ranking, evaluaciones)
        self.assertEqual(salida["principales"], ["R3", "R1"])
        self.assertEqual(salida["variante_con_gate_racha"], "R3b")


class TotalesTest(unittest.TestCase):
    def _eventos(self, n_tp, n_fp):
        return (
            [evento(TP, f"tp_{i}") for i in range(n_tp)]
            + [evento(FP, f"fp_{i}") for i in range(n_fp)]
        )

    def test_agregados_presentes_ok(self):
        agregados = {
            "controles_medianas": {"TP_control": {"n_eventos": 2}},
            "fp_por_fuente_activacion_confirmante": {"single_vertical_cue": 1},
        }
        salida = verificar_totales(self._eventos(2, 1), agregados)
        self.assertEqual(salida["tp_control"], 2)
        self.assertEqual(salida["fp_c2"], 1)
        self.assertEqual(salida["fuente_esperados"], "agregados")

    def test_agregados_discrepantes_abortan(self):
        agregados = {
            "controles_medianas": {"TP_control": {"n_eventos": 3}},
            "fp_por_fuente_activacion_confirmante": {"single_vertical_cue": 1},
        }
        with self.assertRaises(ValueError):
            verificar_totales(self._eventos(2, 1), agregados)

    def test_sin_agregados_usa_fallback_53_47(self):
        salida = verificar_totales(self._eventos(53, 47), {})
        self.assertEqual(salida["fuente_esperados"], "fallback")
        with self.assertRaises(ValueError):
            verificar_totales(self._eventos(2, 1), {})

    def test_cruce_fp_por_categoria(self):
        agregados = {
            "controles_medianas": {"TP_control": {"n_eventos": 1}},
            "fp_por_fuente_activacion_confirmante": {"single_vertical_cue": 1},
            "fp_por_categoria": {
                "confirmacion_run_estabilizado_breve_racha_menor_o_igual_1": 1
            },
        }
        eventos = [evento(TP, "tp_0"), evento(FP, "fp_0", racha=0)]
        verificar_totales(eventos, agregados)
        agregados["fp_por_categoria"][
            "confirmacion_run_estabilizado_breve_racha_menor_o_igual_1"
        ] = 2
        with self.assertRaises(ValueError):
            verificar_totales(eventos, agregados)


class PayloadTest(unittest.TestCase):
    def test_payload_minimo(self):
        diagnostico = {
            "cache_definitiva_id": "abc",
            "split": "train",
            "eventos": [
                evento(TP, "tp_1", fuente="recumbent", previo=False, racha=1,
                       longest=0, total=0),
                evento(FP, "fp_1", fuente="recumbent", previo=True, racha=0,
                       longest=7, total=7),
            ],
            "agregados": {
                "controles_medianas": {"TP_control": {"n_eventos": 1}},
                "fp_por_fuente_activacion_confirmante": {"recumbent": 1},
            },
        }
        payload = construir_payload(diagnostico)
        self.assertEqual(payload["totales"]["tp_control"], 1)
        self.assertEqual(payload["totales"]["fp_c2"], 1)
        self.assertEqual(len(payload["subsets"]), 8)
        self.assertIn("metadata", payload)
        self.assertIn("recomendacion", payload)
        self.assertIn("tabla_cruzada", payload)
        self.assertIn("ranking", payload)
        # R1 expone ambos eventos; el TP tiene racha 1 y ningún run largo.
        r1 = next(s for s in payload["subsets"] if s["id"] == "R1")
        self.assertEqual(r1["tp"], 1)
        self.assertEqual(r1["fp"], 1)
        self.assertEqual(r1["tp_riesgo"]["k1"]["ids_seguro"], ["tp_1"])
        self.assertIn("exposici", payload["metadata"]["caveats"][0])


if __name__ == "__main__":
    unittest.main()
