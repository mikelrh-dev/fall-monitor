"""S32 F0/F1: tests sintéticos del harness de evaluación ML anidada.

Sin caché: helpers puros (folds agrupados, umbral, agregación de evento,
combinación de modos, alineación por event_id, criterios de puerta).
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "experiments" / "s32"))

from evaluacion_ml_s32 import (  # noqa: E402
    alinear_por_evento,
    asignar_folds_externos,
    clave_orden_umbral,
    combinar_modo,
    evaluar_puerta,
    puntuar_eventos,
    seleccionar_umbral,
    verificar_folds_sin_fugas,
)


def _eventos(n_grupos=6, por_grupo=2):
    eventos = []
    for g in range(n_grupos):
        for i in range(por_grupo):
            eventos.append(
                {
                    "event_id": f"ev_{g}_{i}",
                    "group": f"g{g}",
                    "label": "fall" if (g + i) % 2 == 0 else "not_fallen",
                }
            )
    return eventos


class FoldsExternosTest(unittest.TestCase):
    def test_cada_evento_es_test_exactamente_una_vez(self):
        eventos = _eventos()
        folds = asignar_folds_externos(eventos, n_splits=3)
        vistos = [e for fold in folds for e in fold["test"]]
        self.assertEqual(sorted(vistos), sorted(e["event_id"] for e in eventos))
        self.assertEqual(len(folds), 3)

    def test_sin_solape_de_eventos_ni_grupos_g1(self):
        eventos = _eventos()
        grupos = {e["event_id"]: e["group"] for e in eventos}
        claves = {e["event_id"]: f"g2::{e['group']}" for e in eventos}
        folds = asignar_folds_externos(eventos, n_splits=3)
        informe = verificar_folds_sin_fugas(folds, grupos, claves)
        self.assertEqual(informe["solapes_g2"], [])

    def test_solape_de_grupo_g1_lanza(self):
        eventos = _eventos()
        grupos = {e["event_id"]: e["group"] for e in eventos}
        claves = {e["event_id"]: f"g2::{e['group']}" for e in eventos}
        folds = asignar_folds_externos(eventos, n_splits=3)
        folds[0]["train"].append(folds[0]["test"][0])
        with self.assertRaises(ValueError):
            verificar_folds_sin_fugas(folds, grupos, claves)

    def test_solape_g2_se_reporta_sin_lanzar(self):
        eventos = _eventos()
        grupos = {e["event_id"]: e["group"] for e in eventos}
        # Dos eventos de grupos G1 distintos comparten clave G2.
        claves = {e["event_id"]: f"g2::{e['group']}" for e in eventos}
        folds = asignar_folds_externos(eventos, n_splits=3)
        evento_test = folds[0]["test"][0]
        evento_train = folds[0]["train"][0]
        claves[evento_test] = "g2::compartida"
        claves[evento_train] = "g2::compartida"
        informe = verificar_folds_sin_fugas(folds, grupos, claves)
        self.assertTrue(informe["solapes_g2"])


class UmbralTest(unittest.TestCase):
    def test_maximiza_f2_con_caso_calculado_a_mano(self):
        scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
        y = [1, 1, 0, 1, 0, 0]
        resultado = seleccionar_umbral(scores, y)
        self.assertEqual(resultado["umbral"], 0.6)
        self.assertAlmostEqual(resultado["f2"], 0.9375)
        self.assertAlmostEqual(resultado["precision"], 0.75)
        self.assertAlmostEqual(resultado["recall"], 1.0)

    def test_desempate_por_umbral_mayor(self):
        menor = clave_orden_umbral({"f2": 0.8, "precision": 0.5}, 0.4)
        mayor = clave_orden_umbral({"f2": 0.8, "precision": 0.5}, 0.7)
        self.assertGreater(mayor, menor)

    def test_desempate_por_precision(self):
        menos_precisa = clave_orden_umbral({"f2": 0.8, "precision": 0.5}, 0.9)
        mas_precisa = clave_orden_umbral({"f2": 0.8, "precision": 0.7}, 0.1)
        self.assertGreater(mas_precisa, menos_precisa)

    def test_clase_unica_es_error(self):
        with self.assertRaises(ValueError):
            seleccionar_umbral([0.9, 0.8], [1, 1])


class AgregacionEventoTest(unittest.TestCase):
    def test_max_por_evento_y_filtro_de_duracion(self):
        event_ids = ["a", "a", "b", "a"]
        scores = [0.2, 0.9, 0.5, 0.4]
        duraciones = [2.0, 8.0, 2.0, 4.0]
        todas = puntuar_eventos(event_ids, scores, ["a", "b"], duraciones)
        self.assertAlmostEqual(todas["a"], 0.9)
        self.assertAlmostEqual(todas["b"], 0.5)
        solo_8 = puntuar_eventos(
            event_ids, scores, ["a", "b"], duraciones, filtro_duracion=(8.0,)
        )
        self.assertAlmostEqual(solo_8["a"], 0.9)
        # b no tiene ventanas de 8 s: sin evidencia => 0.0 (documentado).
        self.assertEqual(solo_8["b"], 0.0)


class ModosTest(unittest.TestCase):
    def test_tabla_de_verdad(self):
        casos = {
            (True, True): {"independiente": True, "cascada": True, "complemento": True},
            (True, False): {"independiente": False, "cascada": False, "complemento": True},
            (False, True): {"independiente": True, "cascada": False, "complemento": True},
            (False, False): {"independiente": False, "cascada": False, "complemento": False},
        }
        for (reglas, ml), esperado in casos.items():
            for modo, valor in esperado.items():
                self.assertEqual(combinar_modo(reglas, ml, modo), valor)

    def test_modo_desconocido_es_error(self):
        with self.assertRaises(ValueError):
            combinar_modo(True, True, "otro")


class AlineacionTest(unittest.TestCase):
    def test_reordena_por_event_id(self):
        alineadas = alinear_por_evento(
            ["b", "a"], [True, False], ["a", "b"]
        )
        self.assertEqual(alineadas, [False, True])

    def test_falla_si_falta_un_event_id(self):
        with self.assertRaises(ValueError):
            alinear_por_evento(["a", "b"], [True, False], ["a", "c"])

    def test_falla_si_hay_ids_repetidos_en_la_referencia(self):
        with self.assertRaises(ValueError):
            alinear_por_evento(["a", "a"], [True, False], ["a"])


class PuertaTest(unittest.TestCase):
    def _y(self, n_fall=10, n_no=10):
        return [True] * n_fall + [False] * n_no

    def test_pasa_con_recall_alto_y_fp_bajo(self):
        y = self._y()
        pred = [True] * 20
        baseline = [False] * 20
        grupos = [f"g{i}" for i in range(20)]
        puerta = evaluar_puerta("G1", y, pred, baseline, grupos, n_resamples=100)
        self.assertEqual(puerta["discordantes_vs_c2"]["net_tp_gain"], 10)
        self.assertTrue(puerta["criterios"]["fp_pooled_le_60"]["pasa"])
        self.assertTrue(puerta["criterios"]["net_tp_gain_ge_8"]["pasa"])
        self.assertTrue(puerta["criterios"]["ci95_recall_delta_lo_gt_0"]["pasa"])
        self.assertTrue(puerta["pasa"])

    def test_falla_sin_ganancia_neta(self):
        y = self._y()
        pred = [False] * 20
        baseline = [False] * 20
        grupos = [f"g{i}" for i in range(20)]
        puerta = evaluar_puerta("G1", y, pred, baseline, grupos, n_resamples=100)
        self.assertEqual(puerta["discordantes_vs_c2"]["net_tp_gain"], 0)
        self.assertFalse(puerta["criterios"]["net_tp_gain_ge_8"]["pasa"])
        self.assertFalse(puerta["pasa"])

    def test_falla_si_fp_supera_presupuesto(self):
        y = [True] + [False] * 70
        pred = [True] * 71
        baseline = [False] * 71
        grupos = [f"g{i}" for i in range(71)]
        puerta = evaluar_puerta("G1", y, pred, baseline, grupos, n_resamples=100)
        self.assertEqual(puerta["criterios"]["fp_pooled_le_60"]["valor"], 70)
        self.assertFalse(puerta["criterios"]["fp_pooled_le_60"]["pasa"])


if __name__ == "__main__":
    unittest.main()
