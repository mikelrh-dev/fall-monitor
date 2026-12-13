"""Tests for the O5 nested grouped validation module (S25/T42).

Synthetic small arrays only: no cache files, no motor replay, no GPU.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from experiments.s25_motor.validacion_agrupada_o5 import (
    calcular_metricas,
    clave_g2,
    colapsar_duplicados,
    comprobar_fold,
    ensamblar_oof,
    extraer_token_actor,
    presupuesto_fp,
    problemas_de_fold,
    rango_etapa,
    seleccionar_configuracion_interna,
)

STAGE_A = "O4_stage_A_sensibilidad"
STAGE_B = "O4_stage_B_interacciones"
STAGE_C = "O4_stage_C_refinamiento"


class ColapsoDuplicadosTest(unittest.TestCase):
    def test_un_representante_por_vector_distinto_etapa_mas_temprana_gana(self):
        # "aaa"/"bbb" (A) and "ccc" (C) share one prediction vector;
        # "ddd" (B) has a distinct vector. Earliest stage wins, and the
        # config_id breaks the A/A tie.
        predicciones = {
            "ccc": [True, False, True],
            "bbb": [True, False, True],
            "aaa": [True, False, True],
            "ddd": [False, False, True],
        }
        fuente = {
            "aaa": {"stage": STAGE_A, "overlay": {}},
            "bbb": {"stage": STAGE_A, "overlay": {"x": 1}},
            "ccc": {"stage": STAGE_C, "overlay": {"x": 2}},
            "ddd": {"stage": STAGE_B, "overlay": {"y": 3}},
        }

        resultado = colapsar_duplicados(predicciones, fuente)

        self.assertEqual(set(resultado["representantes"]), {"aaa", "ddd"})
        self.assertEqual(resultado["mapa"]["bbb"], "aaa")
        self.assertEqual(resultado["mapa"]["ccc"], "aaa")
        self.assertEqual(resultado["mapa"]["ddd"], "ddd")
        grupos = {g["representante"]: g["miembros"] for g in resultado["grupos"]}
        self.assertEqual(grupos["aaa"], ["aaa", "bbb", "ccc"])
        self.assertEqual(grupos["ddd"], ["ddd"])
        self.assertEqual(resultado["n_grupos_colapsados"], 1)

    def test_rango_etapa_ordena_a_menor_que_b_menor_que_c(self):
        self.assertLess(rango_etapa(STAGE_A), rango_etapa(STAGE_B))
        self.assertLess(rango_etapa(STAGE_B), rango_etapa(STAGE_C))


class SeleccionInternaTest(unittest.TestCase):
    def _escenario(self):
        # 10 positives (0-9), 10 negatives (10-19).
        y_true = [True] * 10 + [False] * 10

        def vec(tp_posiciones, fp_posiciones):
            v = [False] * 20
            for i in tp_posiciones:
                v[i] = True
            for i in fp_posiciones:
                v[10 + i] = True
            return v

        predicciones = {
            # Max recall but violates the budget (3 FP > 1).
            "agresiva": vec(range(10), [0, 1, 2]),
            # Same recall as "timida" but lower precision (1 FP).
            "equilibrada": vec(range(9), [0]),
            # Same recall as "equilibrada", higher precision (0 FP): wins.
            "timida": vec(range(9), []),
        }
        return y_true, predicciones

    def test_respeta_presupuesto_fp_tasa_ajustada_y_desempata_por_precision(self):
        y_true, predicciones = self._escenario()
        # budget = round(10 * 10 / 100) = 1
        seleccion, metricas, presupuesto = seleccionar_configuracion_interna(
            y_true,
            predicciones,
            list(range(20)),
            list(predicciones),
            total_notfallen=100,
            presupuesto_total=10,
        )
        self.assertEqual(presupuesto, 1)
        self.assertEqual(seleccion, "timida")
        self.assertEqual(metricas["tp"], 9)
        self.assertEqual(metricas["fp"], 0)

    def test_desempate_final_por_config_id(self):
        y_true, predicciones = self._escenario()
        # Two configs with identical metrics: smallest config_id wins.
        predicciones["aaa_timida"] = list(predicciones["timida"])
        seleccion, _, _ = seleccionar_configuracion_interna(
            y_true,
            predicciones,
            list(range(20)),
            list(predicciones),
            total_notfallen=100,
            presupuesto_total=10,
        )
        self.assertEqual(seleccion, "aaa_timida")

    def test_presupuesto_rate_matched_valores_conocidos(self):
        self.assertEqual(presupuesto_fp(259), 60)
        self.assertEqual(presupuesto_fp(207), 48)  # round(60*207/259)
        self.assertEqual(presupuesto_fp(0), 0)


class FoldTest(unittest.TestCase):
    def test_detecta_solape_de_grupos_entre_partes(self):
        grupos = ["g1", "g1", "g2", "g2", "g3", "g3"]
        y_true = [True, False, True, False, True, False]
        problemas = problemas_de_fold(grupos, y_true, [0, 1, 2], [3, 4, 5])
        self.assertTrue(any("g2" in p for p in problemas), problemas)
        with self.assertRaises(AssertionError):
            comprobar_fold(grupos, y_true, [0, 1, 2], [3, 4, 5])

    def test_detecta_clase_ausente_en_una_parte(self):
        grupos = ["a", "b", "c", "d", "e", "f"]
        y_true = [True, False, True, False, True, False]
        problemas = problemas_de_fold(grupos, y_true, [0, 2, 4], [1, 3, 5])
        self.assertTrue(any("out" not in p and "train" in p for p in problemas), problemas)
        with self.assertRaises(AssertionError):
            comprobar_fold(grupos, y_true, [0, 2, 4], [1, 3, 5])

    def test_fold_limpio_sin_problemas(self):
        grupos = ["g1", "g1", "g2", "g2", "g3", "g3"]
        y_true = [True, False, True, False, True, False]
        self.assertEqual(problemas_de_fold(grupos, y_true, [0, 1], [2, 3, 4, 5]), [])
        informe = comprobar_fold(grupos, y_true, [0, 1], [2, 3, 4, 5])
        self.assertEqual(informe["solape_grupos"], 0)


class EnsamblarOofTest(unittest.TestCase):
    def test_cada_evento_predicho_exactamente_una_vez_por_su_fold(self):
        predicciones = {
            "cfg_x": [True, True, False, False, False, False],
            "cfg_y": [False, False, False, True, True, False],
        }
        oof = ensamblar_oof(
            6, [[0, 1, 2], [3, 4, 5]], ["cfg_x", "cfg_y"], predicciones
        )
        self.assertEqual(oof, [True, True, False, True, True, False])
        self.assertNotIn(None, oof)

    def test_asignacion_duplicada_es_error(self):
        predicciones = {"cfg_x": [True] * 4, "cfg_y": [False] * 4}
        with self.assertRaises(AssertionError):
            ensamblar_oof(4, [[0, 1], [1, 2, 3]], ["cfg_x", "cfg_y"], predicciones)


class MetricasTest(unittest.TestCase):
    def test_conteo_y_derivadas_basicas(self):
        m = calcular_metricas([True, True, False, False], [True, False, True, False])
        self.assertEqual((m["tp"], m["fp"], m["fn"], m["tn"]), (1, 1, 1, 1))
        for clave in ("precision", "recall", "specificity", "f1", "f2", "f3"):
            self.assertAlmostEqual(m[clave], 0.5)


class ActorG2Test(unittest.TestCase):
    def test_token_fallvision_desde_event_id(self):
        self.assertEqual(
            extraer_token_actor(
                "fallvision__f_raw_b_2__B_N_177_resized", "fallvision"
            ),
            "B_N",
        )
        self.assertEqual(
            extraer_token_actor("fallvision__nf_raw_b_1__B_N_115", "fallvision"),
            "B_N",
        )

    def test_mismo_cluster_g2_para_grupos_fall_y_no_fall_del_mismo_actor(self):
        clave_f = clave_g2(
            "fallvision__f_raw_b_2__B_N_177_resized", "fallvision", "f_raw_b_2"
        )
        clave_nf = clave_g2(
            "fallvision__nf_raw_b_1__B_N_115", "fallvision", "nf_raw_b_1"
        )
        self.assertEqual(clave_f, clave_nf)

    def test_no_fallvision_usa_dataset_y_grupo(self):
        self.assertEqual(
            clave_g2("le2i__Coffee_room_01_video_1", "le2i", "Coffee_room_01"),
            "le2i::Coffee_room_01",
        )
        self.assertIsNone(extraer_token_actor("le2i__x", "le2i"))


if __name__ == "__main__":
    unittest.main()
