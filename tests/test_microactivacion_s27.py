"""Tests for the S27/F2 micro-activation experiment (S-C).

Pure generation / classification / incremental helpers: no cache replay,
no YOLO, no GPU.
"""

import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from experiments.s27.microactivacion_s27 import (  # noqa: E402
    ANCLA_ESPERADA,
    CONFIGURACIONES,
    DESCENT_VALORES,
    RECUMBENT_VALORES,
    SHOULDER_VALORES,
    clasificar_configuracion,
    clasificar_dominancia,
    config_id_para_overlay,
    construir_payload_o5,
    etiqueta_overlay,
    eventos_incrementales,
    generar_configuraciones,
    verificar_ancla,
)

# Independently transcribed grid from the S-C spec: 3 x 2 x 2.
REJILLA_ESPERADA = [
    (rec, desc, sh)
    for rec in (0.05, 0.1, 0.2)
    for desc in (0.005, 0.02)
    for sh in (0.2, 0.5)
]


class RejillaTest(unittest.TestCase):
    def test_13_replays_ancla_mas_12_microexperimentos(self):
        self.assertEqual(len(CONFIGURACIONES), 13)
        self.assertEqual(CONFIGURACIONES[0]["overlay"], {})
        self.assertEqual(CONFIGURACIONES[0]["etiqueta"], "C2")
        self.assertEqual(len(CONFIGURACIONES[1:]), 12)

    def test_constantes_de_rejilla(self):
        self.assertEqual(RECUMBENT_VALORES, (0.05, 0.1, 0.2))
        self.assertEqual(DESCENT_VALORES, (0.005, 0.02))
        self.assertEqual(SHOULDER_VALORES, (0.2, 0.5))

    def test_rejilla_exacta_y_sin_duplicados(self):
        combos = []
        for config in CONFIGURACIONES[1:]:
            overlay = config["overlay"]
            self.assertEqual(set(overlay), {"fall"})
            self.assertEqual(
                set(overlay["fall"]),
                {
                    "recumbent_min_descent_ratio",
                    "min_descent_ratio",
                    "min_shoulder_speed_ratio_per_s",
                },
            )
            combos.append(
                (
                    overlay["fall"]["recumbent_min_descent_ratio"],
                    overlay["fall"]["min_descent_ratio"],
                    overlay["fall"]["min_shoulder_speed_ratio_per_s"],
                )
            )
        self.assertEqual(len(combos), 12)
        self.assertEqual(len(set(combos)), 12)
        self.assertEqual(set(combos), set(REJILLA_ESPERADA))

    def test_orden_de_generacion_es_el_producto_declarado(self):
        combos = [
            (
                c["overlay"]["fall"]["recumbent_min_descent_ratio"],
                c["overlay"]["fall"]["min_descent_ratio"],
                c["overlay"]["fall"]["min_shoulder_speed_ratio_per_s"],
            )
            for c in CONFIGURACIONES[1:]
        ]
        self.assertEqual(combos, REJILLA_ESPERADA)

    def test_etiquetas_unicas(self):
        etiquetas = [c["etiqueta"] for c in CONFIGURACIONES]
        self.assertEqual(len(set(etiquetas)), 13)
        self.assertEqual(etiquetas[0], "C2")
        self.assertIn("rec0.05_min0.005_sh0.2", etiquetas)
        self.assertIn("rec0.2_min0.02_sh0.5", etiquetas)

    def test_generar_configuraciones_es_pura_y_estable(self):
        primera = generar_configuraciones()
        segunda = generar_configuraciones()
        self.assertEqual(
            [c["config_id"] for c in primera],
            [c["config_id"] for c in segunda],
        )
        self.assertEqual([c["orden"] for c in primera], list(range(13)))


class ConfigIdTest(unittest.TestCase):
    def test_ancla_es_sha256_del_json_canonico_de_overlay_vacio(self):
        ancla = CONFIGURACIONES[0]
        esperado = hashlib.sha256(b"{}").hexdigest()
        self.assertEqual(esperado, config_id_para_overlay({}))
        self.assertEqual(ancla["config_id"], esperado)
        # Id congelado de la baseline overlay {} en las etapas S25.
        self.assertEqual(
            ancla["config_id"],
            "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
        )

    def test_ids_estables_e_independientes_del_orden_de_insercion(self):
        overlay_a = {
            "fall": {
                "recumbent_min_descent_ratio": 0.05,
                "min_descent_ratio": 0.005,
                "min_shoulder_speed_ratio_per_s": 0.2,
            }
        }
        overlay_b = {
            "fall": {
                "min_shoulder_speed_ratio_per_s": 0.2,
                "min_descent_ratio": 0.005,
                "recumbent_min_descent_ratio": 0.05,
            }
        }
        self.assertEqual(
            config_id_para_overlay(overlay_a),
            config_id_para_overlay(overlay_b),
        )
        canonico = json.dumps(
            overlay_a, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )
        self.assertEqual(
            config_id_para_overlay(overlay_a),
            hashlib.sha256(canonico.encode("utf-8")).hexdigest(),
        )

    def test_todos_los_config_ids_unicos(self):
        ids = [c["config_id"] for c in CONFIGURACIONES]
        self.assertEqual(len(set(ids)), 13)


class DominanciaTest(unittest.TestCase):
    @staticmethod
    def _metricas(recall, precision):
        return {"recall": recall, "precision": precision}

    def test_dominada_por_mayor_recall_y_precision(self):
        resultado = clasificar_dominancia(
            {
                "A": self._metricas(0.9, 0.9),
                "B": self._metricas(0.8, 0.8),
            }
        )
        self.assertTrue(resultado["B"]["dominada"])
        self.assertEqual(resultado["B"]["dominada_por"], ["A"])
        self.assertFalse(resultado["A"]["dominada"])
        self.assertTrue(resultado["A"]["frontera"])

    def test_dominancia_estricta_en_un_eje_con_el_otro_igual(self):
        resultado = clasificar_dominancia(
            {
                "A": self._metricas(0.9, 0.9),
                "C": self._metricas(0.9, 0.8),  # mismo recall, peor precision
                "D": self._metricas(0.8, 0.95),  # mejor precision, peor recall
            }
        )
        self.assertTrue(resultado["C"]["dominada"])
        self.assertEqual(resultado["C"]["dominada_por"], ["A"])
        self.assertFalse(resultado["D"]["dominada"])
        self.assertTrue(resultado["D"]["frontera"])

    def test_empate_exacto_no_es_dominancia(self):
        resultado = clasificar_dominancia(
            {
                "E": self._metricas(0.7, 0.85),
                "F": self._metricas(0.7, 0.85),
            }
        )
        self.assertFalse(resultado["E"]["dominada"])
        self.assertFalse(resultado["F"]["dominada"])
        self.assertEqual(resultado["E"]["dominada_por"], [])
        self.assertTrue(resultado["E"]["frontera"])
        self.assertTrue(resultado["F"]["frontera"])

    def test_clasificacion_prioriza_supported_y_luego_dominated(self):
        self.assertEqual(clasificar_configuracion(True, True), "supported")
        self.assertEqual(clasificar_configuracion(True, False), "supported")
        self.assertEqual(clasificar_configuracion(False, True), "dominated")
        self.assertEqual(clasificar_configuracion(False, False), "exploratory")


class IncrementalesTest(unittest.TestCase):
    def test_recuperados_perdidos_nuevos_fp_y_removidos(self):
        etiquetas = ["fall", "fall", "not_fallen", "not_fallen", "mixed"]
        referencia = [False, True, False, True, False]
        config = [True, False, True, False, True]
        event_ids = ["e0", "e1", "e2", "e3", "e4"]
        resultado = eventos_incrementales(
            etiquetas, referencia, config, event_ids
        )
        self.assertEqual(resultado["recuperados_tp"], ["e0"])
        self.assertEqual(resultado["perdidos_tp"], ["e1"])
        self.assertEqual(resultado["nuevos_fp"], ["e2"])
        self.assertEqual(resultado["fp_removidos"], ["e3"])

    def test_predicciones_identicas_no_producen_incrementos(self):
        etiquetas = ["fall", "not_fallen", "mixed"]
        vector = [True, False, True]
        resultado = eventos_incrementales(
            etiquetas, vector, vector, ["a", "b", "c"]
        )
        self.assertEqual(
            resultado,
            {
                "recuperados_tp": [],
                "perdidos_tp": [],
                "nuevos_fp": [],
                "fp_removidos": [],
            },
        )

    def test_longitudes_desalineadas_fallan(self):
        with self.assertRaises(ValueError):
            eventos_incrementales(["fall"], [True], [True, False], ["a"])

    def test_etiqueta_desconocida_falla(self):
        with self.assertRaises(ValueError):
            eventos_incrementales(["otra"], [False], [True], ["a"])


class AnclaTest(unittest.TestCase):
    def test_ancla_c2_esperada(self):
        self.assertEqual(
            ANCLA_ESPERADA,
            {"tp": 352, "fp": 47, "fn": 41, "tn": 212, "mixed": 18},
        )
        self.assertTrue(verificar_ancla(dict(ANCLA_ESPERADA)))

    def test_ancla_distinta_o_ausente_falla(self):
        self.assertFalse(verificar_ancla(None))
        for clave in ANCLA_ESPERADA:
            metricas = dict(ANCLA_ESPERADA)
            metricas[clave] += 1
            self.assertFalse(
                verificar_ancla(metricas), msg=f"no detecta mismatch en {clave}"
            )


class PayloadO5Test(unittest.TestCase):
    def test_forma_predicciones_por_config(self):
        configuraciones = [
            {"config_id": "id_ancla", "overlay": {}, "etiqueta": "C2"},
            {
                "config_id": "id_grid",
                "overlay": {"fall": {"min_descent_ratio": 0.005}},
                "etiqueta": "rec0.1_min0.005_sh0.35",
            },
        ]
        event_ids = ["ev2", "ev1"]
        predicciones = {
            "id_ancla": [True, False],
            "id_grid": [False, True],
        }
        metricas = {
            "id_ancla": {"tp": 1, "fp": 0, "fn": 0, "tn": 1},
            "id_grid": {"tp": 0, "fp": 1, "fn": 1, "tn": 0},
        }
        payload = construir_payload_o5(
            configuraciones, predicciones, metricas, event_ids
        )
        self.assertEqual(payload["metadata"]["event_ids"], event_ids)
        self.assertEqual(payload["metadata"]["n_eventos"], 2)
        self.assertEqual(
            payload["predicciones"], {"id_ancla": [True, False], "id_grid": [False, True]}
        )
        fuente = payload["metadata"]["fuente_por_config"]
        self.assertEqual(fuente["id_ancla"]["overlay"], {})
        self.assertEqual(fuente["id_grid"]["metricas"]["fp"], 1)
        self.assertEqual(
            set(fuente), {"id_ancla", "id_grid"}
        )


if __name__ == "__main__":
    unittest.main()
