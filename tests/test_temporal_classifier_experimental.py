import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from fallmonitor.contracts import Detection, Keypoint
from fallmonitor.reglas.configuracion import load_shadow_rule_settings
from temporal_classifier.analizar_errores import clasificar_causas
from temporal_classifier.caracteristicas import (
    ObservacionPose,
    extraer_caracteristicas_track,
)
from temporal_classifier.clasificadores import (
    agregar_puntuaciones_evento,
    comprobar_sin_fugas,
    crear_modelo,
    especificacion_red_temporal,
    metricas_evento,
)
from temporal_classifier.comparar_yolo import construir_plan
from temporal_classifier.ventanas import extraer_filas_ventanas, generar_ventanas

AJUSTES = load_shadow_rule_settings(ROOT / "configs" / "visor_prueba.json").posture
SEG = 1_000_000_000


def _puntos(posiciones):
    puntos = [(50.0, 20.0, 0.9)] * 17
    for indice, (x, y) in posiciones.items():
        puntos[indice] = (x, y, 0.9)
    return tuple(Keypoint(x=x, y=y, confidence=c) for x, y, c in puntos)


def _de_pie(desplazamiento_y: float = 0.0) -> Detection:
    dy = desplazamiento_y
    puntos = _puntos(
        {
            5: (40.0, 30.0 + dy), 6: (60.0, 30.0 + dy),
            11: (42.0, 60.0 + dy), 12: (58.0, 60.0 + dy),
            13: (42.0, 90.0 + dy), 14: (58.0, 90.0 + dy),
            15: (42.0, 115.0 + dy), 16: (58.0, 115.0 + dy),
        }
    )
    return Detection(
        bbox=(20.0, 5.0 + dy, 80.0, 120.0 + dy), confidence=0.9, keypoints=puntos
    )


def _tumbado(desplazamiento_y: float = 0.0) -> Detection:
    dy = desplazamiento_y
    puntos = _puntos(
        {
            5: (30.0, 50.0 + dy), 6: (55.0, 50.0 + dy),
            11: (80.0, 52.0 + dy), 12: (105.0, 52.0 + dy),
            13: (130.0, 54.0 + dy), 14: (155.0, 54.0 + dy),
            15: (160.0, 55.0 + dy), 16: (185.0, 55.0 + dy),
        }
    )
    return Detection(
        bbox=(20.0, 35.0 + dy, 195.0, 70.0 + dy), confidence=0.9, keypoints=puntos
    )


def _historial_caida():
    observaciones = []
    for i in range(3):
        observaciones.append(
            ObservacionPose(
                event_ns=i * SEG // 4, detection=_de_pie(desplazamiento_y=4.0 * i), hits=i + 1
            )
        )
    for j in range(3):
        observaciones.append(
            ObservacionPose(
                event_ns=(3 + j) * SEG // 4,
                detection=_tumbado(desplazamiento_y=6.0 * j),
                hits=4 + j,
            )
        )
    return observaciones


class CaracteristicasTest(unittest.TestCase):
    def test_historia_de_pie_a_tumbado_genera_senales_esperadas(self):
        caracteristicas = extraer_caracteristicas_track(
            _historial_caida(), ajustes_postura=AJUSTES
        )
        self.assertGreater(caracteristicas["frac_standing"], 0.0)
        self.assertGreater(caracteristicas["frac_lying"], 0.0)
        self.assertGreaterEqual(caracteristicas["transiciones_de_pie_a_tumbado"], 1.0)
        self.assertGreater(caracteristicas["descenso_cadera_max_rel"], 0.0)
        self.assertGreaterEqual(caracteristicas["tronco_deg_max"], 60.0)
        self.assertAlmostEqual(caracteristicas["duracion_s"], 1.25)

    def test_historia_vacia_es_error(self):
        with self.assertRaises(ValueError):
            extraer_caracteristicas_track([], ajustes_postura=AJUSTES)


class VentanasTest(unittest.TestCase):
    EVENTO = {
        "event_id": "ev1", "label": "fall", "subject": "s1",
        "group": "g1", "dataset": "d1",
    }

    def test_ventanas_solo_contienen_pasado(self):
        observaciones = {
            7: [
                ObservacionPose(event_ns=i * SEG // 2, detection=_de_pie(), hits=i + 1)
                for i in range(5)
            ]
        }
        ventanas = generar_ventanas(
            observaciones, evento=self.EVENTO, duraciones_s=(1.0,), paso_s=0.5, min_obs=2
        )
        self.assertTrue(ventanas)
        historial = observaciones[7]
        for ventana in ventanas:
            self.assertEqual(ventana.fin_ns - ventana.inicio_ns, SEG)
            for indice in ventana.indices:
                self.assertLessEqual(historial[indice].event_ns, ventana.fin_ns)
                self.assertGreater(historial[indice].event_ns, ventana.inicio_ns)

    def test_mixed_se_excluye_por_defecto(self):
        observaciones = {1: _historial_caida()}
        evento_mixed = {**self.EVENTO, "label": "mixed"}
        self.assertEqual(generar_ventanas(observaciones, evento=evento_mixed), [])
        filas, y, grupos, ventanas = extraer_filas_ventanas(
            observaciones, evento=evento_mixed, ajustes_postura=AJUSTES
        )
        self.assertEqual((filas, y, grupos, ventanas), ([], [], [], []))

    def test_filas_llevan_etiqueta_debil_de_evento_y_grupo(self):
        filas, y, grupos, ventanas = extraer_filas_ventanas(
            {3: _historial_caida()},
            evento=self.EVENTO,
            ajustes_postura=AJUSTES,
            duraciones_s=(1.0,),
            paso_s=0.5,
            min_obs=2,
        )
        self.assertTrue(filas)
        self.assertEqual(len(filas), len(y))
        self.assertEqual(len(filas), len(ventanas))
        self.assertTrue(all(etiqueta == 1 for etiqueta in y))
        self.assertTrue(all(grupo == "s1" for grupo in grupos))


class ClasificadoresTest(unittest.TestCase):
    def test_metricas_de_evento(self):
        metricas = metricas_evento([1, 1, 0, 0, 1, 0], [1, 0, 1, 0, 1, 0])
        self.assertEqual(
            (metricas["tp"], metricas["fp"], metricas["fn"], metricas["tn"]),
            (2, 1, 1, 2),
        )
        self.assertAlmostEqual(metricas["precision"], 2 / 3)
        self.assertAlmostEqual(metricas["recall"], 2 / 3)
        self.assertAlmostEqual(metricas["especificidad"], 2 / 3)
        self.assertAlmostEqual(metricas["f1"], metricas["f2"])

    def test_agregacion_de_puntuaciones(self):
        puntuaciones = {"a": [0.1, 0.9, 0.3], "b": [0.2, 0.4]}
        self.assertEqual(agregar_puntuaciones_evento(puntuaciones)["a"], 0.9)
        self.assertAlmostEqual(
            agregar_puntuaciones_evento(puntuaciones, metodo="media_topk", k=2)["a"],
            0.6,
        )

    def test_fabricas_sin_entrenar(self):
        logistica = crear_modelo("logistica")
        self.assertEqual(
            [nombre for nombre, _ in logistica.steps],
            ["imputador", "escalador", "clasificador"],
        )
        bosque = crear_modelo("random_forest", n_jobs=1)
        self.assertEqual(bosque.named_steps["clasificador"].n_jobs, 1)
        xgboost = crear_modelo("xgboost", n_jobs=1)
        self.assertEqual(type(xgboost.named_steps["clasificador"]).__name__, "XGBClassifier")

    def test_redes_temporales_solo_especificadas(self):
        with self.assertRaises(NotImplementedError):
            crear_modelo("tcn")
        especificacion = especificacion_red_temporal("gru")
        self.assertEqual(especificacion["hidden_size"], 64)

    def test_fuga_de_grupos_se_detecta(self):
        comprobar_sin_fugas(["s1", "s2"], ["s3"])
        with self.assertRaises(ValueError):
            comprobar_sin_fugas(["s1", "s2"], ["s2", "s3"])


class ComparacionYoloTest(unittest.TestCase):
    def test_plan_determinista_y_separado_por_pesos(self):
        with tempfile.TemporaryDirectory() as tmp:
            carpeta = Path(tmp)
            peso_a = carpeta / "a.pt"
            peso_b = carpeta / "b.pt"
            peso_a.write_bytes(b"pesos-a")
            peso_b.write_bytes(b"pesos-b-distintos")
            plan = construir_plan(
                [("modelo_a", peso_a), ("modelo_b", peso_b)],
                manifest_sha256="a" * 64,
                temporal_dataset_id="temporal-prueba",
            )
            ids = [m["cache_id"] for m in plan["modelos"]]
            self.assertNotEqual(ids[0], ids[1])
            repetido = construir_plan(
                [("modelo_a", peso_a), ("modelo_b", peso_b)],
                manifest_sha256="a" * 64,
                temporal_dataset_id="temporal-prueba",
            )
            self.assertEqual(ids, [m["cache_id"] for m in repetido["modelos"]])
            self.assertEqual(plan["inferencia"]["sample_fps"], 8.0)
            self.assertEqual(plan["inferencia"]["imgsz"], 1280)
            self.assertEqual(plan["split"], "train")
            self.assertEqual(len(plan["motor_congelado"]["sha256"]), 64)


class CausasProbablesTest(unittest.TestCase):
    def _resumen(self, **cambios):
        resumen = {
            "frac_sin_deteccion": 0.0,
            "frac_multiples_detecciones": 0.0,
            "frac_sin_postura_conocida": 0.6,
            "frames_tumbado_raw": 10,
            "fraccion_tumbado_raw": 0.4,
            "candidato_observado": True,
            "confirmado": False,
            "hueco_max_s": 0.125,
            "tasa_rasgos_movimiento_no_disponibles": 0.0,
            "primera_activacion_recumbente_probable": False,
            "n_tracks": 2,
            "hits_min_confirmado": None,
        }
        resumen.update(cambios)
        return resumen

    def test_fn_con_candidato_sin_confirmar_y_geometria_ambigua(self):
        causas = clasificar_causas("fn", self._resumen())
        self.assertIn("candidato_sin_confirmacion", causas)
        self.assertIn("geometria_o_keypoints_no_concluyentes", causas)

    def test_fp_por_tumbado_persistente(self):
        resumen = self._resumen(
            frac_sin_postura_conocida=0.1, confirmado=True, fraccion_tumbado_raw=0.5
        )
        causas = clasificar_causas("fp", resumen)
        self.assertIn("tumbado_persistente_en_no_caida", causas)


if __name__ == "__main__":
    unittest.main()
