"""Pruebas sintéticas del evaluador offline F5a."""

import json
import tempfile
import unittest
from pathlib import Path

from fallmonitor.evaluation import EvaluationError, evaluate_files

RAIZ_PROYECTO = Path(__file__).resolve().parents[1]
FIXTURES = RAIZ_PROYECTO / "tests" / "fixtures" / "evaluacion"


def _escribir_json(ruta: Path, datos: dict) -> None:
    ruta.write_text(json.dumps(datos), encoding="utf-8")


class EvaluacionDosEscenasTest(unittest.TestCase):
    def test_misma_decision_no_mezcla_denominadores_entre_escenas(self):
        informe = evaluate_files(
            FIXTURES / "inventario.json",
            FIXTURES / "anotaciones.json",
            FIXTURES / "avisos.json",
        )

        global_metrics = informe["overall"]
        self.assertEqual(global_metrics["positive_adjudicable"], 4)
        self.assertEqual(global_metrics["positive_not_adjudicable"], 1)
        self.assertEqual(global_metrics["tp"], 2)
        self.assertEqual(global_metrics["fn"], 2)
        self.assertAlmostEqual(global_metrics["recall"], 0.5)
        self.assertEqual(global_metrics["false_alarms"], 2)
        self.assertAlmostEqual(
            global_metrics["false_alarms_per_hour"], 18.0
        )
        self.assertEqual(global_metrics["duplicates"], 2)
        self.assertEqual(global_metrics["early"], 1)
        self.assertEqual(global_metrics["late"], 0)
        self.assertEqual(global_metrics["unmatched_alerts"], 1)
        self.assertAlmostEqual(global_metrics["observable_ratio"], 0.75)
        self.assertEqual(global_metrics["delay_median_ns"], 127_500_000_000)
        self.assertEqual(global_metrics["delay_p95_ns"], 130_000_000_000)

        sala_a = informe["by_scene"]["sala-a"]
        sala_b = informe["by_scene"]["sala-b"]
        self.assertEqual(sala_a["positive_adjudicable"], 2)
        self.assertEqual(sala_a["tp"], 1)
        self.assertEqual(sala_a["fn"], 1)
        self.assertAlmostEqual(sala_a["recall"], 0.5)
        self.assertEqual(sala_a["false_alarms"], 2)
        self.assertAlmostEqual(sala_a["false_alarms_per_hour"], 36.0)
        self.assertEqual(sala_a["duplicates"], 1)
        self.assertEqual(sala_a["early"], 0)
        self.assertAlmostEqual(sala_a["observable_ratio"], 1.0)

        self.assertEqual(sala_b["positive_adjudicable"], 2)
        self.assertEqual(sala_b["tp"], 1)
        self.assertEqual(sala_b["fn"], 1)
        self.assertAlmostEqual(sala_b["recall"], 0.5)
        self.assertEqual(sala_b["false_alarms"], 0)
        self.assertEqual(sala_b["duplicates"], 1)
        self.assertEqual(sala_b["early"], 1)
        self.assertEqual(sala_b["unmatched_alerts"], 1)
        self.assertAlmostEqual(sala_b["observable_ratio"], 0.5)

        self.assertEqual(
            set(informe["by_session"]), {"sesion-a", "sesion-b"}
        )
        self.assertIn("profile_sha256", informe["hashes"])


class EvaluacionCasosLimiteTest(unittest.TestCase):
    def test_sin_positivos_recall_no_es_estimable(self):
        with tempfile.TemporaryDirectory() as carpeta:
            raiz = Path(carpeta)
            inventario = {
                "schema_version": 1,
                "sessions": [
                    {
                        "session_id": "s1",
                        "scene_id": "sala",
                        "programmed_ns": 3_600_000_000_000,
                        "observable_ns": 3_600_000_000_000,
                    }
                ],
            }
            anotaciones = {
                "schema_version": 1,
                "episodes": [
                    {
                        "episode_id": "negativo",
                        "session_id": "s1",
                        "label": "negative",
                        "start_ns": 0,
                        "end_ns": 600_000_000_000,
                        "complete": True,
                    }
                ],
            }
            avisos = {"schema_version": 1, "alerts": []}
            _escribir_json(raiz / "inventario.json", inventario)
            _escribir_json(raiz / "anotaciones.json", anotaciones)
            _escribir_json(raiz / "avisos.json", avisos)

            informe = evaluate_files(
                raiz / "inventario.json",
                raiz / "anotaciones.json",
                raiz / "avisos.json",
            )

        self.assertIsNone(informe["overall"]["recall"])
        self.assertEqual(informe["overall"]["positive_adjudicable"], 0)
        self.assertEqual(informe["overall"]["false_alarms"], 0)

    def test_dos_avisos_en_hora_negativa_cuentan_dos_falsas_alarmas(self):
        with tempfile.TemporaryDirectory() as carpeta:
            raiz = Path(carpeta)
            inventario = {
                "schema_version": 1,
                "sessions": [
                    {
                        "session_id": "s1",
                        "scene_id": "sala",
                        "programmed_ns": 3_600_000_000_000,
                        "observable_ns": 3_600_000_000_000,
                    }
                ],
            }
            anotaciones = {
                "schema_version": 1,
                "episodes": [
                    {
                        "episode_id": "negativo",
                        "session_id": "s1",
                        "label": "negative",
                        "start_ns": 0,
                        "end_ns": 3_600_000_000_000,
                        "complete": True,
                    }
                ],
            }
            avisos = {
                "schema_version": 1,
                "alerts": [
                    {
                        "session_id": "s1",
                        "episode_id": "negativo",
                        "event_ns": 100_000_000_000,
                    },
                    {
                        "session_id": "s1",
                        "episode_id": "negativo",
                        "event_ns": 200_000_000_000,
                    },
                ],
            }
            _escribir_json(raiz / "inventario.json", inventario)
            _escribir_json(raiz / "anotaciones.json", anotaciones)
            _escribir_json(raiz / "avisos.json", avisos)

            informe = evaluate_files(
                raiz / "inventario.json",
                raiz / "anotaciones.json",
                raiz / "avisos.json",
            )

        self.assertEqual(informe["overall"]["false_alarms"], 2)
        self.assertAlmostEqual(
            informe["overall"]["false_alarms_per_hour"], 2.0
        )
        self.assertEqual(informe["overall"]["duplicates"], 1)

    def test_episode_id_fuera_no_salta_la_comprobacion_temporal(self):
        with tempfile.TemporaryDirectory() as carpeta:
            raiz = Path(carpeta)
            inventario = {
                "schema_version": 1,
                "sessions": [
                    {
                        "session_id": "s1",
                        "scene_id": "sala",
                        "programmed_ns": 3_600_000_000_000,
                        "observable_ns": 3_600_000_000_000,
                    }
                ],
            }
            anotaciones = {
                "schema_version": 1,
                "episodes": [
                    {
                        "episode_id": "positivo-a",
                        "session_id": "s1",
                        "label": "positive",
                        "start_ns": 0,
                        "end_ns": 180_000_000_000,
                        "complete": True,
                    },
                    {
                        "episode_id": "negativo-b",
                        "session_id": "s1",
                        "label": "negative",
                        "start_ns": 200_000_000_000,
                        "end_ns": 3_600_000_000_000,
                        "complete": True,
                    },
                ],
            }
            aviso_sin_id = {
                "session_id": "s1",
                "event_ns": 250_000_000_000,
            }
            aviso_con_id = {
                "session_id": "s1",
                "episode_id": "positivo-a",
                "event_ns": 250_000_000_000,
            }
            _escribir_json(raiz / "inventario.json", inventario)
            _escribir_json(raiz / "anotaciones.json", anotaciones)
            _escribir_json(
                raiz / "avisos_sin_id.json",
                {"schema_version": 1, "alerts": [aviso_sin_id]},
            )
            _escribir_json(
                raiz / "avisos_con_id.json",
                {"schema_version": 1, "alerts": [aviso_con_id]},
            )

            sin_id = evaluate_files(
                raiz / "inventario.json",
                raiz / "anotaciones.json",
                raiz / "avisos_sin_id.json",
            )
            con_id = evaluate_files(
                raiz / "inventario.json",
                raiz / "anotaciones.json",
                raiz / "avisos_con_id.json",
            )

        self.assertEqual(con_id["overall"], sin_id["overall"])
        self.assertEqual(con_id["by_scene"], sin_id["by_scene"])
        self.assertEqual(con_id["by_session"], sin_id["by_session"])
        self.assertEqual(con_id["overall"]["false_alarms"], 1)
        self.assertEqual(con_id["overall"]["late"], 0)

    def test_positivo_censurado_deja_denominador_vacio(self):
        with tempfile.TemporaryDirectory() as carpeta:
            raiz = Path(carpeta)
            inventario = {
                "schema_version": 1,
                "sessions": [
                    {
                        "session_id": "s1",
                        "scene_id": "sala",
                        "programmed_ns": 3_600_000_000_000,
                        "observable_ns": 3_600_000_000_000,
                    }
                ],
            }
            anotaciones = {
                "schema_version": 1,
                "episodes": [
                    {
                        "episode_id": "censurado",
                        "session_id": "s1",
                        "label": "positive",
                        "start_ns": 0,
                        "end_ns": 50_000_000_000,
                        "complete": True,
                    }
                ],
            }
            avisos = {"schema_version": 1, "alerts": []}
            _escribir_json(raiz / "inventario.json", inventario)
            _escribir_json(raiz / "anotaciones.json", anotaciones)
            _escribir_json(raiz / "avisos.json", avisos)

            informe = evaluate_files(
                raiz / "inventario.json",
                raiz / "anotaciones.json",
                raiz / "avisos.json",
            )

        self.assertIsNone(informe["overall"]["recall"])
        self.assertEqual(informe["overall"]["positive_total"], 1)
        self.assertEqual(informe["overall"]["positive_adjudicable"], 0)
        self.assertEqual(informe["overall"]["positive_not_adjudicable"], 1)

    def test_emparejamiento_por_tiempo_sin_episode_id(self):
        with tempfile.TemporaryDirectory() as carpeta:
            raiz = Path(carpeta)
            inventario = {
                "schema_version": 1,
                "sessions": [
                    {
                        "session_id": "s1",
                        "scene_id": "sala",
                        "programmed_ns": 3_600_000_000_000,
                        "observable_ns": 3_600_000_000_000,
                    }
                ],
            }
            anotaciones = {
                "schema_version": 1,
                "episodes": [
                    {
                        "episode_id": "positivo",
                        "session_id": "s1",
                        "label": "positive",
                        "start_ns": 0,
                        "end_ns": 180_000_000_000,
                        "complete": True,
                    }
                ],
            }
            avisos = {
                "schema_version": 1,
                "alerts": [
                    {"session_id": "s1", "event_ns": 125_000_000_000}
                ],
            }
            _escribir_json(raiz / "inventario.json", inventario)
            _escribir_json(raiz / "anotaciones.json", anotaciones)
            _escribir_json(raiz / "avisos.json", avisos)

            informe = evaluate_files(
                raiz / "inventario.json",
                raiz / "anotaciones.json",
                raiz / "avisos.json",
            )

        self.assertEqual(informe["overall"]["tp"], 1)
        self.assertEqual(informe["overall"]["fn"], 0)
        self.assertEqual(informe["overall"]["recall"], 1.0)

    def test_aviso_tardio_cuenta_como_fn_y_tardio(self):
        with tempfile.TemporaryDirectory() as carpeta:
            raiz = Path(carpeta)
            inventario = {
                "schema_version": 1,
                "sessions": [
                    {
                        "session_id": "s1",
                        "scene_id": "sala",
                        "programmed_ns": 3_600_000_000_000,
                        "observable_ns": 3_600_000_000_000,
                    }
                ],
            }
            anotaciones = {
                "schema_version": 1,
                "episodes": [
                    {
                        "episode_id": "positivo",
                        "session_id": "s1",
                        "label": "positive",
                        "start_ns": 0,
                        "end_ns": 180_000_000_000,
                        "complete": True,
                    }
                ],
            }
            avisos = {
                "schema_version": 1,
                "alerts": [
                    {
                        "session_id": "s1",
                        "episode_id": "positivo",
                        "event_ns": 131_000_000_000,
                    }
                ],
            }
            _escribir_json(raiz / "inventario.json", inventario)
            _escribir_json(raiz / "anotaciones.json", anotaciones)
            _escribir_json(raiz / "avisos.json", avisos)

            informe = evaluate_files(
                raiz / "inventario.json",
                raiz / "anotaciones.json",
                raiz / "avisos.json",
            )

        self.assertEqual(informe["overall"]["tp"], 0)
        self.assertEqual(informe["overall"]["fn"], 1)
        self.assertEqual(informe["overall"]["late"], 1)
        self.assertEqual(informe["overall"]["recall"], 0.0)


class MetadatosDeSesionTest(unittest.TestCase):
    """El registro de `camera` declara la base temporal de una sola sesión."""

    def _documentos(self, raiz: Path, avisos: dict) -> None:
        inventario = {
            "schema_version": 1,
            "sessions": [
                {
                    "session_id": "s1",
                    "scene_id": "sala",
                    "programmed_ns": 3_600_000_000_000,
                    "observable_ns": 3_600_000_000_000,
                }
            ],
        }
        anotaciones = {
            "schema_version": 1,
            "episodes": [
                {
                    "episode_id": "positivo",
                    "session_id": "s1",
                    "label": "positive",
                    "start_ns": 0,
                    "end_ns": 180_000_000_000,
                    "complete": True,
                }
            ],
        }
        _escribir_json(raiz / "inventario.json", inventario)
        _escribir_json(raiz / "anotaciones.json", anotaciones)
        _escribir_json(raiz / "avisos.json", avisos)

    def test_aviso_con_base_de_sesion_conserva_la_evaluacion(self):
        with tempfile.TemporaryDirectory() as carpeta:
            raiz = Path(carpeta)
            self._documentos(
                raiz,
                {
                    "schema_version": 1,
                    "session_id": "s1",
                    "time_base": "session_relative",
                    "session_start_ns": 5_000_000_000,
                    "session_start_utc": "2026-12-09T10:00:00+00:00",
                    "alerts": [
                        {
                            "alert_id": "s1-aviso-001",
                            "session_id": "s1",
                            "event_ns": 125_000_000_000,
                        }
                    ],
                },
            )
            informe = evaluate_files(
                raiz / "inventario.json",
                raiz / "anotaciones.json",
                raiz / "avisos.json",
            )

        self.assertEqual(informe["overall"]["tp"], 1)
        self.assertEqual(informe["overall"]["recall"], 1.0)

    def test_base_temporal_desconocida_falla(self):
        with tempfile.TemporaryDirectory() as carpeta:
            raiz = Path(carpeta)
            self._documentos(
                raiz,
                {
                    "schema_version": 1,
                    "time_base": "wall_clock",
                    "alerts": [],
                },
            )
            with self.assertRaises(EvaluationError) as error:
                evaluate_files(
                    raiz / "inventario.json",
                    raiz / "anotaciones.json",
                    raiz / "avisos.json",
                )

        self.assertIn("time_base", str(error.exception))

    def test_aviso_de_otra_sesion_en_el_mismo_fichero_falla(self):
        with tempfile.TemporaryDirectory() as carpeta:
            raiz = Path(carpeta)
            self._documentos(
                raiz,
                {
                    "schema_version": 1,
                    "session_id": "s1",
                    "alerts": [
                        {"session_id": "s1", "event_ns": 125_000_000_000}
                    ],
                },
            )
            avisos = json.loads((raiz / "avisos.json").read_text(encoding="utf-8"))
            avisos["session_id"] = "s2"
            _escribir_json(raiz / "avisos.json", avisos)
            with self.assertRaises(EvaluationError) as error:
                evaluate_files(
                    raiz / "inventario.json",
                    raiz / "anotaciones.json",
                    raiz / "avisos.json",
                )

        self.assertIn("sesión", str(error.exception))


if __name__ == "__main__":
    unittest.main()
