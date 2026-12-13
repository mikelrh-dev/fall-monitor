"""Pruebas de la CLI de `fallmonitor` para la fase 1.

Comprueban `doctor` y `demo` sin cámara, sin pesos reales y sin backend de
visión, además de los códigos de salida y el rechazo de trazas inválidas.
"""

import contextlib
import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from fallmonitor.app import BenchReport
from fallmonitor.cli import EXIT_ERROR, EXIT_OK, main
from fallmonitor.contracts import State, read_trace
from fallmonitor.evaluation import evaluate_files
from fallmonitor.source import FrameStatus

RAIZ_PROYECTO = Path(__file__).resolve().parents[1]
CONFIGS = RAIZ_PROYECTO / "configs"
FIXTURES = RAIZ_PROYECTO / "tests" / "fixtures"

PERFIL_SINTETICO = CONFIGS / "demo_synthetic.json"
PERFIL_S1280 = CONFIGS / "s1280.json"
TRAZA = FIXTURES / "floor_120s.jsonl"


def ejecutar(argumentos):
    """Ejecuta la CLI capturando salida estándar y de error."""
    salida = io.StringIO()
    errores = io.StringIO()
    with contextlib.redirect_stdout(salida), contextlib.redirect_stderr(errores):
        codigo = main(argumentos)
    return codigo, salida.getvalue(), errores.getvalue()


class DoctorTest(unittest.TestCase):
    def test_doctor_perfil_sintetico(self):
        codigo, salida, _ = ejecutar(["doctor", "--profile", str(PERFIL_SINTETICO)])
        self.assertEqual(codigo, EXIT_OK)
        self.assertIn("demo-synthetic", salida)
        self.assertIn("Python", salida)

    def test_doctor_plantilla_s1280_sin_pesos_falla(self):
        codigo, _, errores = ejecutar(["doctor", "--profile", str(PERFIL_S1280)])
        self.assertEqual(codigo, EXIT_ERROR)
        self.assertIn("--weights", errores)

    def test_doctor_plantilla_con_pesos_incorrectos_falla(self):
        with tempfile.TemporaryDirectory() as carpeta:
            pesos = Path(carpeta) / "pesos.pt"
            pesos.write_bytes(b"no son los pesos declarados")
            codigo, _, errores = ejecutar(
                ["doctor", "--profile", str(PERFIL_S1280), "--weights", str(pesos)]
            )
        self.assertEqual(codigo, EXIT_ERROR)
        self.assertIn("SHA-256", errores)

    def test_doctor_plantilla_con_pesos_correctos_usa_el_fotograma_completo(self):
        with tempfile.TemporaryDirectory() as carpeta:
            pesos = Path(carpeta) / "pesos.pt"
            pesos.write_bytes(b"pesos")
            datos = json.loads(PERFIL_S1280.read_text(encoding="utf-8"))

            datos["weights"]["sha256"] = hashlib.sha256(pesos.read_bytes()).hexdigest()
            perfil = Path(carpeta) / "s1280.json"
            perfil.write_text(json.dumps(datos), encoding="utf-8")

            codigo, salida, _ = ejecutar(
                ["doctor", "--profile", str(perfil), "--weights", str(pesos)]
            )
        self.assertEqual(codigo, EXIT_OK)
        self.assertIn("fotograma completo", salida)
        self.assertIn("perfil completo para modo cámara", salida)

    def test_doctor_perfil_inexistente_falla(self):
        codigo, _, errores = ejecutar(
            ["doctor", "--profile", str(CONFIGS / "no-existe.json")]
        )
        self.assertEqual(codigo, EXIT_ERROR)
        self.assertIn("no-existe.json", errores)


class DemoTest(unittest.TestCase):
    def test_demo_lee_traza_sintetica(self):
        codigo, salida, _ = ejecutar(["demo", "--trace", str(TRAZA)])
        self.assertEqual(codigo, EXIT_OK)
        self.assertIn("1000", salida)
        self.assertIn("FLOOR", salida)
        # La traza no necesita pesos, cámara ni GPU.
        self.assertIn("sin cámara", salida)

    def test_demo_emite_un_unico_aviso_a_los_120_s_acreditados(self):
        codigo, salida, _ = ejecutar(["demo", "--trace", str(TRAZA)])
        self.assertEqual(codigo, EXIT_OK)
        self.assertIn("avisos: 1", salida)
        self.assertIn("Permanencia en suelo", salida)
        self.assertIn("tiempo máximo acreditado: 120.000 s", salida)
        # El aviso sale tras 120 s acreditados, medidos desde el primer FLOOR
        # de la traza (1 s), no desde el inicio del fichero.
        self.assertIn("a los 121.000 s", salida)
        self.assertNotIn("avisos: 2", salida)

    def test_demo_usa_la_temporizacion_del_perfil_indicado(self):
        codigo, salida, _ = ejecutar(
            ["demo", "--trace", str(TRAZA), "--profile", str(PERFIL_SINTETICO)]
        )
        self.assertEqual(codigo, EXIT_OK)
        self.assertIn("demo_synthetic.json", salida)
        self.assertIn("avisos: 1", salida)

    def test_demo_traza_inexistente_falla(self):
        codigo, _, errores = ejecutar(
            ["demo", "--trace", str(FIXTURES / "no-existe.jsonl")]
        )
        self.assertEqual(codigo, EXIT_ERROR)
        self.assertIn("no-existe.jsonl", errores)

    def test_demo_traza_con_estado_invalido_falla(self):
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "traza.jsonl"
            ruta.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {
                                "type": "header",
                                "schema_version": 1,
                                "session_id": "prueba",
                                "start_ns": 0,
                                "time_base": "synthetic",
                            }
                        ),
                        json.dumps(
                            {
                                "type": "observation",
                                "frame_id": 0,
                                "event_ns": 0,
                                "state": "TUMBADO",
                                "reason": None,
                            }
                        ),
                    ]
                ),
                encoding="utf-8",
            )
            codigo, _, errores = ejecutar(["demo", "--trace", str(ruta)])
        self.assertEqual(codigo, EXIT_ERROR)
        self.assertIn("TUMBADO", errores)

    def test_demo_traza_sin_cabecera_falla(self):
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "traza.jsonl"
            ruta.write_text(
                json.dumps(
                    {
                        "type": "observation",
                        "frame_id": 0,
                        "event_ns": 0,
                        "state": "FLOOR",
                        "reason": None,
                    }
                ),
                encoding="utf-8",
            )
            codigo, _, errores = ejecutar(["demo", "--trace", str(ruta)])
        self.assertEqual(codigo, EXIT_ERROR)
        self.assertIn("cabecera", errores)


class TrazaPositivaTest(unittest.TestCase):
    """La traza positiva debe cubrir 120 s de suelo continuo medidos con marcas."""

    def test_intervalo_de_suelo_cubre_120_s_segun_marcas(self):
        traza = read_trace(TRAZA)
        marcas_suelo = [
            observacion
            for observacion in traza.observations
            if observacion.state is State.FLOOR
        ]
        self.assertTrue(marcas_suelo, "la traza positiva no contiene FLOOR")

        primera, ultima = marcas_suelo[0], marcas_suelo[-1]
        intervalo_ns = ultima.event_ns - primera.event_ns
        self.assertGreaterEqual(
            intervalo_ns,
            120_000_000_000,
            "la traza positiva no cubre 120 s entre la primera y la ultima "
            f"observacion FLOOR: {intervalo_ns / 1e9:.3f} s",
        )

        # El episodio va precedido y seguido de otra postura: el intervalo
        # se mide entre marcas FLOOR, no con la duracion total de la traza.
        self.assertGreater(primera.event_ns, traza.header.start_ns)
        self.assertLess(ultima.event_ns, traza.observations[-1].event_ns)

        # Continuidad: entre la primera y la ultima marca no cambia el estado.
        entre_marcas = traza.observations[
            traza.observations.index(primera) : traza.observations.index(ultima) + 1
        ]
        self.assertTrue(
            all(observacion.state is State.FLOOR for observacion in entre_marcas),
            "hay una postura intermedia entre la primera y la ultima marca FLOOR",
        )


def perfil_con_pesos(carpeta: Path, sha256: str) -> Path:
    """Perfil mínimo con pesos; sirve para probar el orden de validación."""
    datos = {
        "schema_version": 1,
        "profile_id": "sala-prueba",
        "profile_kind": "template",
        "description": "perfil de prueba, sin datos de una sala real",
        "geometry": {
            "min_trunk_keypoint_conf": 0.5,
            "min_leg_keypoint_conf": 0.5,
            "box_aspect_min": 1.2,
            "trunk_angle_max_deg": 45.0,
            "min_leg_extension_deg": 160.0,
            "min_association_iou": 0.3,
        },
        "timing": {
            "persistence_s": 120.0,
            "rearm_s": 2.0,
            "max_gap_s": 0.2,
            "target_decisions_per_s": 8.0,
        },
        "weights": {
            "sha256": sha256,
            "imgsz": 1280,
            "conf": 0.25,
            "kconf": 0.5,
            "batch": 1,
            "inference_device": "cpu",
        },
    }
    ruta = carpeta / "perfil_con_pesos.json"
    ruta.write_text(json.dumps(datos), encoding="utf-8")
    return ruta


class CameraYBenchValidacionTest(unittest.TestCase):
    """Perfil y pesos se validan antes de construir el backend de cámara."""

    def test_camera_expone_shadow_rules_solo_con_opt_in(self):
        resumen = SimpleNamespace(
            frames_published=0,
            discarded_frames=0,
            read_failures=0,
            stale_frames=0,
        )
        pipeline = SimpleNamespace(
            telemetry=SimpleNamespace(summary=lambda: resumen)
        )

        with mock.patch(
            "fallmonitor.cli._perfil_y_pesos_verificados",
            return_value=(SimpleNamespace(profile_id="sala-prueba"), "a" * 64),
        ), mock.patch(
            "fallmonitor.cli._pipeline_de_camara", return_value=pipeline
        ) as crear_pipeline, mock.patch(
            "fallmonitor.cli.run_camera", return_value=0
        ):
            argumentos = [
                "camera",
                "--profile",
                str(PERFIL_SINTETICO),
                "--weights",
                "pesos.pt",
                "--device-index",
                "0",
            ]
            codigo, _, _ = ejecutar(argumentos)
            self.assertFalse(crear_pipeline.call_args.args[1].shadow_rules)

            codigo_con_sombra, _, _ = ejecutar(
                [*argumentos, "--shadow-rules"]
            )

        self.assertEqual(codigo, EXIT_OK)
        self.assertEqual(codigo_con_sombra, EXIT_OK)
        self.assertTrue(crear_pipeline.call_args.args[1].shadow_rules)

    def test_camera_muestra_aviso_aunque_no_cambie_la_postura(self):
        observacion = SimpleNamespace(
            state=State.FLOOR, reason=None, event_ns=1_000_000_000
        )
        aviso = SimpleNamespace(
            message="Permanencia en suelo",
            event_ns=121_000_000_000,
            episode_key="ep-1",
        )
        primera = SimpleNamespace(
            status=FrameStatus.OK,
            observation=observacion,
            timer=SimpleNamespace(alert=None),
        )
        segunda = SimpleNamespace(
            status=FrameStatus.OK,
            observation=observacion,
            timer=SimpleNamespace(alert=aviso),
        )
        resumen = SimpleNamespace(
            frames_published=2,
            discarded_frames=0,
            read_failures=0,
            stale_frames=0,
        )
        pipeline = SimpleNamespace(
            telemetry=SimpleNamespace(summary=lambda: resumen)
        )

        def run_falso(_pipeline, *, on_update=None, **_opciones):
            on_update(primera)
            on_update(segunda)
            return 2

        with mock.patch(
            "fallmonitor.cli._perfil_y_pesos_verificados",
            return_value=(SimpleNamespace(profile_id="sala-prueba"), "a" * 64),
        ), mock.patch(
            "fallmonitor.cli._pipeline_de_camara", return_value=pipeline
        ), mock.patch(
            "fallmonitor.cli.run_camera", side_effect=run_falso
        ):
            codigo, salida, _ = ejecutar(
                [
                    "camera",
                    "--profile",
                    str(PERFIL_SINTETICO),
                    "--weights",
                    "pesos.pt",
                    "--device-index",
                    "0",
                ]
            )

        self.assertEqual(codigo, EXIT_OK)
        # La postura no cambia entre las dos actualizaciones: se imprime una
        # sola vez. El aviso de la segunda sí debe verse, y una sola vez.
        self.assertEqual(salida.count("FLOOR"), 1)
        self.assertEqual(salida.count("AVISO"), 1)
        self.assertIn("Permanencia en suelo", salida)

    def test_camera_rechaza_perfil_sin_pesos_sin_abrir_camara(self):
        with tempfile.TemporaryDirectory() as carpeta:
            pesos = Path(carpeta) / "pesos.pt"
            pesos.write_bytes(b"pesos")
            with mock.patch("fallmonitor.cli.OpenCvBackend") as backend:
                codigo, _, errores = ejecutar(
                    [
                        "camera",
                        "--profile",
                        str(PERFIL_SINTETICO),
                        "--weights",
                        str(pesos),
                        "--device-index",
                        "0",
                    ]
                )
        self.assertEqual(codigo, EXIT_ERROR)
        self.assertIn("incompleto para cámara", errores)
        backend.assert_not_called()

    def test_camera_rechaza_hash_incorrecto_sin_abrir_camara(self):
        with tempfile.TemporaryDirectory() as carpeta:
            pesos = Path(carpeta) / "pesos.pt"
            pesos.write_bytes(b"no coinciden con el hash")
            perfil = perfil_con_pesos(Path(carpeta), "0" * 64)
            with mock.patch("fallmonitor.cli.OpenCvBackend") as backend:
                codigo, _, errores = ejecutar(
                    [
                        "camera",
                        "--profile",
                        str(perfil),
                        "--weights",
                        str(pesos),
                        "--device-index",
                        "0",
                    ]
                )
        self.assertEqual(codigo, EXIT_ERROR)
        self.assertIn("SHA-256", errores)
        backend.assert_not_called()

    def test_bench_rechaza_perfil_sin_pesos_sin_abrir_camara(self):
        with tempfile.TemporaryDirectory() as carpeta:
            pesos = Path(carpeta) / "pesos.pt"
            pesos.write_bytes(b"pesos")
            salida = Path(carpeta) / "informe.txt"
            with mock.patch("fallmonitor.cli.OpenCvBackend") as backend:
                codigo, _, errores = ejecutar(
                    [
                        "bench",
                        "--profile",
                        str(PERFIL_SINTETICO),
                        "--weights",
                        str(pesos),
                        "--device-index",
                        "0",
                        "--duration-s",
                        "1",
                        "--output",
                        str(salida),
                    ]
                )
        self.assertEqual(codigo, EXIT_ERROR)
        self.assertIn("incompleto para cámara", errores)
        self.assertFalse(salida.exists())
        backend.assert_not_called()

    def test_bench_no_sobrescribe_un_informe_existente(self):
        with tempfile.TemporaryDirectory() as carpeta:
            pesos = Path(carpeta) / "pesos.pt"
            pesos.write_bytes(b"pesos")
            sha = hashlib.sha256(pesos.read_bytes()).hexdigest()
            perfil = perfil_con_pesos(Path(carpeta), sha)
            salida = Path(carpeta) / "informe.txt"
            salida.write_text("informe previo", encoding="utf-8")
            with mock.patch("fallmonitor.cli.OpenCvBackend") as backend:
                codigo, _, errores = ejecutar(
                    [
                        "bench",
                        "--profile",
                        str(perfil),
                        "--weights",
                        str(pesos),
                        "--device-index",
                        "0",
                        "--duration-s",
                        "1",
                        "--output",
                        str(salida),
                    ]
                )
            self.assertEqual(salida.read_text(encoding="utf-8"), "informe previo")
        self.assertEqual(codigo, EXIT_ERROR)
        self.assertIn("no sobrescribe", errores)
        backend.assert_not_called()

    def test_camera_acepta_url_y_la_pasa_al_backend(self):
        with tempfile.TemporaryDirectory() as carpeta:
            pesos = Path(carpeta) / "pesos.pt"
            pesos.write_bytes(b"pesos")
            sha = hashlib.sha256(pesos.read_bytes()).hexdigest()
            perfil = perfil_con_pesos(Path(carpeta), sha)
            url = "http://192.168.1.139:8080/video"
            with mock.patch(
                "fallmonitor.cli.PoseAdapter.from_weights"
            ), mock.patch("fallmonitor.cli.OpenCvBackend") as backend, mock.patch(
                "fallmonitor.cli.run_camera", return_value=0
            ):
                codigo, salida, errores = ejecutar(
                    [
                        "camera",
                        "--profile",
                        str(perfil),
                        "--weights",
                        str(pesos),
                        "--camera-url",
                        url,
                    ]
                )

        self.assertEqual(codigo, EXIT_OK, errores)
        # Sin resolución de sala, el backend se abre sin exigir un tamaño fijo.
        backend.assert_called_once_with(url)
        self.assertIn("URL", salida)

    def test_camera_rechaza_indice_y_url_a_la_vez(self):
        codigo, _, errores = ejecutar(
            [
                "camera",
                "--profile",
                str(PERFIL_SINTETICO),
                "--weights",
                "pesos.pt",
                "--device-index",
                "0",
                "--camera-url",
                "http://192.168.1.139:8080/video",
            ]
        )
        self.assertEqual(codigo, EXIT_ERROR)
        self.assertIn("not allowed", errores)

    def test_camera_sin_argumentos_falla(self):
        codigo, _, _ = ejecutar(["camera"])
        self.assertEqual(codigo, EXIT_ERROR)

    def test_evaluate_escribe_informe_sin_camara(self):
        evaluacion = FIXTURES / "evaluacion"
        with tempfile.TemporaryDirectory() as carpeta:
            salida = Path(carpeta) / "informe.json"
            codigo, texto, errores = ejecutar(
                [
                    "evaluate",
                    "--inventory",
                    str(evaluacion / "inventario.json"),
                    "--annotations",
                    str(evaluacion / "anotaciones.json"),
                    "--events",
                    str(evaluacion / "avisos.json"),
                    "--output",
                    str(salida),
                ]
            )
            self.assertEqual(codigo, EXIT_OK, errores)
            informe = json.loads(salida.read_text(encoding="utf-8"))

        self.assertEqual(informe["evaluator"], "f5a")
        self.assertEqual(informe["overall"]["tp"], 2)
        self.assertEqual(informe["overall"]["fn"], 2)
        self.assertIn("recall: 0.500", texto)
        self.assertIn("sala-a", informe["by_scene"])
        self.assertIn("sala-b", informe["by_scene"])

    def test_evaluate_no_sobrescribe_informe(self):
        evaluacion = FIXTURES / "evaluacion"
        with tempfile.TemporaryDirectory() as carpeta:
            salida = Path(carpeta) / "informe.json"
            salida.write_text("no borrar", encoding="utf-8")
            codigo, _, errores = ejecutar(
                [
                    "evaluate",
                    "--inventory",
                    str(evaluacion / "inventario.json"),
                    "--annotations",
                    str(evaluacion / "anotaciones.json"),
                    "--events",
                    str(evaluacion / "avisos.json"),
                    "--output",
                    str(salida),
                ]
            )
            contenido = salida.read_text(encoding="utf-8")

        self.assertEqual(codigo, EXIT_ERROR)
        self.assertIn("no se sobrescribe", errores)
        self.assertEqual(contenido, "no borrar")


class RegistroDeAvisosTest(unittest.TestCase):
    """El registro de `camera` debe poder evaluarse sin retoques manuales."""

    def _actualizaciones(self):
        observacion = SimpleNamespace(
            state=State.FLOOR, reason=None, event_ns=5_000_000_000
        )
        aviso = SimpleNamespace(
            message="Permanencia en suelo",
            event_ns=126_000_000_000,
            episode_key="ep-1",
        )
        primera = SimpleNamespace(
            status=FrameStatus.OK,
            observation=observacion,
            timer=SimpleNamespace(alert=None),
        )
        segunda = SimpleNamespace(
            status=FrameStatus.OK,
            observation=observacion,
            timer=SimpleNamespace(alert=aviso),
        )
        resumen = SimpleNamespace(
            frames_published=2,
            discarded_frames=0,
            read_failures=0,
            stale_frames=0,
        )
        pipeline = SimpleNamespace(
            telemetry=SimpleNamespace(summary=lambda: resumen)
        )
        return primera, segunda, pipeline

    def test_camera_escribe_avisos_evaluables_con_base_de_sesion(self):
        primera, segunda, pipeline = self._actualizaciones()

        def run_falso(_pipeline, *, on_update=None, **_opciones):
            on_update(primera)
            on_update(segunda)
            return 2

        with tempfile.TemporaryDirectory() as carpeta:
            raiz = Path(carpeta)
            avisos = raiz / "avisos.json"
            (raiz / "inventario.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "sessions": [
                            {
                                "session_id": "sesion-a",
                                "scene_id": "sala",
                                "programmed_ns": 180_000_000_000,
                                "observable_ns": 180_000_000_000,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (raiz / "anotaciones.json").write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "episodes": [
                            {
                                "episode_id": "positivo",
                                "session_id": "sesion-a",
                                "label": "positive",
                                "start_ns": 0,
                                "end_ns": 180_000_000_000,
                                "complete": True,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            with mock.patch(
                "fallmonitor.cli._perfil_y_pesos_verificados",
                return_value=(
                    SimpleNamespace(profile_id="sala-prueba"),
                    "a" * 64,
                ),
            ), mock.patch(
                "fallmonitor.cli._pipeline_de_camara", return_value=pipeline
            ), mock.patch(
                "fallmonitor.cli.run_camera", side_effect=run_falso
            ):
                codigo, salida, errores = ejecutar(
                    [
                        "camera",
                        "--profile",
                        str(PERFIL_SINTETICO),
                        "--weights",
                        "pesos.pt",
                        "--device-index",
                        "0",
                        "--session-id",
                        "sesion-a",
                        "--events-out",
                        str(avisos),
                    ]
                )

            self.assertEqual(codigo, EXIT_OK, errores)
            documento = json.loads(avisos.read_text(encoding="utf-8"))
            informe = evaluate_files(
                raiz / "inventario.json", raiz / "anotaciones.json", avisos
            )

        self.assertEqual(documento["session_id"], "sesion-a")
        self.assertEqual(documento["time_base"], "session_relative")
        self.assertEqual(documento["session_start_ns"], 5_000_000_000)
        self.assertEqual(len(documento["alerts"]), 1)
        self.assertEqual(documento["alerts"][0]["event_ns"], 121_000_000_000)
        self.assertEqual(documento["alerts"][0]["session_id"], "sesion-a")
        self.assertIn("avisos", salida)
        self.assertEqual(informe["overall"]["tp"], 1)
        self.assertEqual(informe["overall"]["recall"], 1.0)

    def test_camera_no_sobrescribe_un_registro_de_avisos(self):
        primera, segunda, pipeline = self._actualizaciones()

        with tempfile.TemporaryDirectory() as carpeta:
            avisos = Path(carpeta) / "avisos.json"
            avisos.write_text("registro previo", encoding="utf-8")
            with mock.patch(
                "fallmonitor.cli._perfil_y_pesos_verificados"
            ) as validar, mock.patch(
                "fallmonitor.cli.run_camera"
            ) as ejecutar_camara:
                codigo, _, errores = ejecutar(
                    [
                        "camera",
                        "--profile",
                        str(PERFIL_SINTETICO),
                        "--weights",
                        "pesos.pt",
                        "--device-index",
                        "0",
                        "--events-out",
                        str(avisos),
                    ]
                )
            contenido = avisos.read_text(encoding="utf-8")

        self.assertEqual(codigo, EXIT_ERROR)
        self.assertIn("no sobrescribe", errores)
        validar.assert_not_called()
        ejecutar_camara.assert_not_called()
        self.assertEqual(contenido, "registro previo")


if __name__ == "__main__":
    unittest.main()
