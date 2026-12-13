import io
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

RAIZ_ENTREGA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_ENTREGA / "src"))
sys.path.insert(0, str(RAIZ_ENTREGA / "scripts"))

import probar_camara


class InstanteEventoTest(unittest.TestCase):
    def test_usa_el_instante_de_captura_del_lector(self):
        lector = SimpleNamespace(instante_ns=123_456_789)
        self.assertEqual(probar_camara._instante_evento(lector), 123_456_789)

    def test_sin_instante_cae_al_reloj_de_proceso(self):
        lector = SimpleNamespace(instante_ns=None)
        antes = time.monotonic_ns()
        valor = probar_camara._instante_evento(lector)
        despues = time.monotonic_ns()
        self.assertGreaterEqual(valor, antes)
        self.assertLessEqual(valor, despues)


class MainCamaraFalsaTest(unittest.TestCase):
    def test_main_usa_instante_de_captura_y_resumenifica_descartados(self):
        import numpy as np

        from fallmonitor.contracts import State

        frame = np.zeros((8, 8, 3), dtype="uint8")
        instante_captura = 123_456_789_000
        eventos = []

        observacion = SimpleNamespace(state=State.CLEAR_UPRIGHT, reason=None)
        actualizacion = SimpleNamespace(alert=None, status=SimpleNamespace(value="IDLE"))
        resultado = SimpleNamespace(
            detecciones=(), observacion=observacion, actualizacion=actualizacion
        )

        class ProcesadorFalso:
            def __init__(self, *args, **kwargs):
                pass

            def procesar(self, imagen, frame_id, event_ns):
                eventos.append(event_ns)
                return resultado

        class MotorFalso:
            def update(self, detecciones, event_ns, session_id):
                return SimpleNamespace(tracks=[])

        class LectorFalso:
            def __init__(self, abrir, **_kwargs):
                self._secuencia = 0

            @property
            def secuencia(self):
                return self._secuencia

            @property
            def instante_ns(self):
                return instante_captura

            @property
            def descartados(self):
                return 3

            def esperar_frame(self, timeout_s=8.0):
                self._secuencia = 1
                return frame

            def nueva(self, secuencia_vista):
                if secuencia_vista >= 3:
                    raise KeyboardInterrupt
                self._secuencia = secuencia_vista + 1
                return frame, self._secuencia

            def close(self):
                pass

        salida = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            pesos = Path(tmp) / "dummy.pt"
            pesos.write_bytes(b"dummy")
            with mock.patch.object(
                probar_camara, "LectorSinBuffer", LectorFalso
            ), mock.patch.object(
                probar_camara, "Procesador", ProcesadorFalso
            ), mock.patch.object(
                probar_camara,
                "crear_motor_prueba",
                lambda: MotorFalso(),
            ), mock.patch.object(
                probar_camara,
                "crear_permanencia_multi",
                lambda args, bilateral_sombra=False: SimpleNamespace(
                    actualizar=lambda *a, **k: {}
                ),
            ), mock.patch("fallmonitor.pose.PoseAdapter") as pose:
                pose.from_weights.return_value = object()
                with redirect_stdout(salida):
                    codigo = probar_camara.main(
                        [
                            "--pesos",
                            str(pesos),
                            "--sin-ventana",
                            "--fps-objetivo",
                            "0",
                        ]
                    )
        self.assertEqual(codigo, 0)
        self.assertEqual(eventos, [instante_captura, instante_captura])
        texto = salida.getvalue()
        self.assertIn("Prueba terminada", texto)
        self.assertIn("3 fotograma(s) descartados", texto)


if __name__ == "__main__":
    unittest.main()
