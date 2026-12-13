import sys
import threading
import time
import unittest
from pathlib import Path

RAIZ_ENTREGA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_ENTREGA / "src"))
sys.path.insert(0, str(RAIZ_ENTREGA / "scripts"))

import visor_comun


class CapturaFalsa:
    """Cámara de prueba: entrega la lista y después falla como una real."""

    def __init__(self, frames):
        self._frames = list(frames)
        self.llamadas_set = []
        self._props = {}
        self.released = False

    def isOpened(self):
        return True

    def set(self, propiedad, valor):
        self.llamadas_set.append((propiedad, valor))
        self._props[propiedad] = valor
        return True

    def get(self, propiedad):
        return self._props.get(propiedad, 0.0)

    def read(self):
        if self._frames:
            return True, self._frames.pop(0)
        time.sleep(0.01)
        return False, None

    def release(self):
        self.released = True


class LectorSinBufferInstanteTest(unittest.TestCase):
    def test_nueva_expone_el_instante_de_captura_sin_cambiar_su_api(self):
        captura = CapturaFalsa(["frame"])
        lector = visor_comun.LectorSinBuffer(lambda: captura)
        try:
            self.assertEqual(lector.esperar_frame(1.0), "frame")
            # Antes de nueva() nadie ha consumido el fotograma: sin instante.
            self.assertIsNone(lector.instante_ns)
            antes = time.monotonic_ns()
            frame, secuencia = lector.nueva(0)
            despues = time.monotonic_ns()
            self.assertEqual((frame, secuencia), ("frame", 1))
            self.assertIsNotNone(lector.instante_ns)
            self.assertGreaterEqual(lector.instante_ns, antes - 1_000_000_000)
            self.assertLessEqual(lector.instante_ns, despues)
            # La API de retorno no cambia: repetir la secuencia vista da None.
            self.assertEqual(lector.nueva(secuencia), (None, secuencia))
        finally:
            lector.close()

    def test_instante_crece_con_cada_fotograma_entregado(self):
        class CapturaPorPasos:
            """Entrega el 2º fotograma solo cuando la prueba lo libera."""

            def __init__(self):
                self._paso = 0
                self.liberar_segundo = threading.Event()

            def isOpened(self):
                return True

            def set(self, propiedad, valor):
                return True

            def read(self):
                if self._paso == 0:
                    self._paso = 1
                    return True, 1
                if self._paso == 1 and self.liberar_segundo.wait(0.05):
                    self._paso = 2
                    return True, 2
                time.sleep(0.01)
                return False, None

            def release(self):
                pass

        captura = CapturaPorPasos()
        lector = visor_comun.LectorSinBuffer(lambda: captura)
        try:
            self.assertEqual(lector.esperar_frame(1.0), 1)
            frame, secuencia = lector.nueva(0)
            self.assertEqual((frame, secuencia), (1, 1))
            primero = lector.instante_ns
            self.assertIsNotNone(primero)
            # El reloj monotónico de Windows puede ir en ticks de ~1 ms:
            # dar tiempo a que el segundo sello sea estrictamente mayor.
            time.sleep(0.02)
            captura.liberar_segundo.set()
            limite = time.monotonic() + 2.0
            while lector.secuencia < 2 and time.monotonic() < limite:
                time.sleep(0.005)
            frame2, secuencia2 = lector.nueva(secuencia)
            self.assertEqual((frame2, secuencia2), (2, 2))
            self.assertGreater(lector.instante_ns, primero)
            self.assertEqual(lector.descartados, 0)
        finally:
            captura.liberar_segundo.set()
            lector.close()

    def test_descartados_cuenta_los_sobrescritos_antes_de_consumir(self):
        captura = CapturaFalsa([1, 2, 3, 4, 5])
        lector = visor_comun.LectorSinBuffer(lambda: captura)
        try:
            self.assertIsNotNone(lector.esperar_frame(1.0))
            limite = time.monotonic() + 2.0
            while lector.secuencia < 5 and time.monotonic() < limite:
                time.sleep(0.005)
            self.assertEqual(lector.secuencia, 5)
            # 1..4 se sobrescribieron sin que nadie los pidiera con nueva().
            self.assertEqual(lector.descartados, 4)
            frame, secuencia = lector.nueva(0)
            self.assertEqual((frame, secuencia), (5, 5))
            self.assertEqual(lector.descartados, 4)
        finally:
            lector.close()

    def test_sin_sobrescritura_el_contador_queda_a_cero(self):
        captura = CapturaFalsa(["frame"])
        lector = visor_comun.LectorSinBuffer(lambda: captura)
        try:
            self.assertIsNotNone(lector.esperar_frame(1.0))
            frame, _secuencia = lector.nueva(0)
            self.assertEqual(frame, "frame")
            self.assertEqual(lector.descartados, 0)
        finally:
            lector.close()

    def test_solicita_formato_y_negociado_lo_refleja(self):
        import cv2

        captura = CapturaFalsa(["frame"])
        lector = visor_comun.LectorSinBuffer(
            lambda: captura,
            ancho_solicitado=1280,
            alto_solicitado=720,
            fps_solicitado=30.0,
        )
        try:
            self.assertIsNotNone(lector.esperar_frame(1.0))
            self.assertEqual(lector.negociado, (30.0, 1280, 720))
            self.assertIn(
                (cv2.CAP_PROP_FRAME_WIDTH, 1280), captura.llamadas_set)
        finally:
            lector.close()


class LectorEnColaTest(unittest.TestCase):
    """Entrega en orden los frames seleccionables (semantica de video)."""

    def test_siguiente_entrega_en_orden_sin_sobrescribir(self):
        captura = CapturaFalsa([1, 2, 3])
        lector = visor_comun.LectorEnCola(lambda: captura)
        try:
            self.assertEqual(lector.esperar_frame(1.0), 1)
            entregados = []
            for _ in range(3):
                frame, secuencia, instante = lector.siguiente()
                self.assertIsNotNone(instante)
                entregados.append((frame, secuencia))
            self.assertEqual(entregados, [(1, 1), (2, 2), (3, 3)])
            self.assertEqual(lector.descartados, 0)
        finally:
            lector.close()

    def test_desborde_descarta_los_viejos_y_los_cuenta(self):
        captura = CapturaFalsa(list(range(1, 11)))
        lector = visor_comun.LectorEnCola(lambda: captura, max_frames=5)
        try:
            limite = time.monotonic() + 2.0
            while lector.secuencia < 10 and time.monotonic() < limite:
                time.sleep(0.005)
            self.assertEqual(lector.secuencia, 10)
            frame, secuencia, _instante = lector.siguiente()
            self.assertEqual((frame, secuencia), (6, 6))  # 1..5 desbordaron
            self.assertEqual(lector.descartados, 5)
            self.assertEqual(lector.descartes_por_causa["desborde"], 5)
        finally:
            lector.close()

    def test_muestreo_previo_solo_encola_los_seleccionados(self):
        captura = CapturaFalsa(list(range(1, 7)))
        lector = visor_comun.LectorEnCola(
            lambda: captura, fps_objetivo=50.0)  # rejilla de 20 ms
        try:
            self.assertEqual(lector.esperar_frame(1.0), 1)
            limite = time.monotonic() + 2.0
            while lector.secuencia < 6 and time.monotonic() < limite:
                time.sleep(0.005)
            self.assertEqual(lector.secuencia, 6)
            frame, secuencia, _instante = lector.siguiente()
            self.assertEqual((frame, secuencia), (1, 1))
            self.assertEqual(lector.profundidad, 0)
            self.assertGreaterEqual(
                lector.descartes_por_causa["muestreo"], 3)
            self.assertEqual(
                lector.descartados,
                sum(lector.descartes_por_causa.values()),
            )
        finally:
            lector.close()

    def test_siguiente_descarta_por_edad_al_extraer(self):
        captura = CapturaFalsa([1, 2, 3])
        lector = visor_comun.LectorEnCola(
            lambda: captura, max_edad_ns=1)
        try:
            self.assertIsNotNone(lector.esperar_frame(1.0))
            time.sleep(0.03)
            frame, _secuencia, _instante = lector.siguiente()
            self.assertIsNone(frame)
            self.assertGreaterEqual(
                lector.descartes_por_causa["edad"], 1)
        finally:
            lector.close()


class RegistroMetricasTest(unittest.TestCase):
    def test_escribe_jsonl_al_cerrar(self):
        import json
        import tempfile

        with tempfile.TemporaryDirectory() as directorio:
            ruta = Path(directorio) / "metricas.jsonl"
            registro = visor_comun.RegistroMetricas(ruta)
            self.assertTrue(registro.activo)
            registro.registrar({"modo": "camara-web", "event_ns": 5})
            registro.cerrar()
            filas = [
                json.loads(linea)
                for linea in ruta.read_text(encoding="utf-8").splitlines()
            ]
        self.assertEqual(filas, [{"modo": "camara-web", "event_ns": 5}])
        self.assertFalse(registro.activo)


if __name__ == "__main__":
    unittest.main()
