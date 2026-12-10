import sys
import time
import unittest
from pathlib import Path

RAIZ_ENTREGA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_ENTREGA / "src"))
sys.path.insert(0, str(RAIZ_ENTREGA / "scripts"))

import probar_web


class CapturaFalsa:
    """Cámara de prueba: entrega la lista y después falla como una real."""

    def __init__(self, frames):
        self._frames = list(frames)
        self.llamadas_set = []
        self.released = False

    def isOpened(self):
        return True

    def set(self, propiedad, valor):
        self.llamadas_set.append((propiedad, valor))
        return True

    def read(self):
        if self._frames:
            return True, self._frames.pop(0)
        # Igual que una cámara sin fotogramas: no bloquea al lector.
        time.sleep(0.01)
        return False, None

    def release(self):
        self.released = True


class LectorSinBufferTest(unittest.TestCase):
    def test_solicita_un_solo_fotograma_en_buffer(self):
        captura = CapturaFalsa(["frame"])
        lector = probar_web.LectorSinBuffer(lambda: captura)
        try:
            self.assertEqual(lector.esperar_frame(1.0), "frame")
        finally:
            lector.close()

        self.assertIn(
            (probar_web.cv2.CAP_PROP_BUFFERSIZE, 1), captura.llamadas_set
        )
        self.assertTrue(captura.released)

    def test_conserva_el_ultimo_y_no_repite_el_mismo(self):
        captura = CapturaFalsa([1, 2, 3, 4, 5])
        lector = probar_web.LectorSinBuffer(lambda: captura)
        try:
            self.assertIsNotNone(lector.esperar_frame(1.0))
            limite = time.monotonic() + 2.0
            while lector.secuencia < 5 and time.monotonic() < limite:
                time.sleep(0.005)

            frame, secuencia = lector.nueva(0)
            self.assertEqual(frame, 5)
            self.assertEqual(secuencia, 5)
            # El mismo fotograma no se entrega dos veces: el visor espera
            # al siguiente en vez de gastar GPU repitiéndolo.
            self.assertEqual(lector.nueva(secuencia), (None, secuencia))
        finally:
            lector.close()


if __name__ == "__main__":
    unittest.main()
