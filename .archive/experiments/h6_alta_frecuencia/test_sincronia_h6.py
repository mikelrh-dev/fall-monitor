"""Tests TDD de la lógica de sincronía H6 (funciones puras sobre series).

Sin motor ni cachés: series sintéticas (ts_ns, postura). Ejecutar:
python -m unittest discover -s experiments/h6_alta_frecuencia -p "test_sincronia_h6.py" -v
"""

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from sincronia_h6 import (  # noqa: E402
    aceptada_por_estabilizada,
    recuperacion_erecta_sostenida,
)

MS = 1_000_000


def serie(*pasos):
    return [(ms * MS, p) for ms, p in pasos]


class PuertaEstabilizadaTest(unittest.TestCase):
    def test_acepta_si_estabilizada_lying_persistio_62_5ms(self):
        posturas = serie((0, "STANDING"), (100, "SITTING"), (200, "LYING"),
                         (250, "LYING"), (263, "LYING"), (300, "LYING"))
        aceptada, t = aceptada_por_estabilizada(posturas, 263 * MS)
        self.assertTrue(aceptada)
        self.assertEqual(t, 263 * MS)

    def test_retrasa_si_confirma_antes_de_que_estabilice(self):
        # Confirmación a los 30 ms de empezar el spell: debe retrasarse a >=62,5 ms.
        posturas = serie((0, "SITTING"), (200, "LYING"), (230, "LYING"),
                         (263, "LYING"), (300, "LYING"))
        aceptada, t = aceptada_por_estabilizada(posturas, 230 * MS)
        self.assertTrue(aceptada)
        self.assertGreaterEqual(t, 262 * MS)

    def test_no_acepta_si_nunca_estabiliza_lying(self):
        posturas = serie((0, "SITTING"), (200, "STANDING"), (500, "STANDING"),
                         (900, "SITTING"), (1500, "SITTING"))
        aceptada, t = aceptada_por_estabilizada(posturas, 230 * MS)
        self.assertFalse(aceptada)
        self.assertIsNone(t)

    def test_unknown_interrumpe_el_spell(self):
        posturas = serie((200, "LYING"), (240, "LYING"), (250, "UNKNOWN"),
                         (260, "LYING"), (300, "LYING"), (400, "LYING"))
        aceptada, t = aceptada_por_estabilizada(posturas, 300 * MS)
        self.assertTrue(aceptada)  # nuevo spell desde 260: 40 ms <62,5 a las 300...
        self.assertGreater(t, 300 * MS)  # ...acepta solo al persistir desde 260

    def test_hueco_largo_interrumpe_el_spell(self):
        posturas = serie((200, "LYING"), (240, "LYING"), (900, "LYING"), (1000, "LYING"))
        aceptada, t = aceptada_por_estabilizada(posturas, 920 * MS)
        self.assertTrue(aceptada)
        self.assertGreaterEqual(t, 962 * MS)


class RecuperacionSostenidaTest(unittest.TestCase):
    def test_recuperacion_erecta_sostenida_suprime(self):
        posturas = serie((0, "LYING"), (100, "SITTING"), (300, "STANDING"),
                         (500, "STANDING"), (700, "SITTING"), (900, "STANDING"))
        self.assertTrue(recuperacion_erecta_sostenida(posturas, 0))

    def test_oscilacion_no_es_recuperacion(self):
        # Erecta breve y vuelta a LYING: no sostenida.
        posturas = serie((0, "LYING"), (100, "SITTING"), (200, "LYING"),
                         (400, "LYING"), (800, "LYING"))
        self.assertFalse(recuperacion_erecta_sostenida(posturas, 0))

    def test_unknown_no_es_recuperacion(self):
        posturas = serie((0, "LYING"), (100, "UNKNOWN"), (300, "UNKNOWN"),
                         (500, "UNKNOWN"), (800, "UNKNOWN"))
        self.assertFalse(recuperacion_erecta_sostenida(posturas, 0))

    def test_sin_cobertura_no_acredita(self):
        # Erecta y fin de serie enseguida: censurada, no suprimir.
        posturas = serie((0, "LYING"), (100, "SITTING"), (200, "STANDING"))
        self.assertFalse(recuperacion_erecta_sostenida(posturas, 0))

    def test_recuperacion_tardia_no_suprime(self):
        posturas = serie((0, "LYING"), (600, "LYING"), (1200, "SITTING"),
                         (1500, "STANDING"), (1800, "STANDING"))
        self.assertFalse(recuperacion_erecta_sostenida(posturas, 0))


if __name__ == "__main__":
    unittest.main()
