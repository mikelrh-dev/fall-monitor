import contextlib
import io
import sys
import unittest
from pathlib import Path

RAIZ_ENTREGA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_ENTREGA / "scripts"))

import sondear_camara


class CapturaFalsa:
    """Camara de prueba: entrega los resultados de lectura en orden."""

    def __init__(self, resultados, abierta=True):
        self._resultados = list(resultados)
        self._abierta = abierta
        self.released = False

    def isOpened(self):
        return self._abierta

    def read(self):
        if self._resultados:
            return self._resultados.pop(0)
        return False, None

    def release(self):
        self.released = True


def fabrica(respuestas_por_indice, creadas):
    """Devuelve un abrir(indice) que registra cada captura creada."""

    def abrir(indice):
        creada = creadas.setdefault(indice, CapturaFalsa(respuestas_por_indice.get(indice, [])))
        return creada

    return abrir


class PrimerIndiceConFrameTest(unittest.TestCase):
    def test_devuelve_el_primer_indice_que_entrega_frame(self):
        creadas = {}
        abrir = fabrica(
            {0: [], 1: [(True, "frame")], 2: [(True, "frame")]}, creadas
        )
        self.assertEqual(sondear_camara.primer_indice_con_frame(abrir=abrir), 1)
        # No sigue abriendo indices una vez encontrado uno usable.
        self.assertNotIn(2, creadas)
        self.assertTrue(creadas[0].released)
        self.assertTrue(creadas[1].released)

    def test_el_indice_cero_es_un_resultado_valido(self):
        creadas = {}
        abrir = fabrica({0: [(True, "frame")]}, creadas)
        indice = sondear_camara.primer_indice_con_frame(abrir=abrir)
        self.assertEqual(indice, 0)
        self.assertIsNotNone(indice)

    def test_reintenta_lectura_antes_de_descartar_el_indice(self):
        creadas = {}
        abrir = fabrica({0: [(False, None), (True, "frame")]}, creadas)
        self.assertEqual(sondear_camara.primer_indice_con_frame(abrir=abrir), 0)

    def test_sin_frames_en_ningun_indice_devuelve_none(self):
        creadas = {}
        abrir = fabrica({}, creadas)
        self.assertIsNone(
            sondear_camara.primer_indice_con_frame(maximo=2, abrir=abrir)
        )
        self.assertEqual(sorted(creadas), [0, 1, 2])
        self.assertTrue(all(c.released for c in creadas.values()))


class MainSondearCamaraTest(unittest.TestCase):
    def test_main_imprime_solo_el_indice_encontrado(self):
        creadas = {}
        abrir = fabrica({1: [(True, "frame")]}, creadas)
        salida = io.StringIO()
        with contextlib.redirect_stdout(salida):
            codigo = sondear_camara.main([], abrir=abrir)
        self.assertEqual(codigo, 0)
        self.assertEqual(salida.getvalue(), "1\n")

    def test_main_sin_camara_sale_con_error_y_sin_salida(self):
        abrir = fabrica({}, {})
        salida, error = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(salida), contextlib.redirect_stderr(error):
            codigo = sondear_camara.main(["--maximo", "1"], abrir=abrir)
        self.assertEqual(codigo, 2)
        self.assertEqual(salida.getvalue(), "")
        self.assertIn("error", error.getvalue())


if __name__ == "__main__":
    unittest.main()
