"""S28/F1a: generation invariants for the continuity overlay replay."""

import unittest

from experiments.s25_motor.trazar_cache_tracks import configuracion_con_overlay
from experiments.s28.variantes_continuidad_s28 import (
    ETIQUETAS_C8,
    ETIQUETAS_ESPERADAS,
    generar_configuraciones,
    generar_configuraciones_c8,
)


class TestVariantesContinuidadS28(unittest.TestCase):
    def test_anclas_primero_y_conteo(self):
        configuraciones = generar_configuraciones()
        self.assertEqual(configuraciones[0]["overlay"], {})
        self.assertEqual(configuraciones[0]["etiqueta"], "ancla_c2")
        self.assertEqual(configuraciones[1]["etiqueta"], "ref_c8")
        self.assertEqual(len(configuraciones), 8)
        self.assertEqual(
            {c["etiqueta"] for c in configuraciones}, set(ETIQUETAS_ESPERADAS)
        )

    def test_ids_unicos_y_overlays_validos(self):
        configuraciones = generar_configuraciones()
        ids = [c["config_id"] for c in configuraciones]
        self.assertEqual(len(ids), len(set(ids)))
        for configuracion in configuraciones:
            configuracion_con_overlay(configuracion["overlay"])

    def test_conjunto_c8_anclas_y_conteo(self):
        configuraciones = generar_configuraciones_c8()
        self.assertEqual(configuraciones[0]["overlay"], {})
        self.assertEqual(configuraciones[1]["etiqueta"], "ref_c8")
        self.assertEqual(len(configuraciones), 7)
        self.assertEqual(
            {c["etiqueta"] for c in configuraciones}, set(ETIQUETAS_C8)
        )
        ids = [c["config_id"] for c in configuraciones]
        self.assertEqual(len(ids), len(set(ids)))
        for configuracion in configuraciones:
            configuracion_con_overlay(configuracion["overlay"])


if __name__ == "__main__":
    unittest.main()
