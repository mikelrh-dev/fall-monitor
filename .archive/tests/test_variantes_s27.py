"""S27: generation invariants for the variants replay (experiments/s27)."""

import unittest

from experiments.s25_motor.trazar_cache_tracks import configuracion_con_overlay
from experiments.s27.variantes_s27 import (
    ETIQUETAS_COMBINACIONES,
    ETIQUETAS_ESPERADAS,
    generar_configuraciones_combinaciones,
    generar_configuraciones_variantes,
)


class TestVariantesS27(unittest.TestCase):
    def test_ancla_primero_y_conteo(self):
        configuraciones = generar_configuraciones_variantes()
        self.assertEqual(configuraciones[0]["overlay"], {})
        self.assertEqual(len(configuraciones), 11)
        self.assertEqual(
            {c["etiqueta"] for c in configuraciones}, set(ETIQUETAS_ESPERADAS)
        )

    def test_ids_unicos_y_overlays_validos(self):
        configuraciones = generar_configuraciones_variantes()
        ids = [c["config_id"] for c in configuraciones]
        self.assertEqual(len(ids), len(set(ids)))
        # Every overlay must validate against the real visor (C2) settings.
        for configuracion in configuraciones:
            configuracion_con_overlay(configuracion["overlay"])

    def test_combinaciones_ancla_y_unicas(self):
        combinaciones = generar_configuraciones_combinaciones()
        self.assertEqual(combinaciones[0]["overlay"], {})
        self.assertEqual(len(combinaciones), 9)
        self.assertEqual(
            {c["etiqueta"] for c in combinaciones},
            set(ETIQUETAS_COMBINACIONES),
        )
        ids = [c["config_id"] for c in combinaciones]
        self.assertEqual(len(ids), len(set(ids)))
        for configuracion in combinaciones:
            configuracion_con_overlay(configuracion["overlay"])


if __name__ == "__main__":
    unittest.main()
