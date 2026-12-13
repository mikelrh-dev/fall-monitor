"""S29/F2: generation invariants for the bounded combinations replay."""

import unittest

from experiments.s25_motor.trazar_cache_tracks import configuracion_con_overlay
from experiments.s29.combinaciones_s29 import (
    ETIQUETAS_ESPERADAS,
    generar_configuraciones,
)


class TestCombinacionesS29(unittest.TestCase):
    def test_anclas_y_conteo(self):
        configuraciones = generar_configuraciones()
        self.assertEqual(
            [c["etiqueta"] for c in configuraciones[:3]],
            ["ancla_c2", "ref_c8", "ref_c8gap"],
        )
        self.assertEqual(len(configuraciones), 7)
        self.assertEqual(
            {c["etiqueta"] for c in configuraciones}, set(ETIQUETAS_ESPERADAS)
        )

    def test_ids_unicos_overlays_validos_y_triple_completo(self):
        configuraciones = generar_configuraciones()
        ids = [c["config_id"] for c in configuraciones]
        self.assertEqual(len(ids), len(set(ids)))
        for configuracion in configuraciones:
            configuracion_con_overlay(configuracion["overlay"])
        triple = [c for c in configuraciones if c["etiqueta"] == "combo_triple"][0]
        self.assertEqual(triple["overlay"]["posture"]["lying_trunk_min_deg"], 20)
        self.assertEqual(triple["overlay"]["tracking"]["max_center_shift"], 2.0)
        self.assertEqual(triple["overlay"]["tracking"]["multi_track_min_hits"], 1)


if __name__ == "__main__":
    unittest.main()
