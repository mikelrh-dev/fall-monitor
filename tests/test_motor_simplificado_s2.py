"""S2 motor simplificado: gap unico de 750 ms en todas las politicas."""

import unittest
from dataclasses import replace
from pathlib import Path

from fallmonitor.reglas.configuracion import load_shadow_rule_settings

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "configs/candidata_h6_equilibrado_estatico_sentado_d005_agrupado_dedup_experimental.json"
S2 = ROOT / "configs/motor_simplificado_s2_experimental.json"
GAP = 750_000_000


class GapUnicoS2Test(unittest.TestCase):
    def test_s2_unifica_gaps_a_750ms(self):
        settings = load_shadow_rule_settings(S2)
        self.assertEqual(settings.tracking.max_gap_ns, GAP)
        self.assertEqual(settings.stabilization.max_gap_ns, GAP)
        self.assertEqual(settings.fall.max_gap_ns, GAP)
        self.assertEqual(settings.fall.pose_gap_tolerance_ns, GAP)
        self.assertEqual(settings.fall.candidate_unknown_tolerance_ns, GAP)

    def test_s2_solo_cambia_gaps_respecto_a_dedup(self):
        base = load_shadow_rule_settings(BASE)
        esperado = replace(
            base,
            fall=replace(
                base.fall,
                max_gap_ns=GAP,
                pose_gap_tolerance_ns=GAP,
                candidate_unknown_tolerance_ns=GAP,
            ),
        )
        self.assertEqual(load_shadow_rule_settings(S2), esperado)


if __name__ == "__main__":
    unittest.main()
