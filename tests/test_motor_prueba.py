import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from motor_prueba import crear_motor_prueba


class SharedViewerEngineTest(unittest.TestCase):
    def test_factory_loads_the_selected_multi_track_configuration(self):
        first = crear_motor_prueba()
        second = crear_motor_prueba()

        self.assertIsNot(first, second)
        self.assertEqual(first._settings, second._settings)
        self.assertTrue(first._settings.tracking.multi_track_enabled)
        self.assertEqual(first._settings.tracking.multi_track_min_hits, 2)


if __name__ == "__main__":
    unittest.main()
