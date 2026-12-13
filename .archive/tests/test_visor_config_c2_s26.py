"""S26 Wave 4 (T49): C2 adopted ONLY in the experimental visor config.

C2 = posture.lying_trunk_min_deg 25, posture.lying_bbox_aspect_min 0.8,
fall.min_motion_window_ns 100_000_000 in configs/visor_prueba.json.
The BASE snapshot (configs/visor_base_definitivo.json) and the production
dataclass defaults (ShadowRuleSettings()) must stay untouched. Every player
mode (web cached, web inference, camera) must resolve the motor solely via
scripts/motor_prueba.crear_motor_prueba() -> CONFIG_PATH.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from fallmonitor.reglas.configuracion import (  # noqa: E402
    ShadowRuleSettings,
    load_shadow_rule_settings,
)

import motor_prueba  # noqa: E402

VISOR_PATH = ROOT / "configs" / "visor_prueba.json"
SNAPSHOT_PATH = ROOT / "configs" / "visor_base_definitivo.json"
PROBAR_WEB_PATH = ROOT / "scripts" / "probar_web.py"
PROBAR_CAMARA_PATH = ROOT / "scripts" / "probar_camara.py"


class VisorC2Test(unittest.TestCase):
    def test_visor_prueba_adopta_los_tres_valores_c2(self):
        settings = load_shadow_rule_settings(VISOR_PATH)

        self.assertEqual(settings.posture.lying_trunk_min_deg, 25.0)
        self.assertEqual(settings.posture.lying_bbox_aspect_min, 0.8)
        self.assertEqual(settings.fall.min_motion_window_ns, 100_000_000)


    def test_solo_difieren_los_tres_campos_c2(self):
        # Full-field diff visor vs snapshot: exactly the 3 C2 fields may differ.
        from dataclasses import asdict

        def flat(d, prefix=""):
            out = {}
            for key, value in d.items():
                path = f"{prefix}.{key}" if prefix else key
                if isinstance(value, dict):
                    out.update(flat(value, path))
                else:
                    out[path] = value
            return out

        visor = flat(asdict(load_shadow_rule_settings(VISOR_PATH)))
        snapshot = flat(asdict(load_shadow_rule_settings(SNAPSHOT_PATH)))
        self.assertEqual(set(visor), set(snapshot))
        diff = {k: (snapshot[k], visor[k]) for k in visor if visor[k] != snapshot[k]}
        self.assertEqual(
            diff,
            {
                "fall.min_motion_window_ns": (200_000_000, 100_000_000),
                "posture.lying_bbox_aspect_min": (0.4, 0.8),
                "posture.lying_trunk_min_deg": (35.0, 25.0),
            },
        )


class SnapshotBaseIntactoTest(unittest.TestCase):
    def test_snapshot_conserva_base_y_ventana_por_defecto(self):
        settings = load_shadow_rule_settings(SNAPSHOT_PATH)

        self.assertEqual(settings.posture.lying_trunk_min_deg, 35.0)
        self.assertEqual(settings.posture.lying_bbox_aspect_min, 0.4)
        # The snapshot fall section does not pin min_motion_window_ns, so
        # the loaded value is the dataclass default (200 ms).
        self.assertEqual(settings.fall.min_motion_window_ns, 200_000_000)


class DefaultsProduccionIntactosTest(unittest.TestCase):
    def test_defaults_de_shadow_rule_settings_sin_cambios(self):
        # Verified against src/fallmonitor/reglas/configuracion.py:
        # PostureRuleSettings.lying_trunk_min_deg = 65.0,
        # PostureRuleSettings.lying_bbox_aspect_min = 1.0,
        # FallRuleSettings.min_motion_window_ns = 200_000_000.
        defaults = ShadowRuleSettings()

        self.assertEqual(defaults.posture.lying_trunk_min_deg, 65.0)
        self.assertEqual(defaults.posture.lying_bbox_aspect_min, 1.0)
        self.assertEqual(defaults.fall.min_motion_window_ns, 200_000_000)


class MotorPruebaConsistenteTest(unittest.TestCase):
    def test_crear_motor_prueba_carga_el_visor_con_c2(self):
        # ShadowRuleEngine exposes no public settings accessor, so the
        # consistency check reads the private _settings (set to the loaded
        # settings verbatim when no confidence_threshold override is given).
        motor = motor_prueba.crear_motor_prueba()
        esperado = load_shadow_rule_settings(VISOR_PATH)

        self.assertEqual(motor._settings, esperado)
        self.assertEqual(motor._settings.posture.lying_trunk_min_deg, 25.0)
        self.assertEqual(motor._settings.posture.lying_bbox_aspect_min, 0.8)
        self.assertEqual(
            motor._settings.fall.min_motion_window_ns, 100_000_000
        )

    def test_config_path_apunta_a_visor_prueba(self):
        self.assertEqual(motor_prueba.CONFIG_PATH.name, "visor_prueba.json")
        self.assertEqual(
            motor_prueba.CONFIG_PATH.resolve(), VISOR_PATH.resolve()
        )


class CuatroModosMismoMotorTest(unittest.TestCase):
    def test_probar_web_y_camara_usando_solo_crear_motor_prueba(self):
        fuente_web = PROBAR_WEB_PATH.read_text(encoding="utf-8")
        fuente_camara = PROBAR_CAMARA_PATH.read_text(encoding="utf-8")

        for nombre, fuente in (
            ("probar_web.py", fuente_web),
            ("probar_camara.py", fuente_camara),
        ):
            with self.subTest(modo=nombre):
                self.assertIn("crear_motor_prueba()", fuente)
                # No mode may load settings from another path on its own;
                # the single loader lives in motor_prueba.py.
                self.assertNotIn("load_shadow_rule_settings", fuente)
                self.assertNotIn("visor_base_definitivo", fuente)
                self.assertNotIn("visor_prueba.json", fuente)

        # Web constructs the motor in both its paths: cached playback and
        # real inference. Camera constructs it once.
        self.assertGreaterEqual(fuente_web.count("crear_motor_prueba()"), 2)
        self.assertGreaterEqual(
            fuente_camara.count("crear_motor_prueba()"), 1
        )


if __name__ == "__main__":
    unittest.main()
