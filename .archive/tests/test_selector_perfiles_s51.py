"""S51/F1: selector opt-in de perfiles por allowlist (C2 por defecto).

Contratos:
- ``crear_motor_prueba()`` sin argumentos conserva exactamente los ajustes de
  ``configs/visor_prueba.json`` (perfil C2).
- Los nombres permitidos son ``c2``, ``c8``, ``c8gap``, ``shift20`` y
  ``trunk20``; un nombre desconocido falla con ``ValueError`` (sin fallback).
- ``shift20`` es ``c8gap`` con ``tracking.max_center_shift=2.0`` y nada más.
- El adaptador S37 acepta los mismos nombres y conserva los ya existentes.

Solo CPU: construye motores y runtimes, sin cargar ningún modelo.
"""

import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT / "src", ROOT / "scripts", ROOT / "experiments" / "s37"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from fallmonitor.reglas.configuracion import load_shadow_rule_settings  # noqa: E402

import adaptador_runtime_s37  # noqa: E402
import motor_prueba  # noqa: E402

VISOR = ROOT / "configs" / "visor_prueba.json"
C8 = ROOT / "configs" / "candidata_s27_c8_experimental.json"
C8GAP = ROOT / "configs" / "candidata_s28_c8gap_experimental.json"
TRUNK20 = ROOT / "configs" / "candidata_s29_c8gap_trunk20_experimental.json"
SHIFT20 = ROOT / "configs" / "candidata_s29_shift20_experimental.json"

NOMBRES_PERMITIDOS = {"c2", "c8", "c8gap", "shift20", "trunk20"}

# Campos que de verdad difieren de C2 en los JSON de c8 y c8gap (comprobados
# cargando los ficheros): el desempate lateral de LYING y la confirmación por
# secuencia de transición; c8gap añade además el hueco de caída de 750 ms.
CAMPOS_C8 = ("posture.lying_wins_side_conflict", "fall.transition_sequence_enabled")


def _json_de(ruta):
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


class SelectorMotorPruebaTest(unittest.TestCase):
    """Allowlist de ``scripts/motor_prueba.py`` y su default C2."""

    def test_allowlist_declara_los_perfiles_de_s51(self):
        self.assertLessEqual(NOMBRES_PERMITIDOS, set(motor_prueba.PERFILES))
        self.assertEqual(motor_prueba.PERFIL_POR_DEFECTO, "c2")

    def test_default_carga_exactamente_los_ajustes_del_visor(self):
        # ShadowRuleSettings es un dataclass congelado: la igualdad compara
        # todas las secciones y campos a la vez.
        motor = motor_prueba.crear_motor_prueba()

        self.assertEqual(motor._settings, load_shadow_rule_settings(VISOR))

    def test_perfil_c2_explicito_es_igual_al_default(self):
        self.assertEqual(
            motor_prueba.crear_motor_prueba("c2")._settings,
            motor_prueba.crear_motor_prueba()._settings,
        )

    def test_c2_conserva_el_tronco_en_25(self):
        settings = motor_prueba.crear_motor_prueba("c2")._settings

        self.assertEqual(settings.posture.lying_trunk_min_deg, 25.0)

    def test_trunk20_baja_el_tronco_a_20(self):
        settings = motor_prueba.crear_motor_prueba("trunk20")._settings

        self.assertEqual(settings.posture.lying_trunk_min_deg, 20.0)

    def test_c8_y_c8gap_cargan_y_difieren_de_c2(self):
        c2 = motor_prueba.crear_motor_prueba("c2")._settings
        c8 = motor_prueba.crear_motor_prueba("c8")._settings
        c8gap = motor_prueba.crear_motor_prueba("c8gap")._settings

        self.assertNotEqual(c8, c2)
        self.assertNotEqual(c8gap, c2)
        for nombre, settings in (("c8", c8), ("c8gap", c8gap)):
            with self.subTest(perfil=nombre):
                self.assertTrue(settings.posture.lying_wins_side_conflict)
                self.assertTrue(settings.fall.transition_sequence_enabled)

        # c8gap es c8 más el hueco de caída de 750 ms; difieren de verdad.
        self.assertNotEqual(c8gap, c8)
        self.assertEqual(c8gap.fall.max_gap_ns, 750_000_000)

    def test_shift20_es_c8gap_solo_con_desplazamiento_2(self):
        shift20 = motor_prueba.crear_motor_prueba("shift20")._settings
        esperado = load_shadow_rule_settings(C8GAP)
        esperado = replace(
            esperado,
            tracking=replace(esperado.tracking, max_center_shift=2.0),
        )

        self.assertEqual(shift20, esperado)
        self.assertEqual(shift20.tracking.max_center_shift, 2.0)

    def test_shift20_json_solo_difiere_en_max_center_shift(self):
        c8gap = _json_de(C8GAP)
        shift20 = _json_de(SHIFT20)

        self.assertEqual(c8gap["tracking"]["max_center_shift"], 1.5)
        self.assertEqual(shift20["tracking"]["max_center_shift"], 2.0)
        c8gap["tracking"].pop("max_center_shift")
        shift20["tracking"].pop("max_center_shift")
        self.assertEqual(shift20, c8gap)

    def test_perfil_desconocido_falla_sin_fallback(self):
        with self.assertRaises(ValueError) as contexto:
            motor_prueba.crear_motor_prueba("no_existe")

        mensaje = str(contexto.exception)
        self.assertIn("no_existe", mensaje)
        for permitido in NOMBRES_PERMITIDOS:
            self.assertIn(permitido, mensaje)

    def test_ruta_perfil_desconocido_falla(self):
        with self.assertRaises(ValueError):
            motor_prueba.ruta_perfil("no_existe")

    def test_config_corrupta_propaga_el_error_de_lectura(self):
        # La factoría no admite ruta inyectada: se añade temporalmente una
        # entrada a la allowlist apuntando a un JSON roto y se comprueba que
        # el error del loader sube tal cual, sin fallback a C2.
        with tempfile.TemporaryDirectory() as carpeta:
            rota = Path(carpeta) / "rota.json"
            rota.write_text("{ esto no es json", encoding="utf-8")
            with mock.patch.dict(motor_prueba.PERFILES, {"rota": rota}):
                with self.assertRaises(json.JSONDecodeError):
                    motor_prueba.crear_motor_prueba("rota")


class SelectorAdaptadorS37Test(unittest.TestCase):
    """Misma allowlist por nombre en el adaptador runtime experimental."""

    def test_default_sigue_siendo_c2(self):
        runtime = adaptador_runtime_s37.construir_runtime()

        self.assertEqual(runtime.perfil, "c2")
        self.assertEqual(runtime.ajustes.posture.lying_trunk_min_deg, 25.0)

    def test_trunk20_resuelve_tronco_20(self):
        runtime = adaptador_runtime_s37.construir_runtime("trunk20")

        self.assertEqual(runtime.ajustes.posture.lying_trunk_min_deg, 20.0)

    def test_shift20_resuelve_desplazamiento_2(self):
        runtime = adaptador_runtime_s37.construir_runtime("shift20")

        self.assertEqual(runtime.ajustes.tracking.max_center_shift, 2.0)

    def test_c8_y_c8gap_resuelven_sus_ajustes(self):
        self.assertTrue(
            adaptador_runtime_s37.construir_runtime(
                "c8"
            ).ajustes.fall.transition_sequence_enabled
        )
        self.assertEqual(
            adaptador_runtime_s37.construir_runtime("c8gap").ajustes.fall.max_gap_ns,
            750_000_000,
        )

    def test_nombres_existentes_siguen_funcionando(self):
        # ``candidata_s29`` era el nombre previo del perfil trunk20.
        runtime = adaptador_runtime_s37.construir_runtime("candidata_s29")

        self.assertEqual(runtime.perfil, "candidata_s29")
        self.assertEqual(runtime.ajustes.posture.lying_trunk_min_deg, 20.0)

    def test_perfil_desconocido_falla(self):
        with self.assertRaises(ValueError):
            adaptador_runtime_s37.construir_runtime("no_existe")


if __name__ == "__main__":
    unittest.main()
