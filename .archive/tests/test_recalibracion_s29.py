"""S29/F1: generation invariants for the OFAT recalibration replay."""

import unittest
from dataclasses import fields

from experiments.s25_motor.trazar_cache_tracks import configuracion_con_overlay
from experiments.s29.recalibracion_s29 import (
    ANCLAS,
    OFAT_VARIANTES,
    generar_configuraciones,
)

# Rejilla OFAT registrada en el plan previo (docs/INFORME_PROGRESO.md,
# "S29-F1 / plan previo"): base c8gap con UN campo cambiado.
REJILLA_PREVIA = {
    ("fall", "lying_confirmation_ns", 125_000_000),
    ("fall", "lying_confirmation_ns", 250_000_000),
    ("posture", "lying_trunk_min_deg", 20),
    ("posture", "lying_trunk_min_deg", 30),
    ("posture", "lying_bbox_aspect_min", 0.7),
    ("posture", "lying_bbox_aspect_min", 0.9),
    ("fall", "candidate_unknown_tolerance_ns", 1_250_000_000),
    ("fall", "candidate_unknown_tolerance_ns", 5_000_000_000),
    ("fall", "candidate_recovery_tolerance_ns", 0),
    ("fall", "candidate_recovery_tolerance_ns", 1_500_000_000),
    ("fall", "candidate_timeout_ns", 2_000_000_000),
    ("fall", "candidate_timeout_ns", 8_000_000_000),
    ("fall", "pose_gap_tolerance_ns", 0),
    ("fall", "pose_gap_tolerance_ns", 5_000_000_000),
    ("tracking", "multi_track_min_hits", 1),
    ("tracking", "multi_track_min_hits", 3),
    ("tracking", "min_iou", 0.1),
    ("tracking", "max_center_shift", 2.0),
}

SECCIONES = ("posture", "tracking", "stabilization", "fall")


class TestRecalibracionS29(unittest.TestCase):
    def test_anclas_primero_y_conteo(self):
        configuraciones = generar_configuraciones()
        self.assertEqual(len(configuraciones), 21)
        self.assertEqual(
            [configuracion["etiqueta"] for configuracion in configuraciones[:3]],
            [etiqueta for etiqueta, _ in ANCLAS],
        )
        self.assertEqual(configuraciones[0]["overlay"], {})
        etiquetas = [configuracion["etiqueta"] for configuracion in configuraciones]
        self.assertEqual(len(etiquetas), len(set(etiquetas)))

    def test_ids_unicos_y_overlays_validos(self):
        configuraciones = generar_configuraciones()
        ids = [configuracion["config_id"] for configuracion in configuraciones]
        self.assertEqual(len(ids), len(set(ids)))
        for configuracion in configuraciones:
            configuracion_con_overlay(configuracion["overlay"])

    def test_rejilla_ofat_exacta(self):
        self.assertEqual(len(OFAT_VARIANTES), 18)
        observado = {
            (variante["seccion"], variante["campo"], variante["valor"])
            for variante in OFAT_VARIANTES
        }
        self.assertEqual(observado, REJILLA_PREVIA)

    def test_cada_ofat_cambia_un_solo_campo_efectivo_sobre_c8gap(self):
        configuraciones = {
            configuracion["etiqueta"]: configuracion
            for configuracion in generar_configuraciones()
        }
        ajustes_base = configuracion_con_overlay(
            configuraciones["base_c8gap"]["overlay"]
        )
        for variante in OFAT_VARIANTES:
            ajustes = configuracion_con_overlay(
                configuraciones[variante["etiqueta"]]["overlay"]
            )
            diferencias = [
                (seccion, campo.name, getattr(getattr(ajustes, seccion), campo.name))
                for seccion in SECCIONES
                for campo in fields(getattr(ajustes_base, seccion))
                if getattr(getattr(ajustes_base, seccion), campo.name)
                != getattr(getattr(ajustes, seccion), campo.name)
            ]
            self.assertEqual(
                diferencias,
                [(variante["seccion"], variante["campo"], variante["valor"])],
                variante["etiqueta"],
            )


if __name__ == "__main__":
    unittest.main()
