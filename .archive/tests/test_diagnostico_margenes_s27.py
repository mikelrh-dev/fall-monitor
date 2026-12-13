"""Tests for the S27/F5 geometry-margin diagnostic pure helpers.

Synthetic summaries and posture sequences only: no cache, no visor
config file, no motor replay. The pure functions under test live in
``experiments/s27/diagnostico_margenes_s27.py``.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from experiments.s27.diagnostico_margenes_s27 import (
    calcular_rachas_lying,
    clasificar_subcausa_a,
    clasificar_subcausa_b,
    margenes_geometricos,
)

CONFIRMACION_NS = 125_000_000
MAX_GAP_NS = 750_000_000


def _fila(
    posicion: int,
    timestamp_ns: int,
    *,
    presente: bool = True,
    raw_posture: str | None = "LYING",
) -> dict:
    return {
        "frame_position": posicion,
        "timestamp_ns": timestamp_ns,
        "presente": presente,
        "raw_posture": raw_posture if presente else None,
    }


def _resumen_a(**overrides) -> dict:
    resumen = {
        "n_frames_usables": 5,
        "trunk_pasa": False,
        "aspect_pasa": False,
        "joint_pasa_mismo_lado_frame": False,
    }
    resumen.update(overrides)
    return resumen


def _resumen_b(**overrides) -> dict:
    resumen = {
        "n_runs": 1,
        "max_run_ns": 0,
        "confirmacion_ns": CONFIRMACION_NS,
        "hay_hueco_rompe_candidato": False,
        "hay_hueco_track_ausente_corto": False,
        "hay_oscilacion_postura": False,
    }
    resumen.update(overrides)
    return resumen


class MargenesGeometricosTest(unittest.TestCase):
    def test_pasan_ambos_criterios(self):
        margenes = margenes_geometricos(30.0, 0.9)

        self.assertAlmostEqual(margenes["trunk_margin"], 5.0)
        self.assertAlmostEqual(margenes["aspect_margin"], 0.1)
        self.assertTrue(margenes["trunk_pasa"])
        self.assertTrue(margenes["aspect_pasa"])

    def test_limites_son_inclusivos(self):
        margenes = margenes_geometricos(25.0, 0.8)

        self.assertEqual(margenes["trunk_margin"], 0.0)
        self.assertAlmostEqual(margenes["aspect_margin"], 0.0)
        self.assertTrue(margenes["trunk_pasa"])
        self.assertTrue(margenes["aspect_pasa"])

    def test_fallan_ambos_criterios(self):
        margenes = margenes_geometricos(20.0, 0.5)

        self.assertAlmostEqual(margenes["trunk_margin"], -5.0)
        self.assertAlmostEqual(margenes["aspect_margin"], -0.3)
        self.assertFalse(margenes["trunk_pasa"])
        self.assertFalse(margenes["aspect_pasa"])

    def test_valores_ausentes_no_se_inventan(self):
        margenes = margenes_geometricos(None, None)

        self.assertIsNone(margenes["trunk_margin"])
        self.assertIsNone(margenes["aspect_margin"])
        self.assertIsNone(margenes["trunk_pasa"])
        self.assertIsNone(margenes["aspect_pasa"])

    def test_lado_ausente_con_aspecto_presente(self):
        margenes = margenes_geometricos(None, 0.9)

        self.assertIsNone(margenes["trunk_pasa"])
        self.assertTrue(margenes["aspect_pasa"])


class ClasificarSubcausaATest(unittest.TestCase):
    def test_a5_sin_frames_usables(self):
        self.assertEqual(
            clasificar_subcausa_a(_resumen_a(n_frames_usables=0)), "A5"
        )

    def test_a3_ningun_criterio_pasa(self):
        self.assertEqual(clasificar_subcausa_a(_resumen_a()), "A3")

    def test_a1_solo_pasa_aspecto(self):
        self.assertEqual(
            clasificar_subcausa_a(_resumen_a(aspect_pasa=True)), "A1"
        )

    def test_a2_solo_pasa_trunk(self):
        self.assertEqual(
            clasificar_subcausa_a(_resumen_a(trunk_pasa=True)), "A2"
        )

    def test_a4_cada_criterio_pasa_pero_nunca_juntos(self):
        self.assertEqual(
            clasificar_subcausa_a(
                _resumen_a(trunk_pasa=True, aspect_pasa=True)
            ),
            "A4",
        )

    def test_a4_conflicto_lados_cuando_el_joint_existe(self):
        self.assertEqual(
            clasificar_subcausa_a(
                _resumen_a(
                    trunk_pasa=True,
                    aspect_pasa=True,
                    joint_pasa_mismo_lado_frame=True,
                )
            ),
            "A4_conflicto_lados",
        )


class ClasificarSubcausaBTest(unittest.TestCase):
    def test_b2_racha_unica_corta(self):
        self.assertEqual(clasificar_subcausa_b(_resumen_b()), "B2")

    def test_b1_multiples_rachas_sin_hueco(self):
        self.assertEqual(
            clasificar_subcausa_b(_resumen_b(n_runs=2)), "B1"
        )

    def test_b3_hueco_que_rompe_el_candidato(self):
        self.assertEqual(
            clasificar_subcausa_b(
                _resumen_b(n_runs=2, hay_hueco_rompe_candidato=True)
            ),
            "B3",
        )

    def test_b3_tiene_prioridad_sobre_b1(self):
        self.assertEqual(
            clasificar_subcausa_b(
                _resumen_b(
                    n_runs=3,
                    hay_hueco_rompe_candidato=True,
                    hay_oscilacion_postura=True,
                )
            ),
            "B3",
        )

    def test_b0_racha_suficiente_sin_estabilizar(self):
        self.assertEqual(
            clasificar_subcausa_b(_resumen_b(max_run_ns=CONFIRMACION_NS)),
            "B0_racha_suficiente_sin_estabilizar",
        )


class CalcularRachasLyingTest(unittest.TestCase):
    def test_racha_unica_y_histograma(self):
        filas = [_fila(posicion, posicion * 100_000_000) for posicion in range(5)]

        rachas = calcular_rachas_lying(
            filas,
            confirmacion_ns=CONFIRMACION_NS,
            max_gap_ns=MAX_GAP_NS,
        )

        self.assertEqual(rachas["n_runs"], 1)
        self.assertEqual(rachas["max_run_frames"], 5)
        self.assertEqual(rachas["max_run_ns"], 400_000_000)
        self.assertEqual(rachas["histograma_frames"], {5: 1})
        self.assertEqual(rachas["total_frames_lying"], 5)
        self.assertTrue(rachas["alguna_racha_por_si_sola"])

    def test_hueco_de_track_ausente_corto(self):
        filas = [
            _fila(0, 0),
            _fila(1, 100_000_000),
            _fila(2, 200_000_000, presente=False),
            _fila(3, 400_000_000),
        ]

        rachas = calcular_rachas_lying(
            filas,
            confirmacion_ns=CONFIRMACION_NS,
            max_gap_ns=MAX_GAP_NS,
        )

        self.assertEqual(rachas["n_runs"], 2)
        self.assertEqual(rachas["max_run_frames"], 2)
        self.assertEqual(len(rachas["gaps"]), 1)
        self.assertEqual(rachas["gaps"][0]["causa"], "track_ausente_corto")
        self.assertEqual(rachas["gaps"][0]["n_frames_ausente"], 1)

    def test_hueco_unknown_rompe_candidato(self):
        filas = [
            _fila(0, 0),
            _fila(1, 100_000_000, raw_posture="UNKNOWN"),
            _fila(2, 200_000_000),
        ]

        rachas = calcular_rachas_lying(
            filas,
            confirmacion_ns=CONFIRMACION_NS,
            max_gap_ns=MAX_GAP_NS,
        )

        self.assertEqual(rachas["gaps"][0]["causa"], "raw_unknown")
        self.assertTrue(rachas["hay_hueco_rompe_candidato"])

    def test_oscilacion_entre_posturas_conocidas(self):
        filas = [
            _fila(0, 0),
            _fila(1, 100_000_000, raw_posture="STANDING"),
            _fila(2, 200_000_000),
        ]

        rachas = calcular_rachas_lying(
            filas,
            confirmacion_ns=CONFIRMACION_NS,
            max_gap_ns=MAX_GAP_NS,
        )

        self.assertEqual(rachas["gaps"][0]["causa"], "raw_otra_postura")
        self.assertTrue(rachas["hay_oscilacion_postura"])
        self.assertFalse(rachas["hay_hueco_rompe_candidato"])

    def test_racha_con_hueco_ausente_que_confirmaria(self):
        filas = [
            _fila(0, 0),
            _fila(1, 50_000_000, presente=False),
            _fila(2, 200_000_000),
        ]

        rachas = calcular_rachas_lying(
            filas,
            confirmacion_ns=CONFIRMACION_NS,
            max_gap_ns=MAX_GAP_NS,
        )

        # El candidato sobrevive al hueco corto: 200 ms desde el primer LYING.
        self.assertTrue(rachas["alguna_racha_con_hueco_que_confirmaria"])

    def test_sin_filas_lying(self):
        filas = [_fila(0, 0, raw_posture="STANDING")]

        rachas = calcular_rachas_lying(
            filas,
            confirmacion_ns=CONFIRMACION_NS,
            max_gap_ns=MAX_GAP_NS,
        )

        self.assertEqual(rachas["n_runs"], 0)
        self.assertEqual(rachas["max_run_frames"], 0)
        self.assertEqual(rachas["max_run_ns"], 0)
        self.assertEqual(rachas["histograma_frames"], {})
        self.assertEqual(rachas["gaps"], [])


if __name__ == "__main__":
    unittest.main()
