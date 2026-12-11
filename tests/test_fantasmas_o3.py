"""Tests for O3 ghost characterization features (S25/T40).

Synthetic trace rows only: no cache files, no motor, no YOLO. The feature
functions consume present rows exclusively; absent frames have no row and
must never be interpolated or counted as observations.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from experiments.s25_motor.analizar_fantasmas_o3 import (  # noqa: E402
    RADIO_ESTATICO_PX,
    caracteristicas_evento,
    caracteristicas_track,
    resumen_grupo,
    seleccionar_muestra_multideteccion,
)


def _fila(
    posicion,
    cx,
    cy,
    track_id=1,
    estabilizada="STANDING",
    cruda=None,
    paso_ms=125,
    confianza=0.9,
    kp_confianza=0.8,
    fall_status="NORMAL",
    fall_event_ns=None,
    hits=None,
):
    return {
        "record_kind": "track",
        "event_id": "ev_sintetico",
        "track_id": track_id,
        "frame_position": posicion,
        "frame_index": posicion,
        "timestamp_ns": posicion * paso_ms * 1_000_000,
        "hits": hits if hits is not None else posicion + 1,
        "bbox": [cx - 50.0, cy - 100.0, cx + 50.0, cy + 100.0],
        "confidence": confianza,
        "keypoints": [[cx, cy, kp_confianza] for _ in range(17)],
        "raw_posture": cruda if cruda is not None else estabilizada,
        "stabilized_posture": estabilizada,
        "fall_status": fall_status,
        "fall_event_ns": fall_event_ns,
    }


def _frame(posicion, fall_primario_evento=False, paso_ms=125):
    return {
        "record_kind": "frame",
        "event_id": "ev_sintetico",
        "frame_position": posicion,
        "timestamp_ns": posicion * paso_ms * 1_000_000,
        "fall_primario_evento": fall_primario_evento,
    }


class CaracteristicasTrackTest(unittest.TestCase):
    def test_track_estatico_desplazamiento_cero_y_siempre_standing(self):
        filas = [_fila(i, 200.0, 300.0) for i in range(5)]

        f = caracteristicas_track(filas, n_frames_evento=5)

        self.assertEqual(f["n_present"], 5)
        self.assertAlmostEqual(f["cx_range_px"], 0.0)
        self.assertAlmostEqual(f["cy_range_px"], 0.0)
        self.assertAlmostEqual(f["path_total_px"], 0.0)
        self.assertAlmostEqual(
            f["max_centre_speed_px_s_derived"], 0.0
        )
        self.assertEqual(f["fracciones_estabilizada"]["STANDING"], 1.0)
        self.assertEqual(f["fracciones_raw"]["STANDING"], 1.0)
        self.assertEqual(f["n_transiciones_estabilizada"], 0)
        self.assertEqual(f["longest_static_frames"], 5)
        self.assertAlmostEqual(f["path_before_longest_static_px"], 0.0)
        self.assertEqual(f["longest_standing_run_estab_frames"], 5)

    def test_track_que_se_mueve_y_luego_queda_estatico(self):
        filas = [
            _fila(0, 100.0, 100.0),
            _fila(1, 200.0, 100.0),
            _fila(2, 300.0, 100.0),
            _fila(3, 300.0, 100.0, estabilizada="LYING"),
            _fila(4, 300.0, 100.0, estabilizada="LYING"),
            _fila(5, 300.0, 100.0, estabilizada="LYING"),
        ]

        f = caracteristicas_track(filas, n_frames_evento=6)

        self.assertGreater(f["path_total_px"], 0.0)
        self.assertGreater(f["path_first_half_px"], 0.0)
        # The longest static stretch is the silent tail (positions 2..5);
        # movement exists strictly before it.
        self.assertEqual(f["longest_static_frames"], 4)
        self.assertEqual(f["longest_static_start_frame_position"], 2)
        self.assertGreater(f["path_before_longest_static_px"], 0.0)
        self.assertAlmostEqual(f["path_inside_longest_static_px"], 0.0)
        self.assertEqual(f["n_transiciones_estabilizada"], 1)
        self.assertEqual(f["fracciones_estabilizada"]["LYING"], 0.5)

    def test_filas_ausentes_excluidas_no_interpoladas(self):
        # Present only at 0,1 (centre A) and 5,6 (centre B, far away).
        # Absent positions 2..4 have no row: they must not fabricate
        # observations, bridge the static runs, or shrink the time step
        # used by the derived speed.
        filas = [
            _fila(0, 100.0, 100.0),
            _fila(1, 100.0, 100.0),
            _fila(5, 500.0, 100.0, estabilizada="LYING"),
            _fila(6, 500.0, 100.0, estabilizada="LYING"),
        ]

        f = caracteristicas_track(filas, n_frames_evento=7)

        self.assertEqual(f["n_present"], 4)
        self.assertEqual(f["first_frame_position"], 0)
        self.assertEqual(f["last_frame_position"], 6)
        # Only the 3 present-to-present steps exist: 0 + 400 + 0.
        self.assertAlmostEqual(f["path_total_px"], 400.0)
        # The static run does not bridge the absent gap.
        self.assertEqual(f["longest_static_frames"], 2)
        # Derived speed uses the real 500 ms gap (positions 1 -> 5).
        self.assertAlmostEqual(
            f["max_centre_speed_px_s_derived"], 400.0 / 0.5
        )
        # Posture fractions use present rows as denominator.
        self.assertEqual(f["fracciones_estabilizada"]["STANDING"], 0.5)
        self.assertEqual(f["fracciones_estabilizada"]["LYING"], 0.5)
        self.assertAlmostEqual(f["presence_fraction_event"], 4 / 7)

    def test_radio_estatico_es_el_definido_y_justificado(self):
        # 15 px: covers observed bbox jitter of static objects while
        # remaining a small fraction of typical bbox heights (150-500 px).
        self.assertEqual(RADIO_ESTATICO_PX, 15.0)
        filas = [_fila(i, 100.0 + 7.0 * (i % 3), 100.0) for i in range(6)]
        f = caracteristicas_track(filas)
        self.assertEqual(f["longest_static_frames"], 6)


class ContextoEventoTest(unittest.TestCase):
    def test_copresencia_e_iou_con_track_mas_longevo(self):
        filas_track = [
            _fila(0, 50.0, 50.0, track_id=1),
            _fila(1, 50.0, 50.0, track_id=1),
            _fila(2, 50.0, 50.0, track_id=1),
            # track 2 bbox [50,0,150,100] shifted +100 in x vs track 1 centre
            _fila(1, 100.0, 50.0, track_id=2),
            _fila(2, 100.0, 50.0, track_id=2),
        ]
        # fix bbox of track 2 rows: _fila centres at 100 -> [50,-50,150,150];
        # IoU vs [0,-50,100,150]: inter 50*200, union 100*200+100*200-50*200
        filas_frame = [_frame(i) for i in range(3)]

        feats = caracteristicas_evento(filas_track, filas_frame)

        self.assertAlmostEqual(feats[1]["co_presence_fraction"], 2 / 3)
        self.assertAlmostEqual(feats[2]["co_presence_fraction"], 1.0)
        self.assertAlmostEqual(feats[1]["mean_iou_longest_other"], 1 / 3)
        self.assertEqual(feats[1]["reference_other_track_id"], 2)

    def test_confirmante_primario_derivado_de_filas_frame(self):
        filas_track = [
            _fila(0, 50.0, 50.0, fall_status="NORMAL"),
            _fila(
                1,
                55.0,
                50.0,
                fall_status="CONFIRMED",
                fall_event_ns=125_000_000,
            ),
        ]
        filas_frame = [
            _frame(0, fall_primario_evento=False),
            _frame(1, fall_primario_evento=True),
        ]

        feats = caracteristicas_evento(filas_track, filas_frame)

        self.assertTrue(feats[1]["is_confirming_track"])
        self.assertTrue(feats[1]["is_primary_confirming_derived"])
        self.assertEqual(feats[1]["first_confirmed_frame_position"], 1)


class SeleccionTest(unittest.TestCase):
    def test_multideteccion_desempata_por_event_id_y_excluye_conocidos(self):
        conteos = [
            {"event_id": "ev_b", "fraccion_multidet": 1.0, "n_frames": 10},
            {"event_id": "ev_a", "fraccion_multidet": 1.0, "n_frames": 10},
            {"event_id": "ev_c", "fraccion_multidet": 1.0, "n_frames": 10},
            {"event_id": "ev_d", "fraccion_multidet": 0.5, "n_frames": 10},
            {
                "event_id": "ev_conocido",
                "fraccion_multidet": 1.0,
                "n_frames": 10,
            },
        ]

        seleccion = seleccionar_muestra_multideteccion(
            conteos, limite=2, excluidos={"ev_conocido"}
        )

        self.assertEqual(
            [c["event_id"] for c in seleccion], ["ev_a", "ev_b"]
        )

    def test_resumen_grupo_mediana_y_rango(self):
        resumen = resumen_grupo(
            [
                {"path_total_px": 0.0, "x": 1.0},
                {"path_total_px": 10.0, "x": None},
                {"path_total_px": 30.0, "x": 5.0},
            ],
            campos=["path_total_px", "x"],
        )

        self.assertEqual(resumen["path_total_px"]["n"], 3)
        self.assertEqual(resumen["path_total_px"]["mediana"], 10.0)
        self.assertEqual(resumen["path_total_px"]["min"], 0.0)
        self.assertEqual(resumen["path_total_px"]["max"], 30.0)
        self.assertEqual(resumen["x"]["n"], 2)
        self.assertEqual(resumen["x"]["mediana"], 3.0)


if __name__ == "__main__":
    unittest.main()
