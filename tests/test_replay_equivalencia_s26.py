"""Tests for the S26 Wave 3 full-cache equivalence replay (T48).

Synthetic metrics/overlay/loader checks plus one tiny synthetic cache
event replayed in memory: no full-cache replay, no YOLO.
"""

import json
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from fallmonitor.reglas.configuracion import FallRuleSettings  # noqa: E402

from experiments.s25_motor.replay_equivalencia_s26 import (  # noqa: E402
    OVERLAY_C2,
    SNAPSHOT_PATH,
    aplicar_overlay_sobre_base,
    calcular_metricas,
    cargar_settings_base,
    configuracion_c2_desde_snapshot,
    evaluar_gate,
    reproducir_evento,
)


def _keypoints(confidence=0.9):
    points = [(90.0, 100.0, confidence) for _ in range(17)]
    points[5] = (80.0, 50.0, confidence)
    points[6] = (100.0, 50.0, confidence)
    points[11] = (80.0, 200.0, confidence)
    points[12] = (100.0, 200.0, confidence)
    points[13] = (82.0, 300.0, confidence)
    points[14] = (102.0, 300.0, confidence)
    points[15] = (84.0, 390.0, confidence)
    points[16] = (104.0, 390.0, confidence)
    return [list(point) for point in points]


def _detection_record():
    return {
        "bbox_xyxy": [0.0, 0.0, 180.0, 400.0],
        "confidence": 0.9,
        "keypoints": _keypoints(),
    }


def _diff_paths(base, otro):
    """Dotted leaf paths where two settings dataclasses differ."""
    diferencias = set()

    def recorrer(nombre, valor_base, valor_otro):
        if isinstance(valor_base, dict):
            for clave in valor_base:
                recorrer(
                    f"{nombre}.{clave}" if nombre else clave,
                    valor_base[clave],
                    valor_otro[clave],
                )
        elif valor_base != valor_otro:
            diferencias.add(nombre)

    recorrer("", asdict(base), asdict(otro))
    return diferencias


class CalcularMetricasTest(unittest.TestCase):
    def test_mixed_excluido_de_tp_fp_fn_tn(self):
        etiquetas = ["fall", "fall", "not_fallen", "not_fallen", "mixed", "mixed"]
        predicciones = [True, False, True, False, True, False]
        metricas = calcular_metricas(etiquetas, predicciones)

        self.assertEqual(metricas["tp"], 1)
        self.assertEqual(metricas["fn"], 1)
        self.assertEqual(metricas["fp"], 1)
        self.assertEqual(metricas["tn"], 1)
        # Both mixed events count separately, predicted or not.
        self.assertEqual(metricas["mixed"], 2)
        self.assertEqual(metricas["precision"], 0.5)
        self.assertEqual(metricas["recall"], 0.5)
        self.assertEqual(metricas["specificity"], 0.5)
        self.assertEqual(metricas["f1"], 0.5)
        self.assertEqual(metricas["f2"], 0.5)
        self.assertEqual(metricas["f3"], 0.5)

    def test_f2_f3_ponderan_el_recall(self):
        # tp=1, fn=1, fp=0, tn=1 -> precision 1.0, recall 0.5.
        metricas = calcular_metricas(
            ["fall", "fall", "not_fallen"], [True, False, False]
        )
        self.assertAlmostEqual(metricas["f1"], 2.0 / 3.0)
        self.assertAlmostEqual(metricas["f2"], 2.5 / 4.5)
        self.assertAlmostEqual(metricas["f3"], 5.0 / 9.5)

    def test_denominadores_cero_y_longitudes_distintas(self):
        solo_mixed = calcular_metricas(["mixed"], [True])
        self.assertEqual(solo_mixed["mixed"], 1)
        self.assertEqual(solo_mixed["tp"] + solo_mixed["fp"], 0)
        self.assertEqual(solo_mixed["precision"], 0.0)
        self.assertEqual(solo_mixed["recall"], 0.0)
        self.assertEqual(solo_mixed["specificity"], 0.0)
        self.assertEqual(solo_mixed["f1"], 0.0)

        with self.assertRaises(ValueError):
            calcular_metricas(["fall"], [True, False])


class SettingsBaseTest(unittest.TestCase):
    def test_loader_iguala_los_valores_del_snapshot(self):
        # Expected values come from the actual snapshot file, not assumed.
        snapshot = json.loads(SNAPSHOT_PATH.read_text(encoding="utf-8"))
        settings = cargar_settings_base()

        self.assertEqual(
            settings.posture.lying_trunk_min_deg,
            snapshot["posture"]["lying_trunk_min_deg"],
        )
        self.assertEqual(settings.posture.lying_trunk_min_deg, 35.0)
        self.assertEqual(
            settings.posture.lying_bbox_aspect_min,
            snapshot["posture"]["lying_bbox_aspect_min"],
        )
        self.assertEqual(settings.posture.lying_bbox_aspect_min, 0.4)
        self.assertEqual(
            settings.tracking.max_gap_ns, snapshot["tracking"]["max_gap_ns"]
        )
        self.assertEqual(
            settings.fall.lying_confirmation_ns,
            snapshot["fall"]["lying_confirmation_ns"],
        )
        # The snapshot fall section does not pin min_motion_window_ns, so
        # the loaded value must be the dataclass default (200 ms).
        self.assertNotIn("min_motion_window_ns", snapshot["fall"])
        self.assertEqual(
            settings.fall.min_motion_window_ns,
            FallRuleSettings().min_motion_window_ns,
        )
        self.assertEqual(settings.fall.min_motion_window_ns, 200_000_000)


class OverlayC2Test(unittest.TestCase):
    def test_c2_cambia_solo_los_tres_campos_nombrados(self):
        base = cargar_settings_base()
        c2 = configuracion_c2_desde_snapshot(base)

        self.assertEqual(
            _diff_paths(base, c2),
            {
                "posture.lying_trunk_min_deg",
                "posture.lying_bbox_aspect_min",
                "fall.min_motion_window_ns",
            },
        )
        self.assertEqual(c2.posture.lying_trunk_min_deg, 25)
        self.assertEqual(c2.posture.lying_bbox_aspect_min, 0.8)
        self.assertEqual(c2.fall.min_motion_window_ns, 100_000_000)
        self.assertEqual(
            OVERLAY_C2,
            {
                "posture": {
                    "lying_trunk_min_deg": 25,
                    "lying_bbox_aspect_min": 0.8,
                },
                "fall": {"min_motion_window_ns": 100_000_000},
            },
        )
        # The snapshot base itself is untouched.
        self.assertEqual(base.posture.lying_trunk_min_deg, 35.0)
        self.assertEqual(base.posture.lying_bbox_aspect_min, 0.4)
        self.assertEqual(base.fall.min_motion_window_ns, 200_000_000)

    def test_overlay_desconocido_lanza_sobre_la_base_snapshot(self):
        base = cargar_settings_base()
        with self.assertRaises(ValueError):
            aplicar_overlay_sobre_base(base, {"fall": {"campo_que_no_existe": 1}})
        with self.assertRaises(ValueError):
            aplicar_overlay_sobre_base(base, {"seccion_que_no_existe": {}})


class GateTest(unittest.TestCase):
    def test_gate_exacto_y_desviacion_de_uno(self):
        base_ok = {"tp": 341, "fp": 58, "fn": 52, "tn": 201, "mixed": 18}
        c2_ok = {"tp": 352, "fp": 47, "fn": 41, "tn": 212, "mixed": 18}
        self.assertEqual(
            evaluar_gate(base_ok, c2_ok),
            {"base_exacta": True, "c2_exacta": True, "supera": True},
        )

        c2_off = dict(c2_ok, fp=48)
        gate = evaluar_gate(base_ok, c2_off)
        self.assertTrue(gate["base_exacta"])
        self.assertFalse(gate["c2_exacta"])
        self.assertFalse(gate["supera"])

        gate = evaluar_gate(None, c2_ok)
        self.assertFalse(gate["base_exacta"])
        self.assertFalse(gate["supera"])


class ReproducirEventoTest(unittest.TestCase):
    def test_evento_sintetico_en_caché_estricta(self):
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "ev_replay.jsonl"
            header = {
                "type": "header",
                "cache_id": "abc123",
                "event_id": "ev_replay",
                "dataset": "synthetic",
                "label": "not_fallen",
                "split": "train",
            }
            frames = [
                {
                    "type": "frame",
                    "event_id": "ev_replay",
                    "split": "train",
                    "timestamp_ns": 0,
                    "frame_index": 0,
                    "detections": [_detection_record()],
                },
                {
                    "type": "frame",
                    "event_id": "ev_replay",
                    "split": "train",
                    "timestamp_ns": 125_000_000,
                    "frame_index": 1,
                    "detections": [_detection_record()],
                },
            ]
            footer = {"type": "complete", "frame_count": len(frames)}
            ruta.write_text(
                "\n".join(
                    json.dumps(line) for line in (header, *frames, footer)
                )
                + "\n",
                encoding="utf-8",
            )

            resultado = reproducir_evento(
                ruta, cargar_settings_base(), cache_id="abc123"
            )

        self.assertEqual(resultado["event_id"], "ev_replay")
        self.assertEqual(resultado["label"], "not_fallen")
        self.assertEqual(resultado["dataset"], "synthetic")
        self.assertFalse(resultado["predicted"])
        self.assertEqual(resultado["n_frames"], 2)
        for clave in (
            "n_frame_traces_no_null",
            "n_track_traces_no_null",
            "n_frame_confirmado",
            "n_track_confirmado",
        ):
            self.assertIsInstance(resultado[clave], int)
            self.assertGreaterEqual(resultado[clave], 0)


if __name__ == "__main__":
    unittest.main()
