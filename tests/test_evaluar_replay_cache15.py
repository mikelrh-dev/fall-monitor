"""Tests del evaluador del replay cache15: transformaciones y metricas."""

import random
import unittest
from types import SimpleNamespace

import evaluar_replay_cache15 as ev


def _frames(n, paso_ns=100_000_000):
    return [
        {"timestamp_ns": i * paso_ns, "detections": []} for i in range(n)
    ]


class _EngineFalso:
    """Motor minimo: emite evento de caida al recibir el timestamp dado."""

    def __init__(self, ts_evento):
        self.ts_evento = ts_evento
        self.vistos = []

    def update(self, detections, *, event_ns, session_id):
        self.vistos.append(event_ns)
        evento = object() if event_ns == self.ts_evento else None
        return SimpleNamespace(fall=SimpleNamespace(event=evento))

    def flush_sitting_veto(self):
        return ()


class TestSeleccionFrames(unittest.TestCase):
    def test_regular_no_descarta_ninguno(self):
        frames = _frames(10)
        self.assertEqual(ev.seleccionar_frames(frames, "regular", random.Random(0)), frames)

    def test_stride2_retiene_los_pares_conservando_timestamps(self):
        frames = _frames(10)
        sel = ev.seleccionar_frames(frames, "stride2", random.Random(0))
        self.assertEqual([f["timestamp_ns"] for f in sel],
                         [0, 200_000_000, 400_000_000, 600_000_000, 800_000_000])

    def test_stride3_retiene_cada_tres(self):
        sel = ev.seleccionar_frames(_frames(10), "stride3", random.Random(0))
        self.assertEqual([f["timestamp_ns"] for f in sel],
                         [0, 300_000_000, 600_000_000, 900_000_000])

    def test_random20_descarta_el_20_porciento_y_es_reproducible(self):
        frames = _frames(100)
        a = ev.seleccionar_frames(frames, "random20", random.Random(12345))
        b = ev.seleccionar_frames(frames, "random20", random.Random(12345))
        self.assertEqual(len(a), 80)
        self.assertEqual(a, b)
        ts = [f["timestamp_ns"] for f in a]
        self.assertEqual(ts, sorted(ts))

    def test_burst1s_quita_la_ventana_central_de_un_segundo(self):
        frames = _frames(11, paso_ns=1_000_000_000)  # 0..10 s
        sel = ev.seleccionar_frames(frames, "burst1s", random.Random(0))
        self.assertEqual([f["timestamp_ns"] // 1_000_000_000 for f in sel],
                         [0, 1, 2, 3, 4, 6, 7, 8, 9, 10])

    def test_modo_desconocido_falla(self):
        with self.assertRaises(ValueError):
            ev.seleccionar_frames(_frames(3), "inventado", random.Random(0))


class TestMetricasBinarias(unittest.TestCase):
    def test_cuenta_solo_binarios_y_calcula_precision_recall(self):
        # (etiqueta, prediccion): 2 TP, 1 FP, 1 FN, 3 TN, 2 mixtos fuera
        outcomes = [
            ("fall", True), ("fall", True), ("fall", False),
            ("not_fallen", True),
            ("not_fallen", False), ("not_fallen", False), ("not_fallen", False),
            ("mixed", True), ("mixed", False),
        ]
        m = ev.metricas_binarias(outcomes)
        self.assertEqual((m["TP"], m["FP"], m["FN"], m["TN"]), (2, 1, 1, 3))
        self.assertEqual(m["mixtos_excluidos"], 2)
        self.assertAlmostEqual(m["precision"], 2 / 3)
        self.assertAlmostEqual(m["recall"], 2 / 3)


class TestEvaluarEvento(unittest.TestCase):
    def test_aplica_la_transformacion_y_el_flush(self):
        frames = _frames(10)  # evento a los 400 ms: en stride2 se retiene
        engine = _EngineFalso(400_000_000)
        predicho = ev.evaluar_evento(frames, crear_engine=lambda: engine,
                                     modo="stride2", rng=random.Random(0),
                                     session_id="ev")
        self.assertTrue(predicho)
        self.assertEqual(engine.vistos,
                         [0, 200_000_000, 400_000_000, 600_000_000, 800_000_000])

    def test_sin_evento_no_predice(self):
        engine = _EngineFalso(-1)
        predicho = ev.evaluar_evento(_frames(5), crear_engine=lambda: engine,
                                     modo="regular", rng=random.Random(0),
                                     session_id="ev")
        self.assertFalse(predicho)


if __name__ == "__main__":
    unittest.main()
