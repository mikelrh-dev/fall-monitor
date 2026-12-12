"""Tests sintéticos de la rejilla entera H6 (60/120 FPS y VFR).

Incluye la prueba clave para la derivación sin re-inferencia: aplicar la
rejilla entera sobre el superconjunto retenido por la rejilla flotante
original reproduce exactamente la selección entera sobre los frames nativos.
Ejecutar: python -m unittest discover -s experiments/h6_alta_frecuencia -p "test_rejilla_h6.py"
"""

import random
import sys
import unittest
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(HERE))

from entrega_v2.experimentacion.predicciones import sampled_frames  # noqa: E402  (src, flotante)
from rejilla_h6 import indices_seleccionados, sampled_frames_entera  # noqa: E402


def flujo_uniforme(fps_nativo, n):
    return [(i, round(i * 1_000_000_000 / fps_nativo), i) for i in range(n)]


def flujo_vfr(semilla, n, dt_medio_ms=11.0):
    rng = random.Random(semilla)
    ts, t = [], 0
    for _ in range(n):
        ts.append(t)
        t += max(1, round(rng.gauss(dt_medio_ms, 4.0) * 1_000_000))
    return [(i, ts_i, i) for i, ts_i in enumerate(ts)]


class RejillaEnteraTest(unittest.TestCase):
    def test_120fps_stride_exacto_4(self):
        frames = flujo_uniforme(120, 360)
        sel = list(sampled_frames_entera(iter(frames), sample_fps=30.0))
        idx = [f[0] for f in sel]
        self.assertEqual(len(sel), 90)
        self.assertTrue(all(b - a == 4 for a, b in zip(idx, idx[1:])))

    def test_60fps_stride_exacto_2(self):
        frames = flujo_uniforme(60, 300)
        sel = list(sampled_frames_entera(iter(frames), sample_fps=30.0))
        idx = [f[0] for f in sel]
        self.assertEqual(len(sel), 150)
        self.assertTrue(all(b - a == 2 for a, b in zip(idx, idx[1:])))

    def test_flotante_reproduce_el_defecto_y_entera_no(self):
        frames = flujo_uniforme(120, 360)
        flotante = [f[0] for f in sampled_frames(iter(frames), sample_fps=30.0)]
        entera = [f[0] for f in sampled_frames_entera(iter(frames), sample_fps=30.0)]
        # El defecto histórico: retiene frames extra en bordes exactos.
        self.assertEqual(len(flotante), 128)
        self.assertEqual(len(entera), 90)
        self.assertTrue(set(entera).issubset(set(flotante)))

    def test_derivar_desde_superconjunto_flotante(self):
        # Propiedad clave: entera(superconjunto flotante) == entera(nativos).
        for fps_nativo, n in ((120, 360), (60, 600), (30, 240)):
            frames = flujo_uniforme(fps_nativo, n)
            superconjunto = list(sampled_frames(iter(frames), sample_fps=30.0))
            desde_super = [f[0] for f in sampled_frames_entera(iter(superconjunto), sample_fps=30.0)]
            desde_nativos = [f[0] for f in sampled_frames_entera(iter(frames), sample_fps=30.0)]
            self.assertEqual(desde_super, desde_nativos, f"fps={fps_nativo}")

    def test_vfr_derivacion_y_slots(self):
        for semilla in range(5):
            frames = flujo_vfr(semilla, 400)
            superconjunto = list(sampled_frames(iter(frames), sample_fps=30.0))
            desde_super = [f[0] for f in sampled_frames_entera(iter(superconjunto), sample_fps=30.0)]
            desde_nativos = [f[0] for f in sampled_frames_entera(iter(frames), sample_fps=30.0)]
            self.assertEqual(desde_super, desde_nativos, f"semilla={semilla}")
            # Un frame por slot como máximo y conteo acorde al span.
            span_s = (frames[-1][1] - frames[0][1]) / 1e9
            self.assertLessEqual(abs(len(desde_nativos) - round(span_s * 30)), 2)

    def test_bajos_fps_conserva_todos(self):
        for fps_nativo in (15, 24, 25, 30):
            frames = flujo_uniforme(fps_nativo, 300)
            sel = list(sampled_frames_entera(iter(frames), sample_fps=30.0))
            self.assertEqual(len(sel), 300, f"fps={fps_nativo}")

    def test_indices_sobre_lista_coincide_con_flujo(self):
        frames = flujo_uniforme(120, 360)
        pos = indices_seleccionados([f[1] for f in frames], 30.0)
        esperado = [f[0] for f in sampled_frames_entera(iter(frames), sample_fps=30.0)]
        self.assertEqual(pos, esperado)

    def test_rechaza_no_monotono(self):
        with self.assertRaises(ValueError):
            indices_seleccionados([0, 10, 10], 30.0)

    def test_slot_independiente_fraccionario(self):
        # Primer frame >= cada punto de rejilla k*(100/3) ms (tolerancia 0,5ns).
        intervalo = Fraction(100_000_000, 3)
        frames = flujo_uniforme(120, 48)
        sel = [f[0] for f in sampled_frames_entera(iter(frames), sample_fps=30.0)]
        for k, idx in enumerate(sel):
            ts = frames[idx][1]
            self.assertGreaterEqual(Fraction(ts) + Fraction(1, 2), k * intervalo)


if __name__ == "__main__":
    unittest.main()
