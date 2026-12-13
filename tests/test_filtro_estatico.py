"""Tests del filtro estatico de detecciones (opt-in, OFF por defecto)."""

import unittest
from pathlib import Path

from fallmonitor.contracts import Detection, Keypoint
from fallmonitor.reglas.configuracion import load_shadow_rule_settings
from fallmonitor.reglas.motor_simple import SimpleRuleEngine

RAIZ = Path(__file__).resolve().parents[1]
DT = 66_666_667


def _det(bbox, conf):
    pts = [(50.0, 50.0, 0.9)] * 17
    for idx, (x, y) in {5: (50, 20), 6: (60, 20), 11: (50, 70), 12: (60, 70),
                        13: (50, 120), 14: (60, 120), 15: (50, 170), 16: (60, 170)}.items():
        pts[idx] = (float(x), float(y), 0.9)
    return Detection(bbox=tuple(float(v) for v in bbox), confidence=conf,
                     keypoints=tuple(Keypoint(*p) for p in pts))


def _engine(perfil="motor_simple_v1_experimental.json"):
    return SimpleRuleEngine(
        settings=load_shadow_rule_settings(RAIZ / "configs" / perfil))


def _run(engine, n, bbox, conf, t0=0):
    upd = None
    for i in range(n):
        upd = engine.update([_det(bbox, conf)], event_ns=t0 + i * DT, session_id="s")
    return upd


class FiltroEstaticoTest(unittest.TestCase):
    def test_desactivado_no_suprime(self):
        from dataclasses import replace as _replace
        _s = load_shadow_rule_settings(RAIZ / "configs" / "motor_simple_v1_experimental.json")
        e = SimpleRuleEngine(settings=_replace(
            _s, tracking=_replace(_s.tracking, static_filter_enabled=False)))
        upd = _run(e, 30, (100, 100, 220, 320), 0.35)
        self.assertTrue(e.filtro_activo is False)
        self.assertEqual(len(upd.tracks), 1)

    def test_suprime_estatico_bajo_tras_075s(self):
        e = _engine()
        upd = _run(e, 6, (100, 100, 220, 320), 0.35)  # ~0,4 s: aun admitido
        self.assertEqual(len(upd.tracks), 1)
        upd = _run(e, 14, (100, 100, 220, 320), 0.35, t0=6 * DT)  # >0,75 s
        self.assertEqual(len(upd.tracks), 0)
        self.assertEqual(len(e.detecciones_admitidas), 0)

    def test_libera_al_moverse(self):
        e = _engine()
        _run(e, 20, (100, 100, 220, 320), 0.35)
        upd = None
        for i in range(6):  # desplazamiento progresivo del centro
            upd = e.update([_det((100 + 30 * (i + 1), 100, 220 + 30 * (i + 1), 320), 0.35)],
                           event_ns=20 * DT + i * DT, session_id="s")
        self.assertEqual(len(upd.tracks), 1)

    def test_libera_al_subir_confianza_sostenida(self):
        e = _engine()
        _run(e, 20, (100, 100, 220, 320), 0.35)
        upd = _run(e, 45, (100, 100, 220, 320), 0.9, t0=20 * DT)
        self.assertEqual(len(upd.tracks), 1)  # det media acumulada >= 0,72

    def test_no_suprime_tumbado_estatico(self):
        e = _engine()
        # aspecto ancho (tumbado): bbox 260x130 -> aspecto 2.0 >= max_aspect
        upd = _run(e, 25, (100, 200, 360, 330), 0.35)
        self.assertEqual(len(upd.tracks), 1)

    def test_no_suprime_inmovil_con_confianza_alta(self):
        e = _engine()
        upd = _run(e, 25, (100, 100, 220, 320), 0.9)
        self.assertEqual(len(upd.tracks), 1)


    def test_cambio_de_sesion_no_hereda_supresion(self):
        e = _engine()
        upd = None
        for i in range(20):
            upd = e.update([_det((100, 100, 220, 320), 0.35)], event_ns=i * DT, session_id="s1")
        self.assertEqual(len(e.detecciones_admitidas), 0)
        upd = e.update([_det((100, 100, 220, 320), 0.35)], event_ns=0, session_id="s2")
        self.assertEqual(len(upd.tracks), 1)  # primer frame de s2: admitido

    def test_pico_aislado_no_libera(self):
        e = _engine()
        _run(e, 20, (100, 100, 220, 320), 0.35)            # suprimido
        _run(e, 1, (100, 100, 220, 320), 0.95, t0=20 * DT)  # pico aislado
        upd = _run(e, 3, (100, 100, 220, 320), 0.35, t0=21 * DT)
        self.assertEqual(len(upd.tracks), 0)               # sigue suprimido


    def test_sospechoso_no_se_dibuja_desde_el_inicio(self):
        e = _engine()
        upd = _run(e, 3, (100, 100, 220, 320), 0.35)   # ventana inicial
        self.assertEqual(len(upd.tracks), 1)            # procesado internamente
        self.assertEqual(len(e.detecciones_visibles), 0)  # pero no dibujado

    def test_fiable_se_dibuja_inmediatamente(self):
        e = _engine()
        upd = _run(e, 1, (100, 100, 220, 320), 0.9)
        self.assertEqual(len(e.detecciones_visibles), 1)

    def test_flash_ancho_baja_confianza_no_se_dibuja_en_1_2_frames(self):
        # Fantasma de 1-2 frames con caja ancha (aspecto >= 1) y confianza
        # baja: la retencion visual no debe depender del aspecto.
        e = _engine()
        visibles = []
        for i in range(3):
            e.update([_det((100, 200, 360, 330), 0.3)],
                     event_ns=i * DT, session_id="s")
            visibles.append(len(e.detecciones_visibles))
        self.assertEqual(visibles, [0, 0, 1])  # se dibuja al tercer frame

    def test_recien_nacido_confiable_ancho_se_dibuja_al_instante(self):
        e = _engine()
        e.update([_det((100, 200, 360, 330), 0.9)], event_ns=0, session_id="s")
        self.assertEqual(len(e.detecciones_visibles), 1)

    def test_sin_parpadeo_tras_quedar_validado(self):
        e = _engine()
        visibles = []
        for i in range(8):
            e.update([_det((100, 200, 360, 330), 0.3)],
                     event_ns=i * DT, session_id="s")
            visibles.append(len(e.detecciones_visibles))
        # Oculto en los 2 primeros frames y visible estable despues.
        self.assertEqual(visibles, [0, 0, 1, 1, 1, 1, 1, 1])


if __name__ == "__main__":
    unittest.main()
