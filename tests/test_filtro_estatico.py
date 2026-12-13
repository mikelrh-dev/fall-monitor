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

    def test_nuevo_id_en_mismo_sitio_hereda_supresion(self):
        # En camara el tracker cambia de ID sobre el mismo objeto estatico
        # (ropa al salir/entrar): la sospecha debe sobrevivir al ID.
        from fallmonitor.reglas.filtro_estatico import FiltroEstaticoPistas
        f = FiltroEstaticoPistas(enabled=True, min_dur_ns=400_000_000)
        det = _det((100, 100, 220, 320), 0.35)
        for i in range(8):
            f.actualizar(1, det, i * DT)
        f.limpiar(set(), event_ns=8 * DT)  # el track 1 desaparece
        self.assertFalse(f.actualizar(2, det, 9 * DT))  # hereda supresion
        self.assertFalse(f.visible(2, 9 * DT))

    def test_nuevo_id_lejos_no_hereda_supresion(self):
        from fallmonitor.reglas.filtro_estatico import FiltroEstaticoPistas
        f = FiltroEstaticoPistas(enabled=True, min_dur_ns=400_000_000)
        det = _det((100, 100, 220, 320), 0.35)
        for i in range(8):
            f.actualizar(1, det, i * DT)
        f.limpiar(set(), event_ns=8 * DT)
        lejos = _det((500, 100, 620, 320), 0.35)
        self.assertTrue(f.actualizar(2, lejos, 9 * DT))

    def test_resumen_expone_las_stats_que_deciden_la_supresion(self):
        # Diagnostico en vivo: hay que ver que condicion de la conjuncion
        # impide suprimir un fantasma persistente, sin adivinar.
        from fallmonitor.reglas.filtro_estatico import FiltroEstaticoPistas
        f = FiltroEstaticoPistas(enabled=True, min_dur_ns=400_000_000)
        det = _det((100, 100, 220, 320), 0.35)
        for i in range(8):
            f.actualizar(7, det, i * DT)
        r = f.resumen(7, 7 * DT)
        self.assertEqual(r["n"], 8)
        self.assertAlmostEqual(r["det_mean"], 0.35)
        self.assertAlmostEqual(r["aspect_mean"], 120 / 220)
        self.assertAlmostEqual(r["rango_rel"], 0.0)
        self.assertTrue(r["suprimido"])
        self.assertAlmostEqual(r["edad_s"], 7 * DT / 1e9)
        self.assertIsNone(f.resumen(99, 0))

    def test_rango_reciente_suprime_tras_quedarse_quieto(self):
        # El rango historico nunca decae: si el track nacio moviendose,
        # bloqueaba la supresion para siempre aunque luego estuviera
        # estatico minutos. Debe contar solo la ventana reciente.
        from fallmonitor.reglas.filtro_estatico import FiltroEstaticoPistas
        f = FiltroEstaticoPistas(enabled=True, min_dur_ns=400_000_000)
        det_a = _det((100, 100, 220, 320), 0.35)
        det_b = _det((170, 100, 290, 320), 0.35)
        t = 0
        for det in [det_a] * 3 + [det_b] * 3:
            f.actualizar(1, det, t)
            t += DT
        admitido = True
        for _ in range(40):  # >2 s quieto en det_b
            admitido = f.actualizar(1, det_b, t)
            t += DT
        self.assertFalse(admitido)
        self.assertFalse(f.visible(1, t))

    def test_reaparicion_tras_hueco_sigue_suprimida(self):
        # Equivalente a nivel motor: suprimido, el tracker pasa a otra
        # deteccion lejana (el ID original caduca en el filtro) y la
        # primera deteccion reaparece en el mismo sitio con ID nuevo.
        e = _engine()
        _run(e, 20, (100, 100, 220, 320), 0.35)
        _run(e, 15, (500, 100, 620, 320), 0.9, t0=20 * DT)
        upd = _run(e, 3, (100, 100, 220, 320), 0.35, t0=35 * DT)
        self.assertEqual(len(upd.tracks), 0)


if __name__ == "__main__":
    unittest.main()
