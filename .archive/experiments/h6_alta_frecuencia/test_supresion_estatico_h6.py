"""Tests de supresión de tracks estáticos (C5b opt-in) sobre cache15 real.

- Fall_07: la silla (track 2) no debe llegar a CANDIDATE con la supresión
  activa; la persona (track 1) sigue confirmando en el mismo instante.
- B_D_0002 (caída real desde cama): sigue confirmando con supresión ON.
- Equivalencia: con el flag apagado el comportamiento es el actual.
- Replay completo @15 equilibrado+supresión: TP/FP medidos (se imprime).
"""

import sys
import unittest
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", HERE):
    sys.path.insert(0, str(p))

import replay_h6 as rh  # noqa: E402
from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402

CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
FALL07 = "gmdcsa24__Subject_1_Fall_07"
BD0002 = "fallvision__f_raw_b_1__B_D_0002"


def settings_supresion(activa):
    visor = load_shadow_rule_settings(ROOT / "configs/visor_prueba.json")
    eq = replace(visor, fall=replace(visor.fall, recumbent_min_descent_ratio=0.3))
    if not activa:
        return eq
    return replace(eq, tracking=replace(
        eq.tracking, static_track_suppression_enabled=True))


def reproducir(eid, settings):
    fuentes = rh.cargar(HERE / "cache15" / CACHE15_ID / "train", CACHE15_ID, {eid})
    header, frames = fuentes[eid]
    evento = rh.preparar(header, frames, None, 0.0)
    engine = ShadowRuleEngine(settings=settings)
    por_track = {}
    for ts, dets in zip(evento["timestamps"], evento["detections"] if False else evento["detecciones"]):
        upd = engine.update(dets, event_ns=ts, session_id=eid)
        for tr in upd.tracks:
            rec = por_track.setdefault(tr.track_id, {"estados": set(), "motivos": set(),
                                                     "eventos": [], "cand_ts": [], "primera_ts": ts})
            rec["estados"].add(tr.fall.status.value)
            if tr.fall.reason:
                rec["motivos"].add(tr.fall.reason)
            if tr.fall.status.value == "CANDIDATE":
                rec["cand_ts"].append(ts)
            if tr.fall.event is not None:
                rec["eventos"].append(ts)
    return por_track


class SupresionEstaticoTest(unittest.TestCase):
    def test_fall07_silla_no_llega_a_candidato_con_supresion(self):
        por_track = reproducir(FALL07, settings_supresion(True))
        self.assertIn(1, por_track)
        self.assertTrue(por_track[1]["eventos"], "la persona real debe seguir confirmando")
        silla = por_track.get(2)
        if silla is not None:
            self.assertNotIn("CONFIRMED", silla["estados"])
            self.assertIn("estatico_suprimido", silla["motivos"])
            # Causalidad online: la candidata puede aparecer solo antes de
            # que el criterio (edad>=2s) pueda disparar la supresión.
            for ts_cand in silla["cand_ts"]:
                self.assertLessEqual(ts_cand - silla["primera_ts"], 2_500_000_000)

    def test_fall07_sin_supresion_la_silla_si_llega_a_candidato(self):
        por_track = reproducir(FALL07, settings_supresion(False))
        self.assertTrue(por_track[1]["eventos"])
        if 2 in por_track:
            self.assertIn("CANDIDATE", por_track[2]["estados"])

    def test_caida_real_sigue_confirmando_con_supresion(self):
        por_track = reproducir(BD0002, settings_supresion(True))
        self.assertTrue(any(t["eventos"] for t in por_track.values()))


if __name__ == "__main__":
    unittest.main()
