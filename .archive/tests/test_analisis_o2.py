"""Tests for the S25/T39 O2 causal diagnosis over the O1 trace glue.

Synthetic summaries only: no cache, no YOLO, no motor replay here.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from experiments.s25_motor.analizar_casos_o2 import (  # noqa: E402
    classify_fn,
    classify_fp,
    construir_seleccion,
    resumen_evento,
    seleccionar_controles,
)


def _resumen_base(**overrides):
    """A clean D-shaped FN summary, overridable per case."""
    resumen = {
        "algun_raw_lying": True,
        "algun_estabilizado_lying": True,
        "candidato_primario_observado": False,
        "candidato_any_observado": True,
        "candidato_activo_al_final": True,
        "estabilizado_lying_activo_al_final": True,
        "candidato_salio_a_normal_antes_del_final": False,
        "track_candidato_desaparecido_antes_del_final": False,
        "fragmentacion_probable": False,
    }
    resumen.update(overrides)
    return resumen


class ClassifyFnTest(unittest.TestCase):
    def test_a_nunca_lying_raw_tiene_precedencia(self):
        resultado = classify_fn(
            _resumen_base(
                algun_raw_lying=False,
                algun_estabilizado_lying=False,
                candidato_primario_observado=True,
                candidato_any_observado=True,
                fragmentacion_probable=True,
            )
        )
        self.assertEqual(resultado["causa_primaria"], "A_nunca_lying_raw")
        self.assertIn("F_fragmentacion_probable", resultado["causas_secundarias"])

    def test_b_lying_raw_sin_estabilizar(self):
        resultado = classify_fn(
            _resumen_base(algun_estabilizado_lying=False)
        )
        self.assertEqual(
            resultado["causa_primaria"], "B_lying_raw_sin_estabilizar"
        )

    def test_c_estabilizado_sin_candidato(self):
        resultado = classify_fn(
            _resumen_base(
                candidato_primario_observado=False,
                candidato_any_observado=False,
                candidato_activo_al_final=False,
                estabilizado_lying_activo_al_final=True,
            )
        )
        self.assertEqual(
            resultado["causa_primaria"], "C_estabilizado_sin_candidato"
        )

    def test_d_candidato_activo_al_final(self):
        resultado = classify_fn(_resumen_base())
        self.assertEqual(
            resultado["causa_primaria"], "D_candidato_no_confirmado_al_final"
        )
        self.assertEqual(resultado["causas_secundarias"], [])

    def test_e_candidato_caducado_aunque_haya_lying_despues(self):
        resultado = classify_fn(
            _resumen_base(
                candidato_activo_al_final=False,
                estabilizado_lying_activo_al_final=True,
                candidato_salio_a_normal_antes_del_final=True,
            )
        )
        self.assertEqual(
            resultado["causa_primaria"], "E_candidato_caducado_o_limpiado"
        )

    def test_f_es_flag_secundario_sobre_la_primaria(self):
        resultado = classify_fn(
            _resumen_base(fragmentacion_probable=True)
        )
        self.assertEqual(
            resultado["causa_primaria"], "D_candidato_no_confirmado_al_final"
        )
        self.assertIn("F_fragmentacion_probable", resultado["causas_secundarias"])

    def test_sin_campos_verificables_es_no_verificable(self):
        resumen = _resumen_base()
        del resumen["algun_raw_lying"]
        resultado = classify_fn(resumen)
        self.assertEqual(resultado["causa_primaria"], "NO_VERIFICABLE")
        self.assertTrue(resultado["ambiguedades"])

    def test_multiples_episodios_quedan_ambiguos(self):
        resultado = classify_fn(
            _resumen_base(candidato_salio_a_normal_antes_del_final=True)
        )
        # Both an earlier exit and an end-active candidate fit: primary follows
        # the end state (D) and the conflict is listed for visual review.
        self.assertEqual(
            resultado["causa_primaria"], "D_candidato_no_confirmado_al_final"
        )
        self.assertTrue(resultado["ambiguedades"])


def _eventos(dataset, prefijo, n):
    return [
        {
            "event_id": f"{prefijo}_{i:03d}",
            "dataset": dataset,
            "label": "fall",
            "predicho_sombra": True,
            "escenario": "sin_etiqueta_superficie",
        }
        for i in range(n)
    ]


class SeleccionControlesTest(unittest.TestCase):
    def test_determinista_y_estratificada_por_dataset(self):
        eventos = _eventos("dataset_a", "a", 60) + _eventos("dataset_b", "b", 40)
        primera = seleccionar_controles(eventos, objetivo=40)
        segunda = seleccionar_controles(eventos, objetivo=40)

        self.assertEqual(primera, segunda)
        self.assertEqual(len(primera), 40)
        self.assertEqual(len({e["event_id"] for e in primera}), 40)
        por_dataset = {}
        for evento in primera:
            por_dataset[evento["dataset"]] = por_dataset.get(evento["dataset"], 0) + 1
        # Proportional stratification: 60/40 of 100 -> 24 / 16.
        self.assertEqual(por_dataset, {"dataset_a": 24, "dataset_b": 16})
        # Fixed stride starts at the first sorted event_id of each dataset.
        self.assertIn("a_000", {e["event_id"] for e in primera})
        self.assertIn("b_000", {e["event_id"] for e in primera})

    def test_objetivo_mayor_que_la_clase_devuelve_todos(self):
        eventos = _eventos("dataset_a", "a", 3)
        self.assertEqual(len(seleccionar_controles(eventos, objetivo=40)), 3)


class ConstruirSeleccionTest(unittest.TestCase):
    def test_clases_y_transiciones_prov_def(self):
        definitivos = [
            {"event_id": "tp_recuperado", "dataset": "d", "label": "fall",
             "predicho_sombra": True, "escenario": "sin_etiqueta_superficie"},
            {"event_id": "fn_empeorado", "dataset": "d", "label": "fall",
             "predicho_sombra": False, "escenario": "sin_etiqueta_superficie"},
            {"event_id": "tp_estable", "dataset": "d", "label": "fall",
             "predicho_sombra": True, "escenario": "sin_etiqueta_superficie"},
            {"event_id": "fp1", "dataset": "d", "label": "not_fallen",
             "predicho_sombra": True, "escenario": "sin_etiqueta_superficie"},
        ]
        provisionales = [
            {"event_id": "tp_recuperado", "predicho_sombra": False},
            {"event_id": "fn_empeorado", "predicho_sombra": True},
            {"event_id": "tp_estable", "predicho_sombra": True},
            {"event_id": "fp1", "predicho_sombra": True},
        ]
        seleccion, transiciones = construir_seleccion(
            definitivos, provisionales, objetivo_controles=40
        )
        por_id = {e["event_id"]: e for e in seleccion}
        self.assertEqual(por_id["fn_empeorado"]["clase_o2"], "FN")
        self.assertTrue(por_id["fn_empeorado"]["es_empeorado_tp_a_fn"])
        self.assertEqual(por_id["tp_recuperado"]["clase_o2"], "TP_control")
        self.assertTrue(por_id["tp_recuperado"]["es_recuperado_fn_a_tp"])
        self.assertEqual(por_id["fp1"]["clase_o2"], "FP")
        self.assertEqual(transiciones["recuperados_fn_a_tp"], ["tp_recuperado"])
        self.assertEqual(transiciones["empeorados_tp_a_fn"], ["fn_empeorado"])


class ClassifyFpTest(unittest.TestCase):
    def test_recumbente_inferido_y_track_breve(self):
        resumen = {
            "confirmacion_track_id": 7,
            "confirmacion_hits": 2,
            "confirmacion_edad_track_ns": 250_000_000,
            "confirmacion_previo_erecto_estabilizado": False,
            "confirmacion_duracion_lying_estabilizado_previa_ns": 125_000_000,
            "confirmacion_racha_lying_estabilizado_frames": 1,
        }
        resultado = classify_fp(
            resumen, escenario="sin_caida_intencional_cama"
        )
        self.assertIn(
            "recumbente_inferido_sin_erecto_previo_estabilizado",
            resultado["categorias"],
        )
        self.assertIn(
            "confirmacion_en_track_breve_hits_menor_o_igual_3",
            resultado["categorias"],
        )
        self.assertEqual(
            resultado["escenario_intencion"], "sin_caida_intencional_cama"
        )


class ResumenEventoTest(unittest.TestCase):
    def test_runs_raw_y_estabilizados_por_track(self):
        def track(pos, raw, stab):
            return {
                "record_kind": "track",
                "event_id": "ev",
                "dataset": "d",
                "label": "fall",
                "track_id": 1,
                "frame_position": pos,
                "timestamp_ns": pos * 125_000_000,
                "raw_posture": raw,
                "stabilized_posture": stab,
                "fall_status": "NORMAL",
                "keypoints": [[0.0, 0.0, 0.9]] * 17,
                "geometry": {
                    "left": {"hip": [0.0, 100.0]},
                    "right": {"hip": [10.0, 100.0]},
                },
                "bbox": [0.0, 0.0, 100.0, 200.0],
            }

        registros = [
            {"record_kind": "frame", "event_id": "ev", "dataset": "d",
             "label": "fall", "frame_position": 0, "timestamp_ns": 0,
             "fall_primario_evento": False, "fall_primario_status": "NORMAL",
             "n_detections_raw": 1, "n_tracks_present": 1},
            track(0, "LYING", "UNKNOWN"),
            track(1, "LYING", "LYING"),
            track(2, "LYING", "LYING"),
            {"record_kind": "frame", "event_id": "ev", "dataset": "d",
             "label": "fall", "frame_position": 1, "timestamp_ns": 125_000_000,
             "fall_primario_evento": False, "fall_primario_status": "NORMAL",
             "n_detections_raw": 1, "n_tracks_present": 1},
            {"record_kind": "frame", "event_id": "ev", "dataset": "d",
             "label": "fall", "frame_position": 2, "timestamp_ns": 250_000_000,
             "fall_primario_evento": False, "fall_primario_status": "NORMAL",
             "n_detections_raw": 1, "n_tracks_present": 1},
        ]
        resumen = resumen_evento(registros)
        self.assertTrue(resumen["algun_raw_lying"])
        self.assertEqual(resumen["raw_lying_longest_frames"], 3)
        self.assertEqual(resumen["estabilizado_lying_longest_frames"], 2)
        self.assertEqual(resumen["estabilizado_lying_longest_ns"], 125_000_000)
        self.assertFalse(resumen["predicho_primario"])


if __name__ == "__main__":
    unittest.main()
