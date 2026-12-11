"""Tests for the S26/T50 C2 diagnostic classifiers and selection.

Synthetic summary dicts only: no cache, no visor config file, no motor
replay. The pure functions under test live in
``experiments/s25_motor/diagnostico_c2_s26.py``.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from experiments.s25_motor.diagnostico_c2_s26 import (
    clasificar_fn_c2,
    clasificar_fp_c2,
    construir_seleccion_c2,
    identificar_config_por_overlay,
    seleccionar_controles,
)

OVERLAY_C2 = {
    "posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.8},
    "fall": {"min_motion_window_ns": 100000000},
}


def _resumen_fn(**overrides):
    resumen = {
        "event_id": "ev_fn",
        "dataset": "fallvision",
        "escenario": "caida_de_pie",
        "label": "fall",
        "n_frames": 100,
        "algun_raw_lying": True,
        "algun_estabilizado_lying": True,
        "fragmentacion_probable": False,
        "hay_activacion_trace": False,
        "hay_confirmado_trace": False,
        "hay_caducado_trace": False,
        "hay_recuperacion_trace": False,
        "candidato_tardio": False,
        "elapsed_candidato_al_final_ns": 1_000_000_000,
        "lying_confirmation_ns": 62_500_000,
    }
    resumen.update(overrides)
    return resumen


def _resumen_fp(**overrides):
    resumen = {
        "event_id": "ev_fp",
        "dataset": "fallvision",
        "escenario": "sin_caida_intencional_cama",
        "label": "not_fallen",
        "confirmacion_track_id": 3,
        "confirmacion_trace_track_id": 3,
        "confirmacion_criterio": "primario",
        "confirmacion_posicion": 40,
        "confirmacion_timestamp_ns": 5_000_000_000,
        "confirmacion_hits": 12,
        "confirmacion_edad_track_ns": 2_000_000_000,
        "confirmacion_previo_erecto_estabilizado": True,
        "confirmacion_duracion_lying_estabilizado_previa_ns": 500_000_000,
        "confirmacion_frames_lying_estabilizado_previos": 4,
        "confirmacion_racha_lying_estabilizado_frames": 5,
        "activacion_confirmante_track_id": 3,
        "activacion_confirmante_source": "paired_vertical",
        "activacion_confirmante_posicion": 36,
        "activacion_confirmante_timestamp_ns": 4_500_000_000,
        "activacion_confirmante_descent_fired": True,
        "activacion_confirmante_shoulder_speed_fired": True,
        "activacion_confirmante_trunk_rotation_fired": True,
        "activacion_confirmante_compression_fired": False,
        "activacion_confirmante_posture_cue_fired": True,
    }
    resumen.update(overrides)
    return resumen


class ClasificarFnC2Test(unittest.TestCase):
    def test_a_nunca_lying_raw(self):
        resultado = clasificar_fn_c2(
            _resumen_fn(algun_raw_lying=False, algun_estabilizado_lying=False)
        )
        self.assertEqual(resultado["causa_primaria"], "A_nunca_lying_raw")

    def test_b_raw_sin_estabilizar(self):
        resultado = clasificar_fn_c2(
            _resumen_fn(algun_raw_lying=True, algun_estabilizado_lying=False)
        )
        self.assertEqual(resultado["causa_primaria"], "B_raw_sin_estabilizar")

    def test_c_estabilizado_sin_candidato(self):
        resultado = clasificar_fn_c2(_resumen_fn())
        self.assertEqual(
            resultado["causa_primaria"], "C_estabilizado_sin_candidato"
        )

    def test_d_tardio_por_posicion(self):
        resultado = clasificar_fn_c2(
            _resumen_fn(
                hay_activacion_trace=True,
                candidato_tardio=True,
            )
        )
        self.assertEqual(
            resultado["causa_primaria"], "D_candidato_tardio_sin_confirmar"
        )
        self.assertTrue(resultado["detalle_candidato"]["fits_d_tardio"])

    def test_d_tardio_prevalece_sobre_e_con_secundaria_e(self):
        resultado = clasificar_fn_c2(
            _resumen_fn(
                hay_activacion_trace=True,
                candidato_tardio=True,
                hay_caducado_trace=True,
            )
        )
        self.assertEqual(
            resultado["causa_primaria"], "D_candidato_tardio_sin_confirmar"
        )
        self.assertIn(
            "E_candidato_caducado_o_rechazado", resultado["causas_secundarias"]
        )

    def test_e_por_caducidad(self):
        resultado = clasificar_fn_c2(
            _resumen_fn(
                hay_activacion_trace=True,
                hay_caducado_trace=True,
            )
        )
        self.assertEqual(
            resultado["causa_primaria"], "E_candidato_caducado_o_rechazado"
        )

    def test_e_por_recuperacion_observada(self):
        resultado = clasificar_fn_c2(
            _resumen_fn(
                hay_activacion_trace=True,
                hay_recuperacion_trace=True,
            )
        )
        self.assertEqual(
            resultado["causa_primaria"], "E_candidato_caducado_o_rechazado"
        )

    def test_e_prevalece_sobre_d_solo_por_elapsed(self):
        resultado = clasificar_fn_c2(
            _resumen_fn(
                hay_activacion_trace=True,
                hay_caducado_trace=True,
                candidato_tardio=False,
                elapsed_candidato_al_final_ns=31_250_000,
            )
        )
        self.assertEqual(
            resultado["causa_primaria"], "E_candidato_caducado_o_rechazado"
        )
        self.assertIn(
            "D_candidato_tardio_sin_confirmar", resultado["causas_secundarias"]
        )

    def test_d_solo_por_elapsed_menor_que_confirmacion(self):
        resultado = clasificar_fn_c2(
            _resumen_fn(
                hay_activacion_trace=True,
                candidato_tardio=False,
                elapsed_candidato_al_final_ns=31_250_000,
            )
        )
        self.assertEqual(
            resultado["causa_primaria"], "D_candidato_tardio_sin_confirmar"
        )
        self.assertTrue(resultado["detalle_candidato"]["fits_d_elapsed"])

    def test_f_es_solo_secundario_y_coexiste(self):
        resultado = clasificar_fn_c2(
            _resumen_fn(fragmentacion_probable=True)
        )
        self.assertEqual(
            resultado["causa_primaria"], "C_estabilizado_sin_candidato"
        )
        self.assertIn(
            "F_fragmentacion_probable", resultado["causas_secundarias"]
        )

        resultado_e = clasificar_fn_c2(
            _resumen_fn(
                hay_activacion_trace=True,
                hay_caducado_trace=True,
                fragmentacion_probable=True,
            )
        )
        self.assertEqual(
            resultado_e["causa_primaria"], "E_candidato_caducado_o_rechazado"
        )
        self.assertIn(
            "F_fragmentacion_probable", resultado_e["causas_secundarias"]
        )

    def test_no_verificable_si_candidato_activo_sin_tardanza_ni_caducidad(self):
        resultado = clasificar_fn_c2(
            _resumen_fn(
                hay_activacion_trace=True,
                candidato_tardio=False,
                elapsed_candidato_al_final_ns=2_000_000_000,
            )
        )
        self.assertEqual(resultado["causa_primaria"], "NO_VERIFICABLE")
        self.assertTrue(resultado["ambiguedades"])

    def test_no_verificable_si_confirmado_sin_primario(self):
        resultado = clasificar_fn_c2(
            _resumen_fn(hay_activacion_trace=True, hay_confirmado_trace=True)
        )
        self.assertEqual(resultado["causa_primaria"], "NO_VERIFICABLE")

    def test_no_verificable_si_falta_campo_requerido(self):
        resumen = _resumen_fn(hay_activacion_trace=True)
        del resumen["lying_confirmation_ns"]
        resultado = clasificar_fn_c2(resumen)
        self.assertEqual(resultado["causa_primaria"], "NO_VERIFICABLE")
        self.assertTrue(
            any("lying_confirmation_ns" in a for a in resultado["ambiguedades"])
        )

    def test_no_verificable_si_algun_campo_es_none(self):
        resultado = clasificar_fn_c2(_resumen_fn(algun_raw_lying=None))
        self.assertEqual(resultado["causa_primaria"], "NO_VERIFICABLE")

    def test_a_con_activacion_registra_ambiguedad(self):
        resultado = clasificar_fn_c2(
            _resumen_fn(
                algun_raw_lying=False,
                algun_estabilizado_lying=False,
                hay_activacion_trace=True,
            )
        )
        self.assertEqual(resultado["causa_primaria"], "A_nunca_lying_raw")
        self.assertTrue(resultado["ambiguedades"])


class ClasificarFpC2Test(unittest.TestCase):
    def test_recumbent_y_run_breve(self):
        resultado = clasificar_fp_c2(
            _resumen_fp(
                activacion_confirmante_source="recumbent",
                activacion_confirmante_descent_fired=None,
                activacion_confirmante_shoulder_speed_fired=None,
                activacion_confirmante_trunk_rotation_fired=None,
                activacion_confirmante_compression_fired=None,
                activacion_confirmante_posture_cue_fired=None,
                confirmacion_racha_lying_estabilizado_frames=1,
                confirmacion_hits=2,
                confirmacion_previo_erecto_estabilizado=False,
            )
        )
        self.assertIn("activacion_recumbent", resultado["categorias"])
        self.assertIn(
            "confirmacion_run_estabilizado_breve_racha_menor_o_igual_1",
            resultado["categorias"],
        )
        self.assertIn(
            "confirmacion_sin_erecto_estabilizado_previo",
            resultado["categorias"],
        )
        self.assertEqual(
            resultado["track_confirmante"]["fuente_activacion"], "recumbent"
        )
        self.assertEqual(
            resultado["escenario_intencion"], "sin_caida_intencional_cama"
        )

    def test_paired_sin_run_breve(self):
        resultado = clasificar_fp_c2(_resumen_fp())
        self.assertIn("activacion_paired_vertical", resultado["categorias"])
        self.assertNotIn(
            "confirmacion_run_estabilizado_breve_racha_menor_o_igual_1",
            resultado["categorias"],
        )
        self.assertEqual(
            resultado["track_confirmante"]["fuente_activacion"],
            "paired_vertical",
        )

    def test_single_vertical_cue(self):
        resultado = clasificar_fp_c2(
            _resumen_fp(activacion_confirmante_source="single_vertical_cue")
        )
        self.assertIn(
            "activacion_single_vertical_cue", resultado["categorias"]
        )

    def test_sin_track_confirmante_es_no_verificable(self):
        resultado = clasificar_fp_c2(
            _resumen_fp(
                confirmacion_track_id=None,
                confirmacion_trace_track_id=None,
                activacion_confirmante_source=None,
            )
        )
        self.assertIn(
            "NO_VERIFICABLE_sin_track_confirmante_en_trazas",
            resultado["categorias"],
        )
        self.assertIsNone(resultado["track_confirmante"]["fuente_activacion"])

    def test_fuente_no_identificada_con_track_presente(self):
        resultado = clasificar_fp_c2(
            _resumen_fp(activacion_confirmante_source=None)
        )
        self.assertIn(
            "activacion_fuente_no_identificada_en_traza_confirmante",
            resultado["categorias"],
        )


class SeleccionC2Test(unittest.TestCase):
    def _tabla_falsa(self):
        eventos = []
        # 10 fall in ds_a, 10 fall in ds_b; 6 not_fallen in ds_a.
        for dataset, prefijo in (("ds_a", "a"), ("ds_b", "b")):
            for i in range(10):
                eventos.append(
                    {
                        "event_id": f"{dataset}__{prefijo}fall{i:02d}",
                        "dataset": dataset,
                        "escenario": "caida_de_pie",
                        "label": "fall",
                        # BASE misses the first two of each dataset;
                        # C2 recovers one of them (i=0) and loses none.
                        "pred_base": i >= 2,
                        "pred_c2": i >= 1,
                    }
                )
        for i in range(6):
            eventos.append(
                {
                    "event_id": f"ds_a__aneg{i:02d}",
                    "dataset": "ds_a",
                    "escenario": "sin_caida_actividades_de_pie",
                    "label": "not_fallen",
                    "pred_base": i == 0,
                    "pred_c2": i < 2,
                }
            )
        for i in range(6):
            eventos.append(
                {
                    "event_id": f"ds_b__bneg{i:02d}",
                    "dataset": "ds_b",
                    "escenario": "sin_caida_actividades_de_pie",
                    "label": "not_fallen",
                    "pred_base": False,
                    "pred_c2": i == 0,
                }
            )
        return eventos

    def test_stride_determinista_sobre_ids_falsos(self):
        eventos = [
            {"event_id": f"ds__ev{i:03d}", "dataset": "ds"}
            for i in range(20, 0, -1)
        ]
        primera = [e["event_id"] for e in seleccionar_controles(eventos, 5)]
        segunda = [e["event_id"] for e in seleccionar_controles(eventos, 5)]
        self.assertEqual(primera, segunda)
        # Sorted ids ev001..ev020, quota 5: floor(i*20/5) -> ev001,005,009,013,017.
        self.assertEqual(
            primera,
            ["ds__ev001", "ds__ev005", "ds__ev009", "ds__ev013", "ds__ev017"],
        )

    def test_construir_seleccion_es_determinista_y_fuerza_recuperados(self):
        tabla = self._tabla_falsa()
        seleccion1, info1 = construir_seleccion_c2(tabla, objetivo_controles=4)
        seleccion2, info2 = construir_seleccion_c2(tabla, objetivo_controles=4)
        self.assertEqual(
            [e["event_id"] for e in seleccion1],
            [e["event_id"] for e in seleccion2],
        )
        self.assertEqual(info1, info2)

        por_id = {e["event_id"]: e for e in seleccion1}
        # C2: fall TP = 18 (9+9), FN = 2 (i=0 each dataset).
        self.assertEqual(info1["conteos_tabulares"]["C2"]["tp"], 18)
        self.assertEqual(info1["conteos_tabulares"]["C2"]["fn"], 2)
        self.assertEqual(info1["conteos_tabulares"]["C2"]["fp"], 3)
        self.assertEqual(info1["conteos_tabulares"]["C2"]["tn"], 9)
        self.assertEqual(info1["conteos_por_clase"]["FN_C2"], 2)
        self.assertEqual(info1["conteos_por_clase"]["FP_C2"], 3)
        self.assertEqual(
            info1["transiciones"]["recuperados_fnbase_tpc2"],
            ["ds_a__afall01", "ds_b__bfall01"],
        )
        self.assertEqual(info1["transiciones"]["empeorados_tpbase_fnc2"], [])
        # Recovered events are forced into TP controls.
        for event_id in info1["transiciones"]["recuperados_fnbase_tpc2"]:
            self.assertIn(event_id, por_id)
            self.assertEqual(por_id[event_id]["clase_s26"], "TP_control")
            self.assertTrue(por_id[event_id]["es_recuperado_fnbase_tpc2"])
        # FN_C2 census is complete.
        self.assertEqual(por_id["ds_a__afall00"]["clase_s26"], "FN_C2")

    def test_identificar_config_por_overlay(self):
        fuente = {
            "id_base": {"overlay": {}},
            "id_c2": {"overlay": OVERLAY_C2},
            "id_otro": {"overlay": {"posture": {"lying_trunk_min_deg": 25}}},
        }
        self.assertEqual(
            identificar_config_por_overlay(fuente, {}), "id_base"
        )
        self.assertEqual(
            identificar_config_por_overlay(fuente, OVERLAY_C2), "id_c2"
        )
        with self.assertRaises(ValueError):
            identificar_config_por_overlay(
                fuente, {"fall": {"min_motion_window_ns": 999}}
            )
        duplicada = {
            "id1": {"overlay": {}},
            "id2": {"overlay": {}},
        }
        with self.assertRaises(ValueError):
            identificar_config_por_overlay(duplicada, {})


if __name__ == "__main__":
    unittest.main()
