"""Tests de los helpers puros del diagnóstico de continuidad S28/F0.

Solo filas sintéticas con la forma del glue de trazas (S25 + instrumentación
S-A): sin caché, sin motor y sin ficheros de configuración. Las funciones bajo
prueba viven en ``experiments/s28/diagnostico_continuidad_s28.py``.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from experiments.s28.diagnostico_continuidad_s28 import (
    UMBRAL_GAP_CORTO_NS,
    UMBRAL_GAP_LARGO_NS,
    clasificar_fn,
    contar_outcomes,
    huecos_mismo_id,
    muertes_y_renacimientos,
    resumen_deteccion_final,
    resumen_evento_config,
    verificar_ancla,
)


def _fila_track(
    track_id: int,
    posicion: int,
    timestamp_ns: int,
    *,
    fall_event_ns: int | None = None,
    outcome: str | None = None,
    gap_frames: int | None = None,
    gap_ns: int | None = None,
) -> dict:
    return {
        "record_kind": "track",
        "track_id": track_id,
        "frame_position": posicion,
        "timestamp_ns": timestamp_ns,
        "fall_event_ns": fall_event_ns,
        "fall_candidate_trace": (
            {"candidate_outcome": outcome} if outcome is not None else None
        ),
        "glue_frames_since_track_seen": gap_frames,
        "glue_dt_since_track_last_seen_ns": gap_ns,
    }


def _fila_ausente(
    track_id: int, posicion: int, timestamp_ns: int, outcome: str
) -> dict:
    return {
        "record_kind": "absent_track",
        "track_id": track_id,
        "frame_position": posicion,
        "timestamp_ns": timestamp_ns,
        "fall_candidate_trace": {"candidate_outcome": outcome},
    }


def _fila_frame(
    posicion: int,
    timestamp_ns: int,
    *,
    detecciones: int,
    tracks_empty: bool = False,
) -> dict:
    return {
        "record_kind": "frame",
        "frame_position": posicion,
        "timestamp_ns": timestamp_ns,
        "n_detections_raw": detecciones,
        "tracks_empty": tracks_empty,
    }


class HuecosMismoIdTest(unittest.TestCase):
    def test_track_continuo_sin_huecos(self):
        filas = [
            _fila_track(1, 0, 0, gap_frames=None),
            _fila_track(1, 1, 100, gap_frames=1, gap_ns=100),
            _fila_track(1, 2, 200, gap_frames=1, gap_ns=100),
        ]

        resumen = huecos_mismo_id(filas)

        self.assertEqual(resumen["n_reapariciones"], 0)
        self.assertIsNone(resumen["max_gap_frames"])
        self.assertIsNone(resumen["max_gap_ns"])
        self.assertEqual(resumen["n_gaps_gt_350ms"], 0)
        self.assertEqual(resumen["n_gaps_gt_750ms"], 0)

    def test_reaparicion_tras_ausencia_cuenta_como_hueco(self):
        filas = [
            _fila_track(1, 0, 0),
            _fila_track(1, 4, 400_000_000, gap_frames=4, gap_ns=400_000_000),
        ]

        resumen = huecos_mismo_id(filas)

        self.assertEqual(resumen["n_reapariciones"], 1)
        self.assertEqual(resumen["max_gap_frames"], 4)
        self.assertEqual(resumen["max_gap_ns"], 400_000_000)
        self.assertEqual(resumen["n_gaps_gt_350ms"], 1)
        self.assertEqual(resumen["n_gaps_gt_750ms"], 0)

    def test_umbrales_de_tiempo_se_cuentan_por_gap(self):
        filas = [
            _fila_track(1, 0, 0),
            _fila_track(1, 2, 300_000_000, gap_frames=2, gap_ns=300_000_000),
            _fila_track(1, 5, 700_000_000, gap_frames=3, gap_ns=400_000_000),
            _fila_track(1, 9, 1_500_000_000, gap_frames=4, gap_ns=800_000_000),
        ]

        resumen = huecos_mismo_id(filas)

        self.assertEqual(resumen["n_reapariciones"], 3)
        self.assertEqual(resumen["max_gap_frames"], 4)
        self.assertEqual(resumen["max_gap_ns"], 800_000_000)
        self.assertEqual(resumen["n_gaps_gt_350ms"], 2)
        self.assertEqual(resumen["n_gaps_gt_750ms"], 1)

    def test_tracks_distintos_no_se_mezclan(self):
        filas = [
            _fila_track(1, 0, 0),
            _fila_track(2, 1, 100),
            _fila_track(1, 2, 200, gap_frames=1, gap_ns=200),
            _fila_track(2, 8, 800_000_000, gap_frames=7, gap_ns=700_000_000),
        ]

        resumen = huecos_mismo_id(filas)

        self.assertEqual(resumen["n_reapariciones"], 1)
        self.assertEqual(resumen["max_gap_ns"], 700_000_000)

    def test_deriva_del_hueco_si_faltan_campos_del_glue(self):
        filas = [
            _fila_track(1, 0, 0),
            _fila_track(1, 3, 500_000_000),
        ]

        resumen = huecos_mismo_id(filas)

        self.assertEqual(resumen["n_reapariciones"], 1)
        self.assertEqual(resumen["max_gap_frames"], 3)
        self.assertEqual(resumen["max_gap_ns"], 500_000_000)


class MuertesYRenacimientosTest(unittest.TestCase):
    def test_muerte_y_renacimiento_dentro_de_un_segundo(self):
        filas = [
            _fila_track(1, 0, 0),
            _fila_track(1, 3, 300_000_000),
            _fila_track(2, 5, 500_000_000),
            _fila_track(2, 8, 800_000_000),
        ]

        resumen = muertes_y_renacimientos(filas, ultima_posicion=9)

        self.assertEqual(resumen["n_tracks"], 2)
        # Ambos tracks desaparecen antes del final del evento.
        self.assertEqual(resumen["n_muertes"], 2)
        # El track 2 nace 200 ms después de la muerte del track 1.
        self.assertEqual(resumen["n_renacimientos_sospechosos"], 1)
        sospechoso = resumen["sospechosos"][0]
        self.assertEqual(sospechoso["muerto"], 1)
        self.assertEqual(sospechoso["renacido"], 2)
        self.assertEqual(sospechoso["delta_ns"], 200_000_000)

    def test_track_vivo_al_final_no_es_muerte(self):
        filas = [
            _fila_track(1, 0, 0),
            _fila_track(1, 9, 900_000_000),
        ]

        resumen = muertes_y_renacimientos(filas, ultima_posicion=9)

        self.assertEqual(resumen["n_muertes"], 0)
        self.assertEqual(resumen["n_renacimientos_sospechosos"], 0)

    def test_renacimiento_tardio_no_es_sospechoso(self):
        filas = [
            _fila_track(1, 0, 0),
            _fila_track(1, 2, 200_000_000),
            _fila_track(2, 15, 1_500_000_000),
        ]

        resumen = muertes_y_renacimientos(filas, ultima_posicion=16)

        self.assertEqual(resumen["n_muertes"], 2)
        self.assertEqual(resumen["n_renacimientos_sospechosos"], 0)


class ResumenDeteccionFinalTest(unittest.TestCase):
    def test_final_veinte_por_ciento_sin_detecciones(self):
        frames = [
            _fila_frame(posicion, posicion * 100, detecciones=2)
            for posicion in range(8)
        ] + [
            _fila_frame(8, 800, detecciones=0),
            _fila_frame(9, 900, detecciones=0, tracks_empty=True),
        ]

        resumen = resumen_deteccion_final(frames)

        self.assertEqual(resumen["n_frames_final"], 2)
        self.assertEqual(resumen["n_final_det0"], 2)
        self.assertTrue(resumen["sin_deteccion_final"])
        self.assertEqual(resumen["trailing_det0_frames"], 2)
        self.assertTrue(resumen["final_frame_det0"])
        self.assertTrue(resumen["tracks_empty_final"])

    def test_una_deteccion_final_rompe_la_ausencia(self):
        frames = [
            _fila_frame(posicion, posicion * 100, detecciones=1)
            for posicion in range(9)
        ] + [_fila_frame(9, 900, detecciones=1)]

        resumen = resumen_deteccion_final(frames)

        self.assertEqual(resumen["n_final_det0"], 0)
        self.assertFalse(resumen["sin_deteccion_final"])
        self.assertEqual(resumen["trailing_det0_frames"], 0)
        self.assertFalse(resumen["final_frame_det0"])

    def test_evento_corto_usa_al_menos_el_ultimo_frame(self):
        frames = [
            _fila_frame(0, 0, detecciones=2),
            _fila_frame(1, 100, detecciones=2),
            _fila_frame(2, 200, detecciones=0),
        ]

        resumen = resumen_deteccion_final(frames)

        self.assertEqual(resumen["n_frames_final"], 1)
        self.assertTrue(resumen["sin_deteccion_final"])

    def test_racha_final_parcial_cuenta_frames_det0(self):
        frames = [
            _fila_frame(posicion, posicion * 100, detecciones=0)
            for posicion in range(8)
        ] + [
            _fila_frame(8, 800, detecciones=0),
            _fila_frame(9, 900, detecciones=1),
        ]

        resumen = resumen_deteccion_final(frames)

        self.assertEqual(resumen["n_final_det0"], 1)
        self.assertFalse(resumen["sin_deteccion_final"])
        self.assertEqual(resumen["trailing_det0_frames"], 0)


class ContarOutcomesTest(unittest.TestCase):
    def test_cuenta_trazas_de_track_y_ausencia(self):
        filas = [
            _fila_track(1, 0, 0, outcome="activado"),
            _fila_track(1, 1, 100, outcome="candidato_en_curso"),
            _fila_track(1, 2, 200, outcome="confirmado"),
            _fila_track(1, 3, 300, outcome="hueco_temporal"),
            _fila_ausente(1, 4, 400, "track_expirado"),
            _fila_ausente(2, 4, 400, "track_ausente"),
        ]

        resumen = contar_outcomes(filas)

        self.assertEqual(resumen["n_activaciones"], 1)
        self.assertEqual(resumen["outcomes"]["activado"], 1)
        self.assertEqual(resumen["outcomes"]["hueco_temporal"], 1)
        self.assertEqual(resumen["outcomes"]["track_expirado"], 1)
        self.assertEqual(resumen["outcomes"]["track_ausente"], 1)

    def test_filas_frame_no_se_cuentan_para_evitar_duplicados(self):
        filas = [
            _fila_track(1, 0, 0, outcome="hueco_temporal"),
            {
                "record_kind": "frame",
                "frame_position": 0,
                "timestamp_ns": 0,
                "fall_primario_candidate_trace": {
                    "candidate_outcome": "hueco_temporal"
                },
            },
        ]

        resumen = contar_outcomes(filas)

        self.assertEqual(resumen["outcomes"]["hueco_temporal"], 1)

    def test_trazas_ausentes_no_se_inventan(self):
        resumen = contar_outcomes([_fila_track(1, 0, 0)])

        self.assertEqual(resumen["outcomes"], {})
        self.assertEqual(resumen["n_activaciones"], 0)


class ClasificarFnTest(unittest.TestCase):
    def _marcadores(self, **overrides) -> dict:
        marcadores = {
            "n_absent_expirado": 0,
            "outcomes": {},
            "n_activaciones": 0,
            "fragmentacion_s26": None,
            "sin_deteccion_final": False,
        }
        marcadores.update(overrides)
        return marcadores

    def test_expiracion_con_candidato(self):
        self.assertEqual(
            clasificar_fn(self._marcadores(n_absent_expirado=1)),
            "EXPIRACION_TRACK_CON_CANDIDATO",
        )

    def test_reset_por_hueco_temporal(self):
        self.assertEqual(
            clasificar_fn(
                self._marcadores(outcomes={"hueco_temporal": 1})
            ),
            "RESET_DETECTOR_HUECO",
        )

    def test_candidato_caducado(self):
        self.assertEqual(
            clasificar_fn(
                self._marcadores(outcomes={"candidato_caducado": 1})
            ),
            "CADUCADO_O_RECUPERACION",
        )

    def test_recuperacion_observada(self):
        self.assertEqual(
            clasificar_fn(
                self._marcadores(outcomes={"recuperacion_observada": 1})
            ),
            "CADUCADO_O_RECUPERACION",
        )

    def test_fragmentado_por_activaciones(self):
        self.assertEqual(
            clasificar_fn(self._marcadores(n_activaciones=3)),
            "FRAGMENTADO",
        )

    def test_fragmentado_por_flag_s26(self):
        self.assertEqual(
            clasificar_fn(
                self._marcadores(n_activaciones=1, fragmentacion_s26=True)
            ),
            "FRAGMENTADO",
        )

    def test_sin_deteccion_final(self):
        self.assertEqual(
            clasificar_fn(self._marcadores(sin_deteccion_final=True)),
            "SIN_DETECCION_FINAL",
        )

    def test_sin_marcadores(self):
        self.assertEqual(
            clasificar_fn(self._marcadores()),
            "OTRO_SIN_MARCADOR_CONTINUIDAD",
        )

    def test_prioridad_expiracion_sobre_hueco_y_ausencia_final(self):
        self.assertEqual(
            clasificar_fn(
                self._marcadores(
                    n_absent_expirado=2,
                    outcomes={"hueco_temporal": 1, "candidato_caducado": 1},
                    n_activaciones=5,
                    sin_deteccion_final=True,
                )
            ),
            "EXPIRACION_TRACK_CON_CANDIDATO",
        )

    def test_prioridad_hueco_sobre_caducado_y_fragmentado(self):
        self.assertEqual(
            clasificar_fn(
                self._marcadores(
                    outcomes={
                        "hueco_temporal": 1,
                        "candidato_caducado": 1,
                        "recuperacion_observada": 1,
                    },
                    n_activaciones=4,
                    sin_deteccion_final=True,
                )
            ),
            "RESET_DETECTOR_HUECO",
        )

    def test_prioridad_caducado_sobre_fragmentado_y_ausencia_final(self):
        self.assertEqual(
            clasificar_fn(
                self._marcadores(
                    outcomes={"candidato_caducado": 1},
                    n_activaciones=3,
                    sin_deteccion_final=True,
                )
            ),
            "CADUCADO_O_RECUPERACION",
        )

    def test_prioridad_fragmentado_sobre_ausencia_final(self):
        self.assertEqual(
            clasificar_fn(
                self._marcadores(n_activaciones=3, sin_deteccion_final=True)
            ),
            "FRAGMENTADO",
        )


class VerificarAnclaTest(unittest.TestCase):
    def test_ancla_exacta_no_devuelve_error(self):
        confusion = {"tp": 352, "fp": 47, "fn": 41, "tn": 212}
        esperado = {"tp": 352, "fp": 47, "fn": 41, "tn": 212}

        self.assertIsNone(verificar_ancla(confusion, esperado))

    def test_ancla_distinta_devuelve_mensaje_con_diffs(self):
        confusion = {"tp": 351, "fp": 47, "fn": 42, "tn": 212}
        esperado = {"tp": 352, "fp": 47, "fn": 41, "tn": 212}

        error = verificar_ancla(confusion, esperado)

        self.assertIsNotNone(error)
        self.assertIn("tp", error)
        self.assertIn("351", error)
        self.assertIn("352", error)

    def test_ancla_incompleta_devuelve_error(self):
        error = verificar_ancla({"tp": 1}, {"tp": 1, "fp": 0})

        self.assertIsNotNone(error)
        self.assertIn("fp", error)


class ResumenEventoConfigTest(unittest.TestCase):
    def _filas_fn_con_expiracion(self) -> list[dict]:
        filas = [
            _fila_frame(posicion, posicion * 100_000_000, detecciones=1)
            for posicion in range(6)
        ]
        filas += [
            _fila_frame(6, 600_000_000, detecciones=0),
            _fila_frame(7, 700_000_000, detecciones=0, tracks_empty=True),
            _fila_track(1, 0, 0),
            _fila_track(1, 1, 100_000_000),
            _fila_track(1, 2, 200_000_000, outcome="activado"),
            _fila_track(1, 3, 300_000_000, outcome="candidato_en_curso"),
            _fila_ausente(1, 4, 400_000_000, "track_expirado"),
        ]
        return filas

    def test_fn_con_expiracion_y_candidato(self):
        resumen = resumen_evento_config(
            self._filas_fn_con_expiracion(), label="fall"
        )

        self.assertFalse(resumen["predicho"])
        self.assertEqual(resumen["clase"], "FN")
        self.assertEqual(resumen["n_absent_expirado"], 1)
        self.assertEqual(resumen["n_absent_ausente"], 0)
        self.assertEqual(resumen["n_activaciones"], 1)
        self.assertTrue(resumen["sin_deteccion_final"])
        self.assertEqual(
            resumen["bucket_fn"], "EXPIRACION_TRACK_CON_CANDIDATO"
        )
        self.assertIn("SIN_DETECCION_FINAL", resumen["buckets_secundarios"])

    def test_expiraciones_resume_elapsed_y_lying_since(self):
        filas = [
            _fila_frame(0, 0, detecciones=1),
            _fila_track(1, 0, 0, outcome="activado"),
            {
                "record_kind": "absent_track",
                "track_id": 1,
                "frame_position": 1,
                "timestamp_ns": 100_000_000,
                "fall_candidate_trace": {
                    "candidate_outcome": "track_expirado",
                    "candidate_elapsed_ns": 800_000_000,
                    "lying_since_ns": 50_000_000,
                },
            },
            {
                "record_kind": "absent_track",
                "track_id": 2,
                "frame_position": 2,
                "timestamp_ns": 200_000_000,
                "fall_candidate_trace": {
                    "candidate_outcome": "track_expirado",
                    "candidate_elapsed_ns": 300_000_000,
                    "lying_since_ns": None,
                },
            },
        ]

        resumen = resumen_evento_config(filas, label="fall")

        self.assertEqual(resumen["expiraciones"]["n"], 2)
        self.assertEqual(resumen["expiraciones"]["max_elapsed_ns"], 800_000_000)
        self.assertEqual(resumen["expiraciones"]["n_con_lying_since"], 1)

    def test_tp_con_evento_de_caida(self):
        filas = [
            _fila_frame(0, 0, detecciones=1),
            _fila_track(1, 0, 0, fall_event_ns=50_000_000),
        ]

        resumen = resumen_evento_config(filas, label="fall")

        self.assertTrue(resumen["predicho"])
        self.assertEqual(resumen["clase"], "TP")
        self.assertIsNone(resumen["bucket_fn"])

    def test_fp_en_no_caida(self):
        filas = [
            _fila_frame(0, 0, detecciones=1),
            _fila_track(1, 0, 0, fall_event_ns=50_000_000),
        ]

        resumen = resumen_evento_config(filas, label="not_fallen")

        self.assertEqual(resumen["clase"], "FP")

    def test_mixed_se_excluye_de_la_confusion(self):
        filas = [_fila_frame(0, 0, detecciones=1)]

        resumen = resumen_evento_config(filas, label="mixed")

        self.assertEqual(resumen["clase"], "mixed")


if __name__ == "__main__":
    unittest.main()
