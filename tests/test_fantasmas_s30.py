"""Tests for S30-F0 ghost separability helpers (synthetic rows only).

No cache files, no motor, no YOLO: every helper below is pure over trace-row
dicts or plain value lists. The static-stretch definition is the O3 one
(radio 15 px, consecutive frame positions, absence breaks the run) reused via
import from ``experiments.s25_motor.analizar_fantasmas_o3``.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src", ROOT / "scripts", ROOT / "experiments" / "s25_motor"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from experiments.s30.fantasmas_s30 import (  # noqa: E402
    CADENA_KP,
    UMBRAL_KP_BAJA,
    caracteristicas_anatomia,
    caracteristicas_calidad_pose,
    caracteristicas_persistencia,
    construir_fila_decision,
    cv,
    evaluar_combo,
    fraccion_bajo,
    longest_static_stretch,
    percentil,
    ratio_mediana_pares,
    seleccionar_inmoviles,
    track_principal,
    veredicto_solape,
)


def _lado(hombro, cadera, rodilla, tobillo, torso):
    return {
        "shoulder": hombro,
        "hip": cadera,
        "knee": rodilla,
        "ankle": tobillo,
        "trunk_angle_deg": 0.0,
        "hip_angle_deg": 0.0,
        "knee_angle_deg": 0.0,
        "thigh_angle_deg": 0.0,
        "torso_length_px": torso,
    }


def _fila(
    posicion,
    *,
    track_id=1,
    cx=100.0,
    cy=100.0,
    confianza=0.9,
    kp_conf=0.8,
    kp_override=None,
    torso_izq=100.0,
    torso_der=100.0,
    puntos_izq=None,
    puntos_der=None,
    estabilizada="STANDING",
    paso_ms=125,
    hits=None,
):
    keypoints = [[cx, cy, kp_conf] for _ in range(17)]
    for indice, valor in (kp_override or {}).items():
        keypoints[indice] = valor
    izq = puntos_izq or {
        "hombro": [90.0, 50.0],
        "cadera": [90.0, 150.0],
        "rodilla": [90.0, 250.0],
        "tobillo": [90.0, 350.0],
    }
    der = puntos_der or {
        "hombro": [110.0, 50.0],
        "cadera": [110.0, 150.0],
        "rodilla": [110.0, 250.0],
        "tobillo": [110.0, 350.0],
    }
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
        "keypoints": keypoints,
        "raw_posture": estabilizada,
        "stabilized_posture": estabilizada,
        "fall_status": "NORMAL",
        "fall_event_ns": None,
        "geometry": {
            "left": _lado(
                izq["hombro"], izq["cadera"], izq["rodilla"], izq["tobillo"], torso_izq
            ),
            "right": _lado(
                der["hombro"], der["cadera"], der["rodilla"], der["tobillo"], torso_der
            ),
            "bbox_aspect_ratio": 0.5,
            "bbox_height_px": 200.0,
        },
    }


class StretchEstaticoTest(unittest.TestCase):
    """The O3 static-stretch definition, reused (not reimplemented)."""

    def test_racha_consecutiva_dentro_del_radio(self):
        filas = [_fila(i, cx=100.0 + 7.0 * (i % 3)) for i in range(6)]

        estatico = longest_static_stretch(filas)

        self.assertEqual(estatico["frames"], 6)

    def test_ausencia_rompe_la_racha(self):
        filas = [_fila(0), _fila(1), _fila(5), _fila(6)]

        estatico = longest_static_stretch(filas)

        self.assertEqual(estatico["frames"], 2)

    def test_salto_de_centro_rompe_la_racha(self):
        filas = [_fila(0, cx=100.0), _fila(1, cx=100.0), _fila(2, cx=100.0)]
        filas += [_fila(3, cx=200.0), _fila(4, cx=200.0)]

        estatico = longest_static_stretch(filas)

        self.assertEqual(estatico["frames"], 3)


class CvYRatioTest(unittest.TestCase):
    def test_cv_constante_es_cero(self):
        self.assertEqual(cv([10.0, 10.0, 10.0]), 0.0)

    def test_cv_de_dos_valores(self):
        # mean 5, pstdev 5 -> 1.0
        self.assertAlmostEqual(cv([0.0, 10.0]), 1.0)

    def test_cv_insuficiente_o_indefinido(self):
        self.assertIsNone(cv([]))
        self.assertIsNone(cv([5.0]))
        self.assertIsNone(cv([None, None]))
        self.assertIsNone(cv([0.0, 0.0]))

    def test_ratio_mediana_por_pares_presentes(self):
        # ratios 10/20=0.5 y 20/20=1.0; el par con None se ignora
        self.assertAlmostEqual(
            ratio_mediana_pares([10.0, 20.0, None], [20.0, 20.0, 10.0]), 0.75
        )

    def test_ratio_sin_pares_validos(self):
        self.assertIsNone(ratio_mediana_pares([], []))
        self.assertIsNone(ratio_mediana_pares([10.0], [0.0]))

    def test_percentil_interpolado(self):
        self.assertAlmostEqual(percentil([0.0, 10.0], 10), 1.0)
        self.assertAlmostEqual(percentil([0.0, 10.0], 50), 5.0)
        self.assertIsNone(percentil([], 10))

    def test_fraccion_bajo_umbral_estricto(self):
        # 0.2 < 0.5 sí; 0.5 no es estrictamente menor; None se ignora
        self.assertAlmostEqual(
            fraccion_bajo([0.2, 0.5, 0.7, None], UMBRAL_KP_BAJA), 1 / 3
        )


class VeredictoSolapeTest(unittest.TestCase):
    def test_rangos_disjuntos(self):
        resultado = veredicto_solape([1.0, 2.0, 3.0], [10.0, 12.0])

        self.assertEqual(resultado["veredicto"], "disjoint-with-margin")
        self.assertGreater(resultado["gap"], 0.0)

    def test_rangos_solapados(self):
        resultado = veredicto_solape([1.0, 5.0], [4.0, 8.0])

        self.assertEqual(resultado["veredicto"], "overlaps")

    def test_grupo_vacio_es_insuficiente(self):
        self.assertEqual(
            veredicto_solape([], [1.0])["veredicto"], "insufficient"
        )
        self.assertEqual(
            veredicto_solape([1.0], [])["veredicto"], "insufficient"
        )


class ComboCongeladoTest(unittest.TestCase):
    COMBO = {
        "longest_static_fraction": {"min": 0.7},
        "estab_standing_fraction": {"min": 0.85},
        "path_before_longest_static_px": {"max": 18.0},
    }

    def test_dentro_de_todos_los_criterios(self):
        evaluacion = evaluar_combo(
            {
                "longest_static_fraction": 0.8,
                "estab_standing_fraction": 0.9,
                "path_before_longest_static_px": 0.0,
            },
            self.COMBO,
        )

        self.assertTrue(evaluacion["dentro"])
        self.assertEqual(evaluacion["criterios_incumplidos"], [])

    def test_umbral_minimo_no_satisfecho(self):
        evaluacion = evaluar_combo(
            {
                "longest_static_fraction": 0.5,
                "estab_standing_fraction": 0.9,
                "path_before_longest_static_px": 0.0,
            },
            self.COMBO,
        )

        self.assertFalse(evaluacion["dentro"])
        self.assertEqual(
            evaluacion["criterios_incumplidos"], ["longest_static_fraction"]
        )

    def test_umbral_maximo_excedido(self):
        evaluacion = evaluar_combo(
            {
                "longest_static_fraction": 0.8,
                "estab_standing_fraction": 0.9,
                "path_before_longest_static_px": 30.0,
            },
            self.COMBO,
        )

        self.assertFalse(evaluacion["dentro"])
        self.assertEqual(
            evaluacion["criterios_incumplidos"],
            ["path_before_longest_static_px"],
        )

    def test_campo_ausente_cuenta_como_fuera(self):
        evaluacion = evaluar_combo(
            {
                "longest_static_fraction": 0.8,
                "estab_standing_fraction": None,
                "path_before_longest_static_px": 0.0,
            },
            self.COMBO,
        )

        self.assertFalse(evaluacion["dentro"])
        self.assertEqual(
            evaluacion["criterios_incumplidos"], ["estab_standing_fraction"]
        )


class SeleccionInmovilesTest(unittest.TestCase):
    RESUMENES = [
        {
            "event_id": "ev_b",
            "track_id": 1,
            "longest_static_span_ns": 11_000_000_000,
            "estab_standing_fraction": 0.9,
        },
        {
            "event_id": "ev_a",
            "track_id": 2,
            "longest_static_span_ns": 11_000_000_000,
            "estab_standing_fraction": 0.9,
        },
        {
            "event_id": "ev_c",
            "track_id": 1,
            "longest_static_span_ns": 9_000_000_000,
            "estab_standing_fraction": 0.95,
        },
        {
            "event_id": "ev_d",
            "track_id": 1,
            "longest_static_span_ns": 12_000_000_000,
            "estab_standing_fraction": 0.5,
        },
        {
            "event_id": "ev_e",
            "track_id": 1,
            "longest_static_span_ns": 12_000_000_000,
            "estab_standing_fraction": 0.8,
        },
    ]

    def test_regla_orden_determinista_y_limite(self):
        elegidos = seleccionar_inmoviles(self.RESUMENES, limite=2)

        self.assertEqual([e["event_id"] for e in elegidos], ["ev_a", "ev_b"])

    def test_regla_completa_sin_recorte(self):
        elegidos = seleccionar_inmoviles(self.RESUMENES, limite=10)

        self.assertEqual(
            [e["event_id"] for e in elegidos], ["ev_a", "ev_b", "ev_e"]
        )

    def test_sin_resumenes(self):
        self.assertEqual(seleccionar_inmoviles([]), [])


class FilaDecisionTest(unittest.TestCase):
    GRUPOS = {
        "fantasma": [{"es_fantasma": True}] * 3,
        "primario_caido_quieto": [{"es_fantasma": False}] * 2,
        "inmueble_real": [{"es_fantasma": False}],
    }

    def _fila(self, predicado, sin_etiquetar=()):
        return construir_fila_decision(
            {"nombre": "regla", "descripcion": "sintetica", "predicado": predicado},
            self.GRUPOS,
            list(sin_etiquetar),
        )

    def test_pasa_bar_sin_ambiguos(self):
        fila = self._fila(lambda f: f["es_fantasma"])

        self.assertEqual(fila["fantasmas_ok"], 3)
        self.assertEqual(fila["controles_etiquetados_ok"], 0)
        self.assertEqual(fila["sin_etiquetar_ok"], 0)
        self.assertEqual(fila["estado"], "pasa_bar")
        self.assertTrue(fila["pasa_bar_estricto"])

    def test_abstencion_con_sin_etiquetar(self):
        fila = self._fila(
            lambda f: f["es_fantasma"], sin_etiquetar=[{"es_fantasma": True}] * 2
        )

        self.assertEqual(fila["sin_etiquetar_ok"], 2)
        self.assertEqual(fila["estado"], "abstencion_sin_etiquetar")
        self.assertTrue(fila["pasa_bar_etiquetados"])
        self.assertFalse(fila["pasa_bar_estricto"])

    def test_refutada_por_control_etiquetado(self):
        fila = construir_fila_decision(
            {
                "nombre": "regla",
                "descripcion": "sintetica",
                "predicado": lambda f: f.get("marca") is not None,
            },
            {
                "fantasma": [{"marca": 1}, {"marca": 1}, {"marca": 1}],
                "primario_caido_quieto": [{"marca": 1}],
                "inmueble_real": [],
            },
            [],
        )

        self.assertEqual(fila["controles_etiquetados_ok"], 1)
        self.assertEqual(fila["estado"], "refutada_por_control_etiquetado")

    def test_no_retiene_fantasmas(self):
        fila = self._fila(lambda f: False)

        self.assertEqual(fila["fantasmas_ok"], 0)
        self.assertEqual(fila["estado"], "no_retiene_fantasmas")


class CaracteristicasCalidadPoseTest(unittest.TestCase):
    def test_confianza_de_keypoints_de_la_cadena(self):
        filas = [
            _fila(0, confianza=0.9),
            _fila(1, confianza=0.7, kp_override={5: [10.0, 10.0, 0.2]}),
        ]

        calidad = caracteristicas_calidad_pose(filas)

        # 16 valores de cadena: 8 a 0.8 y 8 a 0.8 salvo el índice 5 de la fila 1
        self.assertAlmostEqual(calidad["kp_cadena_min"], 0.2)
        self.assertAlmostEqual(calidad["kp_cadena_mean"], (15 * 0.8 + 0.2) / 16)
        self.assertAlmostEqual(calidad["kp_cadena_fraccion_bajo_0_5"], 1 / 16)
        self.assertAlmostEqual(calidad["det_conf_media"], 0.8)
        self.assertAlmostEqual(calidad["det_conf_rango"], 0.2)

    def test_cadena_incompleta_por_frame(self):
        filas = [
            _fila(0),
            _fila(1, kp_override={16: None}),
        ]

        calidad = caracteristicas_calidad_pose(filas)

        self.assertAlmostEqual(calidad["kp_frames_cadena_incompleta"], 0.5)
        self.assertEqual(len(CADENA_KP), 8)


class CaracteristicasAnatomiaTest(unittest.TestCase):
    def test_cv_torso_y_ratio_mediana(self):
        filas = [
            _fila(0, torso_izq=100.0, torso_der=90.0),
            _fila(1, torso_izq=100.0, torso_der=90.0),
            _fila(2, torso_izq=100.0, torso_der=90.0),
        ]

        anatomia = caracteristicas_anatomia(filas)

        self.assertEqual(anatomia["cv_torso_izq"], 0.0)
        self.assertEqual(anatomia["cv_torso_der"], 0.0)
        self.assertAlmostEqual(anatomia["ratio_torso_mediana"], 100.0 / 90.0)
        self.assertEqual(anatomia["fraccion_frames_geometria_incompleta"], 0.0)

    def test_segmentos_constantes_cv_cero(self):
        filas = [_fila(i) for i in range(3)]

        anatomia = caracteristicas_anatomia(filas)

        for campo in (
            "cv_cadera_rodilla_izq",
            "cv_cadera_rodilla_der",
            "cv_rodilla_tobillo_izq",
            "cv_rodilla_tobillo_der",
        ):
            self.assertEqual(anatomia[campo], 0.0)

    def test_geometria_incompleta_por_frame(self):
        filas = [
            _fila(0),
            _fila(1, puntos_izq={"hombro": [90.0, 50.0], "cadera": None,
                                 "rodilla": [90.0, 250.0], "tobillo": [90.0, 350.0]}),
        ]

        anatomia = caracteristicas_anatomia(filas)

        self.assertAlmostEqual(anatomia["fraccion_frames_geometria_incompleta"], 0.5)


class CaracteristicasPersistenciaTest(unittest.TestCase):
    def test_huecos_y_duracion(self):
        filas = [_fila(0), _fila(1), _fila(4), _fila(5)]

        persistencia = caracteristicas_persistencia(filas)

        self.assertEqual(persistencia["hits_max"], 6)
        self.assertAlmostEqual(persistencia["duracion_s"], 5 * 0.125)
        # posiciones 0..5: 6 posiciones, 4 presentes -> 2/6 huecos
        self.assertAlmostEqual(persistencia["fraccion_huecos"], 2 / 6)
        self.assertEqual(persistencia["longest_static_frames"], 2)


class TrackPrincipalTest(unittest.TestCase):
    def test_mas_filas_y_desempate_por_id_menor(self):
        por_track = {1: [_fila(0)], 2: [_fila(0), _fila(1)], 3: [_fila(0), _fila(1)]}

        self.assertEqual(track_principal(por_track), 2)

    def test_sin_tracks(self):
        self.assertIsNone(track_principal({}))


if __name__ == "__main__":
    unittest.main()
