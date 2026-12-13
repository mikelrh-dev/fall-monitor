"""Pruebas de geometría local, sin escena ni adaptación a la sala.

No usan cámara, pesos ni GPU. Los umbrales se declaran aquí; no se copian
valores de `reglas.py` ni de una sala real. El suelo es siempre el fotograma
completo, así que no hay polígonos que probar.
"""

import unittest

from fallmonitor.config import GeometryThresholds
from fallmonitor.contracts import Detection, Keypoint, State
from fallmonitor.reglas import (
    GeometryCriteria,
    GeometryError,
    GeometryEvaluator,
    intersection_over_union,
    leg_extension,
    trunk_angle_from_vertical_deg,
)

CRITERIOS = GeometryCriteria(
    min_trunk_keypoint_conf=0.5,
    min_leg_keypoint_conf=0.5,
    box_aspect_min=1.2,
    trunk_angle_max_deg=45.0,
    min_leg_extension_deg=160.0,
    min_association_iou=0.3,
)

# Persona tumbada: hombros a la izquierda y caderas a la derecha, tronco
# horizontal (90 grados respecto a la vertical).
POSICIONES_TUMBADO = {
    5: (120.0, 380.0),
    6: (160.0, 380.0),
    11: (300.0, 380.0),
    12: (340.0, 380.0),
}

POSICIONES_DE_PIE = {
    5: (345.0, 150.0),
    6: (375.0, 150.0),
    11: (350.0, 300.0),
    12: (370.0, 300.0),
    13: (350.0, 350.0),
    14: (370.0, 350.0),
    15: (350.0, 400.0),
    16: (370.0, 400.0),
}

POSICIONES_SENTADO = {
    5: (345.0, 150.0),
    6: (375.0, 150.0),
    11: (350.0, 300.0),
    12: (370.0, 300.0),
    13: (390.0, 350.0),
    14: (390.0, 350.0),
    15: (390.0, 400.0),
    16: (390.0, 400.0),
}


def deteccion(bbox, posiciones=None, confianzas=None, conf=0.9):
    """Detección con 17 puntos; los no indicados caen en el centro."""
    x1, y1, x2, y2 = bbox
    centro = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    posiciones = posiciones or {}
    confianzas = confianzas or {}
    puntos = []
    for indice in range(17):
        x, y = posiciones.get(indice, centro)
        puntos.append(
            Keypoint(
                x=float(x),
                y=float(y),
                confidence=float(confianzas.get(indice, conf)),
            )
        )
    return Detection(
        bbox=tuple(float(valor) for valor in bbox),
        confidence=0.9,
        keypoints=tuple(puntos),
    )


class AgnosticoTest(unittest.TestCase):
    def test_una_caja_que_solapa_un_mueble_sigue_dando_floor(self):
        # Caja ancha y baja: si existiera una exclusión de mueble, la vetaría.
        # Sin adaptación a la sala, el suelo es todo el fotograma y la postura
        # decide sin consultar polígonos.
        d = deteccion((0.0, 300.0, 400.0, 440.0), POSICIONES_TUMBADO)
        observacion = GeometryEvaluator(CRITERIOS).observe(
            event_ns=0, session_id="s", detections=[d]
        )
        self.assertEqual(observacion.state, State.FLOOR)
        self.assertIsNone(observacion.reason)

    def test_distinto_solape_con_el_mismo_centro_inferior_conserva_el_estado(self):
        grande = deteccion((0.0, 300.0, 400.0, 440.0), POSICIONES_TUMBADO)
        pequena = deteccion((100.0, 340.0, 300.0, 440.0), POSICIONES_TUMBADO)
        self.assertEqual(grande.bottom_center, pequena.bottom_center)
        self.assertLess(intersection_over_union(grande.bbox, pequena.bbox), 1.0)

        evaluador = GeometryEvaluator(CRITERIOS)
        primera = evaluador.observe(event_ns=0, session_id="s", detections=[grande])
        segunda = evaluador.observe(event_ns=1, session_id="s", detections=[pequena])
        self.assertEqual(primera.state, State.FLOOR)
        self.assertEqual(segunda.state, State.FLOOR)
        self.assertEqual(primera.episode_key, segunda.episode_key)


class PosturaTest(unittest.TestCase):
    def evaluar(self, d):
        evaluador = GeometryEvaluator(CRITERIOS)
        return evaluador.observe(event_ns=0, session_id="s", detections=[d])

    def test_tumbado_es_floor(self):
        observacion = self.evaluar(deteccion((0.0, 300.0, 400.0, 440.0), POSICIONES_TUMBADO))
        self.assertEqual(observacion.state, State.FLOOR)

    def test_erguido_con_pierna_extendida_es_clear_upright(self):
        bbox = (300.0, 100.0, 420.0, 400.0)
        d = deteccion(bbox, POSICIONES_DE_PIE)
        self.assertGreaterEqual(trunk_angle_from_vertical_deg(d, 0.5), 0.0)
        self.assertLess(trunk_angle_from_vertical_deg(d, 0.5), 1.0)
        self.assertTrue(leg_extension(d, 0.5, 160.0))
        self.assertEqual(self.evaluar(d).state, State.CLEAR_UPRIGHT)

    def test_sentado_es_clear_other(self):
        bbox = (300.0, 100.0, 420.0, 400.0)
        d = deteccion(bbox, POSICIONES_SENTADO)
        self.assertFalse(leg_extension(d, 0.5, 160.0))
        observacion = self.evaluar(d)
        self.assertEqual(observacion.state, State.CLEAR_OTHER)
        self.assertEqual(observacion.reason, "sin_extension_pierna")

    def test_sin_pierna_fiable_es_unknown(self):
        bbox = (300.0, 100.0, 420.0, 400.0)
        d = deteccion(
            bbox,
            POSICIONES_DE_PIE,
            confianzas={13: 0.1, 14: 0.1, 15: 0.1, 16: 0.1},
        )
        self.assertIsNone(leg_extension(d, 0.5, 160.0))
        observacion = self.evaluar(d)
        self.assertEqual(observacion.state, State.UNKNOWN)
        self.assertEqual(observacion.reason, "extension_no_observable")

    def test_tronco_con_punto_de_baja_confianza_es_unknown(self):
        d = deteccion(
            (0.0, 300.0, 400.0, 440.0), POSICIONES_TUMBADO, confianzas={11: 0.2}
        )
        self.assertIsNone(trunk_angle_from_vertical_deg(d, 0.5))
        observacion = self.evaluar(d)
        self.assertEqual(observacion.state, State.UNKNOWN)
        self.assertEqual(observacion.reason, "tronco_no_fiable")

    def test_kconf_local_elevado_rechaza_el_tronco(self):
        criterios = GeometryCriteria(
            min_trunk_keypoint_conf=0.95,
            min_leg_keypoint_conf=0.5,
            box_aspect_min=1.2,
            trunk_angle_max_deg=45.0,
            min_leg_extension_deg=160.0,
            min_association_iou=0.3,
        )
        evaluador = GeometryEvaluator(criterios)
        observacion = evaluador.observe(
            event_ns=0,
            session_id="s",
            detections=[deteccion((0.0, 300.0, 400.0, 440.0), POSICIONES_TUMBADO)],
        )
        self.assertEqual(observacion.state, State.UNKNOWN)

    def test_criterios_incoherentes_fallan(self):
        with self.assertRaises(GeometryError):
            GeometryCriteria(
                min_trunk_keypoint_conf=0.5,
                min_leg_keypoint_conf=0.5,
                box_aspect_min=1.2,
                trunk_angle_max_deg=45.0,
                min_leg_extension_deg=160.0,
                min_association_iou=0.0,
            )


class AsociacionTest(unittest.TestCase):
    def test_cero_detecciones(self):
        observacion = GeometryEvaluator(CRITERIOS).observe(
            event_ns=0, session_id="s", detections=[]
        )
        self.assertEqual(observacion.state, State.UNKNOWN)
        self.assertEqual(observacion.reason, "sin_deteccion")

    def test_multiples_detecciones_rompen_la_asociacion(self):
        evaluador = GeometryEvaluator(CRITERIOS)
        d = deteccion((0.0, 300.0, 400.0, 440.0), POSICIONES_TUMBADO)

        primera = evaluador.observe(event_ns=0, session_id="s", detections=[d])
        multiple = evaluador.observe(event_ns=1, session_id="s", detections=[d, d])
        despues = evaluador.observe(event_ns=2, session_id="s", detections=[d])

        self.assertEqual(primera.state, State.FLOOR)
        self.assertEqual(multiple.state, State.UNKNOWN)
        self.assertEqual(multiple.reason, "multiples_detecciones")
        self.assertNotEqual(multiple.episode_key, primera.episode_key)
        # Aunque la caja vuelve al mismo sitio, no se hereda el episodio.
        self.assertEqual(despues.state, State.FLOOR)
        self.assertNotEqual(despues.episode_key, primera.episode_key)
        self.assertNotEqual(despues.episode_key, multiple.episode_key)

    def test_salto_de_caja_rompe_episodio(self):
        evaluador = GeometryEvaluator(CRITERIOS)
        cerca = deteccion((0.0, 300.0, 400.0, 440.0), POSICIONES_TUMBADO)
        lejos = deteccion((300.0, 250.0, 620.0, 440.0), POSICIONES_TUMBADO)
        self.assertLess(
            intersection_over_union(cerca.bbox, lejos.bbox),
            CRITERIOS.min_association_iou,
        )

        primera = evaluador.observe(event_ns=0, session_id="s", detections=[cerca])
        rechazo = evaluador.observe(event_ns=1, session_id="s", detections=[lejos])
        tercera = evaluador.observe(event_ns=2, session_id="s", detections=[lejos])

        self.assertEqual(primera.state, State.FLOOR)
        self.assertEqual(rechazo.state, State.UNKNOWN)
        self.assertEqual(rechazo.reason, "continuidad_rechazada")
        self.assertNotEqual(rechazo.episode_key, primera.episode_key)
        self.assertEqual(tercera.state, State.FLOOR)
        self.assertNotEqual(tercera.episode_key, primera.episode_key)
        self.assertNotEqual(tercera.episode_key, rechazo.episode_key)


class UmbralesDesdePerfilTest(unittest.TestCase):
    def test_from_thresholds_copia_todos_los_umbrales_del_perfil(self):
        umbrales = GeometryThresholds(
            min_trunk_keypoint_conf=0.5,
            min_leg_keypoint_conf=0.4,
            box_aspect_min=1.1,
            trunk_angle_max_deg=40.0,
            min_leg_extension_deg=150.0,
            min_association_iou=0.25,
        )
        criterios = GeometryCriteria.from_thresholds(umbrales)
        self.assertEqual(criterios.min_trunk_keypoint_conf, 0.5)
        self.assertEqual(criterios.min_leg_keypoint_conf, 0.4)
        self.assertEqual(criterios.box_aspect_min, 1.1)
        self.assertEqual(criterios.trunk_angle_max_deg, 40.0)
        self.assertEqual(criterios.min_leg_extension_deg, 150.0)
        self.assertEqual(criterios.min_association_iou, 0.25)


if __name__ == "__main__":
    unittest.main()
