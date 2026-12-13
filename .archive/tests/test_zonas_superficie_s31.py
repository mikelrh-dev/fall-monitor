"""Pruebas sintéticas de zonas de superficie por cámara (S31-F1).

No usan cámara, pesos ni caché: solo detecciones inventadas y polígonos
ficticios. Ningún resultado de este fichero mide eficacia sobre datos
reales; solo fija el contrato del mecanismo, sus abstenciones y la
equivalencia cuando la configuración de zonas está desactivada.
"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fallmonitor.contracts import Detection, Keypoint, State
from fallmonitor.reglas.permanencia import TimerStatus
from fallmonitor.reglas.permanencia_multi import PermanenciaMultiTrack
from fallmonitor.reglas.postura import GeometryCriteria, GeometryEvaluator
from fallmonitor.reglas.zonas_superficie import (
    UMBRAL_CONFIANZA_CONTACTO,
    ZONA_SUELO,
    EvaluadorConZonas,
    ZonasSuperficieConfig,
    cargar_zonas_superficie,
    punto_en_poligono,
    zona_contacto,
    zonas_de_punto,
)

SEG = 1_000_000_000
DT = SEG // 8  # 8 FPS, la cadencia usada por la caché

# Los mismos umbrales que usan las pruebas de permanencia: una caja ancha y
# baja con el tronco horizontal da FLOOR.
CRITERIOS = GeometryCriteria(
    min_trunk_keypoint_conf=0.5,
    min_leg_keypoint_conf=0.5,
    box_aspect_min=1.1,
    trunk_angle_max_deg=60.0,
    min_leg_extension_deg=160.0,
    min_association_iou=0.3,
)

POLIGONOS = {
    "suelo": (((0.05, 0.55), (0.95, 0.55), (0.95, 0.98), (0.05, 0.98)),),
    "cama": (((0.05, 0.15), (0.45, 0.15), (0.45, 0.50), (0.05, 0.50)),),
    "sofa": (((0.60, 0.20), (0.95, 0.20), (0.95, 0.50), (0.60, 0.50)),),
}

EJEMPLO_FICTICIO = ROOT / "experiments" / "permanencia" / "ejemplo_zonas_FICTICIO.json"


def _config(image_size=(1280, 720), poligonos=None, camera_id="cam-ficticia", scene_hash="hash-ficticio"):
    return ZonasSuperficieConfig(
        camera_id=camera_id,
        scene_hash=scene_hash,
        image_size=image_size,
        poligonos=dict(POLIGONOS) if poligonos is None else poligonos,
    )


def _deteccion(bbox, posiciones=None, confianza=0.9, confianzas=None):
    """Detección de 17 puntos; los no indicados caen en el centro de la caja."""
    posiciones = posiciones or {}
    confianzas = confianzas or {}
    x1, y1, x2, y2 = bbox
    centro = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    puntos = []
    for indice in range(17):
        x, y = posiciones.get(indice, centro)
        puntos.append(
            Keypoint(
                x=float(x),
                y=float(y),
                confidence=float(confianzas.get(indice, confianza)),
            )
        )
    return Detection(
        bbox=tuple(float(valor) for valor in bbox),
        confidence=0.9,
        keypoints=tuple(puntos),
    )


def _tumbado_en_suelo(desplazamiento_x=0.0):
    """Persona horizontal con la caja inferior y los tobillos dentro de suelo."""
    dx = desplazamiento_x
    return _deteccion(
        (400 + dx, 480, 900 + dx, 650),
        {
            5: (430 + dx, 500), 6: (470 + dx, 500),
            11: (480 + dx, 520), 12: (520 + dx, 520),
            15: (500 + dx, 640), 16: (800 + dx, 640),
        },
    )


def _tumbada_en_cama():
    """Misma postura horizontal, pero con la caja y los tobillos en cama."""
    return _deteccion(
        (100, 130, 500, 350),
        {
            5: (130, 160), 6: (170, 160),
            11: (180, 180), 12: (220, 180),
            15: (200, 340), 16: (400, 340),
        },
    )


def _tumbada_cama_a_suelo():
    """Transición cama→suelo: caja solapada con la anterior, contacto en suelo."""
    return _deteccion(
        (100, 130, 500, 420),
        {
            5: (130, 160), 6: (170, 160),
            11: (180, 180), 12: (220, 180),
            15: (200, 410), 16: (400, 410),
        },
    )


def _de_pie():
    return _deteccion(
        (300, 100, 420, 400),
        {
            5: (345, 150), 6: (375, 150),
            11: (350, 300), 12: (370, 300),
            13: (350, 350), 14: (370, 350),
            15: (350, 400), 16: (370, 400),
        },
    )


def _sentado():
    return _deteccion(
        (300, 100, 420, 400),
        {
            5: (345, 150), 6: (375, 150),
            11: (350, 300), 12: (370, 300),
            13: (390, 350), 14: (390, 350),
            15: (390, 400), 16: (390, 400),
        },
    )


def _fantasma():
    """Detección estática tipo silla: erguida, confianza de detección baja."""
    return _deteccion(
        (130, 30, 200, 170),
        {
            5: (150, 40), 6: (180, 40),
            11: (155, 80), 12: (175, 80),
            13: (155, 120), 14: (175, 120),
            15: (155, 160), 16: (175, 160),
        },
    )


def _deteccion_normalizada(bbox_norm, posiciones_norm, image_size):
    ancho, alto = image_size
    bbox = (
        bbox_norm[0] * ancho,
        bbox_norm[1] * alto,
        bbox_norm[2] * ancho,
        bbox_norm[3] * alto,
    )
    posiciones = {
        indice: (x * ancho, y * alto)
        for indice, (x, y) in posiciones_norm.items()
    }
    return _deteccion(bbox, posiciones)


BBOX_NORMALIZADA = (0.10, 0.60, 0.50, 0.90)
POSICIONES_NORMALIZADAS = {
    5: (0.15, 0.66), 6: (0.25, 0.66),
    11: (0.30, 0.68), 12: (0.40, 0.68),
    15: (0.20, 0.88), 16: (0.40, 0.88),
}


class PuntoEnPoligonoTest(unittest.TestCase):
    def setUp(self):
        self.cuadrado = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
        self.triangulo = ((0.1, 0.1), (0.9, 0.1), (0.5, 0.9))

    def test_cuadrado_dentro_y_fuera(self):
        self.assertTrue(punto_en_poligono(0.5, 0.5, self.cuadrado))
        self.assertFalse(punto_en_poligono(1.5, 0.5, self.cuadrado))
        self.assertFalse(punto_en_poligono(0.5, -0.1, self.cuadrado))

    def test_cuadrado_borde_y_vertice_cuentan_como_dentro(self):
        self.assertTrue(punto_en_poligono(0.5, 0.0, self.cuadrado))
        self.assertTrue(punto_en_poligono(1.0, 0.5, self.cuadrado))
        self.assertTrue(punto_en_poligono(0.0, 0.0, self.cuadrado))

    def test_triangulo_dentro_fuera_y_borde(self):
        self.assertTrue(punto_en_poligono(0.5, 0.3, self.triangulo))
        self.assertFalse(punto_en_poligono(0.1, 0.8, self.triangulo))
        self.assertTrue(punto_en_poligono(0.5, 0.1, self.triangulo))
        # Punto exacto sobre la arista (0.1, 0.1)-(0.5, 0.9).
        self.assertTrue(punto_en_poligono(0.3, 0.5, self.triangulo))

    def test_vertice_repetido_no_convierte_todo_el_plano_en_borde(self):
        # Una arista de longitud cero no debe aceptar cualquier punto.
        poligono = ((0.0, 0.0), (0.5, 0.5), (0.5, 0.5), (1.0, 0.0))
        self.assertFalse(punto_en_poligono(0.25, 0.75, poligono))
        self.assertTrue(punto_en_poligono(0.5, 0.5, poligono))


class ConfigZonasTest(unittest.TestCase):
    def test_desde_dict_normaliza_listas_y_acepta_descripcion(self):
        config = ZonasSuperficieConfig.desde_dict(
            {
                "camera_id": "cam",
                "scene_hash": "hash",
                "image_size": [1280, 720],
                "descripcion": "ejemplo ficticio",
                "poligonos": {
                    "suelo": [[0.0, 0.5], [1.0, 0.5], [1.0, 1.0], [0.0, 1.0]],
                },
            }
        )
        self.assertEqual(config.image_size, (1280, 720))
        self.assertEqual(
            config.poligonos["suelo"],
            (((0.0, 0.5), (1.0, 0.5), (1.0, 1.0), (0.0, 1.0)),),
        )

    def test_desde_dict_acepta_varios_poligonos_por_zona(self):
        config = ZonasSuperficieConfig.desde_dict(
            {
                "camera_id": "cam",
                "scene_hash": "hash",
                "image_size": [640, 480],
                "poligonos": {
                    "suelo": [
                        [[0.0, 0.5], [1.0, 0.5], [1.0, 1.0]],
                        [[0.0, 0.6], [1.0, 0.6], [1.0, 1.0]],
                    ],
                },
            }
        )
        self.assertEqual(len(config.poligonos["suelo"]), 2)

    def test_desde_dict_rechaza_clave_desconocida(self):
        with self.assertRaises(ValueError):
            ZonasSuperficieConfig.desde_dict(
                {
                    "camera_id": "cam",
                    "scene_hash": "hash",
                    "image_size": [640, 480],
                    "poligonos": {"suelo": [[0.0, 0.5], [1.0, 0.5], [1.0, 1.0]]},
                    "zona_extra": {},
                }
            )

    def test_desde_dict_rechaza_clave_obligatoria_ausente(self):
        with self.assertRaises(ValueError):
            ZonasSuperficieConfig.desde_dict({"camera_id": "cam"})

    def test_image_size_con_booleano_falla(self):
        with self.assertRaises(ValueError):
            _config(image_size=(True, 720))

    def test_sin_zonas_falla(self):
        with self.assertRaises(ValueError):
            _config(poligonos={})

    def test_poligono_con_menos_de_tres_puntos_falla(self):
        with self.assertRaises(ValueError):
            _config(poligonos={"suelo": (((0.0, 0.0), (1.0, 1.0)),)})

    def test_coordenada_fuera_de_rango_falla(self):
        with self.assertRaises(ValueError):
            _config(poligonos={"suelo": (((0.0, 0.0), (1.0, 0.0), (1.0, 1.5)),)})

    def test_coordenada_no_finita_falla(self):
        with self.assertRaises(ValueError):
            _config(
                poligonos={
                    "suelo": (((0.0, 0.0), (1.0, 0.0), (1.0, float("nan"))),)
                }
            )

    def test_camera_id_vacio_falla(self):
        with self.assertRaises(ValueError):
            _config(camera_id="")

    def test_cargar_ejemplo_ficticio(self):
        config = cargar_zonas_superficie(EJEMPLO_FICTICIO)
        self.assertEqual(config.camera_id, "ejemplo_ficticio_camara_1")
        self.assertEqual(config.image_size, (1280, 720))
        self.assertEqual(set(config.poligonos), {"suelo", "cama", "sofa"})


class ZonaContactoTest(unittest.TestCase):
    def setUp(self):
        self.config = _config()

    def test_todos_los_puntos_en_suelo(self):
        self.assertEqual(zona_contacto(_tumbado_en_suelo(), self.config), ZONA_SUELO)

    def test_todos_los_puntos_en_cama(self):
        self.assertEqual(zona_contacto(_tumbada_en_cama(), self.config), "cama")

    def test_mezcla_de_zonas_abstiene(self):
        deteccion = _deteccion(
            (500, 500, 900, 650),
            {15: (300, 340), 16: (700, 640)},
        )
        self.assertEqual(zona_contacto(deteccion, self.config), None)

    def test_fuera_de_todas_las_zonas_abstiene(self):
        deteccion = _deteccion((600, 50, 900, 120), {15: (650, 110), 16: (850, 110)})
        self.assertEqual(zona_contacto(deteccion, self.config), None)

    def test_solape_de_suelo_con_otra_zona_abstiene(self):
        poligonos = dict(POLIGONOS)
        poligonos["alfombra"] = (
            ((0.30, 0.70), (0.70, 0.70), (0.70, 0.90), (0.30, 0.90)),
        )
        config = _config(poligonos=poligonos)
        deteccion = _deteccion((420, 510, 860, 640), {15: (500, 630), 16: (780, 630)})
        self.assertEqual(zonas_de_punto((0.5, 0.8), config), frozenset({"suelo", "alfombra"}))
        self.assertEqual(zona_contacto(deteccion, config), None)

    def test_tobillos_bajo_el_umbral_solo_cuentan_por_la_caja(self):
        baja = {15: UMBRAL_CONFIANZA_CONTACTO - 0.1, 16: UMBRAL_CONFIANZA_CONTACTO - 0.1}
        en_suelo = _deteccion(
            (400, 480, 900, 650), {15: (100, 100), 16: (100, 100)}, confianzas=baja
        )
        self.assertEqual(zona_contacto(en_suelo, self.config), ZONA_SUELO)
        en_cama = _deteccion(
            (100, 130, 500, 350), {15: (700, 640), 16: (700, 640)}, confianzas=baja
        )
        self.assertEqual(zona_contacto(en_cama, self.config), "cama")

    def test_tobillos_fiables_fuera_de_zona_abstienen(self):
        deteccion = _deteccion((400, 480, 900, 650), {15: (100, 100), 16: (100, 100)})
        self.assertEqual(zona_contacto(deteccion, self.config), None)


class PassthroughTest(unittest.TestCase):
    """Sin configuración, la envoltura devuelve exactamente la observación base."""

    def _comparar_secuencia(self, detecciones_por_fotograma):
        base = GeometryEvaluator(CRITERIOS)
        envoltura = EvaluadorConZonas(GeometryEvaluator(CRITERIOS), None)
        for indice, detecciones in enumerate(detecciones_por_fotograma):
            esperada = base.observe(
                event_ns=indice * DT, session_id="s", detections=detecciones
            )
            obtenida = envoltura.observe(
                event_ns=indice * DT, session_id="s", detections=detecciones
            )
            self.assertEqual(obtenida, esperada)

    def test_rejilla_de_cajas_posturas_y_confianzas(self):
        cajas = [
            (0, 300, 400, 440),
            (100, 340, 300, 440),
            (300, 100, 420, 400),
            (10, 5, 80, 30),
            (130, 30, 200, 170),
        ]
        posiciones = {
            "tumbado": {5: (120, 380), 6: (160, 380), 11: (300, 380), 12: (340, 380)},
            "de_pie": {
                5: (345, 150), 6: (375, 150), 11: (350, 300), 12: (370, 300),
                13: (350, 350), 14: (370, 350), 15: (350, 400), 16: (370, 400),
            },
            "sentado": {
                5: (345, 150), 6: (375, 150), 11: (350, 300), 12: (370, 300),
                13: (390, 350), 14: (390, 350), 15: (390, 400), 16: (390, 400),
            },
        }
        for caja in cajas:
            for nombre, puntos in posiciones.items():
                with self.subTest(caja=caja, postura=nombre):
                    self._comparar_secuencia([[_deteccion(caja, puntos)]])
                    self._comparar_secuencia(
                        [[_deteccion(caja, puntos, confianzas={11: 0.2})]]
                    )

    def test_secuencias_con_huecos_multiples_y_saltos(self):
        secuencias = [
            [],
            [[], [_tumbado_en_suelo()]],
            [[_tumbado_en_suelo()], [_tumbado_en_suelo(), _de_pie()], [_tumbado_en_suelo()]],
            [
                [_tumbado_en_suelo()],
                [_tumbado_en_suelo()],
                [_tumbado_en_suelo(desplazamiento_x=400.0)],
            ],
            [[_fantasma()], [_sentado()], [_de_pie()], []],
        ]
        for secuencia in secuencias:
            with self.subTest(fotogramas=len(secuencia)):
                self._comparar_secuencia(secuencia)


class AbstencionTest(unittest.TestCase):
    def _observar(self, evaluador, detecciones, event_ns=0):
        return evaluador.observe(
            event_ns=event_ns, session_id="s", detections=detecciones
        )

    def test_camara_distinta_abstiene_aunque_la_base_diga_suelo(self):
        base = self._observar(GeometryEvaluator(CRITERIOS), [_tumbado_en_suelo()])
        self.assertEqual(base.state, State.FLOOR)

        evaluador = EvaluadorConZonas(
            GeometryEvaluator(CRITERIOS),
            _config(camera_id="cam-real"),
            camera_id_esperada="cam-esperada",
        )
        observacion = self._observar(evaluador, [_tumbado_en_suelo()])
        self.assertEqual(observacion.state, State.UNKNOWN)
        self.assertEqual(observacion.reason, "camara_no_coincide")
        self.assertEqual(observacion.event_ns, base.event_ns)
        self.assertEqual(observacion.session_id, base.session_id)
        self.assertEqual(observacion.episode_key, base.episode_key)

    def test_hash_de_escena_distinto_abstiene_aunque_la_base_diga_suelo(self):
        base = self._observar(GeometryEvaluator(CRITERIOS), [_tumbado_en_suelo()])
        self.assertEqual(base.state, State.FLOOR)

        evaluador = EvaluadorConZonas(
            GeometryEvaluator(CRITERIOS),
            _config(scene_hash="hash-real"),
            hash_escena_esperado="hash-esperado",
        )
        observacion = self._observar(evaluador, [_tumbado_en_suelo()])
        self.assertEqual(observacion.state, State.UNKNOWN)
        self.assertEqual(observacion.reason, "hash_escena_no_coincide")
        self.assertEqual(observacion.episode_key, base.episode_key)

    def test_camara_y_hash_coincidentes_conservan_suelo(self):
        evaluador = EvaluadorConZonas(
            GeometryEvaluator(CRITERIOS),
            _config(camera_id="cam", scene_hash="hash"),
            camera_id_esperada="cam",
            hash_escena_esperado="hash",
        )
        observacion = self._observar(evaluador, [_tumbado_en_suelo()])
        self.assertEqual(observacion.state, State.FLOOR)

    def test_salto_de_centro_abstiene_y_movimiento_pequeno_conserva(self):
        evaluador = EvaluadorConZonas(
            GeometryEvaluator(CRITERIOS),
            _config(),
            desplazamiento_max_norm=0.05,
        )
        primera = self._observar(evaluador, [_tumbado_en_suelo()], event_ns=0)
        self.assertEqual(primera.state, State.FLOOR)

        salto = self._observar(
            evaluador, [_tumbado_en_suelo(desplazamiento_x=128.0)], event_ns=DT
        )
        self.assertEqual(salto.state, State.UNKNOWN)
        self.assertEqual(salto.reason, "desplazamiento_excesivo")

        pequeno = self._observar(
            evaluador, [_tumbado_en_suelo(desplazamiento_x=140.0)], event_ns=2 * DT
        )
        self.assertEqual(pequeno.state, State.FLOOR)

    def test_reset_descarta_el_centro_anterior(self):
        evaluador = EvaluadorConZonas(
            GeometryEvaluator(CRITERIOS),
            _config(),
            desplazamiento_max_norm=0.05,
        )
        self._observar(evaluador, [_tumbado_en_suelo()], event_ns=0)
        evaluador.reset()
        reinicio = self._observar(
            evaluador, [_tumbado_en_suelo(desplazamiento_x=400.0)], event_ns=DT
        )
        self.assertEqual(reinicio.state, State.FLOOR)

    def test_contacto_en_cama_abstiene_aunque_la_postura_sea_suelo(self):
        base = self._observar(GeometryEvaluator(CRITERIOS), [_tumbada_en_cama()])
        self.assertEqual(base.state, State.FLOOR)

        evaluador = EvaluadorConZonas(GeometryEvaluator(CRITERIOS), _config())
        observacion = self._observar(evaluador, [_tumbada_en_cama()])
        self.assertEqual(observacion.state, State.UNKNOWN)
        self.assertEqual(observacion.reason, "contacto_no_suelo")
        self.assertEqual(observacion.episode_key, base.episode_key)

    def test_estados_distintos_de_suelo_pasan_sin_cambios(self):
        base = self._observar(GeometryEvaluator(CRITERIOS), [_de_pie()])
        self.assertEqual(base.state, State.CLEAR_UPRIGHT)

        evaluador = EvaluadorConZonas(GeometryEvaluator(CRITERIOS), _config())
        observacion = self._observar(evaluador, [_de_pie()])
        self.assertEqual(observacion, base)


class PermanenciaIntegracionTest(unittest.TestCase):
    def _gestor(self, config):
        return PermanenciaMultiTrack(
            CRITERIOS,
            persistence_s=0.3,
            rearm_s=0.25,
            max_gap_s=0.5,
            fabrica_evaluador=lambda criterios: EvaluadorConZonas(
                GeometryEvaluator(criterios), config
            ),
        )

    @staticmethod
    def _serie(gestor, secuencia):
        return [
            gestor.actualizar(detecciones, event_ns=indice * DT, session_id="sesion")
            for indice, detecciones in enumerate(secuencia)
        ]

    @staticmethod
    def _acreditados(salidas, track_id):
        return [salida[track_id].actualizacion.credited_ns / 1e9 for salida in salidas]

    def test_solo_el_track_con_contacto_en_suelo_acredita(self):
        gestor = self._gestor(_config())
        secuencia = [{1: _tumbado_en_suelo(), 2: _tumbada_en_cama()} for _ in range(5)]
        salidas = self._serie(gestor, secuencia)
        self.assertEqual(
            self._acreditados(salidas, 1), [0.0, 0.125, 0.25, 0.375, 0.375]
        )
        self.assertEqual(self._acreditados(salidas, 2), [0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertIs(salidas[-1][1].actualizacion.status, TimerStatus.ALERTED)
        self.assertIsNot(salidas[-1][2].actualizacion.status, TimerStatus.ALERTED)

    def test_transicion_cama_suelo_solo_acredita_el_intervalo_en_suelo(self):
        gestor = self._gestor(_config())
        secuencia = [{1: _tumbada_en_cama()} for _ in range(3)] + [
            {1: _tumbada_cama_a_suelo()} for _ in range(4)
        ]
        salidas = self._serie(gestor, secuencia)
        self.assertEqual(
            self._acreditados(salidas, 1), [0.0, 0.0, 0.0, 0.0, 0.125, 0.25, 0.375]
        )

    def test_misma_escena_normalizada_en_dos_resoluciones_da_los_mismos_estados(self):
        estados = {}
        for tamano in ((640, 480), (1280, 720)):
            evaluador = EvaluadorConZonas(
                GeometryEvaluator(CRITERIOS), _config(image_size=tamano)
            )
            deteccion = _deteccion_normalizada(
                BBOX_NORMALIZADA, POSICIONES_NORMALIZADAS, tamano
            )
            observacion = evaluador.observe(
                event_ns=0, session_id="s", detections=[deteccion]
            )
            estados[tamano] = observacion.state
        self.assertEqual(estados[(640, 480)], State.FLOOR)
        self.assertEqual(estados[(1280, 720)], State.FLOOR)

    def test_reiniciar_descarta_lo_acreditado(self):
        gestor = self._gestor(_config())
        salidas = self._serie(gestor, [{1: _tumbado_en_suelo()} for _ in range(3)])
        self.assertEqual(self._acreditados(salidas, 1)[-1], 0.25)

        gestor.reiniciar()
        salida = gestor.actualizar(
            {1: _tumbado_en_suelo()}, event_ns=3 * DT, session_id="sesion"
        )[1]
        self.assertEqual(salida.actualizacion.credited_ns, 0)


if __name__ == "__main__":
    unittest.main()
