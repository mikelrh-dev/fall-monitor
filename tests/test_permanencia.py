"""Pruebas del temporizador causal (S4) con reloj inyectado.

No usan `sleep`, cámara, pesos ni GPU: solo `Observation` con marcas
enteras de nanosegundos. El perfil base de 120 s se prueba con su valor
real; el resto de casos usa un perfil sintético corto y explícito para
mantener las pruebas rápidas.
"""

import unittest

from fallmonitor.contracts import Detection, Keypoint, Observation, State
from fallmonitor.reglas import (
    FloorTimer,
    GeometryCriteria,
    GeometryEvaluator,
    TimerStatus,
)

MS = 1_000_000
S = 1_000_000_000


def obs(t_ns, estado, clave="ep-1", sesion="sesion-1"):
    return Observation(
        event_ns=t_ns,
        session_id=sesion,
        episode_key=clave,
        state=estado,
    )


def temporizador(
    persistence_s=1.0, rearm_s=2.0, max_gap_s=0.2, tolerar_huecos=False
):
    return FloorTimer(
        persistence_s=persistence_s,
        rearm_s=rearm_s,
        max_gap_s=max_gap_s,
        tolerar_huecos=tolerar_huecos,
    )


def alimentar(timer, tiempos_ns, estado, clave="ep-1"):
    """Aplica observaciones en orden y devuelve la última actualización."""
    ultima = None
    for t_ns in tiempos_ns:
        ultima = timer.update(obs(t_ns, estado, clave=clave))
    return ultima


class PersistenciaTest(unittest.TestCase):
    def test_119_999_s_no_avisa(self):
        timer = temporizador(120.0, 2.0, 0.2)
        tiempos = [0] + [k * 200 * MS for k in range(1, 600)] + [119_999 * MS]

        ultima = alimentar(timer, tiempos, State.FLOOR)

        self.assertIsNone(ultima.alert)
        self.assertEqual(ultima.credited_ns, 119_999 * MS)
        self.assertEqual(ultima.status, TimerStatus.ACCUMULATING)

    def test_120_s_emiten_un_unico_aviso(self):
        timer = temporizador(120.0, 2.0, 0.2)
        tiempos = [0] + [k * 200 * MS for k in range(1, 600)] + [120_000 * MS]

        ultima = alimentar(timer, tiempos, State.FLOOR)

        self.assertIsNotNone(ultima.alert)
        self.assertEqual(ultima.alert.event_ns, 120_000 * MS)
        self.assertEqual(ultima.alert.message, "Permanencia en suelo")
        self.assertEqual(ultima.credited_ns, 120_000 * MS)
        self.assertEqual(ultima.status, TimerStatus.ALERTED)

        # Ni un segundo aviso ni acumulación nueva dentro del mismo episodio.
        posteriores = alimentar(
            timer, [120_200 * MS, 120_400 * MS], State.FLOOR
        )
        self.assertIsNone(posteriores.alert)
        self.assertTrue(posteriores.alerted)

    def test_huecos_de_199_y_200_ms_acreditan(self):
        for hueco_ms, esperado_ms in ((199, 399), (200, 400)):
            with self.subTest(hueco_ms=hueco_ms):
                timer = temporizador()
                for t_ns in (0, 200 * MS, (200 + hueco_ms) * MS):
                    ultima = timer.update(obs(t_ns, State.FLOOR))
                self.assertEqual(ultima.credited_ns, esperado_ms * MS)

    def test_huecos_de_201_y_250_ms_reinician(self):
        for hueco_ms in (201, 250):
            with self.subTest(hueco_ms=hueco_ms):
                timer = temporizador()
                for t_ns in (0, 200 * MS, (200 + hueco_ms) * MS):
                    ultima = timer.update(obs(t_ns, State.FLOOR))
                self.assertEqual(ultima.credited_ns, 0)
                self.assertIsNone(ultima.alert)

    def test_cambio_de_persona_no_hereda_tiempo(self):
        timer = temporizador()
        for t_ns in (0, 200 * MS, 400 * MS):
            timer.update(obs(t_ns, State.FLOOR, clave="ep-1"))
        self.assertEqual(timer.update(obs(400 * MS, State.FLOOR)).credited_ns, 400 * MS)

        cambio = timer.update(obs(600 * MS, State.FLOOR, clave="ep-2"))
        self.assertEqual(cambio.credited_ns, 0)
        self.assertIsNone(cambio.alert)

        siguiente = timer.update(obs(800 * MS, State.FLOOR, clave="ep-2"))
        self.assertEqual(siguiente.credited_ns, 200 * MS)


class IncertidumbreTest(unittest.TestCase):
    def test_unknown_breve_conserva_sin_abonar_el_hueco(self):
        timer = temporizador()
        timer.update(obs(0, State.FLOOR))
        timer.update(obs(200 * MS, State.FLOOR))
        intermedio = timer.update(obs(300 * MS, State.UNKNOWN))
        self.assertEqual(intermedio.credited_ns, 200 * MS)

        recuperado = timer.update(obs(400 * MS, State.FLOOR))
        self.assertEqual(recuperado.credited_ns, 200 * MS)
        self.assertIsNone(recuperado.alert)

        siguiente = timer.update(obs(600 * MS, State.FLOOR))
        self.assertEqual(siguiente.credited_ns, 400 * MS)

    def test_unknown_con_clave_distinta_descarta_lo_acumulado(self):
        timer = temporizador()
        for t_ns in (0, 200 * MS, 400 * MS):
            timer.update(obs(t_ns, State.FLOOR))
        self.assertEqual(timer.update(obs(400 * MS, State.FLOOR)).credited_ns, 400 * MS)

        perdida = timer.update(obs(500 * MS, State.UNKNOWN, clave="ep-2"))
        self.assertEqual(perdida.credited_ns, 0)
        self.assertEqual(perdida.status, TimerStatus.IDLE)
        self.assertIn("asociación", perdida.reason)

        reinicio = timer.update(obs(600 * MS, State.FLOOR, clave="ep-2"))
        self.assertEqual(reinicio.credited_ns, 0)

    def test_recuperar_floor_con_200_ms_conserva_sin_sumar_el_hueco(self):
        timer = temporizador()
        timer.update(obs(0, State.FLOOR))
        timer.update(obs(200 * MS, State.FLOOR))
        timer.update(obs(300 * MS, State.UNKNOWN))

        recuperado = timer.update(obs(400 * MS, State.FLOOR))
        self.assertEqual(recuperado.credited_ns, 200 * MS)

        siguiente = timer.update(obs(600 * MS, State.FLOOR))
        self.assertEqual(siguiente.credited_ns, 400 * MS)

    def test_recuperar_floor_con_201_ms_reinicia_desde_la_nueva_observacion(self):
        timer = temporizador()
        timer.update(obs(0, State.FLOOR))
        timer.update(obs(200 * MS, State.FLOOR))
        timer.update(obs(300 * MS, State.UNKNOWN))

        # El hueco se mide desde la última FLOOR válida (200 ms), no desde
        # la UNKNOWN intermedia (300 ms): 201 ms reinicia.
        recuperado = timer.update(obs(401 * MS, State.FLOOR))
        self.assertEqual(recuperado.credited_ns, 0)

        siguiente = timer.update(obs(601 * MS, State.FLOOR))
        self.assertEqual(siguiente.credited_ns, 200 * MS)

    def test_recuperar_floor_con_300_ms_reinicia_desde_la_nueva_observacion(self):
        timer = temporizador()
        timer.update(obs(0, State.FLOOR))
        timer.update(obs(200 * MS, State.FLOOR))
        timer.update(obs(300 * MS, State.UNKNOWN))

        recuperado = timer.update(obs(500 * MS, State.FLOOR))
        self.assertEqual(recuperado.credited_ns, 0)

        siguiente = timer.update(obs(700 * MS, State.FLOOR))
        self.assertEqual(siguiente.credited_ns, 200 * MS)

    def test_unknown_mayor_que_el_limite_reinicia(self):
        timer = temporizador()
        timer.update(obs(0, State.FLOOR))
        timer.update(obs(200 * MS, State.FLOOR))
        perdido = timer.update(obs(500 * MS, State.UNKNOWN))
        self.assertEqual(perdido.credited_ns, 0)
        self.assertEqual(perdido.status, TimerStatus.IDLE)

        reinicio = timer.update(obs(600 * MS, State.FLOOR))
        self.assertEqual(reinicio.credited_ns, 0)

    def test_marcas_repetidas_o_anteriores_se_rechazan(self):
        timer = temporizador()
        timer.update(obs(0, State.FLOOR))
        timer.update(obs(200 * MS, State.FLOOR))

        repetida = timer.update(obs(200 * MS, State.FLOOR))
        self.assertEqual(repetida.reason, "marca repetida o anterior")
        self.assertEqual(repetida.credited_ns, 200 * MS)

        anterior = timer.update(obs(100 * MS, State.FLOOR))
        self.assertEqual(anterior.reason, "marca repetida o anterior")
        self.assertEqual(anterior.credited_ns, 200 * MS)

        siguiente = timer.update(obs(400 * MS, State.FLOOR))
        self.assertEqual(siguiente.credited_ns, 400 * MS)

    def test_cambio_de_sesion_reinicia(self):
        timer = temporizador()
        timer.update(obs(0, State.FLOOR, sesion="s1"))
        timer.update(obs(200 * MS, State.FLOOR, sesion="s1"))

        # La observación que estrena sesión se descarta: no se hereda
        # continuidad ni se acumula sobre la sesión anterior.
        nueva = timer.update(obs(400 * MS, State.FLOOR, sesion="s2"))
        self.assertEqual(nueva.credited_ns, 0)
        self.assertEqual(nueva.status, TimerStatus.IDLE)

        primera = timer.update(obs(600 * MS, State.FLOOR, sesion="s2"))
        self.assertEqual(primera.credited_ns, 0)
        self.assertEqual(primera.status, TimerStatus.ACCUMULATING)


class ToleranciaHuecosTest(unittest.TestCase):
    """Modo de demo: dudas breves no destruyen lo acumulado.

    Por defecto el criterio del runtime evaluado sigue siendo estricto: un
    solo CLEAR_OTHER reinicia la acumulación.
    """

    def test_por_defecto_clear_other_reinicia(self):
        timer = temporizador(max_gap_s=0.5)
        timer.update(obs(0, State.FLOOR))
        timer.update(obs(200 * MS, State.FLOOR))

        duda = timer.update(obs(300 * MS, State.CLEAR_OTHER))

        self.assertEqual(duda.credited_ns, 0)
        self.assertEqual(duda.reason, "postura no en suelo")

    def test_duda_breve_conserva_el_episodio_sin_abonar_el_hueco(self):
        timer = temporizador(max_gap_s=0.5, tolerar_huecos=True)
        timer.update(obs(0, State.FLOOR))
        timer.update(obs(200 * MS, State.FLOOR))

        duda = timer.update(obs(300 * MS, State.CLEAR_OTHER))
        self.assertEqual(duda.credited_ns, 200 * MS)
        self.assertEqual(duda.reason, "postura no concluyente breve")

        vuelve = timer.update(obs(400 * MS, State.FLOOR))
        # Conserva los 200 ms acreditados, pero los 200 ms desde la última
        # FLOOR (que incluyen la duda) no se abonan.
        self.assertEqual(vuelve.credited_ns, 200 * MS)

        # Hacen falta otros 800 ms de FLOOR continua tras volver: avisa a
        # los 1200 ms, no a los 1000 del criterio anterior que abonaba huecos.
        for t_ns in (600, 800, 1000):
            ultima = timer.update(obs(t_ns * MS, State.FLOOR))
        self.assertIsNone(ultima.alert)
        self.assertEqual(ultima.credited_ns, 800 * MS)
        ultima = timer.update(obs(1200 * MS, State.FLOOR))
        self.assertIsNotNone(ultima.alert)
        self.assertEqual(ultima.alert.event_ns, 1200 * MS)
        self.assertEqual(ultima.credited_ns, 1000 * MS)

    def test_erguido_reinicia_aunque_se_toleren_huecos(self):
        timer = temporizador(max_gap_s=0.5, tolerar_huecos=True)
        timer.update(obs(0, State.FLOOR))
        timer.update(obs(200 * MS, State.FLOOR))

        erguido = timer.update(obs(300 * MS, State.CLEAR_UPRIGHT))

        self.assertEqual(erguido.credited_ns, 0)
        self.assertEqual(erguido.reason, "postura no en suelo")

    def test_hueco_mayor_que_max_gap_reinicia_igual(self):
        timer = temporizador(max_gap_s=0.5, tolerar_huecos=True)
        timer.update(obs(0, State.FLOOR))
        timer.update(obs(200 * MS, State.FLOOR))

        duda = timer.update(obs(800 * MS, State.CLEAR_OTHER))

        self.assertEqual(duda.credited_ns, 0)
        self.assertEqual(duda.reason, "postura no en suelo")


class RearmeTest(unittest.TestCase):
    def alertar(self, timer, inicio_s=0):
        tiempos = [inicio_s * S + k * 200 * MS for k in range(0, 6)]
        ultima = alimentar(timer, tiempos, State.FLOOR)
        self.assertIsNotNone(ultima.alert)
        return tiempos[-1]

    def test_oclusion_no_rearma(self):
        timer = temporizador()
        self.alertar(timer)

        perdida = timer.update(obs(1_200 * MS, State.UNKNOWN))
        self.assertTrue(perdida.alerted)
        self.assertIsNone(perdida.alert)
        self.assertEqual(perdida.status, TimerStatus.ALERTED)

        # Un segundo de erguido acreditado no basta.
        parcial = alimentar(
            timer, [1_400 * MS + k * 200 * MS for k in range(0, 6)], State.CLEAR_UPRIGHT
        )
        self.assertFalse(parcial.reason == "rearmado tras postura erguida sostenida")
        self.assertTrue(parcial.alerted)
        self.assertLess(parcial.rearm_credited_ns, 2 * S)

        # A los 2 s acreditados sí rearma.
        rearme = alimentar(
            timer, [1_400 * MS + k * 200 * MS for k in range(6, 11)], State.CLEAR_UPRIGHT
        )
        self.assertFalse(rearme.alerted)
        self.assertEqual(rearme.status, TimerStatus.IDLE)
        self.assertEqual(rearme.reason, "rearmado tras postura erguida sostenida")

    def test_clear_other_no_rearma(self):
        timer = temporizador()
        self.alertar(timer)
        actualizacion = alimentar(
            timer, [1_400 * MS + k * 200 * MS for k in range(0, 15)], State.CLEAR_OTHER
        )
        self.assertTrue(actualizacion.alerted)
        self.assertEqual(actualizacion.rearm_credited_ns, 0)

    def test_unknown_con_clave_distinta_tras_aviso_bloquea(self):
        timer = temporizador()
        self.alertar(timer)

        perdida = timer.update(obs(1_200 * MS, State.UNKNOWN, clave="ep-2"))
        self.assertEqual(perdida.status, TimerStatus.BLOCKED)
        self.assertTrue(perdida.alerted)
        self.assertIsNone(perdida.alert)

        # Ni dos segundos de erguido ni volver al suelo rearman o avisan.
        for t_ns in [1_400 * MS + k * 200 * MS for k in range(0, 11)]:
            actualizacion = timer.update(obs(t_ns, State.CLEAR_UPRIGHT, clave="ep-1"))
        self.assertEqual(actualizacion.status, TimerStatus.BLOCKED)
        self.assertTrue(actualizacion.alerted)

        suelo = timer.update(obs(3_600 * MS, State.FLOOR, clave="ep-1"))
        self.assertEqual(suelo.status, TimerStatus.BLOCKED)
        self.assertIsNone(suelo.alert)

    def test_cambio_de_asociacion_bloquea_la_sesion(self):
        timer = temporizador()
        self.alertar(timer)

        cambio = timer.update(obs(1_400 * MS, State.CLEAR_UPRIGHT, clave="ep-2"))
        self.assertEqual(cambio.status, TimerStatus.BLOCKED)
        self.assertTrue(cambio.alerted)

        # Ni volviendo a la asociación original se rearma ni se avisa otra vez.
        for t_ns in [1_600 * MS + k * 200 * MS for k in range(0, 15)]:
            actualizacion = timer.update(obs(t_ns, State.CLEAR_UPRIGHT, clave="ep-1"))
        self.assertEqual(actualizacion.status, TimerStatus.BLOCKED)
        self.assertTrue(actualizacion.alerted)

        suelo = timer.update(obs(4_600 * MS, State.FLOOR, clave="ep-1"))
        self.assertEqual(suelo.status, TimerStatus.BLOCKED)
        self.assertIsNone(suelo.alert)

        # Solo el operador, cerrando la sesión, desbloquea.
        operador = timer.reset()
        self.assertEqual(operador.status, TimerStatus.IDLE)
        self.assertFalse(operador.alerted)


def criterios_sinteticos():
    return GeometryCriteria(
        min_trunk_keypoint_conf=0.5,
        min_leg_keypoint_conf=0.5,
        box_aspect_min=1.2,
        trunk_angle_max_deg=45.0,
        min_leg_extension_deg=160.0,
        min_association_iou=0.3,
    )


def deteccion_tumbado(bbox=(0.0, 300.0, 400.0, 440.0)):
    """Tumbado con tronco horizontal; el resto de puntos, en el centro."""
    x1, y1, x2, y2 = bbox
    ancho = x2 - x1
    alto = y2 - y1
    y_tronco = y1 + 0.5 * alto
    posiciones = {
        5: (x1 + 0.30 * ancho, y_tronco),
        6: (x1 + 0.40 * ancho, y_tronco),
        11: (x1 + 0.75 * ancho, y_tronco),
        12: (x1 + 0.85 * ancho, y_tronco),
    }
    centro = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)
    puntos = tuple(
        Keypoint(
            x=float(posiciones.get(indice, centro)[0]),
            y=float(posiciones.get(indice, centro)[1]),
            confidence=0.9,
        )
        for indice in range(17)
    )
    return Detection(
        bbox=tuple(float(valor) for valor in bbox),
        confidence=0.9,
        keypoints=puntos,
    )


class IntegracionGeometriaTest(unittest.TestCase):
    """Tumbado en el suelo: la cadena geometría + temporizador avisa."""

    def test_tumbado_sostenido_avisa_a_los_120_s(self):
        evaluador = GeometryEvaluator(criterios_sinteticos())
        timer = FloorTimer(persistence_s=120.0, rearm_s=2.0, max_gap_s=0.2)
        deteccion = deteccion_tumbado()

        avisos = []
        for indice in range(961):  # 8 Hz durante 120 s
            t_ns = indice * 125 * MS
            observacion = evaluador.observe(
                event_ns=t_ns, session_id="sala", detections=[deteccion]
            )
            self.assertEqual(observacion.state, State.FLOOR)
            actualizacion = timer.update(observacion)
            if actualizacion.alert is not None:
                avisos.append(actualizacion.alert)

        self.assertEqual(len(avisos), 1)
        self.assertEqual(avisos[0].event_ns, 120 * S)
        self.assertEqual(timer.status, TimerStatus.ALERTED)

    def test_hueco_sin_deteccion_conserva_lo_acumulado(self):
        evaluador = GeometryEvaluator(criterios_sinteticos())
        timer = FloorTimer(persistence_s=120.0, rearm_s=2.0, max_gap_s=0.2)
        deteccion = deteccion_tumbado()

        clave_original = None
        for indice in range(17):  # 2 s a 8 Hz
            observacion = evaluador.observe(
                event_ns=indice * 125 * MS, session_id="sala", detections=[deteccion]
            )
            clave_original = observacion.episode_key
            timer.update(observacion)
        self.assertEqual(timer.status, TimerStatus.ACCUMULATING)

        # Cero detecciones: es un hueco breve de la misma persona, sin
        # evidencia de cambio de objetivo.
        perdida = evaluador.observe(
            event_ns=2_075 * MS, session_id="sala", detections=[]
        )
        self.assertEqual(perdida.state, State.UNKNOWN)
        self.assertEqual(perdida.reason, "sin_deteccion")
        self.assertEqual(perdida.episode_key, clave_original)
        conservado = timer.update(perdida)
        self.assertEqual(conservado.credited_ns, 2_000 * MS)

        # Al recuperar la misma caja 150 ms después de la última FLOOR no se
        # abona el hueco, pero no se pierde lo acreditado antes de la pérdida.
        vuelve = evaluador.observe(
            event_ns=2_150 * MS, session_id="sala", detections=[deteccion]
        )
        self.assertEqual(vuelve.state, State.FLOOR)
        self.assertEqual(vuelve.episode_key, clave_original)
        recuperado = timer.update(vuelve)
        self.assertEqual(recuperado.credited_ns, 2_000 * MS)

        siguiente = timer.update(
            evaluador.observe(
                event_ns=2_275 * MS, session_id="sala", detections=[deteccion]
            )
        )
        self.assertEqual(siguiente.credited_ns, 2_125 * MS)

    def test_dos_personas_rompen_la_asociacion_y_no_se_hereda_tiempo(self):
        evaluador = GeometryEvaluator(criterios_sinteticos())
        timer = FloorTimer(persistence_s=120.0, rearm_s=2.0, max_gap_s=0.2)
        deteccion = deteccion_tumbado()
        otra_persona = deteccion_tumbado((450.0, 250.0, 600.0, 440.0))

        clave_original = None
        for indice in range(17):  # 2 s acreditados
            observacion = evaluador.observe(
                event_ns=indice * 125 * MS, session_id="sala", detections=[deteccion]
            )
            clave_original = observacion.episode_key
            timer.update(observacion)
        self.assertEqual(timer.status, TimerStatus.ACCUMULATING)

        # Aparecen dos personas: no es una pérdida breve de la misma pose.
        dos = evaluador.observe(
            event_ns=2_125 * MS,
            session_id="sala",
            detections=[deteccion, otra_persona],
        )
        self.assertEqual(dos.state, State.UNKNOWN)
        self.assertEqual(dos.reason, "multiples_detecciones")
        self.assertNotEqual(dos.episode_key, clave_original)

        descartado = timer.update(dos)
        self.assertEqual(descartado.credited_ns, 0)
        self.assertEqual(descartado.status, TimerStatus.IDLE)

        # Queda una caja en el mismo sitio: empieza de cero, no hereda nada.
        una = evaluador.observe(
            event_ns=2_250 * MS, session_id="sala", detections=[deteccion]
        )
        self.assertEqual(una.state, State.FLOOR)
        self.assertNotEqual(una.episode_key, clave_original)
        primero = timer.update(una)
        self.assertEqual(primero.credited_ns, 0)

        segundo = timer.update(
            evaluador.observe(
                event_ns=2_375 * MS, session_id="sala", detections=[deteccion]
            )
        )
        self.assertEqual(segundo.credited_ns, 125 * MS)


if __name__ == "__main__":
    unittest.main()
