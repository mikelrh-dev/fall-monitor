import argparse
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from fallmonitor.contracts import Detection, Keypoint
from fallmonitor.reglas.permanencia import TimerStatus
from fallmonitor.reglas.permanencia_multi import PermanenciaMultiTrack
from fallmonitor.reglas.postura import GeometryCriteria

SEG = 1_000_000_000
DT = SEG // 8  # cadencia de la caché: 8 FPS
CRITERIOS = GeometryCriteria(
    min_trunk_keypoint_conf=0.5,
    min_leg_keypoint_conf=0.5,
    box_aspect_min=1.1,
    trunk_angle_max_deg=60.0,
    min_leg_extension_deg=160.0,
    min_association_iou=0.3,
)


def _deteccion(bbox, posiciones, confianza=0.9, confianza_deteccion=0.9):
    puntos = [(50.0, 20.0, confianza)] * 17
    for indice, (x, y) in posiciones.items():
        puntos[indice] = (float(x), float(y), confianza)
    return Detection(
        bbox=tuple(float(v) for v in bbox),
        confidence=confianza_deteccion,
        keypoints=tuple(
            Keypoint(x=x, y=y, confidence=c) for x, y, c in puntos
        ),
    )


def tumbada(desplazamiento_x=0.0):
    dx = desplazamiento_x
    return _deteccion(
        (10 + dx, 5, 80 + dx, 30),
        {
            5: (20 + dx, 15), 6: (35 + dx, 15),
            11: (45 + dx, 17), 12: (60 + dx, 17),
            13: (70 + dx, 18), 14: (85 + dx, 18),
        },
    )


def de_pie(desplazamiento_x=0.0):
    dx = desplazamiento_x
    return _deteccion(
        (20 + dx, 5, 80 + dx, 120),
        {
            5: (40 + dx, 30), 6: (60 + dx, 30),
            11: (42 + dx, 60), 12: (58 + dx, 60),
            13: (42 + dx, 90), 14: (58 + dx, 90),
            15: (42 + dx, 115), 16: (58 + dx, 115),
        },
    )


def fantasma():
    """Detección estática tipo silla: erguida, confianza de detección baja."""
    return _deteccion(
        (130, 30, 200, 170),
        {
            5: (150, 40), 6: (180, 40),
            11: (155, 80), 12: (175, 80),
            13: (155, 120), 14: (175, 120),
            15: (155, 160), 16: (175, 160),
        },
        confianza_deteccion=0.35,
    )


class PermanenciaMultiTrackTest(unittest.TestCase):
    def _gestor(self, tolerar_huecos=False):
        return PermanenciaMultiTrack(
            CRITERIOS,
            persistence_s=0.3,
            rearm_s=0.25,
            max_gap_s=0.5,
            tolerar_huecos=tolerar_huecos,
        )

    @staticmethod
    def _serie(gestor, secuencia):
        """secuencia: lista de dicts track→detección por fotograma."""
        salidas = []
        for indice, detecciones in enumerate(secuencia):
            salidas.append(
                gestor.actualizar(
                    detecciones, event_ns=indice * DT, session_id="sesion"
                )
            )
        return salidas

    @staticmethod
    def _acreditados(salidas, track_id):
        return [s[track_id].actualizacion.credited_ns / 1e9 for s in salidas]

    def test_dos_personas_en_el_suelo_acumulan_en_paralelo(self):
        gestor = self._gestor()
        secuencia = [{1: tumbada(), 2: tumbada(150.0)} for _ in range(5)]
        salidas = self._serie(gestor, secuencia)
        self.assertEqual(self._acreditados(salidas, 1), [0.0, 0.125, 0.25, 0.375, 0.375])
        self.assertEqual(self._acreditados(salidas, 2), [0.0, 0.125, 0.25, 0.375, 0.375])
        self.assertIs(
            salidas[-1][1].actualizacion.status, TimerStatus.ALERTED
        )
        self.assertIs(
            salidas[-1][2].actualizacion.status, TimerStatus.ALERTED
        )
        self.assertIsNotNone(salidas[3][1].actualizacion.alert)
        self.assertIsNotNone(salidas[3][2].actualizacion.alert)

    def test_persona_que_se_acerca_no_interrumpe_al_que_ya_esta_tumbado(self):
        con_aproximacion = [{1: tumbada()} for _ in range(2)] + [
            {1: tumbada(), 2: de_pie(desplazamiento_x=10.0 * i)}
            for i in range(4)
        ]
        gestor = self._gestor()
        salidas = self._serie(gestor, con_aproximacion)
        self.assertEqual(
            self._acreditados(salidas, 1), [0.0, 0.125, 0.25, 0.375, 0.375, 0.375]
        )
        self.assertTrue(all(v == 0.0 for v in self._acreditados(salidas[2:], 2)))

        # Y es idéntico a la secuencia en solitario.
        gestor_solo = self._gestor()
        salidas_solo = self._serie(gestor_solo, [{1: tumbada()} for _ in range(6)])
        self.assertEqual(
            self._acreditados(salidas, 1), self._acreditados(salidas_solo, 1)
        )

    def test_oclusion_breve_no_abona_el_intervalo_no_observado(self):
        gestor = self._gestor(tolerar_huecos=False)
        secuencia = [
            {1: tumbada()},
            {1: tumbada()},
            {},  # oculta: el track no aparece en este fotograma
            {},
            {1: tumbada()},
            {1: tumbada()},
        ]
        salidas = self._serie(gestor, secuencia)
        # Tras volver: conserva lo acreditado (0,125) pero el hueco ausente
        # (0,25 s) no se abona; el siguiente intervalo sí.
        self.assertEqual(salidas[4][1].actualizacion.credited_ns / 1e9, 0.125)
        self.assertEqual(salidas[5][1].actualizacion.credited_ns / 1e9, 0.25)

    def test_desaparicion_larga_reinicia_sin_transferir_tiempo(self):
        gestor = self._gestor(tolerar_huecos=False)
        secuencia = [{1: tumbada()}, {1: tumbada()}] + [{} for _ in range(8)] + [
            {1: tumbada()},
            {1: tumbada()},
        ]
        salidas = self._serie(gestor, secuencia)
        # Al volver tras >max_gap sin observarla: episodio nuevo a cero.
        self.assertEqual(salidas[10][1].actualizacion.credited_ns, 0)
        self.assertEqual(salidas[11][1].actualizacion.credited_ns / 1e9, 0.125)

    def test_cambio_de_identidad_por_salto_de_caja_reinicia(self):
        gestor = self._gestor()
        secuencia = [
            {1: tumbada()},
            {1: tumbada()},
            {1: tumbada()},
            {1: tumbada(desplazamiento_x=400.0)},  # mismo ID, otra posición
        ]
        salidas = self._serie(gestor, secuencia)
        self.assertEqual(salidas[2][1].actualizacion.credited_ns / 1e9, 0.25)
        self.assertEqual(salidas[3][1].actualizacion.credited_ns, 0)
        self.assertIs(salidas[3][1].actualizacion.status, TimerStatus.IDLE)

    def test_deteccion_fantasma_no_interfiere_ni_acumula(self):
        secuencia = [{1: tumbada(), 9: fantasma()} for _ in range(6)]
        gestor = self._gestor()
        salidas = self._serie(gestor, secuencia)
        self.assertTrue(all(v == 0.0 for v in self._acreditados(salidas, 9)))
        self.assertEqual(
            self._acreditados(salidas, 1), [0.0, 0.125, 0.25, 0.375, 0.375, 0.375]
        )
        gestor_solo = self._gestor()
        salidas_solo = self._serie(gestor_solo, [{1: tumbada()} for _ in range(6)])
        self.assertEqual(
            self._acreditados(salidas, 1), self._acreditados(salidas_solo, 1)
        )

    @staticmethod
    def _interpolar(desde, hasta, fraccion):
        bbox = tuple(
            a + (b - a) * fraccion for a, b in zip(desde.bbox, hasta.bbox)
        )
        puntos = tuple(
            Keypoint(
                x=a.x + (b.x - a.x) * fraccion,
                y=a.y + (b.y - a.y) * fraccion,
                confidence=0.9,
            )
            for a, b in zip(desde.keypoints, hasta.keypoints)
        )
        return Detection(bbox=bbox, confidence=0.9, keypoints=puntos)

    def test_recuperacion_y_rearme_son_independientes_por_track(self):
        gestor = self._gestor()
        # Levantarse es gradual en vídeo: se interpolan caja y keypoints
        # para que la asociación del evaluador se conserve entre fotogramas.
        levantandose = [
            {1: self._interpolar(tumbada(), de_pie(), f), 2: tumbada(150.0)}
            for f in (1 / 3, 2 / 3, 1.0)
        ] + [{1: de_pie(), 2: tumbada(150.0)} for _ in range(2)]
        secuencia = [{1: tumbada(), 2: tumbada(150.0)} for _ in range(4)] + levantandose
        salidas = self._serie(gestor, secuencia)
        # Ambos alertan en el 4.º fotograma.
        self.assertIs(salidas[3][1].actualizacion.status, TimerStatus.ALERTED)
        self.assertIs(salidas[3][2].actualizacion.status, TimerStatus.ALERTED)
        # El track 1 se levanta y se rearma; el 2 sigue alertado y acreditado.
        self.assertIs(salidas[-1][1].actualizacion.status, TimerStatus.IDLE)
        self.assertEqual(salidas[-1][1].actualizacion.credited_ns, 0)
        self.assertIs(salidas[-1][2].actualizacion.status, TimerStatus.ALERTED)
        self.assertEqual(salidas[-1][2].actualizacion.credited_ns / 1e9, 0.375)

    def test_ausencia_breve_con_tolerancia_conserva_sin_abonar(self):
        gestor = self._gestor(tolerar_huecos=True)
        secuencia = [
            {1: tumbada()},
            {1: tumbada()},
            {},
            {},
            {1: tumbada()},
            {1: tumbada()},
        ]
        salidas = self._serie(gestor, secuencia)
        # Conserva lo acreditado durante la ausencia breve, pero el hueco
        # (0,25 s sin observación) no se abona al volver.
        self.assertEqual(salidas[4][1].actualizacion.credited_ns / 1e9, 0.125)
        self.assertEqual(salidas[5][1].actualizacion.credited_ns / 1e9, 0.25)

    def test_bloqueo_tras_alerta_solo_se_libera_tras_recuperacion_erguida(self):
        gestor = self._gestor()
        secuencia = (
            [{1: tumbada()} for _ in range(4)]          # alerta en el 4.º
            + [{1: tumbada(400.0)} for _ in range(2)]   # salto: pierde asociación
            + [{1: de_pie(400.0)} for _ in range(2)]    # recuperación erguida
            + [{1: tumbada(400.0)} for _ in range(5)]   # nueva acumulación completa
        )
        salidas = self._serie(gestor, secuencia)
        self.assertIs(salidas[3][1].actualizacion.status, TimerStatus.ALERTED)
        # Tras el salto queda BLOCKED y no re-alertas sin recuperación.
        self.assertIs(salidas[4][1].actualizacion.status, TimerStatus.BLOCKED)
        self.assertIs(salidas[5][1].actualizacion.status, TimerStatus.BLOCKED)
        self.assertEqual(salidas[5][1].actualizacion.credited_ns / 1e9, 0.375)
        # El primer erguido válido aún devuelve BLOCKED (la sustitución del
        # temporizador aplica desde el siguiente fotograma, ya a cero).
        self.assertIs(salidas[7][1].actualizacion.status, TimerStatus.BLOCKED)
        self.assertIs(salidas[8][1].actualizacion.status, TimerStatus.IDLE)
        self.assertEqual(salidas[8][1].actualizacion.credited_ns, 0)
        # Y solo tras reacumular la persistencia completa vuelve a alertar.
        self.assertIs(salidas[-1][1].actualizacion.status, TimerStatus.ALERTED)
        self.assertIsNotNone(salidas[-1][1].actualizacion.alert)

    def test_sin_caida_previa_tambien_acumula(self):
        # La permanencia no depende del detector de caídas: basta la cadena
        # de observaciones FLOOR del propio track.
        gestor = self._gestor()
        salidas = self._serie(gestor, [{5: tumbada()} for _ in range(4)])
        self.assertIs(salidas[-1][5].actualizacion.status, TimerStatus.ALERTED)
        self.assertIsNotNone(salidas[-1][5].actualizacion.alert)


def _deteccion_elevada():
    """Tumbado diagonal de cámara alta: tronco medio ~42°, un lado ≥50°, aspecto 1,6."""
    return _deteccion(
        (20, 40, 110, 95),
        {
            5: (40, 50), 6: (60, 50),
            11: (76, 80), 12: (78, 80),
            13: (90, 95), 14: (95, 95),
            15: (105, 110), 16: (110, 110),
        },
    )


class VarianteBilateralVisoresTest(unittest.TestCase):
    def _args(self):
        return argparse.Namespace(
            kconf=0.5, persistencia_s=0.3, rearme_s=0.25,
            max_gap_s=0.5, tolerar_huecos=False,
        )

    def test_factory_por_defecto_conserva_el_evaluador_original(self):
        from visor_comun import crear_permanencia_multi

        gestor = crear_permanencia_multi(self._args())
        for indice in range(4):
            resultado = gestor.actualizar(
                {1: _deteccion_elevada()}, event_ns=indice * DT, session_id="s"
            )[1]
        self.assertEqual(resultado.actualizacion.credited_ns, 0)
        self.assertIsNot(resultado.actualizacion.status, TimerStatus.ALERTED)

    def test_bilateral_sombra_acumula_con_perspectiva_elevada(self):
        from visor_comun import crear_permanencia_multi

        gestor = crear_permanencia_multi(self._args(), bilateral_sombra=True)
        acreditados = []
        for indice in range(4):
            resultado = gestor.actualizar(
                {1: _deteccion_elevada()}, event_ns=indice * DT, session_id="s"
            )[1]
            acreditados.append(resultado.actualizacion.credited_ns / 1e9)
        self.assertEqual(acreditados, [0.0, 0.125, 0.25, 0.375])
        self.assertIs(resultado.actualizacion.status, TimerStatus.ALERTED)


if __name__ == "__main__":
    unittest.main()
