"""Pruebas de la fuente de captura con dobles de cámara.

No abren ninguna cámara: un backend falso entrega imágenes y un reloj
inyectado fija las marcas. Cubren lectura fallida, imagen caducada,
descarte de imágenes antiguas y la separación entre el reloj de evidencia
y la latencia de recepción.
"""

import sys
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest import mock

from fallmonitor.contracts import FramePacket
from fallmonitor.source import (
    CapturedImage,
    FrameSource,
    FrameStatus,
    OpenCvBackend,
    SourceError,
)


class BackendQueTarda:
    """Backend cuya lectura consume tiempo del reloj inyectado."""

    def __init__(self, reloj, capturada, retardo_ns):
        self.reloj = reloj
        self.capturada = capturada
        self.retardo_ns = retardo_ns
        self.cerrado = False

    def read(self):
        self.reloj.avanzar(self.retardo_ns)
        return self.capturada

    def close(self):
        self.cerrado = True


class RelojFalso:
    def __init__(self, ahora_ns=0):
        self.ahora_ns = ahora_ns

    def __call__(self):
        return self.ahora_ns

    def avanzar(self, delta_ns):
        self.ahora_ns += delta_ns


@dataclass
class BackendFalso:
    """Backend tipo `cv2.VideoCapture` con lecturas programadas."""

    lecturas: list
    cerrado: bool = False

    def __init__(self, lecturas, frame_size=None):
        self.lecturas = list(lecturas)
        self.cerrado = False
        self.lecturas_realizadas = 0
        # Solo los backends que declaran tamaño participan en la
        # resolución declarada; los dobles antiguos lo dejan en None.
        self.frame_size = frame_size

    def read(self):
        self.lecturas_realizadas += 1
        if not self.lecturas:
            return None
        siguiente = self.lecturas.pop(0)
        if isinstance(siguiente, Exception):
            raise siguiente
        return siguiente

    def close(self):
        self.cerrado = True


def imagen(ancho, alto):
    """Imagen falsa con la misma forma que un array de OpenCV."""
    return SimpleNamespace(shape=(alto, ancho, 3))


def fuente(
    lecturas,
    reloj,
    *,
    max_frame_age_ns=250_000_000,
    frame_size=None,
):
    """Fuente con un backend falso y un registro de aperturas."""
    aperturas = []

    def abrir():
        backend = BackendFalso(lecturas, frame_size=frame_size)
        aperturas.append(backend)
        return backend

    origen = FrameSource(
        abrir,
        clock_ns=reloj,
        max_frame_age_ns=max_frame_age_ns,
        session_id="prueba",
    )
    return origen, aperturas


class LecturaTest(unittest.TestCase):
    def test_entrega_paquete_con_ambos_relojes(self):
        reloj = RelojFalso(5_000_000_000)
        imagen = object()
        origen, _ = fuente([CapturedImage(image=imagen)], reloj)

        self.assertEqual(origen.poll(), FrameStatus.OK)
        lectura = origen.next_frame()

        self.assertEqual(lectura.status, FrameStatus.OK)
        self.assertIsInstance(lectura.packet, FramePacket)
        self.assertEqual(lectura.packet.frame_id, 0)
        # Sin marca fiable de la fuente, la evidencia es la recepción.
        self.assertEqual(lectura.packet.event_ns, 5_000_000_000)
        self.assertEqual(lectura.packet.received_ns, 5_000_000_000)
        self.assertIs(lectura.packet.image, imagen)
        self.assertIsNone(lectura.packet.source_time_ns)

    def test_lectura_fallida(self):
        reloj = RelojFalso()
        origen, _ = fuente([None], reloj)

        self.assertEqual(origen.poll(), FrameStatus.READ_FAILED)
        self.assertIn("lectura", origen.last_reason)
        lectura = origen.next_frame()
        self.assertEqual(lectura.status, FrameStatus.NO_FRAME)
        self.assertIsNone(lectura.packet)
        self.assertEqual(origen.read_failures, 1)

    def test_excepcion_del_backend_se_reporta_sin_abortar(self):
        reloj = RelojFalso()
        origen, _ = fuente([RuntimeError("desconectada")], reloj)

        self.assertEqual(origen.poll(), FrameStatus.READ_FAILED)
        self.assertIn("desconectada", origen.last_reason)
        self.assertEqual(origen.read_failures, 1)

    def test_fuente_cerrada(self):
        reloj = RelojFalso()
        origen, aperturas = fuente([], reloj)
        origen.close()

        self.assertTrue(aperturas[0].cerrado)
        self.assertEqual(origen.poll(), FrameStatus.READ_FAILED)
        self.assertIn("cerrada", origen.last_reason)
        self.assertEqual(origen.next_frame().status, FrameStatus.NO_FRAME)
        # Cerrar dos veces es inocuo.
        origen.close()

    def test_no_hay_imagen_sin_poll(self):
        reloj = RelojFalso()
        origen, _ = fuente([CapturedImage(image=object())], reloj)
        self.assertEqual(origen.next_frame().status, FrameStatus.NO_FRAME)


class CaducidadYDescarteTest(unittest.TestCase):
    def test_imagen_caducada_no_produce_paquete(self):
        reloj = RelojFalso()
        origen, _ = fuente([CapturedImage(image=object())], reloj, max_frame_age_ns=200_000_000)
        origen.poll()
        reloj.avanzar(200_000_001)

        lectura = origen.next_frame()
        self.assertEqual(lectura.status, FrameStatus.STALE)
        self.assertIsNone(lectura.packet)
        self.assertIn("caducada", lectura.reason)
        self.assertEqual(origen.stale_frames, 1)
        # La imagen caducada se descarta: un segundo intento no la recupera.
        self.assertEqual(origen.next_frame().status, FrameStatus.NO_FRAME)

    def test_imagen_en_el_limite_sigue_siendo_valida(self):
        reloj = RelojFalso()
        origen, _ = fuente([CapturedImage(image=object())], reloj, max_frame_age_ns=200_000_000)
        origen.poll()
        reloj.avanzar(200_000_000)
        self.assertEqual(origen.next_frame().status, FrameStatus.OK)

    def test_descarte_de_imagen_antigua_al_llegar_otra(self):
        reloj = RelojFalso(1_000_000_000)
        primera = CapturedImage(
            image=object(),
            event_ns=1_000_000_000,
            source_time_origin="video_ms",
        )
        segunda = CapturedImage(
            image=object(),
            event_ns=1_100_000_000,
            source_time_origin="video_ms",
        )
        origen, _ = fuente([primera, segunda], reloj)

        self.assertEqual(origen.poll(), FrameStatus.OK)
        reloj.avanzar(100_000_000)
        self.assertEqual(origen.poll(), FrameStatus.OK)

        self.assertEqual(origen.discarded_frames, 1)
        lectura = origen.next_frame()
        self.assertEqual(lectura.status, FrameStatus.OK)
        self.assertEqual(lectura.packet.event_ns, 1_100_000_000)
        self.assertEqual(lectura.packet.frame_id, 0)

    def test_frame_id_avanza_por_paquete_entregado(self):
        reloj = RelojFalso()
        origen, _ = fuente(
            [CapturedImage(image=object()), CapturedImage(image=object())], reloj
        )
        origen.poll()
        primero = origen.next_frame().packet
        reloj.avanzar(1)
        origen.poll()
        segundo = origen.next_frame().packet
        self.assertEqual((primero.frame_id, segundo.frame_id), (0, 1))


class RelojDeEvidenciaTest(unittest.TestCase):
    def test_evidencia_de_replay_no_es_el_reloj_de_recepcion(self):
        # Replay: la marca de la fuente es 1 s y la recepción ocurre a los 5 s.
        reloj = RelojFalso(5_000_000_000)
        capturada = CapturedImage(
            image=object(),
            event_ns=1_000_000_000,
            source_time_origin="video_ms",
        )
        origen, _ = fuente([capturada], reloj, max_frame_age_ns=10_000_000_000)

        origen.poll()
        paquete = origen.next_frame().packet

        self.assertEqual(paquete.event_ns, 1_000_000_000)
        self.assertEqual(paquete.received_ns, 5_000_000_000)
        self.assertEqual(paquete.source_time_ns, 1_000_000_000)
        self.assertEqual(paquete.source_time_origin, "video_ms")

    def test_procesar_tarde_no_altera_el_reloj_de_evidencia(self):
        reloj = RelojFalso(5_000_000_000)
        capturada = CapturedImage(
            image=object(),
            event_ns=1_000_000_000,
            source_time_origin="video_ms",
        )
        origen, _ = fuente([capturada], reloj, max_frame_age_ns=10_000_000_000)
        origen.poll()
        reloj.avanzar(50_000_000)
        paquete = origen.next_frame().packet

        self.assertEqual(paquete.event_ns, 1_000_000_000)
        # La latencia de software sí refleja el retraso de procesamiento.
        self.assertEqual(paquete.received_ns - paquete.event_ns, 4_000_000_000)
        self.assertEqual(reloj.ahora_ns - paquete.received_ns, 50_000_000)

    def test_evento_posterior_a_la_recepcion_se_rechaza(self):
        reloj = RelojFalso(2_000_000_000)
        capturada = CapturedImage(
            image=object(),
            event_ns=3_000_000_000,
            source_time_origin="video_ms",
        )
        origen, _ = fuente([capturada], reloj)
        self.assertEqual(origen.poll(), FrameStatus.READ_FAILED)
        self.assertIn("reloj", origen.last_reason)

    def test_recepcion_se_fecha_despues_de_leer_la_imagen(self):
        reloj = RelojFalso(5_000_000_000)
        capturada = CapturedImage(
            image=object(),
            event_ns=1_000_000_000,
            source_time_origin="video_ms",
        )

        def abrir():
            return BackendQueTarda(reloj, capturada, 40_000_000)

        origen = FrameSource(
            abrir,
            clock_ns=reloj,
            max_frame_age_ns=1_000_000_000,
        )
        origen.poll()
        paquete = origen.next_frame().packet

        # `read()` consumió 40 ms: la recepción debe ser 5,040 s, no el
        # instante anterior a la lectura. La marca del sensor no cambia.
        self.assertEqual(paquete.received_ns, 5_040_000_000)
        self.assertEqual(paquete.event_ns, 1_000_000_000)
        self.assertEqual(paquete.source_time_ns, 1_000_000_000)

    def test_marca_de_fuente_sin_procedencia_se_rechaza(self):
        with self.assertRaises(SourceError):
            CapturedImage(image=object(), event_ns=1_000_000_000)

    def test_reloj_no_monotonico(self):
        reloj = RelojFalso(10)
        origen, _ = fuente([CapturedImage(image=object())], reloj)
        origen.poll()
        reloj.ahora_ns = 5
        self.assertEqual(origen.next_frame().status, FrameStatus.READ_FAILED)
        self.assertIn("monotónico", origen.last_reason)


class OpenCvBackendUrlTest(unittest.TestCase):
    """El backend acepta una URL de cámara IP sin abrir red en la prueba."""

    def test_acepta_url_y_solicita_la_resolucion_del_perfil(self):
        creadas = []

        class CapturaFalsa:
            def __init__(self, fuente):
                self.fuente = fuente
                self.liberada = False
                self.configuraciones = []

            def isOpened(self):
                return True

            def set(self, propiedad, valor):
                self.configuraciones.append((propiedad, valor))

            def get(self, propiedad):
                return 640 if propiedad == 3 else 480

            def read(self):
                return True, object()

            def release(self):
                self.liberada = True

        def abrir(fuente):
            captura = CapturaFalsa(fuente)
            creadas.append(captura)
            return captura

        cv2_falso = SimpleNamespace(
            CAP_PROP_FRAME_WIDTH=3,
            CAP_PROP_FRAME_HEIGHT=4,
            VideoCapture=abrir,
        )
        url = "http://192.168.1.139:8080/video"

        with mock.patch.dict(sys.modules, {"cv2": cv2_falso}):
            backend = OpenCvBackend(url, width=640, height=480)

        self.assertEqual(creadas[0].fuente, url)
        self.assertEqual(creadas[0].configuraciones, [(3, 640), (4, 480)])
        self.assertEqual(backend.frame_size, (640, 480))
        backend.close()
        self.assertTrue(creadas[0].liberada)

    def test_url_vacia_falla_sin_importar_opencv(self):
        with self.assertRaises(SourceError):
            OpenCvBackend("   ")


class ReinicioTest(unittest.TestCase):
    def test_reinicio_explicito_abre_otro_backend(self):
        reloj = RelojFalso()
        origen, aperturas = fuente([CapturedImage(image=object())], reloj)
        origen.poll()

        origen.restart()

        self.assertEqual(len(aperturas), 2)
        self.assertTrue(aperturas[0].cerrado)
        self.assertEqual(origen.generation, 2)
        self.assertEqual(origen.next_frame().status, FrameStatus.NO_FRAME)

    def test_apertura_fallida_queda_registrada(self):
        def abrir():
            raise SourceError("sin cámara")

        origen = FrameSource(
            abrir,
            clock_ns=RelojFalso(),
            max_frame_age_ns=200_000_000,
        )

        self.assertFalse(origen.is_open)
        self.assertIn("sin cámara", origen.last_reason)
        self.assertEqual(origen.poll(), FrameStatus.READ_FAILED)


if __name__ == "__main__":
    unittest.main()
