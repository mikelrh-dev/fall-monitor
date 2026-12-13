"""Pruebas de telemetría con marcas inyectadas.

Verifican que se registran recepción, inferencia, publicación y descartes
sin almacenar píxeles, y que la latencia de software es distinta del reloj
de evidencia.
"""

import unittest

from fallmonitor.contracts import FramePacket
from fallmonitor.telemetry import Telemetry, TelemetryError


def paquete(frame_id, event_ns=1_000_000_000, received_ns=5_000_000_000):
    return FramePacket(
        frame_id=frame_id,
        event_ns=event_ns,
        received_ns=received_ns,
        image=object(),
    )


class RegistroTest(unittest.TestCase):
    def test_registro_completo_de_un_frame(self):
        telemetria = Telemetry()
        telemetria.note_received(paquete(0))
        telemetria.note_inference_start(0, 5_010_000_000)
        telemetria.note_inference_end(0, 5_040_000_000)
        telemetria.note_published(0, 5_050_000_000)

        resumen = telemetria.summary()
        self.assertEqual(resumen.frames_received, 1)
        self.assertEqual(resumen.frames_published, 1)
        self.assertEqual(resumen.incomplete_frames, 0)
        self.assertEqual(resumen.p95_processing_latency_ns, 50_000_000)
        self.assertEqual(resumen.p95_inference_ns, 30_000_000)
        self.assertEqual(resumen.max_event_lag_ns, 4_000_000_000)

    def test_publicado_sin_recepcion_falla(self):
        telemetria = Telemetry()
        with self.assertRaises(TelemetryError):
            telemetria.note_inference_start(7, 10)

    def test_orden_temporal_invalido_falla(self):
        telemetria = Telemetry()
        telemetria.note_received(paquete(0))
        with self.assertRaises(TelemetryError):
            telemetria.note_inference_start(0, 4_999_999_999)

    def test_publicacion_sin_inferencia_falla(self):
        telemetria = Telemetry()
        telemetria.note_received(paquete(0))
        with self.assertRaises(TelemetryError):
            telemetria.note_published(0, 5_100_000_000)

    def test_frame_incompleto_se_cuenta(self):
        telemetria = Telemetry()
        telemetria.note_received(paquete(0))
        resumen = telemetria.summary()
        self.assertEqual(resumen.frames_received, 1)
        self.assertEqual(resumen.frames_published, 0)
        self.assertEqual(resumen.incomplete_frames, 1)
        self.assertIsNone(resumen.p95_processing_latency_ns)

    def test_contadores_de_descarte_y_fallos(self):
        telemetria = Telemetry()
        telemetria.note_discarded(2)
        telemetria.note_discarded()
        telemetria.note_read_failure()
        telemetria.note_stale_frame()

        resumen = telemetria.summary()
        self.assertEqual(resumen.discarded_frames, 3)
        self.assertEqual(resumen.read_failures, 1)
        self.assertEqual(resumen.stale_frames, 1)

    def test_p95_por_rango_mas_cercano(self):
        telemetria = Telemetry()
        for indice in range(1, 21):
            frame_id = indice - 1
            recibido = 1_000_000_000
            telemetria.note_received(paquete(frame_id, received_ns=recibido))
            telemetria.note_inference_start(frame_id, recibido)
            telemetria.note_inference_end(frame_id, recibido + 1_000_000)
            telemetria.note_published(frame_id, recibido + indice * 1_000_000)

        resumen = telemetria.summary()
        # 20 latencias de 1..20 ms: el percentil 95 por rango más cercano es 19 ms.
        self.assertEqual(resumen.p95_processing_latency_ns, 19_000_000)

    def test_no_se_almacenan_pixeles(self):
        telemetria = Telemetry()
        telemetria.note_received(paquete(0))
        telemetria.note_inference_start(0, 5_010_000_000)
        telemetria.note_inference_end(0, 5_020_000_000)
        telemetria.note_published(0, 5_030_000_000)

        registro = telemetria.timings()[0]
        self.assertFalse(hasattr(registro, "image"))
        self.assertEqual(
            set(registro.__dataclass_fields__),
            {
                "frame_id",
                "event_ns",
                "received_ns",
                "inference_start_ns",
                "inference_end_ns",
                "published_ns",
                "discarded_before",
            },
        )

    def test_evidencia_y_latencia_son_ejes_distintos(self):
        telemetria = Telemetry()
        # Replay: evidencia a 1 s, recepción a 5 s, publicación 40 ms después.
        telemetria.note_received(paquete(0, event_ns=1_000_000_000, received_ns=5_000_000_000))
        telemetria.note_inference_start(0, 5_005_000_000)
        telemetria.note_inference_end(0, 5_030_000_000)
        telemetria.note_published(0, 5_040_000_000)

        registro = telemetria.timings()[0]
        self.assertEqual(registro.event_ns, 1_000_000_000)
        self.assertEqual(registro.processing_latency_ns, 40_000_000)
        self.assertEqual(registro.inference_ns, 25_000_000)
        self.assertEqual(registro.event_lag_ns, 4_000_000_000)


if __name__ == "__main__":
    unittest.main()
