import sys
import time
import unittest
from pathlib import Path

RAIZ_ENTREGA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_ENTREGA / "src"))
sys.path.insert(0, str(RAIZ_ENTREGA / "scripts"))

import probar_web


class CapturaFalsa:
    """Cámara de prueba: entrega la lista y después falla como una real."""

    def __init__(self, frames):
        self._frames = list(frames)
        self.llamadas_set = []
        self.released = False

    def isOpened(self):
        return True

    def set(self, propiedad, valor):
        self.llamadas_set.append((propiedad, valor))
        return True

    def read(self):
        if self._frames:
            return True, self._frames.pop(0)
        # Igual que una cámara sin fotogramas: no bloquea al lector.
        time.sleep(0.01)
        return False, None

    def release(self):
        self.released = True


class LectorSinBufferTest(unittest.TestCase):
    def test_solicita_un_solo_fotograma_en_buffer(self):
        captura = CapturaFalsa(["frame"])
        lector = probar_web.LectorSinBuffer(lambda: captura)
        try:
            self.assertEqual(lector.esperar_frame(1.0), "frame")
        finally:
            lector.close()

        self.assertIn(
            (probar_web.cv2.CAP_PROP_BUFFERSIZE, 1), captura.llamadas_set
        )
        self.assertTrue(captura.released)

    def test_conserva_el_ultimo_y_no_repite_el_mismo(self):
        captura = CapturaFalsa([1, 2, 3, 4, 5])
        lector = probar_web.LectorSinBuffer(lambda: captura)
        try:
            self.assertIsNotNone(lector.esperar_frame(1.0))
            limite = time.monotonic() + 2.0
            while lector.secuencia < 5 and time.monotonic() < limite:
                time.sleep(0.005)

            frame, secuencia = lector.nueva(0)
            self.assertEqual(frame, 5)
            self.assertEqual(secuencia, 5)
            # El mismo fotograma no se entrega dos veces: el visor espera
            # al siguiente en vez de gastar GPU repitiéndolo.
            self.assertEqual(lector.nueva(secuencia), (None, secuencia))
        finally:
            lector.close()


import argparse, json, tempfile


class RelojFalso:
    def __init__(self):
        self.ahora = 0.0

    def __call__(self):
        return self.ahora


class RitmoReproduccionTest(unittest.TestCase):
    def test_espera_solo_el_tiempo_restante_del_siguiente_fotograma(self):
        reloj = RelojFalso()
        ritmo = probar_web.RitmoReproduccion(reloj=reloj)
        ritmo.programar(0.125)
        reloj.ahora = 0.100
        self.assertAlmostEqual(ritmo.espera(), 0.025)

    def test_no_acumula_deuda_si_el_procesado_es_mas_lento_que_la_fuente(self):
        reloj = RelojFalso()
        ritmo = probar_web.RitmoReproduccion(reloj=reloj)
        ritmo.programar(0.125)
        reloj.ahora = 0.500
        # Llegó tarde: el siguiente turno vence ya, sin ráfaga de recuperación.
        ritmo.programar(0.125)
        self.assertEqual(ritmo.espera(), 0.0)
        # Ese fotograma tarda 0,1 s en procesarse; el siguiente delta es 125 ms.
        reloj.ahora = 0.600
        ritmo.programar(0.125)
        # Vuelve a ir por delante: se espera solo lo que falta para 1x.
        self.assertAlmostEqual(ritmo.espera(), 0.025)

    def test_reiniciar_descarta_la_deuda_de_una_vuelta_anterior(self):
        reloj = RelojFalso()
        ritmo = probar_web.RitmoReproduccion(reloj=reloj)
        ritmo.programar(0.125)
        reloj.ahora = 5.0
        ritmo.reiniciar()
        self.assertEqual(ritmo.espera(), 0.0)


class ModoCacheadoTest(unittest.TestCase):
    def _crear_evento(self, directorio, deteccion=None):
        carpeta = directorio / "temporal"
        carpeta.mkdir()
        lineas_manifest = []
        for i, ts in enumerate([0, 125_000_000]):
            lineas_manifest.append(json.dumps({"type": "frame", "timestamp_ns": ts, "image": f"frame_{i:08d}.jpg", "frame_index": i}))
        (carpeta / "manifest.jsonl").write_text("\n".join(lineas_manifest) + "\n", encoding="utf-8")
        import numpy as np
        img = np.zeros((48, 64, 3), dtype="uint8")
        for i in range(2):
            probar_web.cv2.imwrite(str(carpeta / f"frame_{i:08d}.jpg"), img)
        cache = directorio / "cache.jsonl"
        det = deteccion or {"bbox_xyxy": [10, 10, 40, 40], "confidence": 0.9, "keypoints": [[20, 15, 0.9]] * 17}
        lineas = [json.dumps({"type": "header", "cache_id": probar_web.CACHE_ID, "split": "train"})]
        for i, ts in enumerate([0, 125_000_000]):
            lineas.append(json.dumps({"type": "frame", "timestamp_ns": ts, "frame_index": i, "detections": [det]}))
        lineas.append(json.dumps({"type": "complete", "frame_count": 2}))
        cache.write_text("\n".join(lineas) + "\n", encoding="utf-8")
        return {"event_id": "test__evento", "dataset": "test", "stratum": "test", "label": "fall", "subject": "s", "group": "g", "camara_o_vista": "", "carpeta_temporal": carpeta, "ruta_cache": cache, "video_local": directorio / "video.mp4", "estado_cache": "completada", "notas": ""}

    def test_reproductor_cacheado_sin_yolo(self):
        with tempfile.TemporaryDirectory() as tmp:
            evento = self._crear_evento(Path(tmp))
            args = argparse.Namespace(kconf=0.5, persistencia_s=3.0, jpg_calidad=85, dispositivo="cpu", camara=None)
            rep = probar_web.Reproductor([Path("test__evento")], None, args, eventos_cache=[evento])
            jpg = rep.frame_jpeg()
            self.assertTrue(jpg and jpg[:2] == b"\xff\xd8")
            estado = rep.estado()
            self.assertTrue(estado["modo_cacheado"])
            self.assertIsNotNone(estado["diagnostico_sombra"])
            self.assertTrue(rep._motor_sombra._settings.tracking.multi_track_enabled)
            self.assertEqual(
                estado["diagnostico_sombra"]["tracks"][0]["track_id"], 1
            )
            json.dumps(estado)
            self.assertEqual(rep.nombres(), ["test__evento"])
            # La permanencia cacheada es real por track (no un contador a
            # cero fijo): el gestor multi-track existe y el estado es el suyo.
            self.assertIsNotNone(rep._permanencia_multi)
            self.assertIn(estado["estado"], ("IDLE", "ACCUMULATING", "ALERTED", "BLOCKED"))

    def test_permanencia_cacheada_acredita_tiempo_con_observaciones_fundadas(self):
        # Persona tumbada según el evaluador geométrico (no el motor sombra):
        # tronco horizontal y caja ancha en dos fotogramas separados 125 ms.
        puntos = [[30, 15, 0.9]] * 17
        puntos[5] = [20, 15, 0.9]
        puntos[6] = [35, 15, 0.9]
        puntos[11] = [45, 17, 0.9]
        puntos[12] = [60, 17, 0.9]
        det_tumbada = {
            "bbox_xyxy": [10, 5, 80, 30], "confidence": 0.9, "keypoints": puntos,
        }
        with tempfile.TemporaryDirectory() as tmp:
            evento = self._crear_evento(Path(tmp), deteccion=det_tumbada)
            args = argparse.Namespace(
                kconf=0.5, persistencia_s=3.0, jpg_calidad=85,
                dispositivo="cpu", camara=None,
            )
            rep = probar_web.Reproductor(
                [Path("test__evento")], None, args, eventos_cache=[evento]
            )
            rep.frame_jpeg()
            rep.frame_jpeg()
            estado = rep.estado()
            self.assertTrue(estado["suelo"])
            self.assertEqual(estado["estado"], "ACCUMULATING")
            self.assertGreaterEqual(estado["acreditado_s"], 0.1)

    def test_cache_pacing_uses_timestamp_delta_not_fixed_fps(self):
        with tempfile.TemporaryDirectory() as tmp:
            evento = self._crear_evento(Path(tmp))
            args = argparse.Namespace(
                kconf=0.5, persistencia_s=3.0, jpg_calidad=85,
                dispositivo="cpu", camara=None,
            )
            rep = probar_web.Reproductor(
                [Path("test__evento")], None, args, eventos_cache=[evento]
            )
            reloj = RelojFalso()
            rep._ritmo = probar_web.RitmoReproduccion(reloj=reloj)

            rep.frame_jpeg()  # ts=0; el siguiente está a 125 ms
            self.assertAlmostEqual(rep._ritmo.espera(), 0.125)

            reloj.ahora = 0.050
            self.assertAlmostEqual(rep.intervalo_stream(), 0.075)

            rep.frame_jpeg()  # último: no hay siguiente delta que esperar
            self.assertEqual(rep._ritmo.espera(), 0.0)


class DibujoProporcionalTest(unittest.TestCase):
    def test_panel_no_tapa_el_fotograma_pequeno(self):
        import numpy as np

        from entrega_v2.contracts import Detection, Keypoint, Observation, State
        from entrega_v2.reglas.permanencia import TimerStatus, TimerUpdate
        from visor_comun import ResultadoFrame

        puntos = tuple(Keypoint(x=160.0, y=120.0, confidence=0.9) for _ in range(17))
        deteccion = Detection(
            bbox=(100.0, 80.0, 220.0, 160.0), confidence=0.9, keypoints=puntos
        )
        observacion = Observation(
            event_ns=0, session_id="test", episode_key="ep-1",
            state=State.CLEAR_UPRIGHT, reason=None,
        )
        actualizacion = TimerUpdate(
            status=TimerStatus.IDLE, alerted=False, credited_ns=0,
            rearm_credited_ns=0, alert=None, reason=None,
        )
        imagen = np.full((240, 320, 3), 80, dtype="uint8")
        dibujada = probar_web.dibujar_resultado(
            imagen,
            ResultadoFrame((deteccion,), observacion, actualizacion),
            fps=8.0, fuente="evento_prueba", avisos=0, persistencia_s=3.0,
        )
        self.assertEqual(dibujada.shape, imagen.shape)
        pixeles_negros = int((dibujada == 0).all(axis=2).sum())
        fraccion_panel = pixeles_negros / (320 * 240)
        # Antes: panel fijo 320x118 = 49 % del fotograma. Ahora debe ser
        # una esquina proporcional claramente menor.
        self.assertLess(fraccion_panel, 0.15)

    def test_lista_distingue_etiqueta_real_de_diagnostico_historico(self):
        html = (RAIZ_ENTREGA / "assets" / "web" / "prueba.html").read_text(
            encoding="utf-8"
        )
        self.assertIn("diag. anterior", html)
        self.assertIn("caída real", html)
        self.assertNotIn("${ev.stratum || ev.label}", html)


class VideosDelManifiestoTest(unittest.TestCase):
    def test_resuelve_video_local_relativo_desde_la_raiz(self):
        import csv as _csv
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "assets" / "videos" / "edf").mkdir(parents=True)
            video = base / "assets" / "videos" / "edf" / "edf__x.mp4"
            video.write_bytes(b"x")
            manifiesto = base / "m.csv"
            with open(manifiesto, "w", encoding="utf-8", newline="") as fh:
                w = _csv.DictWriter(fh, fieldnames=["event_id", "video_local"])
                w.writeheader()
                w.writerow({"event_id": "edf__x", "video_local": "assets/videos/edf/edf__x.mp4"})
                w.writerow({"event_id": "edf__ausente", "video_local": "assets/videos/edf/no.mp4"})
            original = probar_web.RAIZ_ENTREGA
            try:
                probar_web.RAIZ_ENTREGA = base
                rutas = probar_web.cargar_videos_del_manifiesto(manifiesto)
            finally:
                probar_web.RAIZ_ENTREGA = original
            self.assertEqual(rutas, [video])

    def test_cargar_eventos_cache_incluye_video_local(self):
        import csv as _csv
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            manifiesto = base / "m.csv"
            with open(manifiesto, "w", encoding="utf-8", newline="") as fh:
                w = _csv.DictWriter(fh, fieldnames=["event_id","dataset","stratum","label","subject","group","camara_o_vista","carpeta_temporal","ruta_cache","video_local","estado_cache","notas"])
                w.writeheader()
                w.writerow({"event_id":"edf__x","dataset":"edf","stratum":"","label":"","subject":"","group":"","camara_o_vista":"","carpeta_temporal":"assets/tmp","ruta_cache":"assets/c.jsonl","video_local":"assets/videos/edf/edf__x.mp4","estado_cache":"completada","notas":""})
            eventos = probar_web.cargar_eventos_cache(manifiesto)
            self.assertEqual(eventos[0]["video_local"].name, "edf__x.mp4")
            self.assertTrue(eventos[0]["video_local"].is_absolute())


if __name__ == "__main__":
    unittest.main()
