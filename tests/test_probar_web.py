import sys
import time
import types
import unittest
from pathlib import Path
from unittest import mock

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
    def _crear_evento(self, directorio, deteccion=None, sin_detecciones=False):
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
            lineas.append(json.dumps({"type": "frame", "split": "train", "timestamp_ns": ts, "frame_index": i, "detections": [] if sin_detecciones else [det]}))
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
            # El umbral mostrado es el del motor (config), no el de argumentos.
            self.assertEqual(
                estado["diagnostico_sombra"]["confidence_threshold"],
                rep._motor_sombra._confidence_threshold,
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

    def test_origen_multi_track_visible_en_estado_y_diagnostico(self):
        with tempfile.TemporaryDirectory() as tmp:
            evento = self._crear_evento(Path(tmp))
            args = argparse.Namespace(
                kconf=0.5, persistencia_s=3.0, jpg_calidad=85,
                dispositivo="cpu", camara=None,
            )
            rep = probar_web.Reproductor(
                [Path("test__evento")], None, args, eventos_cache=[evento]
            )
            rep.frame_jpeg()
            estado = rep.estado()
            self.assertEqual(estado["origen_resultado"], "multi_track")
            self.assertEqual(
                estado["diagnostico_sombra"]["origen_resultado"], "multi_track"
            )

    def test_origen_sin_track_visible_cuando_no_hay_detecciones(self):
        with tempfile.TemporaryDirectory() as tmp:
            evento = self._crear_evento(Path(tmp), sin_detecciones=True)
            args = argparse.Namespace(
                kconf=0.5, persistencia_s=3.0, jpg_calidad=85,
                dispositivo="cpu", camara=None,
            )
            rep = probar_web.Reproductor(
                [Path("test__evento")], None, args, eventos_cache=[evento]
            )
            rep.frame_jpeg()
            estado = rep.estado()
            self.assertEqual(estado["origen_resultado"], "sin_track_elegible")
            self.assertEqual(
                estado["diagnostico_sombra"]["origen_resultado"],
                "sin_track_elegible",
            )

    def test_cache_sin_complete_se_rechaza_con_mensaje_claro(self):
        with tempfile.TemporaryDirectory() as tmp:
            evento = self._crear_evento(Path(tmp))
            lineas = evento["ruta_cache"].read_text(encoding="utf-8").splitlines()
            evento["ruta_cache"].write_text(
                "\n".join(lineas[:-1]) + "\n", encoding="utf-8"
            )
            with self.assertRaises(ValueError):
                probar_web._iter_cache_frames(evento["ruta_cache"])
            args = argparse.Namespace(
                kconf=0.5, persistencia_s=3.0, jpg_calidad=85,
                dispositivo="cpu", camara=None,
            )
            with self.assertRaisesRegex(RuntimeError, "caché no válida"):
                probar_web.Reproductor(
                    [Path("test__evento")], None, args, eventos_cache=[evento]
                )

    def test_cache_con_recuento_inconsistente_se_rechaza(self):
        with tempfile.TemporaryDirectory() as tmp:
            evento = self._crear_evento(Path(tmp))
            lineas = evento["ruta_cache"].read_text(encoding="utf-8").splitlines()
            cierre = json.loads(lineas[-1])
            cierre["frame_count"] = 99
            lineas[-1] = json.dumps(cierre)
            evento["ruta_cache"].write_text(
                "\n".join(lineas) + "\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "conteo de frames no coincide"):
                probar_web._iter_cache_frames(evento["ruta_cache"])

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


class GuardiaPuertoTest(unittest.TestCase):
    def test_puerto_ocupado_se_detecta_y_libre_pasa(self):
        import socket

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sonda:
            sonda.bind(("127.0.0.1", 0))
            puerto = sonda.getsockname()[1]
            with self.assertRaises(OSError):
                probar_web._comprobar_puerto_libre("127.0.0.1", puerto)
        probar_web._comprobar_puerto_libre("127.0.0.1", puerto)


class AlertasSeparadasTest(unittest.TestCase):
    def test_tipos_separados_deduplicados_y_limpieza_al_reelegir(self):
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmp:
            evento = ModoCacheadoTest()._crear_evento(Path(tmp))
            args = argparse.Namespace(
                kconf=0.5, persistencia_s=3.0, jpg_calidad=85,
                dispositivo="cpu", camara=None,
            )
            rep = probar_web.Reproductor(
                [Path("test__evento")], None, args, eventos_cache=[evento]
            )

            def track(estado, con_evento):
                return SimpleNamespace(
                    track_id=1,
                    fall=SimpleNamespace(
                        status=SimpleNamespace(value=estado),
                        event=object() if con_evento else None,
                    ),
                )

            # Dos eventos de caída seguidos del mismo track: solo uno avisa.
            rep._registrar_alertas_sombra(
                SimpleNamespace(tracks=[track("CONFIRMED", True)]), 0
            )
            rep._registrar_alertas_sombra(
                SimpleNamespace(tracks=[track("CONFIRMED", True)]), 125_000_000
            )
            rep._registrar_alerta(0, tipo="permanencia", track_id=1, estado="ALERTED")
            estado = rep.estado()
            self.assertEqual(estado["avisos"], 2)
            self.assertEqual(estado["avisos_caida"], 1)
            self.assertEqual(estado["avisos_permanencia"], 1)
            self.assertEqual(
                [a["tipo"] for a in estado["alertas"]], ["caida", "permanencia"]
            )

            # Al volver a abrir el evento se limpian contador e historial.
            rep.seleccionar(0)
            estado = rep.estado()
            self.assertEqual(estado["avisos"], 0)
            self.assertEqual(estado["alertas"], [])


class DibujoProporcionalTest(unittest.TestCase):
    def test_panel_no_tapa_el_fotograma_pequeno(self):
        import numpy as np

        from fallmonitor.contracts import Detection, Keypoint, Observation, State
        from fallmonitor.reglas.permanencia import TimerStatus, TimerUpdate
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


class LanzadoresInferenciaBATest(unittest.TestCase):
    """Los BAT de inferencia que quedan usan el especializado en CUDA."""

    BAT_INFERENCIA = (
        "probar_web_camara_auto.bat",
        "probar_web_camara_local.bat",
        "probar_web_simple.bat",
    )

    def test_los_bat_de_inferencia_usan_best_pt_cuda_y_pct_al_final(self):
        for nombre in self.BAT_INFERENCIA:
            with self.subTest(bat=nombre):
                texto = (RAIZ_ENTREGA / "lanzadores" / nombre).read_text(
                    encoding="utf-8"
                )
                self.assertIn(r"--pesos models\best.pt", texto)
                self.assertIn("--dispositivo cuda", texto)
                self.assertNotIn("yolo26s-pose", texto)
                self.assertNotIn("--dispositivo cpu", texto)
                # %* va el último: lo de la línea de comandos manda.
                self.assertLess(texto.index(r"models\best.pt"), texto.index("%*"))
                self.assertLess(texto.index("--dispositivo cuda"), texto.index("%*"))
                linea_pct = [
                    l for l in texto.splitlines() if "%*" in l
                ][-1]
                self.assertTrue(linea_pct.rstrip().endswith("%*"), linea_pct)

def _torch_falso(disponible: bool, libre_bytes: int):
    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(
        is_available=lambda: disponible,
        mem_get_info=lambda: (libre_bytes, libre_bytes),
    )
    return torch


class DispositivoConMargenTest(unittest.TestCase):
    """El dispositivo pedido se degrada a CPU si no hay GPU usable."""

    LIBRE_DE_SOBRA = 8 * 2**30

    def test_cuda_sin_gpu_baja_a_cpu(self):
        with mock.patch.dict(sys.modules, {"torch": _torch_falso(False, self.LIBRE_DE_SOBRA)}):
            self.assertEqual(probar_web._dispositivo_con_margen("cuda"), "cpu")

    def test_cuda_indexado_sin_gpu_baja_a_cpu(self):
        with mock.patch.dict(sys.modules, {"torch": _torch_falso(False, self.LIBRE_DE_SOBRA)}):
            self.assertEqual(probar_web._dispositivo_con_margen("cuda:0"), "cpu")

    def test_cuda_con_gpu_y_memoria_se_mantiene(self):
        with mock.patch.dict(sys.modules, {"torch": _torch_falso(True, self.LIBRE_DE_SOBRA)}):
            self.assertEqual(probar_web._dispositivo_con_margen("cuda"), "cuda")

    def test_cuda_con_gpu_casi_llena_baja_a_cpu(self):
        with mock.patch.dict(sys.modules, {"torch": _torch_falso(True, 100 * 2**20)}):
            self.assertEqual(probar_web._dispositivo_con_margen("cuda"), "cpu")

    def test_cpu_se_respeta(self):
        with mock.patch.dict(sys.modules, {"torch": _torch_falso(False, 0)}):
            self.assertEqual(probar_web._dispositivo_con_margen("cpu"), "cpu")


class DescubrirVideosTest(unittest.TestCase):
    """Copiar vídeos en la carpeta basta: raíz y subcarpetas cuentan."""

    def test_encuentra_mp4_en_raiz_y_subcarpetas(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            (base / "raiz.mp4").touch()
            (base / "sub" / "otra").mkdir(parents=True)
            (base / "sub" / "otra" / "profundo.mp4").touch()
            (base / "sub" / "apuntes.txt").touch()
            self.assertEqual(
                probar_web.descubrir_videos(base),
                [base / "raiz.mp4", base / "sub" / "otra" / "profundo.mp4"],
            )

    def test_carpeta_inexistente_no_devuelve_nada(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(probar_web.descubrir_videos(Path(tmp) / "nope"), [])


class MuestreadorVideoTest(unittest.TestCase):
    """Rejilla de 8 FPS al leer: misma selección que `sampled_frames`."""

    def test_pos_msec_a_25_fps_selecciona_en_la_rejilla(self):
        muestreador = probar_web._MuestreadorVideo(fps_video=25.0, fps_objetivo=8.0)
        seleccionados = []
        for indice in range(30):
            seleccionado, ts_ns = muestreador.considerar(indice * 40.0)
            if seleccionado:
                seleccionados.append((indice, ts_ns))
        # Rejilla 0,125,250,...: primer fotograma en/cada tras cada instante.
        self.assertEqual(
            [i for i, _ in seleccionados], [0, 4, 7, 10, 13, 16, 19, 22, 25, 29]
        )
        self.assertEqual(seleccionados[1], (4, 160_000_000))
        self.assertEqual(seleccionados[2], (7, 280_000_000))

    def test_sin_pos_msec_usa_indice_entre_fps(self):
        muestreador = probar_web._MuestreadorVideo(fps_video=30.0, fps_objetivo=8.0)
        seleccionados = []
        for indice in range(20):
            seleccionado, ts_ns = muestreador.considerar(None)
            if seleccionado:
                seleccionados.append((indice, ts_ns))
        self.assertEqual(seleccionados[0], (0, 0))
        self.assertEqual(seleccionados[1][0], 4)
        self.assertEqual(seleccionados[1][1], round(4 / 30 * 1e9))
        self.assertEqual(seleccionados[2][0], 8)

    def test_equivale_a_sampled_frames_en_secuencia_irregular(self):
        from fallmonitor.experimentacion.predicciones import sampled_frames

        posiciones = [0.0, 10.0, 90.0, 130.0, 131.0, 260.0, 500.0, 501.0, 502.0, 1000.0, 1120.0, 2000.0]
        muestreador = probar_web._MuestreadorVideo(fps_video=25.0, fps_objetivo=8.0)
        obtenidos = []
        for indice, pos in enumerate(posiciones):
            seleccionado, ts_ns = muestreador.considerar(pos)
            if seleccionado:
                obtenidos.append((indice, ts_ns))
        esperados = [
            (indice, ts_ns)
            for indice, ts_ns, _ in sampled_frames(
                [(i, int(round(p * 1e6)), i) for i, p in enumerate(posiciones)],
                sample_fps=8.0,
            )
        ]
        self.assertEqual(obtenidos, esperados)

    def test_pos_msec_no_monotono_cae_a_indice_entre_fps(self):
        muestreador = probar_web._MuestreadorVideo(fps_video=25.0, fps_objetivo=8.0)
        self.assertEqual(muestreador.considerar(0.0), (True, 0))
        self.assertEqual(muestreador.considerar(40.0), (False, 40_000_000))
        # 10 ms retrocede respecto a 40 ms: manda el índice (2/25 = 80 ms).
        self.assertEqual(muestreador.considerar(10.0), (False, 80_000_000))

    def test_reiniciar_vuelve_a_seleccionar_el_primer_fotograma(self):
        muestreador = probar_web._MuestreadorVideo(fps_video=25.0, fps_objetivo=8.0)
        muestreador.considerar(0.0)
        muestreador.considerar(40.0)
        muestreador.reiniciar()
        self.assertEqual(muestreador.considerar(0.0), (True, 0))
        self.assertEqual(muestreador.considerar(40.0), (False, 40_000_000))


class CamaraRejillaTest(unittest.TestCase):
    """La camara web selecciona con la misma rejilla temporal que el video."""

    def _visor(self):
        import argparse

        visor = object.__new__(probar_web.Reproductor)
        visor._args = argparse.Namespace(fps_objetivo=15.0)
        visor._muestreador_camara = None
        return visor

    def test_sellos_a_30fps_seleccionan_en_rejilla_de_15(self):
        visor = self._visor()
        # 29,97 FPS: tasa realista de webcam (a 30,000000 exactos el sello
        # cae a <1 ns del borde racional de la rejilla y el patron degenera).
        obtenidos = [
            visor._seleccionar_frame_camara(int(i * 1e9 / 29.97)) for i in range(10)
        ]
        self.assertEqual(
            obtenidos,
            [True, False, True, False, True, False, True, False, True, False],
        )

    def test_timestamps_repetidos_al_arrancar_no_llegan_duplicados_al_motor(self):
        # Al abrir, varios frames capturados antes del origen quedan
        # clampados a event_ns=0. El muestreador ya genera una timeline
        # sintetica creciente ante repetidos; esa es la que debe llegar
        # al motor, nunca un 0 duplicado (el tracker resetea ante
        # timestamps no monotonicos y el tracking se fragmenta).
        visor = self._visor()
        obtenidos = []
        for _ in range(3):
            seleccionado, ts_ns = visor._seleccionar_frame_camara_ts(0)
            if seleccionado:
                obtenidos.append(ts_ns)
        self.assertEqual(obtenidos, [0, 80_000_000])

    def test_a_ritmo_lento_no_se_descarta_ningun_frame_nuevo(self):
        visor = self._visor()
        obtenidos = [
            visor._seleccionar_frame_camara(i * 200_000_000) for i in range(5)
        ]
        self.assertEqual(obtenidos, [True] * 5)


class AyudaConsolaWindowsTest(unittest.TestCase):
    """--help debe poder imprimirse en consola Windows cp1252 (f5c343a)."""

    def test_help_no_rompe_con_codificacion_cp1252(self):
        import os
        import subprocess

        raiz = Path(__file__).resolve().parents[1]
        entorno = dict(os.environ, PYTHONIOENCODING="cp1252", PYTHONDONTWRITEBYTECODE="1")
        resultado = subprocess.run(
            [sys.executable, "-B", str(raiz / "scripts" / "probar_web.py"), "--help"],
            capture_output=True, env=entorno, cwd=raiz,
        )
        self.assertEqual(
            resultado.returncode, 0, resultado.stderr.decode("cp1252", "replace")
        )


class ChipRecuperacionTest(unittest.TestCase):
    """El chip «Se recuperó» no debe saltar con recuperacion_no_observada."""

    def test_chip_exige_recuperacion_observada_exacta(self):
        html = (RAIZ_ENTREGA / "assets" / "web" / "prueba.html").read_text(
            encoding="utf-8"
        )
        self.assertIn('razon.includes("recuperacion_observada")', html)
        self.assertNotIn('razon.includes("recuper")', html)


class CapturaVideoFalsa:
    """Vídeo falso: `get(POS_MSEC)` da la posición del puntero antes de leer."""

    def __init__(self, total=30, ms_por_frame=40.0):
        self._pos = 0
        self._total = total
        self._ms = ms_por_frame
        self.llamadas_set = []

    def isOpened(self):
        return True

    def get(self, propiedad):
        if propiedad == probar_web.cv2.CAP_PROP_POS_MSEC:
            return self._pos * self._ms
        if propiedad == probar_web.cv2.CAP_PROP_POS_FRAMES:
            return self._pos
        if propiedad == probar_web.cv2.CAP_PROP_FPS:
            return 25.0
        return 0.0

    def set(self, propiedad, valor):
        self.llamadas_set.append((propiedad, valor))
        if propiedad == probar_web.cv2.CAP_PROP_POS_FRAMES and valor == 0:
            self._pos = 0
        return True

    def read(self):
        if self._pos < self._total:
            frame = self._pos
            self._pos += 1
            return True, frame
        return False, None

    def release(self):
        pass


class LeerSiguienteMuestreoTest(unittest.TestCase):
    def test_leer_siguiente_solo_entrega_seleccionados_y_rebobina(self):
        from types import SimpleNamespace

        rep = object.__new__(probar_web.Reproductor)
        reinicios = []
        rep._captura = CapturaVideoFalsa(total=30)
        rep._camara = None
        rep._eventos_cache = None
        rep._fps_video = 25.0
        rep._muestreador = probar_web._MuestreadorVideo(fps_video=25.0, fps_objetivo=8.0)
        rep._ts_video_ns = None
        rep._instante_s = 0.0
        rep._frame = None
        rep._vueltas = 0
        rep._sesion_base = "video-prueba"
        rep._procesador = SimpleNamespace(
            reiniciar=lambda sesion: reinicios.append(sesion)
        )
        rep._motor_sombra = SimpleNamespace(
            reset=lambda: reinicios.append("motor")
        )
        rep._permanencia_multi = None
        rep._permanencia_tracks = {}
        rep._suavizador = SimpleNamespace(reiniciar=lambda: None)
        rep._ritmo = probar_web.RitmoReproduccion()
        rep._diagnostico_sombra = None
        rep._estado = "INICIANDO"
        rep._motivo = None
        rep._acreditado_s = 0.0
        rep._alertas = []
        rep._siguiente_alerta = 0
        rep._avisos = 0
        rep._avisos_caida = 0
        rep._avisos_permanencia = 0
        rep._alerta_caida_activa = set()
        rep._alerta_permanencia_activa = set()

        seleccionados = []
        marcas = []
        for _ in range(20):
            ts_ns = rep._leer_siguiente()
            seleccionados.append(rep._frame)
            marcas.append(ts_ns)
            if len(seleccionados) > 1 and rep._frame == 0:
                break
        self.assertEqual(
            seleccionados, [0, 4, 7, 10, 13, 16, 19, 22, 25, 29, 0]
        )
        self.assertEqual(marcas[1], 160_000_000)
        self.assertEqual(marcas[-1], 0)
        self.assertEqual(rep._vueltas, 1)
        self.assertIn("motor", reinicios)


    def test_sin_get_en_la_captura_usa_el_respaldo_por_indice(self):
        from types import SimpleNamespace

        class CapturaSinGet:
            def __init__(self, total=12):
                self._restan = list(range(total))
                self.llamadas_set = []

            def set(self, propiedad, valor):
                self.llamadas_set.append((propiedad, valor))
                return True

            def read(self):
                if self._restan:
                    return True, self._restan.pop(0)
                return False, None

            def release(self):
                pass

        rep = object.__new__(probar_web.Reproductor)
        rep._captura = CapturaSinGet()
        rep._camara = None
        rep._eventos_cache = None
        rep._fps_video = 25.0
        rep._muestreador = probar_web._MuestreadorVideo(fps_video=25.0, fps_objetivo=8.0)
        rep._ts_video_ns = None
        rep._instante_s = 0.0
        rep._frame = None
        rep._vueltas = 0
        rep._sesion_base = "video-prueba"
        rep._procesador = None
        rep._motor_sombra = SimpleNamespace(reset=lambda: None)
        rep._permanencia_multi = None
        rep._permanencia_tracks = {}
        rep._suavizador = SimpleNamespace(reiniciar=lambda: None)
        rep._ritmo = probar_web.RitmoReproduccion()

        ts = rep._leer_siguiente()
        self.assertEqual((rep._frame, ts), (0, 0))
        ts = rep._leer_siguiente()
        self.assertEqual((rep._frame, ts), (4, 160_000_000))

    def test_al_abrir_el_primer_fotograma_queda_seleccionado_con_su_ts(self):
        import numpy as np
        from unittest import mock

        class CapturaConForma(CapturaVideoFalsa):
            def read(self):
                if self._pos < self._total:
                    valor = self._pos
                    self._pos += 1
                    return True, np.full((2, 2, 3), valor, dtype="uint8")
                return False, None

        captura = CapturaConForma(total=30)
        args = argparse.Namespace(
            conf=0.25, imgsz=1280, dispositivo="cpu", kconf=0.5,
            aspecto_min=1.1, angulo_max=60.0, extension_min=160.0,
            iou_min=0.3, persistencia_s=3.0, rearme_s=2.0,
            max_gap_s=0.5, tolerar_huecos=False, jpg_calidad=85,
            fps_objetivo=8.0,
        )
        with mock.patch.object(
            probar_web.cv2, "VideoCapture", lambda ruta: captura
        ):
            rep = probar_web.Reproductor([Path("video.mp4")], object(), args)
        self.assertEqual(int(rep._frame[0, 0, 0]), 0)
        self.assertEqual(rep._ts_video_ns, 0)
        self.assertEqual(rep._instante_s, 0.0)
        ts = rep._leer_siguiente()
        self.assertEqual((int(rep._frame[0, 0, 0]), ts), (4, 160_000_000))


class EventoNsCamaraTest(unittest.TestCase):
    def test_rebasa_el_instante_de_captura_al_origen_monotonico(self):
        # El origen es un monotonic_ns (mismo reloj que el sello del lector),
        # no un perf_counter: en Windows ambos relojes tienen orígenes
        # distintos y mezclarlos desplazaría el timeline de la cámara.
        origen_ns = 1_000_000_000_000
        instante = origen_ns + 125_000_000
        self.assertEqual(
            probar_web._evento_ns_camara(instante, origen_ns), 125_000_000
        )
        self.assertIsNone(probar_web._evento_ns_camara(None, origen_ns))
        # Capturado justo antes del origen: nunca negativo.
        self.assertEqual(probar_web._evento_ns_camara(origen_ns - 5, origen_ns), 0)


class DibujarConfianzasTest(unittest.TestCase):
    def test_solo_etiqueta_confianzas_sobre_el_umbral(self):
        # Las etiquetas rojas bajo umbral saturaban la imagen (fantasmas
        # con keypoints casi a cero): solo se dibuja lo fiable.
        import numpy as np
        from types import SimpleNamespace

        imagen = np.zeros((100, 200, 3), dtype="uint8")
        det = SimpleNamespace(keypoints=[
            SimpleNamespace(x=10.0, y=20.0, confidence=0.1),
            SimpleNamespace(x=100.0, y=20.0, confidence=0.9),
        ])
        probar_web._dibujar_confianzas(imagen, [det], 0.5)
        self.assertTrue(np.all(imagen[0:35, 0:45] == 0))
        self.assertTrue(np.any(imagen[0:35, 90:160] != 0))


class CamaraLocalTest(unittest.TestCase):
    """Webcam local por indice en el visor web (misma UI que la de videos).

    El indice 0 es falsy en Python: toda comprobacion de modo camara debe
    ser `is not None`, o la rama de camara se saltaria en silencio.
    """

    def test_fuente_camara_devuelve_url_o_indice(self):
        self.assertEqual(
            probar_web._fuente_camara(
                argparse.Namespace(camara="http://x/video", camara_indice=None)),
            "http://x/video",
        )
        fuente = probar_web._fuente_camara(
            argparse.Namespace(camara=None, camara_indice=0))
        self.assertEqual(fuente, 0)
        self.assertIsNotNone(fuente)
        self.assertIsNone(probar_web._fuente_camara(
            argparse.Namespace(camara=None, camara_indice=None)))

    def test_nombre_fuente_webcam_local_con_indice_cero(self):
        rep = object.__new__(probar_web.Reproductor)
        rep._camara = 0
        rep._eventos_cache = None
        rep._indice = 0
        rep._rutas = [Path("camara-local")]
        self.assertEqual(rep.nombre_fuente, "Webcam local")

    def test_mensaje_apertura_local_no_menciona_red(self):
        rep = object.__new__(probar_web.Reproductor)
        rep._camara = 0
        rep._indice = 0
        rep._rutas = [Path("camara-local")]
        mensaje = rep._mensaje_apertura()
        self.assertIn("webcam local", mensaje)
        self.assertNotIn("IP Webcam", mensaje)

    def test_frame_jpeg_con_indice_cero_usa_rama_camara(self):
        import threading
        from types import SimpleNamespace

        rep = object.__new__(probar_web.Reproductor)
        rep._lock = threading.Lock()
        rep._eventos_cache = None
        rep._camara = 0
        rep._lector = SimpleNamespace(nueva=lambda vista: (None, vista))
        rep._secuencia_vista = 0
        rep._procesador = object()
        rep._pausado = False
        rep._paso_pendiente = False
        rep._ultimo_jpeg = b"previo"
        # Sin fotograma nuevo la rama camara devuelve None; si el indice 0
        # se tratara como "sin camara" devolveria el JPEG previo.
        self.assertIsNone(rep.frame_jpeg())

    def test_frame_jpeg_sigue_la_cola_en_orden_como_en_video(self):
        # Con lector en cola, cada llamada consume descartando al leer
        # hasta el siguiente seleccionado por rejilla, en orden y sin
        # saltarse ninguno aunque el proceso vaya lento (como _leer_siguiente).
        import numpy as np
        import threading
        from types import SimpleNamespace
        from unittest import mock

        from fallmonitor.contracts import State

        frame = np.zeros((8, 8, 3), dtype="uint8")
        origen_ns = 1_000_000_000_000
        eventos = []
        observacion = SimpleNamespace(state=State.CLEAR_UPRIGHT, reason=None)
        actualizacion = SimpleNamespace(
            status=SimpleNamespace(value="IDLE"), credited_ns=0,
            alert=None, reason=None)
        resultado = SimpleNamespace(
            detecciones=(), observacion=observacion,
            actualizacion=actualizacion)

        def procesar(imagen, frame_id, event_ns):
            eventos.append(event_ns)
            return resultado

        class LectorColaFalso:
            def __init__(self, items):
                self._items = list(items)

            @property
            def descartados(self):
                return 0

            def siguiente(self):
                if self._items:
                    return self._items.pop(0)
                return None, 0, None

        items = [(frame, i + 1, origen_ns + ms * 1_000_000)
                 for i, ms in enumerate([0, 33, 67, 100, 133])]
        rep = object.__new__(probar_web.Reproductor)
        rep._lock = threading.Lock()
        rep._eventos_cache = None
        rep._camara = 0
        rep._lector = LectorColaFalso(items)
        rep._secuencia_vista = 0
        rep._frame = None
        rep._frame_id = 0
        rep._instante_s = 0.0
        rep._ts_video_ns = None
        rep._muestreador = None
        rep._muestreador_camara = None
        rep._fps_video = 25.0
        rep._inicio_video = time.perf_counter()
        rep._inicio_video_ns = origen_ns
        rep._inicio_medida = time.perf_counter()
        rep._frames_medidos = 0
        rep._fps_proceso = 0.0
        rep._ultimo_jpeg = None
        rep._error = None
        rep._pausado = False
        rep._paso_pendiente = False
        rep._ultimo_evento_ns = None
        rep._firma_diagnostico = None
        rep._diagnostico_sombra = None
        rep._permanencia_multi = None
        rep._permanencia_tracks = {}
        rep._origen_resultado = "iniciando"
        rep._estado = "INICIANDO"
        rep._motivo = None
        rep._acreditado_s = 0.0
        rep._en_suelo = False
        rep._avisos = 0
        rep._avisos_caida = 0
        rep._avisos_permanencia = 0
        rep._alerta_caida_activa = set()
        rep._alerta_permanencia_activa = set()
        rep._alertas = []
        rep._siguiente_alerta = 0
        rep._ritmo = probar_web.RitmoReproduccion()
        rep._suavizador = SimpleNamespace(reiniciar=lambda: None)
        rep._procesador = SimpleNamespace(sesion="web-camara", procesar=procesar)
        rep._motor_sombra = SimpleNamespace(
            _confidence_threshold=0.5,
            update=lambda dets, event_ns, session_id: SimpleNamespace(tracks=[]),
        )
        rep._args = argparse.Namespace(
            persistencia_s=3.0, kconf=0.5, jpg_calidad=85, fps_objetivo=15.0)
        rep._indice = 0
        rep._rutas = [Path("camara-local")]
        rep._ancho = 8
        rep._alto = 8
        rep._captura = None

        with mock.patch.object(
            probar_web, "dibujar_resultado", lambda imagen, *a, **k: imagen
        ), mock.patch.object(
            probar_web, "serializar_diagnostico", lambda *a, **k: {}
        ):
            self.assertIsNotNone(rep.frame_jpeg())   # t=0
            self.assertIsNotNone(rep.frame_jpeg())   # 33 descartado, t=67
        self.assertEqual(eventos, [0, 67_000_000])

    def test_camara_y_camara_indice_son_excluyentes(self):
        self.assertEqual(
            probar_web.main(["--camara", "http://x/video", "--camara-indice", "0"]),
            2,
        )


class CamaraWebInstanteTest(unittest.TestCase):
    def test_frame_jpeg_usa_el_instante_de_captura_como_event_ns(self):
        import numpy as np
        from types import SimpleNamespace
        from unittest import mock

        from fallmonitor.contracts import State

        frame = np.zeros((8, 8, 3), dtype="uint8")
        inicio_video = 1000.0
        inicio_video_ns = int(inicio_video * 1e9)
        instante_captura = inicio_video_ns + 125_000_000
        eventos = []

        observacion = SimpleNamespace(state=State.CLEAR_UPRIGHT, reason=None)
        actualizacion = SimpleNamespace(
            status=SimpleNamespace(value="IDLE"),
            credited_ns=0,
            alert=None,
            reason=None,
        )
        resultado = SimpleNamespace(
            detecciones=(), observacion=observacion, actualizacion=actualizacion
        )

        def procesar(imagen, frame_id, event_ns):
            eventos.append(event_ns)
            return resultado

        class LectorCamaraFalso:
            @property
            def instante_ns(self):
                return instante_captura

            @property
            def descartados(self):
                return 7

            def nueva(self, secuencia_vista):
                return frame, secuencia_vista + 1

        rep = object.__new__(probar_web.Reproductor)
        rep._lock = __import__("threading").Lock()
        rep._eventos_cache = None
        rep._camara = "http://camara/video"
        rep._lector = LectorCamaraFalso()
        rep._secuencia_vista = 0
        rep._frame = None
        rep._frame_id = 0
        rep._instante_s = 0.0
        rep._ts_video_ns = None
        rep._muestreador = None
        rep._fps_video = 25.0
        rep._inicio_video = inicio_video
        rep._inicio_video_ns = inicio_video_ns
        rep._inicio_medida = time.perf_counter()
        rep._frames_medidos = 0
        rep._fps_proceso = 0.0
        rep._ultimo_jpeg = None
        rep._error = None
        rep._pausado = False
        rep._paso_pendiente = False
        rep._ultimo_evento_ns = None
        rep._firma_diagnostico = None
        rep._diagnostico_sombra = None
        rep._permanencia_multi = None
        rep._permanencia_tracks = {}
        rep._origen_resultado = "iniciando"
        rep._estado = "INICIANDO"
        rep._motivo = None
        rep._acreditado_s = 0.0
        rep._en_suelo = False
        rep._avisos = 0
        rep._avisos_caida = 0
        rep._avisos_permanencia = 0
        rep._alerta_caida_activa = set()
        rep._alerta_permanencia_activa = set()
        rep._alertas = []
        rep._siguiente_alerta = 0
        rep._ritmo = probar_web.RitmoReproduccion()
        rep._suavizador = SimpleNamespace(reiniciar=lambda: None)
        rep._procesador = SimpleNamespace(sesion="web-camara", procesar=procesar)
        rep._motor_sombra = SimpleNamespace(
            _confidence_threshold=0.5,
            update=lambda dets, event_ns, session_id: SimpleNamespace(tracks=[]),
        )
        rep._args = argparse.Namespace(
            persistencia_s=3.0, kconf=0.5, jpg_calidad=85
        )
        rep._indice = 0
        rep._rutas = [Path("camara-ip")]
        rep._ancho = 8
        rep._alto = 8
        rep._captura = None

        with mock.patch.object(
            probar_web, "dibujar_resultado", lambda imagen, *a, **k: imagen
        ), mock.patch.object(
            probar_web, "serializar_diagnostico", lambda *a, **k: {}
        ):
            jpeg = rep.frame_jpeg()
        self.assertTrue(jpeg and jpeg[:2] == b"\xff\xd8")
        self.assertEqual(eventos, [125_000_000])
        self.assertEqual(rep.estado()["descartados_camara"], 7)


class DesacopleCamaraTest(unittest.TestCase):
    def test_frame_jpeg_con_worker_vivo_no_procesa(self):
        import threading

        rep = object.__new__(probar_web.Reproductor)
        rep._lock = threading.Lock()
        rep._camara = 0
        rep._ultimo_jpeg = b"jpeg-publicado"

        class _HiloVivo:
            def is_alive(self):
                return True

        rep._hilo_camara = _HiloVivo()

        def _explota():
            raise AssertionError("frame_jpeg no debe procesar con worker")

        rep._frame_jpeg_sincrono = _explota
        self.assertEqual(rep.frame_jpeg(), b"jpeg-publicado")

    def test_muestreador_camara_usa_el_fps_negociado(self):
        import argparse
        from types import SimpleNamespace

        rep = object.__new__(probar_web.Reproductor)
        rep._muestreador_camara = None
        rep._args = argparse.Namespace(fps_objetivo=15.0)
        rep._lector = SimpleNamespace(negociado=(30.0, 640, 480))
        rep._seleccionar_frame_camara_ts(0)
        self.assertEqual(rep._muestreador_camara._fps_video, 30.0)


if __name__ == "__main__":
    unittest.main()
