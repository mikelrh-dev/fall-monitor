"""Pruebas de integración de F4a: configuración, demo y temporizador.

La demo usa la traza real del repositorio y el temporizador real. Los
fallos de captura se prueban con dobles de cámara y reloj inyectado; no se
abre ninguna cámara ni se cargan pesos.
"""

import unittest
from pathlib import Path
from types import SimpleNamespace

from fallmonitor.app import (
    DEFAULT_DEMO_TIMING,
    Pipeline,
    format_bench_report,
    run_bench,
    run_camera,
    run_trace,
    timer_from_timing,
)
from fallmonitor.config import load_profile
from fallmonitor.contracts import (
    Detection,
    FramePacket,
    Keypoint,
    Observation,
    State,
    Trace,
    read_trace,
)
from fallmonitor.pose import PoseAdapter
from fallmonitor.reglas import (
    FloorTimer,
    GeometryCriteria,
    GeometryEvaluator,
    TimerStatus,
)
from fallmonitor.source import CapturedImage, FrameSource, FrameStatus

RAIZ_PROYECTO = Path(__file__).resolve().parents[1]
CONFIGS = RAIZ_PROYECTO / "configs"
TRAZA = RAIZ_PROYECTO / "tests" / "fixtures" / "floor_120s.jsonl"

MS = 1_000_000
S = 1_000_000_000


class RelojFalso:
    """Reloj controlado; `paso_ns` simula el avance entre llamadas."""

    def __init__(self, ahora_ns=0, paso_ns=0):
        self.ahora_ns = ahora_ns
        self.paso_ns = paso_ns

    def __call__(self):
        valor = self.ahora_ns
        self.ahora_ns += self.paso_ns
        return valor

    def avanzar(self, delta_ns):
        self.ahora_ns += delta_ns


class BackendFalso:
    """Backend con lecturas programadas; `None` simula lectura fallida."""

    def __init__(self, lecturas, frame_size=None):
        self.lecturas = list(lecturas)
        self.cerrado = False
        self.frame_size = frame_size

    def read(self):
        if not self.lecturas:
            return None
        return self.lecturas.pop(0)

    def close(self):
        self.cerrado = True


def crear_fuente(lecturas, reloj, *, max_frame_age_ns=200 * MS):
    return FrameSource(
        lambda: BackendFalso(lecturas),
        clock_ns=reloj,
        max_frame_age_ns=max_frame_age_ns,
        session_id="sintetica",
    )


def paso(fuente, timer, reloj, *, clave="ep-1", estado_ok=State.FLOOR):
    """Un ciclo fuente -> observación -> temporizador.

    Un fallo o una imagen caducada no entregan paquete: se traducen a
    `UNKNOWN` para que el temporizador no fabrique una postura ni acredite
    el intervalo.
    """
    fuente.poll()
    lectura = fuente.next_frame()
    if lectura.status is FrameStatus.OK:
        paquete = lectura.packet
        return timer.update(
            Observation(
                event_ns=paquete.event_ns,
                session_id="sintetica",
                episode_key=clave,
                state=estado_ok,
            )
        )
    return timer.update(
        Observation(
            event_ns=reloj(),
            session_id="sintetica",
            episode_key=clave,
            state=State.UNKNOWN,
            reason=lectura.status.value,
        )
    )


class ConfiguracionDemoTest(unittest.TestCase):
    def test_temporizacion_incorporada_coincide_con_el_perfil_sintetico(self):
        perfil = load_profile(CONFIGS / "demo_synthetic.json")
        self.assertEqual(perfil.timing, DEFAULT_DEMO_TIMING)

    def test_plantilla_s1280_arranca_sin_adaptar_la_sala(self):
        perfil = load_profile(CONFIGS / "s1280.json")
        self.assertIsNone(perfil.geometry)
        self.assertEqual(perfil.problems_for_camera(), [])


class DemoTrazaTest(unittest.TestCase):
    def test_traza_floor_120s_emite_un_unico_aviso_al_llegar_a_120_s(self):
        traza = read_trace(TRAZA)
        resultado = run_trace(traza)

        self.assertEqual(len(resultado.alerts), 1)
        aviso = resultado.alerts[0]
        self.assertEqual(aviso.message, "Permanencia en suelo")
        # La traza empieza con 1 s erguido: 120 s acreditados se alcanzan
        # en la marca 121 s de la fuente.
        self.assertEqual(aviso.event_ns, 121 * S)
        self.assertEqual(resultado.max_credited_ns, 120 * S)
        self.assertEqual(resultado.observations, 1000)
        # La traza termina con 3 s erguidos: tras avisar, rearma una vez.
        self.assertEqual(resultado.final_status, TimerStatus.IDLE)


class FuenteYTemporizadorTest(unittest.TestCase):
    def test_lectura_fallida_no_suma_tiempo(self):
        reloj = RelojFalso(0)
        imagen = CapturedImage(image=object())
        fuente = crear_fuente([imagen, imagen, imagen, None, imagen, imagen], reloj)
        timer = timer_from_timing(DEFAULT_DEMO_TIMING)

        paso(fuente, timer, reloj)
        reloj.avanzar(200 * MS)
        paso(fuente, timer, reloj)
        reloj.avanzar(200 * MS)
        tercera = paso(fuente, timer, reloj)
        self.assertEqual(tercera.credited_ns, 400 * MS)

        # Lectura fallida: la fuente no entrega paquete y el temporizador
        # recibe UNKNOWN, así que el intervalo no se acredita.
        reloj.avanzar(200 * MS)
        fallo = paso(fuente, timer, reloj)
        self.assertEqual(fallo.credited_ns, 400 * MS)
        self.assertEqual(fuente.read_failures, 1)

        # La siguiente imagen válida llega 300 ms después de la última FLOOR
        # válida (400 ms): supera max_gap y reinicia, así que el fallo no
        # transfiere tiempo a la nueva observación.
        reloj.avanzar(100 * MS)
        recuperado = paso(fuente, timer, reloj)
        self.assertEqual(recuperado.credited_ns, 0)

        reloj.avanzar(200 * MS)
        siguiente = paso(fuente, timer, reloj)
        self.assertEqual(siguiente.credited_ns, 200 * MS)

    def test_imagen_caducada_no_suma_tiempo(self):
        reloj = RelojFalso(0)
        imagen = CapturedImage(image=object())
        fuente = crear_fuente(
            [imagen, imagen, imagen, imagen], reloj, max_frame_age_ns=150 * MS
        )
        timer = FloorTimer(persistence_s=120.0, rearm_s=2.0, max_gap_s=0.5)

        paso(fuente, timer, reloj)
        reloj.avanzar(200 * MS)
        segunda = paso(fuente, timer, reloj)
        self.assertEqual(segunda.credited_ns, 200 * MS)

        # La imagen se captura a los 400 ms pero se consume a los 600 ms:
        # supera la edad máxima y se marca caducada, sin paquete.
        reloj.avanzar(200 * MS)
        fuente.poll()
        reloj.avanzar(200 * MS)
        lectura = fuente.next_frame()
        self.assertEqual(lectura.status, FrameStatus.STALE)
        self.assertIsNone(lectura.packet)
        self.assertEqual(fuente.stale_frames, 1)

        caducada = timer.update(
            Observation(
                event_ns=reloj(),
                session_id="sintetica",
                episode_key="ep-1",
                state=State.UNKNOWN,
                reason="STALE",
            )
        )
        self.assertEqual(caducada.credited_ns, 200 * MS)

        # La siguiente imagen válida llega 500 ms después de la última FLOOR
        # válida (200 ms): justo en el límite de este perfil de prueba, se
        # conserva lo acreditado y no se abona el tiempo no observado.
        reloj.avanzar(100 * MS)
        tras_caducidad = paso(fuente, timer, reloj)
        self.assertEqual(tras_caducidad.credited_ns, 200 * MS)

    def test_perder_observacion_tras_aviso_no_rearma(self):
        traza = read_trace(TRAZA)
        # Se recorta hasta el aviso para quedarse en estado avisado: la
        # traza completa seguiría con 3 s erguidos y rearmaría.
        hasta_el_aviso = Trace(
            header=traza.header,
            observations=tuple(
                observacion
                for observacion in traza.observations
                if observacion.event_ns <= 121 * S
            ),
            source_path=traza.source_path,
        )
        timer = timer_from_timing(DEFAULT_DEMO_TIMING)
        resultado = run_trace(hasta_el_aviso, timer=timer)
        self.assertEqual(len(resultado.alerts), 1)
        self.assertEqual(resultado.final_status, TimerStatus.ALERTED)
        clave = resultado.alerts[0].episode_key

        # Se pierde la observación: el aviso sigue emitido y no se rearma.
        perdida = timer.update(
            Observation(
                event_ns=122 * S,
                session_id="demo-floor-120s",
                episode_key=clave,
                state=State.UNKNOWN,
                reason="sin_deteccion",
            )
        )
        self.assertTrue(perdida.alerted)
        self.assertIsNone(perdida.alert)

        # Un segundo de erguido no basta para rearmar.
        ultima = None
        for indice in range(5):
            ultima = timer.update(
                Observation(
                    event_ns=(122_200 + indice * 200) * MS,
                    session_id="demo-floor-120s",
                    episode_key=clave,
                    state=State.CLEAR_UPRIGHT,
                )
            )
        self.assertTrue(ultima.alerted)
        self.assertIsNone(ultima.alert)
        self.assertEqual(ultima.status, TimerStatus.ALERTED)
        self.assertLess(ultima.rearm_credited_ns, 2 * S)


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
    """Persona tumbada con tronco horizontal."""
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


class ModeloPoseFalso:
    """Devuelve siempre las mismas detecciones y cuenta las inferencias."""

    def __init__(self, detecciones):
        self.detecciones = tuple(detecciones)
        self.llamadas = 0

    def predict(self, **opciones):
        self.llamadas += 1
        return [resultado_falso(self.detecciones)]


def resultado_falso(detecciones):
    if not detecciones:
        return SimpleNamespace(
            boxes=SimpleNamespace(xyxy=[], conf=[]), keypoints=None
        )
    return SimpleNamespace(
        boxes=SimpleNamespace(
            xyxy=[list(deteccion.bbox) for deteccion in detecciones],
            conf=[deteccion.confidence for deteccion in detecciones],
        ),
        keypoints=SimpleNamespace(
            xy=[
                [[punto.x, punto.y] for punto in deteccion.keypoints]
                for deteccion in detecciones
            ],
            conf=[
                [punto.confidence for punto in deteccion.keypoints]
                for deteccion in detecciones
            ],
        ),
    )


def crear_pipeline(
    backend,
    reloj,
    *,
    modelo=None,
    persistence_s=1.0,
    max_gap_s=0.2,
    max_frame_age_ns=200 * MS,
    target_decisions_per_s=None,
    enable_shadow_rules=False,
):
    fuente = FrameSource(
        lambda: backend,
        clock_ns=reloj,
        max_frame_age_ns=max_frame_age_ns,
        session_id="prueba",
    )
    return Pipeline(
        source=fuente,
        pose=PoseAdapter(modelo or ModeloPoseFalso([deteccion_tumbado()])),
        geometry=GeometryEvaluator(criterios_sinteticos()),
        timer=FloorTimer(
            persistence_s=persistence_s, rearm_s=2.0, max_gap_s=max_gap_s
        ),
        conf=0.25,
        imgsz=1280,
        device="cpu",
        clock_ns=reloj,
        session_id="prueba",
        target_decisions_per_s=target_decisions_per_s,
        enable_shadow_rules=enable_shadow_rules,
    )


class FuenteSiempre:
    """Fuente doble sin fin; fecha cada frame con el reloj inyectado."""

    def __init__(self, reloj):
        self.reloj = reloj
        self.polls = 0
        self.discarded_frames = 0
        self.cerrada = False
        self._frame_id = 0

    def poll(self):
        self.polls += 1

    def next_frame(self):
        ahora = self.reloj()
        paquete = FramePacket(
            frame_id=self._frame_id,
            event_ns=ahora,
            received_ns=ahora,
            image=object(),
        )
        self._frame_id += 1
        return SimpleNamespace(status=FrameStatus.OK, packet=paquete, reason=None)

    def close(self):
        self.cerrada = True


class PipelineTest(unittest.TestCase):
    def test_shadow_rules_are_opt_in_and_do_not_change_floor_timer_output(self):
        imagenes = [CapturedImage(image=object()) for _ in range(2)]
        disabled = crear_pipeline(
            BackendFalso(imagenes),
            RelojFalso(),
        )
        enabled = crear_pipeline(
            BackendFalso(imagenes),
            RelojFalso(),
            enable_shadow_rules=True,
        )

        ordinary_update = disabled.step()
        shadow_update = enabled.step()

        self.assertIsNone(ordinary_update.shadow_rules)
        self.assertEqual(shadow_update.shadow_rules.raw_posture.posture.value, "LYING")
        self.assertEqual(shadow_update.shadow_rules.fall.status.value, "NORMAL")
        self.assertEqual(shadow_update.observation, ordinary_update.observation)
        self.assertEqual(shadow_update.timer, ordinary_update.timer)

    def test_shadow_rules_reset_after_capture_failure(self):
        imagen = CapturedImage(image=object())
        backend = BackendFalso([imagen, None, imagen])
        pipeline = crear_pipeline(
            backend,
            RelojFalso(),
            enable_shadow_rules=True,
        )

        first = pipeline.step()
        failed = pipeline.step()
        recovered = pipeline.step()

        self.assertEqual(first.shadow_rules.raw_posture.posture.value, "LYING")
        self.assertEqual(failed.status, FrameStatus.NO_FRAME)
        self.assertEqual(failed.shadow_rules.stabilized_posture.reason, "lectura fallida: el backend no devolvió imagen")
        self.assertEqual(recovered.shadow_rules.stabilized_posture.posture.value, "UNKNOWN")
        self.assertEqual(recovered.shadow_rules.fall.status.value, "NORMAL")

    def test_shadow_rules_reset_after_source_generation_changes(self):
        reloj = RelojFalso()
        backends = [
            BackendFalso([CapturedImage(image=object())]),
            BackendFalso([CapturedImage(image=object())]),
        ]
        fuente = FrameSource(
            lambda: backends.pop(0),
            clock_ns=reloj,
            max_frame_age_ns=200 * MS,
            session_id="prueba",
        )
        pipeline = Pipeline(
            source=fuente,
            pose=PoseAdapter(ModeloPoseFalso([deteccion_tumbado()])),
            geometry=GeometryEvaluator(criterios_sinteticos()),
            timer=FloorTimer(persistence_s=1.0, rearm_s=2.0, max_gap_s=0.2),
            conf=0.25,
            imgsz=1280,
            device="cpu",
            clock_ns=reloj,
            session_id="prueba",
            enable_shadow_rules=True,
        )

        pipeline.step()
        fuente.restart()
        update = pipeline.step()

        self.assertEqual(update.shadow_rules.raw_posture.posture.value, "LYING")
        self.assertFalse(update.shadow_rules.tracking.continuous)
        self.assertEqual(update.shadow_rules.stabilized_posture.posture.value, "UNKNOWN")

    """Cadena fuente -> pose -> geometría -> temporizador con dobles."""

    def test_conecta_fuente_pose_geometria_y_temporizador(self):
        reloj = RelojFalso()
        modelo = ModeloPoseFalso([deteccion_tumbado()])
        backend = BackendFalso([CapturedImage(image=object()) for _ in range(3)])
        pipeline = crear_pipeline(backend, reloj, modelo=modelo)

        primera = pipeline.step()
        self.assertEqual(primera.status, FrameStatus.OK)
        self.assertEqual(primera.observation.state, State.FLOOR)
        self.assertEqual(primera.timer.credited_ns, 0)

        reloj.avanzar(200 * MS)
        segunda = pipeline.step()
        self.assertEqual(segunda.timer.credited_ns, 200 * MS)
        self.assertEqual(modelo.llamadas, 2)
        self.assertEqual(pipeline.telemetry.summary().frames_published, 2)

    def test_imagen_caducada_no_anade_evidencia(self):
        # El reloj avanza 60 ms en cada llamada y la edad máxima es 50 ms:
        # toda imagen llega caducada y no se ejecuta el modelo.
        reloj = RelojFalso(paso_ns=60 * MS)
        modelo = ModeloPoseFalso([deteccion_tumbado()])
        backend = BackendFalso([CapturedImage(image=object()) for _ in range(3)])
        pipeline = crear_pipeline(
            backend, reloj, modelo=modelo, max_frame_age_ns=50 * MS
        )

        for _ in range(3):
            actualizacion = pipeline.step()
            self.assertEqual(actualizacion.status, FrameStatus.STALE)
            self.assertEqual(actualizacion.observation.state, State.UNKNOWN)
            self.assertEqual(actualizacion.timer.credited_ns, 0)

        resumen = pipeline.telemetry.summary()
        self.assertEqual(resumen.stale_frames, 3)
        self.assertEqual(resumen.frames_published, 0)
        self.assertEqual(modelo.llamadas, 0)

    def test_lectura_fallida_no_anade_evidencia(self):
        reloj = RelojFalso()
        modelo = ModeloPoseFalso([deteccion_tumbado()])
        imagen = CapturedImage(image=object())
        backend = BackendFalso([imagen, imagen, None, imagen])
        pipeline = crear_pipeline(backend, reloj, modelo=modelo)

        self.assertEqual(pipeline.step().timer.credited_ns, 0)
        reloj.avanzar(200 * MS)
        self.assertEqual(pipeline.step().timer.credited_ns, 200 * MS)

        reloj.avanzar(200 * MS)
        fallo = pipeline.step()
        # El poll falla y no deja pendiente; la fuente lo informa como
        # NO_FRAME con el motivo de la lectura fallida.
        self.assertEqual(fallo.status, FrameStatus.NO_FRAME)
        self.assertIn("lectura fallida", fallo.observation.reason)
        self.assertEqual(fallo.observation.state, State.UNKNOWN)
        self.assertEqual(fallo.timer.credited_ns, 200 * MS)
        self.assertEqual(pipeline.telemetry.summary().read_failures, 1)

        # La siguiente imagen válida llega 300 ms después de la última FLOOR:
        # reinicia y no hereda el intervalo no observado.
        reloj.avanzar(100 * MS)
        recuperado = pipeline.step()
        self.assertEqual(recuperado.timer.credited_ns, 0)
        self.assertEqual(modelo.llamadas, 3)

    def test_perder_observacion_tras_aviso_no_rearma(self):
        reloj = RelojFalso()
        modelo = ModeloPoseFalso([deteccion_tumbado()])
        backend = BackendFalso(
            [CapturedImage(image=object()) for _ in range(6)] + [None] * 10
        )
        pipeline = crear_pipeline(
            backend, reloj, modelo=modelo, persistence_s=1.0
        )

        avisos = []
        for _ in range(6):  # 0, 200, ..., 1.000 ms acreditados
            actualizacion = pipeline.step()
            reloj.avanzar(200 * MS)
            if actualizacion.timer.alert is not None:
                avisos.append(actualizacion.timer.alert)
        self.assertEqual(len(avisos), 1)
        self.assertTrue(pipeline.timer.status is TimerStatus.ALERTED)

        for _ in range(10):
            actualizacion = pipeline.step()
            reloj.avanzar(200 * MS)
            self.assertTrue(actualizacion.timer.alerted)
            self.assertIsNone(actualizacion.timer.alert)

        self.assertTrue(pipeline.timer.status is TimerStatus.ALERTED)

    def test_cadencia_no_se_excede_ni_recupera_turnos_con_rafagas(self):
        # Reloj de 10 ms por llamada y objetivo de 8 decisiones/s: periodo
        # mínimo de 125 ms.
        reloj = RelojFalso(paso_ns=10 * MS)
        fuente = FuenteSiempre(reloj)
        pipeline = Pipeline(
            source=fuente,
            pose=PoseAdapter(ModeloPoseFalso([deteccion_tumbado()])),
            geometry=GeometryEvaluator(criterios_sinteticos()),
            timer=FloorTimer(persistence_s=1.0, rearm_s=2.0, max_gap_s=0.2),
            conf=0.25,
            imgsz=1280,
            device="cpu",
            clock_ns=reloj,
            session_id="cadencia",
            target_decisions_per_s=8.0,
        )

        decisiones = []
        while reloj.ahora_ns < S:
            actualizacion = pipeline.step_if_due()
            if actualizacion is not None:
                decisiones.append(actualizacion)

        # En el primer segundo no caben más de 8 decisiones, y ningún hueco
        # baja del periodo: un turno perdido no se recupera en ráfaga.
        self.assertGreaterEqual(len(decisiones), 1)
        self.assertLessEqual(len(decisiones), 8)
        marcas = [actualizacion.observation.event_ns for actualizacion in decisiones]
        huecos = [segunda - primera for primera, segunda in zip(marcas, marcas[1:])]
        self.assertTrue(
            all(hueco >= 125 * MS for hueco in huecos),
            f"huecos por debajo de la cadencia: {huecos}",
        )
        # Un turno omitido no toca la fuente ni cuenta como lectura fallida.
        self.assertEqual(fuente.polls, len(decisiones))
        self.assertEqual(pipeline.telemetry.summary().read_failures, 0)

    def test_la_fuente_conserva_como_maximo_una_imagen_pendiente(self):
        reloj = RelojFalso()
        imagenes = [CapturedImage(image=object()) for _ in range(3)]
        fuente = FrameSource(
            lambda: BackendFalso(imagenes),
            clock_ns=reloj,
            max_frame_age_ns=200 * MS,
        )

        fuente.poll()
        fuente.poll()
        fuente.poll()
        self.assertEqual(fuente.discarded_frames, 2)

        lectura = fuente.next_frame()
        self.assertEqual(lectura.status, FrameStatus.OK)
        # Solo sobrevive la última: las dos anteriores se descartaron.
        self.assertIs(lectura.packet.image, imagenes[2].image)

    def test_run_camera_cierra_la_fuente_al_terminar(self):
        reloj = RelojFalso()
        backend = BackendFalso([CapturedImage(image=object()) for _ in range(2)])
        pipeline = crear_pipeline(backend, reloj)

        pasos = run_camera(pipeline, max_steps=1)

        self.assertEqual(pasos, 1)
        self.assertTrue(backend.cerrado)

    def test_bench_informa_cadencia_descartes_y_p95_sin_fingir_rendimiento(self):
        reloj = RelojFalso(paso_ns=40 * MS)
        fuente = FuenteConDescartes(6)
        pipeline = Pipeline(
            source=fuente,
            pose=PoseAdapter(ModeloPoseFalso([deteccion_tumbado()])),
            geometry=GeometryEvaluator(criterios_sinteticos()),
            timer=FloorTimer(persistence_s=1.0, rearm_s=2.0, max_gap_s=0.2),
            conf=0.25,
            imgsz=1280,
            device="cpu",
            clock_ns=reloj,
            session_id="bench",
        )

        reporte = run_bench(
            pipeline, duration_ns=400 * MS, clock_ns=reloj, simulated=True
        )

        self.assertTrue(reporte.simulated)
        self.assertGreaterEqual(reporte.decisions, 1)
        self.assertGreater(reporte.discarded_frames, 0)
        self.assertIsNotNone(reporte.p95_processing_latency_ns)
        self.assertGreater(reporte.elapsed_ns, 0)
        self.assertTrue(fuente.cerrada)

        texto = "\n".join(
            format_bench_report(
                reporte, profile_id="prueba", weights_sha256="a" * 64
            )
        )
        self.assertIn("SIMULADA", texto)
        self.assertIn("no es rendimiento real", texto)
        self.assertIn("cadencia útil", texto)
        self.assertIn("descartes de captura", texto)
        self.assertIn("p95 recepción->publicación", texto)


class FuenteConDescartes:
    """Fuente doble que descarta la captura anterior en cada `poll`."""

    def __init__(self, paquetes):
        self._restantes = paquetes
        self.discarded_frames = 0
        self.cerrada = False
        self._frame_id = 0

    def poll(self):
        self.discarded_frames += 1

    def next_frame(self):
        if self._restantes <= 0:
            return SimpleNamespace(
                status=FrameStatus.READ_FAILED, packet=None, reason="agotada"
            )
        self._restantes -= 1
        paquete = FramePacket(
            frame_id=self._frame_id,
            event_ns=0,
            received_ns=0,
            image=object(),
        )
        self._frame_id += 1
        return SimpleNamespace(status=FrameStatus.OK, packet=paquete, reason=None)

    def close(self):
        self.cerrada = True


if __name__ == "__main__":
    unittest.main()
