"""Grabación/replay sincronizado de sesiones (T4 v2): roundtrip sin modelo real."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

RAIZ_ENTREGA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ_ENTREGA / "src"))
sys.path.insert(0, str(RAIZ_ENTREGA / "scripts"))
sys.path.insert(0, str(RAIZ_ENTREGA / "scripts" / "replay"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import grabar_replay  # noqa: E402
import reproducir_replay  # noqa: E402
from fallmonitor.contracts import Detection, Keypoint  # noqa: E402
from tests.test_motor_simple import de_pie, tumbado  # noqa: E402

DT = 66_666_667


class AdaptadorVacio:
    """Doble sin modelo: no detecta nada (para grabar vídeo sintético)."""

    def detect(self, paquete, *, conf, imgsz, device):
        return ()


def _detectora(deteccion):
    return deteccion


class SerializacionTest(unittest.TestCase):
    def test_roundtrip_deteccion_conserva_caja_confianza_y_keypoints(self):
        original = de_pie()
        restaurada = grabar_replay.deteccion_desde_dict(
            grabar_replay.deteccion_a_dict(original)
        )
        self.assertEqual(restaurada.bbox, original.bbox)
        self.assertEqual(restaurada.confidence, original.confidence)
        self.assertEqual(
            [(k.x, k.y, k.confidence) for k in restaurada.keypoints],
            [(k.x, k.y, k.confidence) for k in original.keypoints],
        )


class GrabarYReproducirTest(unittest.TestCase):
    def test_graba_video_sintetico_y_replay_sin_episodios(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            video = tmp / "sintetico.mp4"
            escritor = cv2.VideoWriter(
                str(video), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (160, 120)
            )
            for _ in range(30):
                escritor.write(np.zeros((120, 160, 3), dtype=np.uint8))
            escritor.release()

            salida = tmp / "sesion.jsonl"
            resumen = grabar_replay.grabar_video(
                video,
                salida,
                adaptador=AdaptadorVacio(),
                perfil="motor_simple_v1",
                imgsz=1280,
                conf=0.10,
                dispositivo="cuda",
                fps_objetivo=15.0,
                pesos=None,
            )
            self.assertEqual(resumen["frames_seleccionados"], 30)
            lineas = salida.read_text(encoding="utf-8").strip().splitlines()
            cabecera = json.loads(lineas[0])
            self.assertEqual(cabecera["tipo"], "cabecera_sesion")
            self.assertEqual(cabecera["version"], 1)
            self.assertEqual(cabecera["imgsz"], 1280)
            primero = json.loads(lineas[1])
            self.assertIn("timestamp_ns", primero)
            self.assertIn("received_ns", primero)
            self.assertIn("descartados", primero)

            sesiones = reproducir_replay.leer_sesion(salida)
            self.assertEqual(sesiones["cabecera"]["perfil"], "motor_simple_v1")
            self.assertEqual(len(sesiones["frames"]), 30)
            marcas = [f["timestamp_ns"] for f in sesiones["frames"]]
            self.assertEqual(marcas, sorted(marcas))

    def test_replay_con_caida_sintetica_cuenta_el_episodio(self):
        with tempfile.TemporaryDirectory() as tmp:
            salida = Path(tmp) / "caida.jsonl"
            frames = []
            t = 0
            for _ in range(6):
                frames.append((t, [de_pie()]))
                t += DT
            for _ in range(20):
                frames.append((t, [tumbado(140)]))
                t += DT
            grabar_replay.escribir_sesion(
                salida,
                cabecera={
                    "tipo": "cabecera_sesion",
                    "version": 1,
                    "perfil": "motor_simple_v1",
                    "imgsz": 1280,
                    "conf": 0.10,
                    "dispositivo": "cuda",
                    "pesos_sha256": None,
                    "fuente": "sintetica",
                    "fps_objetivo": 15.0,
                },
                frames=frames,
            )
            resultado = reproducir_replay.reproducir_sesion(salida)
            self.assertGreaterEqual(resultado["episodios"], 1)
            self.assertEqual(resultado["frames"], 26)


if __name__ == "__main__":
    unittest.main()
