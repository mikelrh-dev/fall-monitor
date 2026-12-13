"""Pruebas del adaptador de pose con un modelo falso.

No importan `ultralytics` ni descargan pesos: el doble imita la forma de
`Results` y se comprueba la correspondencia caja-puntos, el recuento y las
confianzas de keypoints.
"""

import unittest
from types import SimpleNamespace

from fallmonitor.contracts import FramePacket
from fallmonitor.pose import PoseAdapter, PoseError


class TensorFalso:
    """Imita lo justo de un tensor: `.cpu().numpy().tolist()`."""

    def __init__(self, datos):
        self._datos = datos

    def cpu(self):
        return self

    def numpy(self):
        return self

    def tolist(self):
        return self._datos


def resultado_falso(boxes_xyxy, boxes_conf, keypoints_xy, keypoints_conf):
    cajas = SimpleNamespace(
        xyxy=TensorFalso(boxes_xyxy),
        conf=TensorFalso(boxes_conf),
    )
    puntos = SimpleNamespace(
        xy=TensorFalso(keypoints_xy),
        conf=TensorFalso(keypoints_conf),
    )
    return SimpleNamespace(boxes=cajas, keypoints=puntos)


class ModeloFalso:
    """Doble estricto: rechaza cualquier opción que no espere `predict`.

    Si el adaptador reenviara `kconf` (o cualquier otro argumento), aquí se
    produciría un `TypeError` en vez de ignorarse en silencio.
    """

    def __init__(self, resultados):
        self.resultados = resultados
        self.llamadas = []

    def predict(
        self, *, source, imgsz, conf, device, verbose, iou=None, max_det=None, batch=1
    ):
        self.llamadas.append(
            {
                "source": source,
                "imgsz": imgsz,
                "conf": conf,
                "device": device,
                "verbose": verbose,
                "iou": iou,
                "max_det": max_det,
                "batch": batch,
            }
        )
        return self.resultados


def paquete(imagen=object()):
    return FramePacket(
        frame_id=0,
        event_ns=1_000_000_000,
        received_ns=1_010_000_000,
        image=imagen,
    )


def puntos_planos(valor=0.9):
    return (
        [[float(indice), float(indice)] for indice in range(17)],
        [valor] * 17,
    )


class CorrespondenciaTest(unittest.TestCase):
    def test_lote_conserva_orden_detecciones_y_frames_vacios(self):
        xy, cf = puntos_planos(0.73)
        xy_otra, cf_otra = puntos_planos(0.41)
        primero = resultado_falso(
            [[10.0, 20.0, 110.0, 220.0], [200.0, 210.0, 310.0, 420.0]],
            [0.81, 0.62],
            [xy, xy_otra],
            [cf, cf_otra],
        )
        segundo = resultado_falso([], [], [], [])
        modelo = ModeloFalso([primero, segundo])
        adaptador = PoseAdapter(modelo)
        imagenes = [object(), object()]

        predicciones = adaptador.detect_batch(
            [paquete(imagen) for imagen in imagenes],
            conf=0.25,
            imgsz=1280,
            device="0",
            iou=0.7,
            max_det=300,
        )

        self.assertEqual(len(predicciones), 2)
        self.assertEqual(len(predicciones[0]), 2)
        self.assertEqual(predicciones[0][0].bbox, (10.0, 20.0, 110.0, 220.0))
        self.assertEqual(predicciones[0][0].confidence, 0.81)
        self.assertEqual(len(predicciones[0][0].keypoints), 17)
        self.assertEqual(predicciones[0][0].keypoints[4].confidence, 0.73)
        self.assertEqual(
            predicciones[0][1].bbox, (200.0, 210.0, 310.0, 420.0)
        )
        self.assertEqual(predicciones[0][1].confidence, 0.62)
        self.assertEqual(predicciones[0][1].keypoints[0].confidence, 0.41)
        self.assertEqual(predicciones[1], ())
        self.assertEqual(modelo.llamadas[0]["source"], imagenes)
        self.assertEqual(modelo.llamadas[0]["batch"], 2)

    def test_lote_rechaza_un_numero_de_resultados_distinto(self):
        modelo = ModeloFalso([resultado_falso([], [], [], [])])
        adaptador = PoseAdapter(modelo)

        with self.assertRaisesRegex(PoseError, "resultados.*lote"):
            adaptador.detect_batch(
                [paquete(object()), paquete(object())],
                conf=0.25,
                imgsz=1280,
                device="0",
            )

    def test_caja_y_puntos_del_mismo_indice(self):
        xy0, cf0 = puntos_planos(0.9)
        xy1, cf1 = pocos_puntos()
        resultado = resultado_falso(
            boxes_xyxy=[[10.0, 20.0, 110.0, 220.0], [300.0, 400.0, 500.0, 600.0]],
            boxes_conf=[0.8, 0.7],
            keypoints_xy=[xy0, xy1],
            keypoints_conf=[cf0, cf1],
        )
        adaptador = PoseAdapter(ModeloFalso([resultado]))

        detecciones = adaptador.detect(
            paquete(), conf=0.25, imgsz=1280, device="cpu"
        )

        self.assertEqual(len(detecciones), 2)
        self.assertEqual(detecciones[0].bbox, (10.0, 20.0, 110.0, 220.0))
        self.assertEqual(detecciones[0].confidence, 0.8)
        self.assertEqual(len(detecciones[0].keypoints), 17)
        self.assertEqual(detecciones[0].keypoints[0].x, 0.0)
        self.assertEqual(detecciones[0].keypoints[16].y, 16.0)
        # El segundo objeto usa puntos distintos a propósito: no se mezclan.
        self.assertEqual(detecciones[1].bbox, (300.0, 400.0, 500.0, 600.0))
        self.assertEqual(detecciones[1].keypoints[0].x, 900.0)
        self.assertEqual(detecciones[1].keypoints[16].confidence, 0.42)
        self.assertEqual(detecciones[0].bottom_center, (60.0, 220.0))

    def test_sin_detecciones(self):
        resultado = resultado_falso([], [], [], [])
        adaptador = PoseAdapter(ModeloFalso([resultado]))
        self.assertEqual(
            adaptador.detect(paquete(), conf=0.25, imgsz=640, device="cpu"),
            (),
        )

    def test_recuento_de_cajas_y_puntos_distinto_falla(self):
        xy, cf = puntos_planos()
        resultado = resultado_falso(
            boxes_xyxy=[[0.0, 0.0, 10.0, 10.0], [20.0, 20.0, 30.0, 30.0]],
            boxes_conf=[0.9, 0.8],
            keypoints_xy=[xy],
            keypoints_conf=[cf],
        )
        adaptador = PoseAdapter(ModeloFalso([resultado]))
        with self.assertRaises(PoseError) as contexto:
            adaptador.detect(paquete(), conf=0.25, imgsz=640, device="cpu")
        self.assertIn("misma detección", str(contexto.exception))

    def test_shape_de_puntos_incorrecta_falla(self):
        resultado = resultado_falso(
            boxes_xyxy=[[0.0, 0.0, 10.0, 10.0]],
            boxes_conf=[0.9],
            keypoints_xy=[[[0.0, 0.0]] * 16],
            keypoints_conf=[[0.9] * 16],
        )
        adaptador = PoseAdapter(ModeloFalso([resultado]))
        with self.assertRaises(PoseError) as contexto:
            adaptador.detect(paquete(), conf=0.25, imgsz=640, device="cpu")
        self.assertIn("17", str(contexto.exception))

    def test_confianza_de_puntos_no_se_filtra_en_el_adaptador(self):
        # Un adaptador no decide postura: conserva los 17 puntos con su
        # confianza, y la geometría decidirá después.
        xy, _ = puntos_planos()
        conf = [0.01] + [0.99] * 16
        resultado = resultado_falso(
            boxes_xyxy=[[0.0, 0.0, 10.0, 10.0]],
            boxes_conf=[0.9],
            keypoints_xy=[xy],
            keypoints_conf=[conf],
        )
        adaptador = PoseAdapter(ModeloFalso([resultado]))
        detecciones = adaptador.detect(
            paquete(), conf=0.25, imgsz=640, device="cpu"
        )
        self.assertEqual(len(detecciones[0].keypoints), 17)
        self.assertEqual(detecciones[0].keypoints[0].confidence, 0.01)

    def test_parametros_llegan_al_modelo(self):
        resultado = resultado_falso([], [], [], [])
        modelo = ModeloFalso([resultado])
        adaptador = PoseAdapter(modelo)
        entrada = paquete()
        adaptador.detect(entrada, conf=0.25, imgsz=1280, device="cuda:0")

        opciones = modelo.llamadas[0]
        self.assertEqual(
            set(opciones),
            {"source", "imgsz", "conf", "device", "verbose", "iou", "max_det", "batch"},
        )
        self.assertEqual(opciones["conf"], 0.25)
        self.assertEqual(opciones["imgsz"], 1280)
        self.assertEqual(opciones["device"], "cuda:0")
        self.assertIs(opciones["source"], entrada.image)
        self.assertFalse(opciones["verbose"])
        self.assertIsNone(opciones["iou"])
        self.assertIsNone(opciones["max_det"])

    def test_inference_thresholds_can_be_configured_for_experiments(self):
        model = ModeloFalso([resultado_falso([], [], [], [])])
        adapter = PoseAdapter(model)

        adapter.detect(
            paquete(),
            conf=0.12,
            imgsz=1280,
            device="cpu",
            iou=0.55,
            max_det=80,
        )

        self.assertEqual(model.llamadas[0]["iou"], 0.55)
        self.assertEqual(model.llamadas[0]["max_det"], 80)

    def test_no_se_reenvia_kconf_al_modelo(self):
        modelo = ModeloFalso([resultado_falso([], [], [], [])])
        adaptador = PoseAdapter(modelo)

        adaptador.detect(paquete(), conf=0.25, imgsz=1280, device="cpu")
        self.assertNotIn("kconf", modelo.llamadas[0])

        # El doble es estricto: si el adaptador reenviara kconf, la llamada
        # anterior habría fallado con TypeError. Se comprueba explícitamente.
        with self.assertRaises(TypeError):
            modelo.predict(
                source=object(),
                imgsz=640,
                conf=0.25,
                device="cpu",
                verbose=False,
                kconf=0.5,
            )


class ErroresTest(unittest.TestCase):
    def test_frame_sin_imagen_falla(self):
        adaptador = PoseAdapter(ModeloFalso([]))
        with self.assertRaises(PoseError) as contexto:
            adaptador.detect(
                paquete(imagen=None), conf=0.25, imgsz=640, device="cpu"
            )
        self.assertIn("imagen", str(contexto.exception))

    def test_varios_resultados_para_una_imagen_falla(self):
        resultado = resultado_falso([], [], [], [])
        adaptador = PoseAdapter(ModeloFalso([resultado, resultado]))
        with self.assertRaises(PoseError) as contexto:
            adaptador.detect(paquete(), conf=0.25, imgsz=640, device="cpu")
        self.assertIn("lote", str(contexto.exception).lower())

    def test_pesos_inexistentes_fallan_sin_importar_ultralytics(self):
        with self.assertRaises(PoseError) as contexto:
            PoseAdapter.from_weights("no-existe.pt")
        self.assertIn("no-existe.pt", str(contexto.exception))


def pocos_puntos():
    """17 puntos distintos y confianzas bajas, para distinguir índices."""
    return (
        [[900.0 + indice, 1000.0 + indice] for indice in range(17)],
        [0.42] * 17,
    )


if __name__ == "__main__":
    unittest.main()
