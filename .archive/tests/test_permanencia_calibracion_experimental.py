import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments" / "permanencia"))

from fallmonitor.contracts import Detection, Keypoint, State
from fallmonitor.reglas.postura import GeometryEvaluator
import calibrar_permanencia as calibracion


def _deteccion_elevada():
    """Tumbado en diagonal de cámara alta: tronco medio ~42°, aspecto ~1,6."""
    puntos = [(50.0, 20.0, 0.9)] * 17
    posiciones = {
        5: (40, 50), 6: (60, 50),      # hombros
        11: (76, 80), 12: (78, 80),    # caderas: lado izquierdo más girado
        13: (90, 95), 14: (95, 95),    # rodillas
        15: (105, 110), 16: (110, 110)  # tobillos
    }
    for indice, (x, y) in posiciones.items():
        puntos[indice] = (float(x), float(y), 0.9)
    return Detection(
        bbox=(20.0, 40.0, 110.0, 95.0),
        confidence=0.9,
        keypoints=tuple(Keypoint(x=x, y=y, confidence=c) for x, y, c in puntos),
    )


class VariantesCalibracionTest(unittest.TestCase):
    def test_perspectiva_elevada_actual_rechaza_y_multivia_acepta(self):
        deteccion = _deteccion_elevada()
        actual = GeometryEvaluator(calibracion._criterios(60.0, 1.1))
        estado_actual, motivo = actual._postura(deteccion)
        self.assertIs(estado_actual, State.CLEAR_OTHER)
        self.assertEqual(motivo, "postura_no_concluyente")

        multivia = calibracion._EvaluadorMultiviaAspecto(
            calibracion._criterios(60.0, 1.1)
        )
        self.assertIs(multivia._postura(deteccion)[0], State.FLOOR)

    def test_bilateral_acepta_por_un_lado_fiable(self):
        deteccion = _deteccion_elevada()
        bilateral = calibracion._EvaluadorBilateral(calibracion._criterios(60.0, 1.1))
        self.assertIs(bilateral._postura(deteccion)[0], State.FLOOR)

    def test_escenario_desde_group_sin_inventar(self):
        self.assertEqual(
            calibracion.escenario({"dataset": "fallvision", "group": "f_raw_b_1"}),
            "caida_desde_cama",
        )
        self.assertEqual(
            calibracion.escenario({"dataset": "mcfd", "group": "chute08"}),
            "mcfd_colchoneta",
        )
        self.assertEqual(
            calibracion.escenario({"dataset": "GMDCSA24", "group": "Subject_1"}),
            "sin_etiqueta_superficie",
        )


if __name__ == "__main__":
    unittest.main()
