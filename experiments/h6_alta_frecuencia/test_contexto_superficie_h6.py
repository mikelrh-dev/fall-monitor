"""Tests sintéticos del contrato de contexto de superficie (sin inferencia)."""

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from contexto_superficie import (  # noqa: E402
    ContextoSuperficie,
    DeteccionMueble,
    registrar_covariable,
    relacion_hip_mueble,
)

SEG = 1_000_000_000


def ctx(muebles, ts=0, ttl=2 * SEG, estado="OK", motivo=None):
    return ContextoSuperficie(estado=estado, muebles=tuple(muebles),
                              timestamp_ns=ts, caduca_ns=ts + ttl, motivo=motivo)


CAMA = DeteccionMueble("bed", (100.0, 200.0, 500.0, 400.0), 0.9)
SOFA = DeteccionMueble("couch", (600.0, 200.0, 900.0, 400.0), 0.8)


class ContextoSuperficieTest(unittest.TestCase):
    def test_hip_dentro_de_cama(self):
        self.assertEqual(relacion_hip_mueble((300, 300), ctx([CAMA]), 0), "HIP_EN_BBOX:bed")

    def test_hip_fuera_de_muebles(self):
        self.assertEqual(relacion_hip_mueble((50, 50), ctx([CAMA, SOFA]), 0), "FUERA_DE_MUEBLES")

    def test_contexto_vencido_abstiene(self):
        self.assertEqual(relacion_hip_mueble((300, 300), ctx([CAMA]), 3 * SEG), "SIN_COBERTURA")

    def test_proveedor_absteniendose_por_camara(self):
        c = ctx([CAMA], estado="ABSTENER", motivo="movimiento_camara")
        self.assertEqual(relacion_hip_mueble((300, 300), c, 0), "SIN_COBERTURA")

    def test_confianza_baja_no_cuenta(self):
        debil = DeteccionMueble("bed", CAMA.bbox_xyxy, 0.2)
        self.assertEqual(relacion_hip_mueble((300, 300), ctx([debil]), 0), "FUERA_DE_MUEBLES")

    def test_sin_contexto_abstiene(self):
        self.assertEqual(relacion_hip_mueble((300, 300), None, 0), "SIN_COBERTURA")

    def test_clase_no_mueble_ignorada(self):
        persona = DeteccionMueble("person", (0.0, 0.0, 1000.0, 1000.0), 0.99)
        self.assertEqual(relacion_hip_mueble((300, 300), ctx([persona]), 0), "FUERA_DE_MUEBLES")

    def test_jamas_veta(self):
        reg = registrar_covariable((300, 300), ctx([CAMA]), 0)
        self.assertFalse(reg["veto_aplicado"])
        self.assertEqual(reg["covariable_superficie"], "HIP_EN_BBOX:bed")


if __name__ == "__main__":
    unittest.main()
