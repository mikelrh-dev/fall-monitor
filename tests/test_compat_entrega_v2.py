"""El nombre histórico `entrega_v2` sigue funcionando vía shim (alias)."""

import importlib
import unittest


class CompatEntregaV2Test(unittest.TestCase):
    def test_alias_mismo_objeto_modulo(self):
        viejo = importlib.import_module("entrega_v2.reglas.motor_simple")
        nuevo = importlib.import_module("fallmonitor.reglas.motor_simple")
        self.assertIs(viejo, nuevo)

    def test_alias_clases_identicas(self):
        from entrega_v2.pose import PoseAdapter as Viejo
        from fallmonitor.pose import PoseAdapter as Nuevo

        self.assertIs(Viejo, Nuevo)

    def test_cli_retirado_no_resuelve(self):
        # El CLI se archivó en la oleada 3: ni el nombre nuevo ni el viejo
        # deben resolver ya (sin el módulo, `python -m entrega_v2` tampoco).
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("entrega_v2.cli")
        with self.assertRaises(ModuleNotFoundError):
            importlib.import_module("fallmonitor.cli")


if __name__ == "__main__":
    unittest.main()
