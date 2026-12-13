"""REDs de API para componentes nuevos de la fase de corrección (aún inexistentes).

Esperado HOY: error de importación (módulo ausente) = RED de fase 2.
Estas pruebas fijan el contrato deseado; la implementación posterior debe
satisfacerlas sin cambiar los 4 RED cotidianos originales de tests/.
- correccion_config.resolver_perfil: resolución explícita con procedencia.
- geometria_compartida.caracteristicas_cuerpo: geometría única consumida
  por caídas y permanencia (decisiones separadas, misma representación).
"""

import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


class ResolverPerfilTest(unittest.TestCase):
    def test_app_declara_procedencia_sin_imponer_c2(self):
        from entrega_v2.reglas.resolucion_perfiles import resolver_perfil
        from entrega_v2.reglas.configuracion import ShadowRuleSettings
        resuelto = resolver_perfil("app")
        self.assertEqual(resuelto.superficie, "app")
        self.assertTrue(resuelto.fuente)  # procedencia explícita, nunca silenciosa
        # Sin imponer C2: la superficie app conserva los defaults declarados.
        self.assertEqual(resuelto.settings, ShadowRuleSettings())

    def test_visor_resuelve_c2_sin_cambiar_valores(self):
        from entrega_v2.reglas.resolucion_perfiles import resolver_perfil
        from entrega_v2.reglas.configuracion import load_shadow_rule_settings
        resuelto = resolver_perfil("visor")
        esperado = load_shadow_rule_settings(Path(__file__).resolve().parents[2]
                                              / "configs/visor_prueba.json")
        self.assertEqual(resuelto.settings, esperado)


class GeometriaCompartidaTest(unittest.TestCase):
    def test_caracteristicas_unicas_para_ambos_caminos(self):
        from entrega_v2.reglas.geometria_compartida import caracteristicas_cuerpo
        from tests.test_posture_classifier import LYING_POINTS, pose_detection
        det = pose_detection(LYING_POINTS)
        car = caracteristicas_cuerpo(det)
        self.assertIsNotNone(car.angulo_tronco_deg)
        self.assertGreater(car.angulo_tronco_deg, 65.0)
        self.assertIsNotNone(car.longitud_torso_px)
        self.assertGreater(car.fraccion_keypoints_fiables, 0.0)


if __name__ == "__main__":
    unittest.main()
