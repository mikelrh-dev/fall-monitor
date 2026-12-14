"""Pruebas del validador de perfiles de `fallmonitor`.

Cubren el rechazo de campos ajenos al perfil de ejecución, los rangos de
los umbrales de geometría y temporización, y la distinción entre perfil
sintético, plantilla y perfil con pesos apto para cámara.
"""

import dataclasses
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from fallmonitor.config import ConfigError, load_profile, verify_weights_hash

HASH_S1280 = "62bb56ea4d5c3d2969bb4418ccfb99cb705412f8b87eff5b1fa260e8494e855d"


def perfil_valido():
    """Perfil mínimo con pesos y geometría; el suelo es el fotograma completo."""
    return {
        "schema_version": 1,
        "profile_id": "prueba",
        "profile_kind": "template",
        "description": "Perfil de prueba sin datos reales.",
        "weights": {
            "sha256": HASH_S1280,
            "imgsz": 1280,
            "conf": 0.25,
            "kconf": 0.5,
            "batch": 1,
            "inference_device": "cpu",
        },
        "geometry": {
            "min_trunk_keypoint_conf": 0.5,
            "min_leg_keypoint_conf": 0.5,
            "box_aspect_min": 1.2,
            "trunk_angle_max_deg": 45.0,
            "min_leg_extension_deg": 160.0,
            "min_association_iou": 0.3,
        },
        "timing": {
            "persistence_s": 120,
            "rearm_s": 2,
            "max_gap_s": 0.2,
            "target_decisions_per_s": 8,
        },
    }


def perfil_sintetico():
    """Perfil sintético sin pesos (ex demo_synthetic.json, archivado)."""
    return {
        "schema_version": 1,
        "profile_id": "demo-synthetic",
        "profile_kind": "synthetic",
        "description": "Demostración con traza de estados.",
        "weights": None,
        "geometry": None,
        "timing": {
            "persistence_s": 120,
            "rearm_s": 2,
            "max_gap_s": 0.2,
            "target_decisions_per_s": 8,
        },
    }


def perfil_plantilla_s1280():
    """Plantilla s1280 sin geometría (ex configs/s1280.json, archivado)."""
    datos = perfil_valido()
    datos["profile_id"] = "s1280"
    datos["weights"]["inference_device"] = "cuda"
    datos["geometry"] = None
    return datos


def cargar_perfil(datos):
    """Escribe el dict en un temporal y lo carga con load_profile."""
    with tempfile.TemporaryDirectory() as carpeta:
        ruta = Path(carpeta) / "perfil.json"
        ruta.write_text(json.dumps(datos), encoding="utf-8")
        return load_profile(ruta)


class PerfilDesdeDiscoTest(unittest.TestCase):
    def test_perfil_sintetico_se_carga(self):
        perfil = cargar_perfil(perfil_sintetico())
        self.assertEqual(perfil.profile_kind, "synthetic")
        self.assertIsNone(perfil.weights)
        self.assertEqual(perfil.timing.persistence_s, 120)
        self.assertEqual(perfil.timing.max_gap_s, 0.2)

    def test_plantilla_s1280_se_carga(self):
        perfil = cargar_perfil(perfil_plantilla_s1280())
        self.assertEqual(perfil.profile_kind, "template")
        self.assertEqual(perfil.weights.sha256, HASH_S1280)
        self.assertEqual(perfil.weights.imgsz, 1280)
        self.assertEqual(perfil.weights.conf, 0.25)
        self.assertEqual(perfil.weights.batch, 1)
        self.assertEqual(perfil.weights.inference_device, "cuda")
        self.assertEqual(perfil.timing.persistence_s, 120)
        self.assertEqual(perfil.timing.rearm_s, 2)
        self.assertEqual(perfil.timing.max_gap_s, 0.2)
        self.assertEqual(perfil.timing.target_decisions_per_s, 8)
        self.assertIsNone(perfil.geometry)
        # Sin geometría el perfil es agnóstico: puede arrancar con el
        # fotograma completo como suelo y criterios provisionales.
        self.assertEqual(perfil.problems_for_camera(), [])
        perfil.require_camera_ready()


class EsquemaTest(unittest.TestCase):
    def _cargar(self, datos):
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "perfil.json"
            ruta.write_text(json.dumps(datos), encoding="utf-8")
            return load_profile(ruta)

    def test_configuracion_es_inmutable(self):
        perfil = self._cargar(perfil_valido())
        with self.assertRaises(dataclasses.FrozenInstanceError):
            perfil.profile_id = "otro"

    def test_campo_desconocido_falla(self):
        datos = perfil_valido()
        datos["furniture_detector"] = {"modelo": "inexistente"}
        with self.assertRaises(ConfigError) as contexto:
            self._cargar(datos)
        self.assertIn("furniture_detector", str(contexto.exception))

    def test_geometria_sin_extension_de_pierna_falla(self):
        datos = perfil_valido()
        del datos["geometry"]["min_leg_extension_deg"]
        with self.assertRaises(ConfigError) as contexto:
            self._cargar(datos)
        self.assertIn("min_leg_extension_deg", str(contexto.exception))

    def test_geometria_sin_iou_de_asociacion_falla(self):
        datos = perfil_valido()
        del datos["geometry"]["min_association_iou"]
        with self.assertRaises(ConfigError) as contexto:
            self._cargar(datos)
        self.assertIn("min_association_iou", str(contexto.exception))

    def test_iou_de_asociacion_fuera_de_rango_falla(self):
        datos = perfil_valido()
        datos["geometry"]["min_association_iou"] = 0
        with self.assertRaises(ConfigError):
            self._cargar(datos)

    def test_extension_de_pierna_fuera_de_rango_falla(self):
        datos = perfil_valido()
        datos["geometry"]["min_leg_extension_deg"] = 181
        with self.assertRaises(ConfigError):
            self._cargar(datos)

    def test_hash_sha256_invalido_falla(self):
        datos = perfil_valido()
        datos["weights"]["sha256"] = "abc123"
        with self.assertRaises(ConfigError) as contexto:
            self._cargar(datos)
        self.assertIn("sha256", str(contexto.exception))

    def test_max_gap_fuera_de_rango_falla(self):
        datos = perfil_valido()
        datos["timing"]["max_gap_s"] = 0
        with self.assertRaises(ConfigError):
            self._cargar(datos)

    def test_persistencia_no_positiva_falla(self):
        datos = perfil_valido()
        datos["timing"]["persistence_s"] = 0
        with self.assertRaises(ConfigError):
            self._cargar(datos)

    def test_esquema_desconocido_falla(self):
        datos = perfil_valido()
        datos["schema_version"] = 99
        with self.assertRaises(ConfigError):
            self._cargar(datos)

    def test_json_invalido_falla(self):
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "roto.json"
            ruta.write_text("{no es json", encoding="utf-8")
            with self.assertRaises(ConfigError):
                load_profile(ruta)


class HuellaDePesosTest(unittest.TestCase):
    def test_huella_coincide(self):
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "pesos.pt"
            contenido = b"pesos de prueba"
            ruta.write_bytes(contenido)
            esperado = hashlib.sha256(contenido).hexdigest()

            datos = perfil_valido()
            datos["weights"]["sha256"] = esperado
            ruta_perfil = Path(carpeta) / "perfil.json"
            ruta_perfil.write_text(json.dumps(datos), encoding="utf-8")

            perfil = load_profile(ruta_perfil)
            verify_weights_hash(perfil, ruta)

    def test_huella_no_coincide(self):
        with tempfile.TemporaryDirectory() as carpeta:
            ruta = Path(carpeta) / "pesos.pt"
            ruta.write_bytes(b"otra cosa")
            with self.assertRaises(ConfigError) as contexto:
                verify_weights_hash(cargar_perfil(perfil_plantilla_s1280()), ruta)
            self.assertIn("SHA-256", str(contexto.exception))

    def test_pesos_inexistentes(self):
        with self.assertRaises(ConfigError):
            verify_weights_hash(
                cargar_perfil(perfil_plantilla_s1280()),
                Path(tempfile.gettempdir()) / "no-existe-entrega-v2.pt",
            )


if __name__ == "__main__":
    unittest.main()
