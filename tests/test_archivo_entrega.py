import unittest
from pathlib import Path


class EntregaSinArchiveTest(unittest.TestCase):
    """La entrega es reproducible sin .archive: el histórico no vuelve al árbol."""

    def test_calibraciones_historicas_no_en_configs(self):
        raiz = Path(__file__).resolve().parents[1]
        patron = "provisional_train_calibration*.json"
        self.assertEqual(list((raiz / "configs").glob(patron)), [])

    def test_sin_directorio_archive_en_la_entrega(self):
        raiz = Path(__file__).resolve().parents[1]
        self.assertFalse((raiz / ".archive").exists())


class LanzadoresInferencia1280Test(unittest.TestCase):
    """S1/S5: todo lanzador de inferencia usa imgsz 1280 y motor_simple_v1."""

    INFERENCIA = (
        "probar_web_camara_auto.bat",
        "probar_web_camara_local.bat",
        "probar_web_simple.bat",
    )

    def test_imgsz_1280_y_perfil_simple(self):
        raiz = Path(__file__).resolve().parents[1] / "lanzadores"
        for nombre in self.INFERENCIA:
            texto = (raiz / nombre).read_text(encoding="utf-8", errors="replace")
            activo = "\n".join(
                linea
                for linea in texto.splitlines()
                if not linea.strip().lower().startswith("rem")
            )
            self.assertIn("--imgsz 1280", activo, nombre)
            self.assertIn("--perfil motor_simple_v1", activo, nombre)
            self.assertNotIn(
                "h6_equilibrado_estatico_sentado_d005_agrupado_dedup", activo, nombre
            )
