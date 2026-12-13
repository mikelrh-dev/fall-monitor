import unittest
from pathlib import Path


class ArchivoEntregaTest(unittest.TestCase):
    """El contenido archivado no se duplica en su ruta original."""

    def test_lote1_calibraciones_solo_en_archive(self):
        raiz = Path(__file__).resolve().parents[1]
        patron = "provisional_train_calibration*.json"
        self.assertEqual(list((raiz / "configs").glob(patron)), [])
        self.assertEqual(len(list((raiz / ".archive" / "configs").glob(patron))), 15)

    def test_index_de_archivo_presente(self):
        raiz = Path(__file__).resolve().parents[1]
        self.assertTrue((raiz / ".archive" / "INDEX.md").is_file())


class LanzadoresInferencia1280Test(unittest.TestCase):
    """S1/S5: todo lanzador de inferencia usa imgsz 1280 y motor_simple_v1."""

    INFERENCIA = (
        "probar_camara.bat",
        "probar_web.bat",
        "probar_web_camara.bat",
        "probar_web_camara_local.bat",
        "probar_web_red.bat",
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
