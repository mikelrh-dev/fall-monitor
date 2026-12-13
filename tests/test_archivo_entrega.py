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
