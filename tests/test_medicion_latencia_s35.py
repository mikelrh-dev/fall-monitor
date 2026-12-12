"""S35/F1: tests de los helpers puros de la medición de latencia.

Solo aritmética determinista: percentiles, selección estratificada y
simulación de consumidor síncrono. Sin caché, sin modelo, sin motor.
"""

import unittest

from experiments.s35.medicion_latencia_s35 import (
    percentil,
    resumen_latencias,
    seleccion_estratificada,
    simular_consumidor_sincrono,
)


class TestPercentil(unittest.TestCase):
    def test_vacio_devuelve_none(self):
        self.assertIsNone(percentil([], 50))

    def test_singleton_devuelve_el_valor_para_cualquier_p(self):
        for p in (0, 50, 95, 100):
            self.assertEqual(percentil([7.0], p), 7.0)

    def test_interpolacion_lineal_valores_a_mano(self):
        # [1, 2, 3, 4]: rango = p/100*(n-1) = p/100*3
        # p50 -> 1.5 -> entre 2 y 3 -> 2.5
        # p95 -> 2.85 -> 3 + 0.85*(4-3) = 3.85
        self.assertEqual(percentil([1.0, 2.0, 3.0, 4.0], 50), 2.5)
        self.assertAlmostEqual(percentil([1.0, 2.0, 3.0, 4.0], 95), 3.85)
        self.assertEqual(percentil([1.0, 2.0, 3.0, 4.0], 0), 1.0)
        self.assertEqual(percentil([1.0, 2.0, 3.0, 4.0], 100), 4.0)

    def test_no_exige_entrada_ordenada(self):
        self.assertEqual(percentil([4.0, 1.0, 3.0, 2.0], 50), 2.5)

    def test_p_fuera_de_rango_es_error(self):
        with self.assertRaises(ValueError):
            percentil([1.0], -1)
        with self.assertRaises(ValueError):
            percentil([1.0], 101)


class TestResumenLatencias(unittest.TestCase):
    def test_vacio(self):
        resumen = resumen_latencias([])
        self.assertEqual(resumen["n"], 0)
        for clave in ("p50_ms", "p95_ms", "p99_ms", "max_ms", "media_ms", "pct_sobre_presupuesto"):
            self.assertIsNone(resumen[clave])

    def test_valores_a_mano(self):
        resumen = resumen_latencias([100.0, 130.0, 150.0])
        self.assertEqual(resumen["n"], 3)
        self.assertEqual(resumen["p50_ms"], 130.0)
        self.assertAlmostEqual(resumen["p95_ms"], 148.0)
        self.assertAlmostEqual(resumen["p99_ms"], 149.6)
        self.assertEqual(resumen["max_ms"], 150.0)
        self.assertAlmostEqual(resumen["media_ms"], 380.0 / 3.0)
        self.assertAlmostEqual(resumen["pct_sobre_presupuesto"], 200.0 / 3.0)

    def test_presupuesto_es_estricto(self):
        # Justo en el presupuesto NO cuenta como excedido.
        resumen = resumen_latencias([125.0, 125.000001])
        self.assertAlmostEqual(resumen["pct_sobre_presupuesto"], 50.0)


class TestSeleccionEstratificada(unittest.TestCase):
    def test_determinista_ante_orden_de_entrada(self):
        unos = {
            "b": ["x2", "x1"],
            "a": ["e6", "e3", "e1", "e5", "e2", "e4"],
        }
        otros = {
            "a": ["e1", "e2", "e3", "e4", "e5", "e6"],
            "b": ["x1", "x2"],
        }
        self.assertEqual(
            seleccion_estratificada(unos),
            seleccion_estratificada(otros),
        )

    def test_indices_repartidos_a_mano(self):
        # a ordenado [e1..e6], k=5: floor(i*(6-1)/(5-1)) = [0, 1, 2, 3, 5]
        eventos = {"a": ["e6", "e3", "e1", "e5", "e2", "e4"]}
        self.assertEqual(
            seleccion_estratificada(eventos),
            ["e1", "e2", "e3", "e4", "e6"],
        )

    def test_dataset_pequeno_devuelve_todos(self):
        eventos = {"b": ["x2", "x1"]}
        self.assertEqual(seleccion_estratificada(eventos), ["x1", "x2"])

    def test_dataset_de_un_evento(self):
        self.assertEqual(seleccion_estratificada({"z": ["unico"]}), ["unico"])

    def test_vacio(self):
        self.assertEqual(seleccion_estratificada({}), [])

    def test_agrupa_por_dataset_ordenado(self):
        eventos = {"b": ["x1"], "a": ["e1"], "c": ["z1"]}
        self.assertEqual(
            seleccion_estratificada(eventos),
            ["e1", "x1", "z1"],
        )


class TestSimulacionConsumidor(unittest.TestCase):
    def test_caso_pequeno_a_mano(self):
        # tiempos [10, 20] ms, fps=80 -> intervalo 12.5 ms, 5 llegadas.
        # llegadas 0, 12.5, 25, 37.5, 50; servicios 10, 20, 10, 20, 10.
        # inicios   0, 12.5, 32.5, 42.5, 62.5
        # fines    10, 32.5, 42.5, 62.5, 72.5
        # latencias 10, 20, 17.5, 25, 22.5
        # cola de espera (sin el frame en servicio) tras cada llegada:
        #   0, 0, 1, 1, 1
        simulacion = simular_consumidor_sincrono([10.0, 20.0], fps=80.0, n_frames=5)
        self.assertEqual(simulacion["n_frames"], 5)
        self.assertAlmostEqual(simulacion["intervalo_ms"], 12.5)
        self.assertEqual(simulacion["cola_max_frames"], 1)
        self.assertEqual(simulacion["cola_final_frames"], 1)
        self.assertAlmostEqual(simulacion["lateness_max_ms"], 25.0)
        self.assertAlmostEqual(simulacion["lateness_media_ms"], 19.0)
        self.assertAlmostEqual(simulacion["lateness_p95_ms"], 24.5)
        self.assertEqual(simulacion["procesados"], 5)
        self.assertEqual(simulacion["procesados_a_tiempo"], 1)
        self.assertAlmostEqual(simulacion["capacidad_fps"], 1000.0 / 15.0)
        # espera_i = inicio_i - llegada_i: [0, 0, 7.5, 5, 12.5]
        self.assertAlmostEqual(simulacion["espera_max_ms"], 12.5)
        self.assertAlmostEqual(simulacion["espera_final_ms"], 12.5)

    def test_sin_cola_cuando_el_servicio_es_menor_que_el_intervalo(self):
        # Servicio 5 ms < intervalo 125 ms (8 fps): nunca hay espera.
        simulacion = simular_consumidor_sincrono([5.0], fps=8.0, n_frames=4)
        self.assertEqual(simulacion["cola_max_frames"], 0)
        self.assertEqual(simulacion["cola_final_frames"], 0)
        self.assertAlmostEqual(simulacion["lateness_max_ms"], 5.0)
        self.assertEqual(simulacion["procesados_a_tiempo"], 4)
        self.assertAlmostEqual(simulacion["espera_max_ms"], 0.0)
        self.assertAlmostEqual(simulacion["espera_final_ms"], 0.0)

    def test_determinista(self):
        primera = simular_consumidor_sincrono([3.0, 7.0, 11.0], fps=16.0)
        segunda = simular_consumidor_sincrono([3.0, 7.0, 11.0], fps=16.0)
        self.assertEqual(primera, segunda)


if __name__ == "__main__":
    unittest.main()
