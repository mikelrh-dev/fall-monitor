"""Pruebas del adaptador runtime opt-in de S37 (fuentes simuladas).

Solo detecciones sintéticas: no hay cámara, pesos ni caché. Los escenarios
comprueban cotas de contextos, causalidad temporal y acreditación; no miden
eficacia de campo.
"""

import inspect
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "experiments" / "s37"))

import adaptador_runtime_s37 as adaptador  # noqa: E402


SEG = 1_000_000_000
DT = 125_000_000


def _runtime(perfil="c2", zonas=None):
    return adaptador.construir_runtime(perfil, zonas=zonas)


class GeneradorTest(unittest.TestCase):
    def test_perfil_por_defecto_es_c2_y_resuelve_sus_ajustes(self):
        runtime = _runtime()
        self.assertEqual(runtime.perfil, "c2")
        # Campo de ShadowRuleSettings leído de configs/visor_prueba.json.
        self.assertEqual(runtime.ajustes.posture.lying_trunk_min_deg, 25.0)
        self.assertIsInstance(runtime.motor, adaptador.ShadowRuleEngine)
        self.assertIsInstance(runtime.permanencia, adaptador.PermanenciaMultiTrack)

    def test_candidata_s29_resuelve_trunk_20(self):
        runtime = _runtime("candidata_s29")
        self.assertEqual(runtime.perfil, "candidata_s29")
        self.assertEqual(runtime.ajustes.posture.lying_trunk_min_deg, 20.0)

    def test_perfil_desconocido_falla(self):
        with self.assertRaises(ValueError):
            _runtime("perfil-inventado")

    def test_zonas_es_none_por_defecto_en_la_firma(self):
        parametros = inspect.signature(adaptador.construir_runtime).parameters
        self.assertIn("zonas", parametros)
        self.assertIsNone(parametros["zonas"].default)
        self.assertIsNone(_runtime().zonas)

    def test_generador_es_determinista(self):
        generadores = (
            adaptador.escenario_multi_persona,
            adaptador.escenario_desconexion,
            adaptador.escenario_cambio_sesion,
            adaptador.escenario_timestamp_no_monotonico,
            adaptador.escenario_zonas,
        )
        for generador in generadores:
            with self.subTest(generador=generador.__name__):
                self.assertEqual(generador(), generador())
        self.assertEqual(
            adaptador.escenario_sesion_larga(n_apariciones=5),
            adaptador.escenario_sesion_larga(n_apariciones=5),
        )

    def test_cadencia_8fps_y_epoch_fijo(self):
        fotogramas = adaptador.escenario_multi_persona()
        self.assertEqual(fotogramas[0].event_ns, adaptador.EPOCH_NS)
        self.assertEqual(
            [fotograma.event_ns for fotograma in fotogramas[:4]],
            [adaptador.EPOCH_NS + indice * DT for indice in range(4)],
        )
        self.assertTrue(
            all(
                siguiente.event_ns - actual.event_ns == DT
                for actual, siguiente in zip(fotogramas, fotogramas[1:])
            )
        )


class EscenarioAMultiPersonaTest(unittest.TestCase):
    """2 personas de pie + 1 que cae y queda tumbada durante 12 s."""

    @classmethod
    def setUpClass(cls):
        cls.fotogramas = adaptador.escenario_multi_persona()
        cls.resultados = adaptador.procesar_escenario(_runtime(), cls.fotogramas)

    def test_contextos_iguales_a_tres_tracks_durante_la_presencia(self):
        self.assertTrue(all(r.n_contextos_motor == 3 for r in self.resultados))
        self.assertTrue(all(r.n_contextos_permanencia == 3 for r in self.resultados))

    def test_alerta_de_caida_del_track_tumbado(self):
        alertas = [r.alertas_motor for r in self.resultados if r.alertas_motor]
        self.assertEqual(len(alertas), 1)
        track_id, _event_ns = alertas[0][0]
        self.assertIn(track_id, self.resultados[-1].ids_motor)
        # La caída se confirma tras iniciar la transición, no antes.
        self.assertGreaterEqual(
            next(r.indice for r in self.resultados if r.alertas_motor), 8
        )

    def test_permanencia_alerta_tras_persistencia(self):
        alertas = [(r.indice, a) for r in self.resultados for a in r.alertas_permanencia]
        self.assertEqual(len(alertas), 1)
        indice, (track_id, event_ns) = alertas[0]
        primer_suelo = next(
            r.event_ns
            for r in self.resultados
            if r.estados_permanencia.get(track_id) == "FLOOR"
        )
        # 3 s de persistencia contados solo desde observaciones FLOOR del track.
        self.assertEqual(event_ns - primer_suelo, 3 * SEG)
        self.assertEqual(self.resultados[-1].acreditado_ns[track_id], 3 * SEG)

    def test_tracks_erguidos_no_acreditan(self):
        final = self.resultados[-1].acreditado_ns
        acreditados = {track_id: valor for track_id, valor in final.items() if valor > 0}
        self.assertEqual(len(acreditados), 1)
        self.assertEqual(next(iter(acreditados.values())), 3 * SEG)


class EscenarioBDesconexionTest(unittest.TestCase):
    """Presencia 2 s, ausencia 3 s sin detecciones y vuelta tumbada 4 s."""

    AUSENCIA = range(16, 40)

    @classmethod
    def setUpClass(cls):
        cls.fotogramas = adaptador.escenario_desconexion()
        cls.resultados = adaptador.procesar_escenario(_runtime(), cls.fotogramas)

    def test_sin_alertas_durante_la_ausencia(self):
        for indice in self.AUSENCIA:
            resultado = self.resultados[indice]
            self.assertEqual(resultado.n_tracks_motor, 0)
            self.assertEqual(resultado.alertas_motor, ())
            self.assertEqual(resultado.alertas_permanencia, ())

    def test_el_hueco_no_aporta_acreditacion(self):
        for indice in self.AUSENCIA:
            actual = self.resultados[indice].acreditado_ns
            anterior = self.resultados[indice - 1].acreditado_ns
            for track_id, valor in actual.items():
                self.assertLessEqual(valor - anterior.get(track_id, 0), 0)
        # Ningún intervalo no observado suma al acreditado final.
        presencia_s = 2 + 4
        self.assertLessEqual(
            max(self.resultados[-1].acreditado_ns.values()), presencia_s * SEG
        )

    def test_contextos_motor_expiran_y_permanencia_conserva_acotado(self):
        self.assertEqual(self.resultados[15].n_contextos_motor, 1)
        # El track caduca a los 750 ms de la última detección (max_gap del perfil).
        self.assertEqual(self.resultados[39].n_contextos_motor, 0)
        # La permanencia conserva la ausencia 3 s (max(2*max_gap, persistencia)).
        self.assertEqual(self.resultados[39].n_contextos_permanencia, 1)

    def test_al_volver_empieza_de_cero_y_solo_acredita_presencia(self):
        primera_vuelta = self.resultados[40]
        self.assertEqual(len(primera_vuelta.acreditado_ns), 1)
        self.assertEqual(next(iter(primera_vuelta.acreditado_ns.values())), 0)
        self.assertEqual(
            max(self.resultados[-1].acreditado_ns.values()), 3 * SEG
        )


class EscenarioCSesionLargaTest(unittest.TestCase):
    """200 apariciones de 0,5 s (una por segundo) durante 200 s simulados."""

    @classmethod
    def setUpClass(cls):
        cls.fotogramas = adaptador.escenario_sesion_larga()
        cls.resultados = adaptador.procesar_escenario(_runtime(), cls.fotogramas)

    def test_contextos_vivos_acotados_por_diseño(self):
        max_motor = max(r.n_contextos_motor for r in self.resultados)
        max_permanencia = max(r.n_contextos_permanencia for r in self.resultados)
        max_total = max(
            r.n_contextos_motor + r.n_contextos_permanencia for r in self.resultados
        )
        self.assertLessEqual(max_motor, adaptador.COTA_MOTOR_SESION_LARGA)
        self.assertLessEqual(max_permanencia, adaptador.COTA_PERMANENCIA_SESION_LARGA)
        self.assertLessEqual(max_total, adaptador.COTA_TOTAL_SESION_LARGA)

    def test_sin_crecimiento_monotono_y_vacio_al_final(self):
        # Hay muchos tracks distintos a lo largo de la sesión...
        ids_distintos = {
            track_id for r in self.resultados for track_id in r.ids_motor
        }
        self.assertGreaterEqual(len(ids_distintos), 200)
        # ...pero los contextos vivos no crecen con el número de apariciones.
        ultimo = self.resultados[-1]
        self.assertEqual(ultimo.n_contextos_motor, 0)
        self.assertEqual(ultimo.n_contextos_permanencia, 0)
        self.assertLessEqual(
            ultimo.n_contextos_motor + ultimo.n_contextos_permanencia,
            adaptador.COTA_CONTEXTOS_FINALES,
        )


class EscenarioDCambioSesionTest(unittest.TestCase):
    """La misma persona tumbada, con session_id distinto a mitad del episodio."""

    CAMBIO = 16

    @classmethod
    def setUpClass(cls):
        cls.fotogramas = adaptador.escenario_cambio_sesion()
        cls.resultados = adaptador.procesar_escenario(_runtime(), cls.fotogramas)

    def test_el_tracker_se_reinicia_en_el_cambio(self):
        self.assertEqual(self.resultados[self.CAMBIO - 1].hits_motor, {1: 16})
        self.assertEqual(self.resultados[self.CAMBIO].hits_motor, {1: 1})

    def test_la_permanencia_reinicia_su_acreditacion(self):
        self.assertGreater(self.resultados[self.CAMBIO - 1].acreditado_ns[1], 0)
        self.assertEqual(self.resultados[self.CAMBIO].acreditado_ns[1], 0)
        maximo_posterior = max(
            r.acreditado_ns.get(1, 0) for r in self.resultados[self.CAMBIO + 1 :]
        )
        self.assertLess(maximo_posterior, 3 * SEG)
        self.assertFalse(any(r.alertas_permanencia for r in self.resultados))

    def test_la_caida_previa_no_se_arrastra_tras_el_cambio(self):
        self.assertTrue(any(r.alertas_motor for r in self.resultados[: self.CAMBIO]))
        self.assertFalse(any(r.alertas_motor for r in self.resultados[self.CAMBIO :]))


class EscenarioETimestampNoMonotonicoTest(unittest.TestCase):
    """Un fotograma retrocede 50 ms respecto al anterior."""

    MALO = 10

    @classmethod
    def setUpClass(cls):
        cls.fotogramas = adaptador.escenario_timestamp_no_monotonico()
        cls.resultados = adaptador.procesar_escenario(_runtime(), cls.fotogramas)

    def test_el_fotograma_retrocedido_no_acredita_y_reinicia(self):
        malo = self.resultados[self.MALO]
        self.assertLess(malo.event_ns, self.resultados[self.MALO - 1].event_ns)
        self.assertEqual(malo.n_contextos_motor, 0)
        self.assertEqual(malo.alertas_motor, ())
        self.assertEqual(malo.alertas_permanencia, ())
        self.assertEqual(
            malo.acreditado_ns, self.resultados[self.MALO - 1].acreditado_ns
        )

    def test_tras_el_retroceso_se_retoma_desde_la_ultima_marca_valida(self):
        acreditado_antes = self.resultados[self.MALO - 1].acreditado_ns[1]
        self.assertEqual(
            self.resultados[self.MALO + 1].acreditado_ns[1] - acreditado_antes,
            2 * DT,
        )
        self.assertEqual(self.resultados[self.MALO + 1].hits_motor, {1: 1})


class EscenarioFZonasOptInTest(unittest.TestCase):
    """Zonas S31 solo cuando el adaptador recibe la configuración explícita."""

    @classmethod
    def setUpClass(cls):
        cls.zonas = adaptador.cargar_zonas_ficticias()
        cls.fotogramas = adaptador.escenario_zonas()
        cls.con_zonas = adaptador.procesar_escenario(
            _runtime(zonas=cls.zonas), cls.fotogramas
        )
        cls.sin_zonas = adaptador.procesar_escenario(_runtime(), cls.fotogramas)

    def test_contacto_en_cama_abstiene_y_no_acredita(self):
        # Track 1 = tumbado en suelo, track 2 = tumbado en cama (orden de entrada).
        for resultado in self.con_zonas:
            self.assertEqual(resultado.acreditado_ns.get(2, 0), 0)
        self.assertGreater(self.con_zonas[-1].acreditado_ns[1], 0)
        self.assertEqual(self.con_zonas[-1].estados_permanencia[2], "UNKNOWN")
        self.assertEqual(self.con_zonas[-1].estados_permanencia[1], "FLOOR")

    def test_sin_zonas_ambos_tracks_acreditan(self):
        self.assertGreater(self.sin_zonas[-1].acreditado_ns[1], 0)
        self.assertGreater(self.sin_zonas[-1].acreditado_ns[2], 0)


class PayloadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.payload = adaptador.ejecutar_escenarios()

    def test_auditoria_con_evidencia_path_linea(self):
        self.assertTrue(self.payload["auditoria"])
        for entrada in self.payload["auditoria"]:
            self.assertTrue(entrada["evidencia"])
            self.assertTrue(
                all(
                    ".py:" in referencia or ".json:" in referencia
                    for referencia in entrada["evidencia"]
                ),
                entrada,
            )

    def test_escenarios_con_metricas_observadas(self):
        self.assertEqual(
            set(self.payload["escenarios"]),
            {
                "A_multi_persona",
                "B_desconexion",
                "C_sesion_larga",
                "D_cambio_sesion",
                "E_timestamp_no_monotonico",
                "F_zonas_opcionales",
            },
        )
        for nombre, escenario in self.payload["escenarios"].items():
            observado = escenario["observado"]
            for clave in (
                "fotogramas",
                "max_contextos_motor",
                "max_contextos_permanencia",
                "max_contextos_total",
                "acreditado_final_ns",
            ):
                self.assertIn(clave, observado, nombre)


if __name__ == "__main__":
    unittest.main()
