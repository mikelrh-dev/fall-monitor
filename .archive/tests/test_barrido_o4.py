"""Tests for the O4 stage-A sensitivity sweep generator (S25/T41).

Pure-generation / pure-metric tests: no cache replay, no YOLO, no GPU.
"""

import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _path in (ROOT, ROOT / "src", ROOT / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from experiments.s25_motor.barrido_o4 import (
    CONFIGURACIONES,
    DEFINICIONES_KNOBS,
    calcular_metricas,
    calcular_pareto,
    config_id_para_overlay,
)


def _overlay_unico(config):
    overlay = config["overlay"]
    secciones = list(overlay.items())
    assert len(secciones) == 1
    seccion, campos = secciones[0]
    assert len(campos) == 1
    campo, valor = next(iter(campos.items()))
    return seccion, campo, valor


class GeneracionTest(unittest.TestCase):
    def test_total_70_configuraciones_sin_ids_duplicados(self):
        self.assertEqual(len(CONFIGURACIONES), 70)
        ids = [c["config_id"] for c in CONFIGURACIONES]
        self.assertEqual(len(set(ids)), 70)

    def test_base_primera_con_overlay_vacio(self):
        base = CONFIGURACIONES[0]
        self.assertEqual(base["orden"], 0)
        self.assertEqual(base["overlay"], {})
        self.assertIsNone(base["knob"])
        self.assertIsNone(base["valor"])

    def test_ids_estables_sha256_del_overlay_canonico(self):
        for config in CONFIGURACIONES:
            canonico = json.dumps(
                config["overlay"], sort_keys=True, separators=(",", ":")
            )
            esperado = hashlib.sha256(canonico.encode("utf-8")).hexdigest()
            self.assertEqual(config["config_id"], esperado)
            self.assertEqual(
                config["config_id"], config_id_para_overlay(config["overlay"])
            )

    def test_orden_de_knobs_y_valores_exactos(self):
        knobs_en_orden = []
        for config in CONFIGURACIONES[1:]:
            seccion, campo, valor = _overlay_unico(config)
            knob = f"{seccion}.{campo}"
            if not knobs_en_orden or knobs_en_orden[-1][0] != knob:
                knobs_en_orden.append((knob, []))
            knobs_en_orden[-1][1].append(valor)
            self.assertEqual(config["knob"], knob)
            self.assertEqual(config["valor"], valor)

        esperado = [
            ("posture.lying_trunk_min_deg", [25, 30, 40, 45, 50]),
            ("posture.lying_bbox_aspect_min", [0.2, 0.3, 0.5, 0.6, 0.8]),
            ("posture.keypoint_confidence_threshold", [0.05, 0.1, 0.25, 0.35, 0.5]),
            ("tracking.min_iou", [0.1, 0.2, 0.3]),
            ("tracking.max_center_shift", [0.35, 0.75, 1.0]),
            ("tracking.max_gap_ns", [350000000, 1250000000]),
            ("tracking.minimum_body_keypoints", [3, 4]),
            ("tracking.multi_track_min_hits", [1, 3, 4]),
            ("stabilization.confirmation_ns", [62500000, 250000000, 375000000]),
            ("stabilization.max_gap_ns", [350000000, 1250000000]),
            ("fall.lying_confirmation_ns", [31000000, 125000000, 250000000, 500000000]),
            ("fall.candidate_timeout_ns", [1000000000, 2000000000, 6000000000]),
            ("fall.candidate_unknown_tolerance_ns", [0, 1250000000]),
            ("fall.candidate_recovery_tolerance_ns", [0, 300000000]),
            ("fall.pose_gap_tolerance_ns", [0, 1250000000]),
            ("fall.min_motion_window_ns", [100000000, 400000000]),
            ("fall.max_motion_window_ns", [600000000, 2000000000]),
            ("fall.min_descent_ratio", [0.05, 0.1, 0.18, 0.3]),
            ("fall.min_shoulder_speed_ratio_per_s", [0.1, 0.2, 0.5, 0.7]),
            ("fall.min_trunk_rotation_deg", [1, 15, 30]),
            ("fall.min_compression_ratio", [0.1, 0.2, 0.3]),
            ("fall.recumbent_min_descent_ratio", [0.3, 0.6]),
            ("fall.motion_activation_mode", ["paired_vertical"]),
            ("fall.require_posture_cue", [True]),
            ("fall.recumbent_activation_enabled", [False]),
        ]
        self.assertEqual(knobs_en_orden, esperado)
        self.assertEqual(
            [(d["knob"], d["valores"]) for d in DEFINICIONES_KNOBS], esperado
        )

    def test_sin_knobs_inertes_ni_inventados(self):
        knobs = {c["knob"] for c in CONFIGURACIONES if c["knob"]}
        prohibidos = {
            "tracking.association_enabled",
            "tracking.bootstrap_selection_mode",
            "tracking.bootstrap_dominance_ratio",
        }
        self.assertTrue(knobs.isdisjoint(prohibidos))
        self.assertEqual(len(knobs), 25)


class InteraccionesGeneracionTest(unittest.TestCase):
    """Stage B (S25/T41, O4): exactly the 18 two-knob overlays + base."""

    # Independent transcription of the Stage B list from the task spec,
    # in the specified generation order.
    OVERLAYS_ESPERADOS = [
        {"posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.5}},
        {"posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.6}},
        {"posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.8}},
        {"posture": {"lying_trunk_min_deg": 30, "lying_bbox_aspect_min": 0.5}},
        {"posture": {"lying_trunk_min_deg": 30, "lying_bbox_aspect_min": 0.6}},
        {"posture": {"lying_trunk_min_deg": 30, "lying_bbox_aspect_min": 0.8}},
        {
            "posture": {"lying_trunk_min_deg": 25},
            "fall": {"min_motion_window_ns": 100000000},
        },
        {
            "posture": {"lying_trunk_min_deg": 30},
            "fall": {"min_motion_window_ns": 100000000},
        },
        {
            "posture": {
                "lying_trunk_min_deg": 25,
                "keypoint_confidence_threshold": 0.05,
            }
        },
        {
            "posture": {
                "lying_trunk_min_deg": 30,
                "keypoint_confidence_threshold": 0.05,
            }
        },
        {
            "posture": {"lying_bbox_aspect_min": 0.6},
            "fall": {"min_motion_window_ns": 100000000},
        },
        {
            "posture": {"lying_bbox_aspect_min": 0.8},
            "fall": {"min_motion_window_ns": 100000000},
        },
        {
            "posture": {
                "lying_bbox_aspect_min": 0.8,
                "keypoint_confidence_threshold": 0.05,
            }
        },
        {
            "posture": {"lying_trunk_min_deg": 25},
            "fall": {"lying_confirmation_ns": 125000000},
        },
        {
            "posture": {"lying_trunk_min_deg": 30},
            "fall": {"lying_confirmation_ns": 125000000},
        },
        {
            "posture": {"lying_trunk_min_deg": 30},
            "fall": {"min_shoulder_speed_ratio_per_s": 0.1},
        },
        {
            "posture": {"lying_trunk_min_deg": 30},
            "fall": {"min_descent_ratio": 0.05},
        },
        {
            "posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.6},
            "fall": {"min_motion_window_ns": 100000000},
        },
    ]

    @staticmethod
    def _canonico(overlay):
        return json.dumps(
            overlay, sort_keys=True, separators=(",", ":"), ensure_ascii=False
        )

    def _configuraciones(self):
        from experiments.s25_motor.barrido_o4 import (
            generar_configuraciones_interacciones,
        )

        return generar_configuraciones_interacciones()

    def test_19_configuraciones_ids_unicos_base_primera(self):
        configuraciones = self._configuraciones()
        self.assertEqual(len(configuraciones), 19)
        ids = [c["config_id"] for c in configuraciones]
        self.assertEqual(len(set(ids)), 19)
        self.assertEqual(
            [c["orden"] for c in configuraciones], list(range(19))
        )
        base = configuraciones[0]
        self.assertEqual(base["overlay"], {})
        self.assertIsNone(base["knob"])
        self.assertIsNone(base["valor"])

    def test_conjunto_exacto_de_overlays_como_json_canonico(self):
        configuraciones = self._configuraciones()
        obtenido = {self._canonico(c["overlay"]) for c in configuraciones}
        esperado = {self._canonico({})} | {
            self._canonico(o) for o in self.OVERLAYS_ESPERADOS
        }
        self.assertEqual(len(self.OVERLAYS_ESPERADOS), 18)
        self.assertEqual(len(esperado), 19)
        self.assertEqual(obtenido, esperado)
        # Generation order after the base follows the specified list.
        self.assertEqual(
            [c["overlay"] for c in configuraciones[1:]],
            self.OVERLAYS_ESPERADOS,
        )

    def test_constante_overlays_interacciones_es_la_lista_especificada(self):
        from experiments.s25_motor.barrido_o4 import OVERLAYS_INTERACCIONES

        self.assertEqual(
            [self._canonico(o) for o in OVERLAYS_INTERACCIONES],
            [self._canonico(o) for o in self.OVERLAYS_ESPERADOS],
        )

    def test_ids_estables_sha256_del_overlay_canonico(self):
        for config in self._configuraciones():
            esperado = hashlib.sha256(
                self._canonico(config["overlay"]).encode("utf-8")
            ).hexdigest()
            self.assertEqual(config["config_id"], esperado)
            self.assertEqual(
                config["config_id"], config_id_para_overlay(config["overlay"])
            )

    def test_knob_y_valor_describen_todos_los_campos_del_overlay(self):
        for config in self._configuraciones()[1:]:
            campos = {
                f"{seccion}.{campo}": valor
                for seccion, valores in config["overlay"].items()
                for campo, valor in valores.items()
            }
            self.assertGreaterEqual(len(campos), 2)
            self.assertEqual(
                dict(zip(config["knob"].split("+"), config["valor"])), campos
            )


class MetricasTest(unittest.TestCase):
    def test_conteo_y_derivadas_con_mixed_excluido(self):
        etiquetas = ["fall"] * 4 + ["not_fallen"] * 3 + ["mixed"] * 2
        predicciones = [True, True, False, False, True, False, False, True, False]
        m = calcular_metricas(etiquetas, predicciones)

        self.assertEqual(
            (m["tp"], m["fp"], m["fn"], m["tn"], m["mixed"]), (2, 1, 2, 2, 2)
        )
        precision = 2 / 3
        recall = 0.5
        self.assertAlmostEqual(m["precision"], precision)
        self.assertAlmostEqual(m["recall"], recall)
        self.assertAlmostEqual(m["specificity"], 2 / 3)
        self.assertAlmostEqual(
            m["f1"], 2 * precision * recall / (precision + recall)
        )
        self.assertAlmostEqual(
            m["f2"], 5 * precision * recall / (4 * precision + recall)
        )
        self.assertAlmostEqual(
            m["f3"], 10 * precision * recall / (9 * precision + recall)
        )

    def test_divisiones_por_cero_devuelven_cero(self):
        m = calcular_metricas([], [])
        self.assertEqual(m["tp"] + m["fp"] + m["fn"] + m["tn"] + m["mixed"], 0)
        for clave in ("precision", "recall", "specificity", "f1", "f2", "f3"):
            self.assertEqual(m[clave], 0.0)

        solo_negativos_sin_alarmas = calcular_metricas(
            ["not_fallen", "not_fallen"], [False, False]
        )
        self.assertEqual(solo_negativos_sin_alarmas["precision"], 0.0)
        self.assertEqual(solo_negativos_sin_alarmas["recall"], 0.0)
        self.assertEqual(solo_negativos_sin_alarmas["specificity"], 1.0)


def _fila(config_id, fp, recall, tp=100, error=None):
    return {
        "config_id": config_id,
        "error": error,
        "metricas": None
        if error is not None
        else {"tp": tp, "fp": fp, "fn": 0, "tn": 0, "mixed": 0, "recall": recall},
    }


class ParetoTest(unittest.TestCase):
    def test_frontera_no_dominada(self):
        filas = [
            _fila("E", fp=5, recall=0.4),
            _fila("A", fp=10, recall=0.5),
            _fila("B", fp=20, recall=0.8),
            _fila("C", fp=20, recall=0.7),  # mismo FP que B, peor recall
            _fila("D", fp=30, recall=0.8),  # B lo domina: menos FP, igual recall
            _fila("F", fp=60, recall=0.9),
            _fila("X", fp=0, recall=0.0, error="boom"),  # errores excluidos
        ]
        pareto = calcular_pareto(filas, presupuestos=(30, 45, 60, 75))
        frontera_ids = [f["config_id"] for f in pareto["frontera"]]
        self.assertEqual(frontera_ids, ["E", "A", "B", "F"])

    def test_mejor_por_presupuesto_y_desempates(self):
        filas = [
            _fila("B", fp=20, recall=0.8),
            _fila("G", fp=15, recall=0.8),  # igual recall, menor FP gana
            _fila("F", fp=60, recall=0.9),
            _fila("H", fp=15, recall=0.8),  # igual recall y FP: gana config_id menor
        ]
        pareto = calcular_pareto(filas, presupuestos=(10, 30, 60))
        por_presupuesto = pareto["por_presupuesto"]

        self.assertIsNone(por_presupuesto[10])  # ninguna con FP<=10
        self.assertEqual(por_presupuesto[30]["config_id"], "G")
        self.assertEqual(por_presupuesto[60]["config_id"], "F")
        self.assertEqual(por_presupuesto[30]["fp"], 15)
        self.assertAlmostEqual(por_presupuesto[30]["recall"], 0.8)


class RefinamientoGeneracionTest(unittest.TestCase):
    """Stage C (S25/T41, O4): grid 20/25/30/35 x 0.5/0.6/0.7/0.8 plus the
    six extras, minus whatever already exists in Stage A/B by config_id."""

    OVERLAYS_GRID_ESPERADOS = [
        {"posture": {"lying_trunk_min_deg": t, "lying_bbox_aspect_min": a}}
        for t in (20, 25, 30, 35)
        for a in (0.5, 0.6, 0.7, 0.8)
    ]
    OVERLAYS_EXTRAS_ESPERADOS = [
        {
            "posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.8},
            "fall": {"min_motion_window_ns": 100000000},
        },
        {
            "posture": {"lying_trunk_min_deg": 30, "lying_bbox_aspect_min": 0.6},
            "fall": {"min_motion_window_ns": 100000000},
        },
        {
            "posture": {"lying_trunk_min_deg": 30, "lying_bbox_aspect_min": 0.8},
            "fall": {"min_motion_window_ns": 100000000},
        },
        {
            "posture": {
                "lying_trunk_min_deg": 25,
                "lying_bbox_aspect_min": 0.8,
                "keypoint_confidence_threshold": 0.05,
            }
        },
        {
            "posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.8},
            "fall": {"lying_confirmation_ns": 125000000},
        },
        {"posture": {"lying_trunk_min_deg": 20}},
    ]
    OVERLAYS_NUEVOS_ESPERADOS = [
        {"posture": {"lying_trunk_min_deg": 20, "lying_bbox_aspect_min": 0.5}},
        {"posture": {"lying_trunk_min_deg": 20, "lying_bbox_aspect_min": 0.6}},
        {"posture": {"lying_trunk_min_deg": 20, "lying_bbox_aspect_min": 0.7}},
        {"posture": {"lying_trunk_min_deg": 20, "lying_bbox_aspect_min": 0.8}},
        {"posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.7}},
        {"posture": {"lying_trunk_min_deg": 30, "lying_bbox_aspect_min": 0.7}},
        {"posture": {"lying_trunk_min_deg": 35, "lying_bbox_aspect_min": 0.5}},
        {"posture": {"lying_trunk_min_deg": 35, "lying_bbox_aspect_min": 0.6}},
        {"posture": {"lying_trunk_min_deg": 35, "lying_bbox_aspect_min": 0.7}},
        {"posture": {"lying_trunk_min_deg": 35, "lying_bbox_aspect_min": 0.8}},
    ] + OVERLAYS_EXTRAS_ESPERADOS
    OVERLAYS_DUPLICADOS_ESPERADOS = [
        {"posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.5}},
        {"posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.6}},
        {"posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.8}},
        {"posture": {"lying_trunk_min_deg": 30, "lying_bbox_aspect_min": 0.5}},
        {"posture": {"lying_trunk_min_deg": 30, "lying_bbox_aspect_min": 0.6}},
        {"posture": {"lying_trunk_min_deg": 30, "lying_bbox_aspect_min": 0.8}},
    ]

    def _candidatas(self):
        from experiments.s25_motor.barrido_o4 import (
            generar_candidatos_refinamiento,
        )

        return generar_candidatos_refinamiento()

    def test_22_candidatas_ids_unicos_y_orden_de_generacion(self):
        candidatas = self._candidatas()
        self.assertEqual(len(candidatas), 22)
        ids = [c["config_id"] for c in candidatas]
        self.assertEqual(len(set(ids)), 22)
        self.assertEqual([c["orden"] for c in candidatas], list(range(22)))
        self.assertEqual(
            [c["overlay"] for c in candidatas],
            self.OVERLAYS_GRID_ESPERADOS + self.OVERLAYS_EXTRAS_ESPERADOS,
        )

    def test_knob_y_valor_describen_todos_los_campos(self):
        for config in self._candidatas():
            campos = {
                f"{seccion}.{campo}": valor
                for seccion, valores in config["overlay"].items()
                for campo, valor in valores.items()
            }
            valores = (
                config["valor"] if isinstance(config["valor"], list) else [config["valor"]]
            )
            self.assertEqual(
                dict(zip(config["knob"].split("+"), valores)), campos
            )

    def test_dedupe_con_ids_falsos_deja_solo_las_no_existentes(self):
        from experiments.s25_motor.barrido_o4 import (
            filtrar_candidatos_refinamiento,
        )

        dup_a = {"posture": {"lying_trunk_min_deg": 25, "lying_bbox_aspect_min": 0.8}}
        dup_b1 = {"posture": {"lying_trunk_min_deg": 30, "lying_bbox_aspect_min": 0.6}}
        dup_b2 = {"posture": {"lying_trunk_min_deg": 20, "lying_bbox_aspect_min": 0.7}}
        existentes = {
            "fuente_fake_a": [config_id_para_overlay(dup_a)],
            "fuente_fake_b": [
                config_id_para_overlay(dup_b1),
                config_id_para_overlay(dup_b2),
            ],
        }
        evaluables, omitidas = filtrar_candidatos_refinamiento(
            self._candidatas(), existentes
        )

        self.assertEqual(len(evaluables), 19)
        self.assertEqual([c["orden"] for c in evaluables], list(range(19)))
        ids_evaluables = {c["config_id"] for c in evaluables}
        self.assertTrue(
            ids_evaluables.isdisjoint(
                config_id_para_overlay(o) for o in (dup_a, dup_b1, dup_b2)
            )
        )
        self.assertEqual(len(omitidas), 3)
        por_overlay = {
            json.dumps(o["overlay"], sort_keys=True): o for o in omitidas
        }
        self.assertEqual(
            por_overlay[json.dumps(dup_a, sort_keys=True)]["fuente_stage"],
            "fuente_fake_a",
        )
        self.assertEqual(
            por_overlay[json.dumps(dup_b1, sort_keys=True)]["fuente_stage"],
            "fuente_fake_b",
        )
        self.assertEqual(
            por_overlay[json.dumps(dup_b2, sort_keys=True)]["fuente_stage"],
            "fuente_fake_b",
        )
        # orden_candidato conserva la posición en la lista de 22 candidatas.
        self.assertEqual(
            {
                o["orden_candidato"]
                for o in omitidas
            },
            {
                i
                for i, c in enumerate(self._candidatas())
                if c["config_id"]
                in {
                    config_id_para_overlay(o)
                    for o in (dup_a, dup_b1, dup_b2)
                }
            },
        )

    def test_dedupe_contra_etapas_a_y_b_generadas_deja_16_nuevas(self):
        from experiments.s25_motor.barrido_o4 import (
            generar_configuraciones,
            generar_configuraciones_interacciones,
            generar_configuraciones_refinamiento,
        )

        existentes = {
            "sensibilidad": [c["config_id"] for c in generar_configuraciones()],
            "interacciones": [
                c["config_id"] for c in generar_configuraciones_interacciones()
            ],
        }
        evaluables, omitidas = generar_configuraciones_refinamiento(existentes)

        self.assertEqual(len(evaluables), 16)
        self.assertEqual(
            [c["overlay"] for c in evaluables], self.OVERLAYS_NUEVOS_ESPERADOS
        )
        self.assertEqual([c["orden"] for c in evaluables], list(range(16)))
        self.assertEqual(len(omitidas), 6)
        self.assertEqual(
            [o["overlay"] for o in omitidas], self.OVERLAYS_DUPLICADOS_ESPERADOS
        )
        self.assertTrue(
            all(o["fuente_stage"] == "interacciones" for o in omitidas)
        )


class PrediccionesTest(unittest.TestCase):
    """Per-event predictions backfill (S25/T41): union dedupe by config_id,
    recorded-metrics assertion helper, ordered prediction lists and a
    synthetic tiny replay of the primary any-frame criterion."""

    @staticmethod
    def _fila(overlay, tp=1, fp=2, fn=3, tn=4):
        from experiments.s25_motor.barrido_o4 import config_id_para_overlay

        return {
            "config_id": config_id_para_overlay(overlay),
            "knob": None,
            "valor": None,
            "overlay": overlay,
            "metricas": {
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "mixed": 0,
                "precision": 0.0,
                "recall": 0.0,
                "specificity": 0.0,
                "f1": 0.0,
                "f2": 0.0,
                "f3": 0.0,
            },
        }

    def test_union_dedupe_conserva_la_primera_fuente(self):
        from experiments.s25_motor.barrido_o4 import (
            construir_union_configuraciones,
        )

        base = {}
        trunk25 = {"posture": {"lying_trunk_min_deg": 25}}
        aspect08 = {"posture": {"lying_bbox_aspect_min": 0.8}}
        trunk20 = {"posture": {"lying_trunk_min_deg": 20}}
        payload_a = {
            "stage": "stage_a_fake",
            "resultados": [self._fila(base), self._fila(trunk25)],
        }
        payload_b = {
            "stage": "stage_b_fake",
            "resultados": [self._fila(base), self._fila(aspect08)],
        }
        payload_c = {
            "stage": "stage_c_fake",
            "resultados": [self._fila(trunk20)],
        }

        configuraciones, fuente_por_config = construir_union_configuraciones(
            [payload_a, payload_b, payload_c]
        )

        self.assertEqual(len(configuraciones), 4)
        self.assertEqual(
            [c["orden"] for c in configuraciones], list(range(4))
        )
        self.assertEqual(len(fuente_por_config), 4)
        self.assertEqual(
            fuente_por_config[config_id_para_overlay(base)]["stage"],
            "stage_a_fake",
        )
        self.assertEqual(
            fuente_por_config[config_id_para_overlay(trunk20)]["stage"],
            "stage_c_fake",
        )
        self.assertEqual(
            fuente_por_config[config_id_para_overlay(aspect08)]["overlay"],
            aspect08,
        )
        self.assertEqual(
            fuente_por_config[config_id_para_overlay(base)]["metricas"]["fp"], 2
        )

    def test_verificar_metricas_ok_y_fallo_lista(self):
        from experiments.s25_motor.barrido_o4 import (
            verificar_metricas_registradas,
        )

        fuente = {
            "id1": {
                "stage": "stage_a_fake",
                "overlay": {},
                "metricas": {"tp": 1, "fp": 2, "fn": 3, "tn": 4},
            }
        }
        # Coinciden: no debe lanzar.
        verificar_metricas_registradas(
            fuente, {"id1": {"tp": 1, "fp": 2, "fn": 3, "tn": 4}}
        )
        with self.assertRaises(ValueError) as contexto:
            verificar_metricas_registradas(
                fuente, {"id1": {"tp": 1, "fp": 9, "fn": 3, "tn": 4}}
            )
        mensaje = str(contexto.exception)
        self.assertIn("id1", mensaje)
        self.assertIn("fp", mensaje)

    def test_lista_de_predicciones_en_orden_de_eventos(self):
        from experiments.s25_motor.barrido_o4 import predicciones_en_orden

        self.assertEqual(
            predicciones_en_orden(
                {"ev2": False, "ev1": True}, ["ev1", "ev2"]
            ),
            [True, False],
        )
        with self.assertRaises(KeyError):
            predicciones_en_orden({"ev1": True}, ["ev1", "ev2"])

    def test_replay_sintetico_criterio_primario_any_frame(self):
        from types import SimpleNamespace

        from experiments.s25_motor.barrido_o4 import _predecir_evento

        class MotorFalso:
            def __init__(self, instantes_con_evento):
                self.instantes = set(instantes_con_evento)
                self.llamadas = []

            def update(self, detecciones, event_ns=None, session_id=None):
                self.llamadas.append((event_ns, session_id, detecciones))
                evento = object() if event_ns in self.instantes else None
                return SimpleNamespace(fall=SimpleNamespace(event=evento))

        frames = [
            {"timestamp_ns": 10, "detections": []},
            {"timestamp_ns": 20, "detections": []},
            {"timestamp_ns": 30, "detections": []},
        ]
        self.assertTrue(_predecir_evento(MotorFalso({20}), "ev1", frames))
        self.assertFalse(_predecir_evento(MotorFalso(set()), "ev2", frames))

        motor = MotorFalso({10})
        self.assertTrue(_predecir_evento(motor, "ev3", frames))
        self.assertEqual(len(motor.llamadas), 1)  # para en el primer evento
        self.assertEqual(motor.llamadas[0][1], "ev3")


if __name__ == "__main__":
    unittest.main()
