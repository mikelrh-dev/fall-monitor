"""S44-F1: ablación por familias de features sobre el conductor mil_max de S43.

Contrato (``odd/tasks/fall-rule-engine-s44.md`` L1 + prompt del worker F1):

* Reutiliza SOLO LECTURA ``experiments/s43/salidas/features_e66d.npz`` y el
  protocolo TAL COMO QUEDÓ EJECUTADO en S43, importando ``mil_s43.py``:
  outer G1 = folds S32 (``metadata.eventos[].fold``), inner GroupKFold(4) por
  grupo G1, early stopping por AUPRC interna, refit con épocas = mediana de las
  mejores épocas internas, umbrales SOLO con scores OOF internos (F2-máximo y
  presupuesto FP por TASA 47/259 con la política primaria «agota presupuesto»;
  30/259 y 60/259 descriptivos), cascada contra trunk20 (payload S41) con la
  abstención (evento sin ventanas) SIN vetar (convención primaria S43).
* Configs: referencia all-147 = resultados guardados de S43 mil_max (NO se
  reentrena); 7 LOFO (147 menos una familia) y 7 family-only (solo esa familia).
  La ÚNICA adaptación por subconjunto es el ancho de entrada del encoder
  (``RedMIL`` se construye con ``X.shape[1]``); imputación/escalado se ajustan
  por nivel sobre las columnas del subconjunto.
* Semilla 0, CPU 1 hilo (OMP/MKL=1, hilos torch=1). Presupuesto ≤10 min: si una
  config supera 60 s se deja de lanzar configs y el payload se marca parcial.

Solo escribe en ``experiments/s44/``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

# CPU acotada: un hilo BLAS/OpenMP antes de importar numpy/torch (contrato S44).
for _variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_variable, "1")

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT / "experiments" / "s43",):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import numpy as np  # noqa: E402
import torch  # noqa: E402

import mil_s43  # noqa: E402  (importa torch/numpy y fija rutas src/scripts/experiments)

SALIDAS_S43 = ROOT / "experiments" / "s43" / "salidas"
FEATURES_NPZ = SALIDAS_S43 / "features_e66d.npz"
PAYLOAD_S43 = SALIDAS_S43 / "mil_s43.json"
S32_PAYLOAD = ROOT / "experiments" / "s32" / "salidas" / "evaluacion_ml_s32.json"

SALIDAS_S44 = ROOT / "experiments" / "s44" / "salidas"
PAYLOAD_S44 = SALIDAS_S44 / "ablacion_s44.json"

# Familias por índice en el vector de 147 features (CONFIRMADAS contra
# metadata.nombres_caracteristicas del payload S32 y los nombres del npz S43;
# cubren 0..146 sin solape: 9+12+45+9+27+36+9 = 147).
FAMILIAS = {
    "exposicion_obs": (0, 8),
    "postura_frac_trans": (9, 20),
    "angulos": (21, 65),
    "caja": (66, 74),
    "confianza": (75, 101),
    "relativas": (102, 137),
    "cinetica": (138, 146),
}
TIPOS = ("lofo", "only")

SEMILLA = 0  # = mil_s43.SEMILLA
LIMITE_CONFIG_S = 60
LIMITE_TOTAL_S = 10 * 60
TOLERANCIA_CONTROL_AUPRC = 1e-3


# ---------------------------------------------------------------------------
# Utilidades JSON / payload
# ---------------------------------------------------------------------------

def _cargar_json(ruta: Path) -> dict:
    return json.loads(ruta.read_text(encoding="utf-8"))


def _cargar_payload_s44() -> dict:
    if PAYLOAD_S44.exists():
        return _cargar_json(PAYLOAD_S44)
    return {}


def _guardar_payload(payload: dict) -> None:
    SALIDAS_S44.mkdir(parents=True, exist_ok=True)
    PAYLOAD_S44.write_text(
        json.dumps(mil_s43._a_json(payload), ensure_ascii=False, indent=1),
        encoding="utf-8",
    )


def _entorno() -> dict:
    entorno = mil_s43._entorno()
    entorno.update(
        {
            "semilla": SEMILLA,
            "hilos_torch_declarados": int(torch.get_num_threads()),
            "cpu_only": True,
        }
    )
    return entorno


# ---------------------------------------------------------------------------
# Familias y saneamiento
# ---------------------------------------------------------------------------

def mapeo_familias(nombres: list[str]) -> dict:
    """Construye el mapeo familia -> índices/nombres y verifica cobertura exacta."""
    n = len(nombres)
    cubiertos = 0
    mapeo = {}
    for familia, (inicio, fin) in FAMILIAS.items():
        if not (0 <= inicio <= fin < n):
            raise ValueError(f"familia {familia} fuera de rango: {inicio}-{fin} de {n}")
        mapeo[familia] = {
            "rango_inclusivo": [inicio, fin],
            "n_features": fin - inicio + 1,
            "nombres": nombres[inicio: fin + 1],
        }
        cubiertos += fin - inicio + 1
    if cubiertos != n:
        raise ValueError(f"las familias cubren {cubiertos} features, se esperaban {n}")
    ordenados = sorted(
        (inicio, fin) for inicio, fin in FAMILIAS.values()
    )
    for (_, fin_previo), (inicio_siguiente, _) in zip(ordenados, ordenados[1:]):
        if inicio_siguiente != fin_previo + 1:
            raise ValueError("las familias se solapan o dejan huecos")
    return mapeo


def verificar_sanity(ds: dict, datos: dict, payload_s43: dict) -> dict:
    """Controles exigidos: forma, eventos binarios, folds S43 y abstenciones."""
    nombres = datos["nombres"]
    mapeo = mapeo_familias(nombres)
    nombres_s32 = _cargar_json(S32_PAYLOAD)["metadata"]["nombres_caracteristicas"]

    ids = ds["orden_eventos"]
    y = ds["y"]
    sin_ventanas = sorted(e for e in ids if ds["n_ventanas"][e] == 0)
    abstenciones_s43 = payload_s43["g1"]["configs"]["mil_max"]["cobertura"]["abstenciones"]

    folds_s43 = {
        str(e): int(f["fold"])
        for f in payload_s43["g1"]["folds_definicion"]
        for e in f["test"]
    }
    discrepan_fold = sorted(e for e in ids if folds_s43.get(e) != ds["fold"][e])

    return {
        "n_ventanas": int(datos["X"].shape[0]),
        "n_ventanas_esperadas": 30261,
        "forma_X": list(datos["X"].shape),
        "forma_X_esperada": [30261, 147],
        "n_eventos": len(ids),
        "n_eventos_binarios_esperados": 652,
        "n_positivos_fall": sum(1 for e in ids if y[e] == 1),
        "n_negativos_not_fallen": sum(1 for e in ids if y[e] == 0),
        "folds_presentes": sorted({ds["fold"][e] for e in ids}),
        "folds_iguales_a_s43": not discrepan_fold,
        "eventos_con_fold_distinto": discrepan_fold,
        "n_eventos_sin_ventanas": len(sin_ventanas),
        "abstenciones": sin_ventanas,
        "abstenciones_iguales_a_s43": sin_ventanas == sorted(abstenciones_s43),
        "nombres_npz_iguales_a_s32": list(nombres) == list(nombres_s32),
        "nombres_caracteristicas": len(nombres),
        "familias": mapeo,
        "familias_cubren_147": sum(f["n_features"] for f in mapeo.values()) == len(nombres),
        "denominador_auprc": (
            "eventos puntuados (con al menos una ventana); las 3 abstenciones "
            "sin ventanas se excluyen, igual que en S43"
        ),
    }


# ---------------------------------------------------------------------------
# Control: recomputa el headline de mil_max all-147 desde scores guardados
# ---------------------------------------------------------------------------

def _resumen(resultado: dict) -> dict:
    criterios = {}
    for criterio in mil_s43.CRITERIOS_EVALUACION:
        ind = resultado["independiente"][criterio]
        cas = resultado["cascada"][criterio]
        criterios[criterio] = {
            "independiente": {"tp": int(ind["tp"]), "fp": int(ind["fp"])},
            "cascada": {
                "tp": int(cas["tp"]),
                "fp": int(cas["fp"]),
                "vetados_fp": int(cas["vetados_fp"]),
                "vetados_tp": int(cas["vetados_tp"]),
            },
        }
    return {
        "auprc_outer": resultado["auprc_outer"],
        "roc_auc_outer": resultado["roc_auc_outer"],
        "n_puntuados": resultado["cobertura"]["n_puntuados"],
        "n_abstenciones": resultado["cobertura"]["n_abstenciones"],
        "criterios": criterios,
        "rho_adl": resultado["exposicion_adl"].get("spearman_rho"),
        "p_adl": resultado["exposicion_adl"].get("p_value"),
    }


def _resumen_almacenado_s43(mil_max: dict) -> dict:
    criterios = {}
    for criterio in mil_s43.CRITERIOS_EVALUACION:
        ind = mil_max["independiente"][criterio]
        cas = mil_max["cascada"][criterio]
        criterios[criterio] = {
            "independiente": {"tp": int(ind["tp"]), "fp": int(ind["fp"])},
            "cascada": {
                "tp": int(cas["tp"]),
                "fp": int(cas["fp"]),
                "vetados_fp": int(cas["vetados_fp"]),
                "vetados_tp": int(cas["vetados_tp"]),
            },
        }
    return {
        "auprc_outer": mil_max["auprc_outer"],
        "roc_auc_outer": mil_max["roc_auc_outer"],
        "n_puntuados": mil_max["cobertura"]["n_puntuados"],
        "n_abstenciones": mil_max["cobertura"]["n_abstenciones"],
        "criterios": criterios,
        "rho_adl": mil_max["exposicion_adl"].get("spearman_rho"),
        "p_adl": mil_max["exposicion_adl"].get("p_value"),
    }


def recomputar_control(ds: dict, trunk: dict, c2: dict, payload_s43: dict) -> dict:
    """Recomputa el headline de mil_max all-147 con los scores/umbrales guardados."""
    mil_max = payload_s43["g1"]["configs"]["mil_max"]
    scores_outer = mil_max["scores_outer"]
    folds = payload_s43["g1"]["folds_definicion"]
    registro = {
        "folds": [
            {
                "fold": int(f["fold"]),
                "umbrales_evaluacion": mil_max["folds"][int(f["fold"])][
                    "umbrales_evaluacion"
                ],
                "scores_test": {e: scores_outer[e] for e in f["test"]},
            }
            for f in folds
        ],
        "inner_oof": mil_max["inner_oof_scores_por_fold"],
    }
    resultado = mil_s43._evaluar_config(ds, "mil_max", registro, trunk, folds, c2)
    recomputado = _resumen(resultado)
    almacenado = _resumen_almacenado_s43(mil_max)

    discrepancias = []
    for criterio, datos_c in recomputado["criterios"].items():
        for modo in ("independiente", "cascada"):
            for campo, valor in datos_c[modo].items():
                esperado = almacenado["criterios"][criterio][modo][campo]
                if valor != esperado:
                    discrepancias.append(
                        f"{criterio}.{modo}.{campo}: recomputado {valor} != {esperado}"
                    )
    delta_auprc = abs(recomputado["auprc_outer"] - almacenado["auprc_outer"])
    delta_roc = abs(recomputado["roc_auc_outer"] - almacenado["roc_auc_outer"])
    delta_rho = abs((recomputado["rho_adl"] or 0.0) - (almacenado["rho_adl"] or 0.0))

    return {
        "recomendado_desde": (
            "scores_outer + umbrales_evaluacion + folds guardados en mil_s43.json "
            "(mil_max all-147; NO se reentrena)"
        ),
        "recomputado": recomputado,
        "almacenado_s43": almacenado,
        "deltas": {
            "auprc_abs": delta_auprc,
            "roc_auc_abs": delta_roc,
            "rho_adl_abs": delta_rho,
        },
        "discrepancias_conteos": discrepancias,
        "coincide_auprc_tol_1e-3": delta_auprc <= TOLERANCIA_CONTROL_AUPRC,
        "estado": (
            "OK"
            if delta_auprc <= TOLERANCIA_CONTROL_AUPRC and not discrepancias
            else "NO_COINCIDE"
        ),
    }


# ---------------------------------------------------------------------------
# Determinismo declarado (sin doble entrenamiento)
# ---------------------------------------------------------------------------

def verificar_determinismo_semilla(n_features: int) -> dict:
    """El init del encoder es idéntico con la misma semilla.

    No se doble-entrena (duplicaría coste): ``mil_s43._entrenar_mil`` re-siembra
    ``torch.manual_seed(0)`` antes de construir el modelo y usa
    ``np.random.default_rng(0)`` para el barajado de bolsas, y el entorno es
    1 hilo, por lo que el entrenamiento es determinista por construcción.
    """
    torch.manual_seed(SEMILLA)
    m1 = mil_s43.RedMIL(n_features, "max")
    torch.manual_seed(SEMILLA)
    m2 = mil_s43.RedMIL(n_features, "max")
    iguales = all(
        torch.equal(a, b)
        for a, b in zip(m1.state_dict().values(), m2.state_dict().values())
    )
    return {
        "encoder_init_identico_con_semilla_0": bool(iguales),
        "n_features": n_features,
        "nota": (
            "no se doble-entrena; semilla fija en init del encoder + re-siembra "
            "de torch y np.random.default_rng(0) por llamada de entrenamiento"
        ),
    }


# ---------------------------------------------------------------------------
# Configs: LOFO y family-only
# ---------------------------------------------------------------------------

def columnas_para(tipo: str, familia: str, n_features: int) -> np.ndarray:
    inicio, fin = FAMILIAS[familia]
    if tipo == "lofo":
        return np.concatenate(
            [np.arange(0, inicio), np.arange(fin + 1, n_features)]
        ).astype(np.int64)
    if tipo == "only":
        return np.arange(inicio, fin + 1).astype(np.int64)
    raise ValueError(f"tipo desconocido: {tipo!r}")


def _delta(actual, referencia):
    if actual is None or referencia is None:
        return None
    return float(actual - referencia)


def _fila_tabla(entrada: dict, control: dict) -> dict:
    resumen = entrada["resumen"]
    return {
        "config": entrada["config"],
        "tipo": entrada["tipo"],
        "familia": entrada["familia"],
        "n_features": entrada["n_features"],
        "auprc_outer": resumen["auprc_outer"],
        "delta_auprc_vs_all147": _delta(
            resumen["auprc_outer"], control["auprc_outer"]
        ),
        "fp47_indep_tp": resumen["criterios"]["fp47"]["independiente"]["tp"],
        "fp47_indep_fp": resumen["criterios"]["fp47"]["independiente"]["fp"],
        "delta_fp47_tp_vs_all147": _delta(
            resumen["criterios"]["fp47"]["independiente"]["tp"],
            control["criterios"]["fp47"]["independiente"]["tp"],
        ),
        "delta_fp47_fp_vs_all147": _delta(
            resumen["criterios"]["fp47"]["independiente"]["fp"],
            control["criterios"]["fp47"]["independiente"]["fp"],
        ),
        "f2_indep_tp": resumen["criterios"]["f2"]["independiente"]["tp"],
        "f2_indep_fp": resumen["criterios"]["f2"]["independiente"]["fp"],
        "fp47_cascada_tp": resumen["criterios"]["fp47"]["cascada"]["tp"],
        "fp47_cascada_fp": resumen["criterios"]["fp47"]["cascada"]["fp"],
        "fp47_cascada_vetados_fp": resumen["criterios"]["fp47"]["cascada"][
            "vetados_fp"
        ],
        "fp47_cascada_vetados_tp": resumen["criterios"]["fp47"]["cascada"][
            "vetados_tp"
        ],
        "f2_cascada_tp": resumen["criterios"]["f2"]["cascada"]["tp"],
        "f2_cascada_fp": resumen["criterios"]["f2"]["cascada"]["fp"],
        "rho_adl": resumen["rho_adl"],
        "delta_rho_adl_vs_all147": _delta(resumen["rho_adl"], control["rho_adl"]),
        "tiempo_s": entrada["tiempo_s"],
    }


def _tabla(configs: dict, tipo: str, control: dict) -> list:
    filas = [
        _fila_tabla(entrada, control)
        for entrada in configs.values()
        if entrada["tipo"] == tipo
    ]
    return sorted(filas, key=lambda f: (f["auprc_outer"] is None, -(f["auprc_outer"] or 0)))


def _lecturas_hipotesis(ds: dict, tabla_lofo: list, tabla_only: list, control: dict) -> dict:
    ids = ds["orden_eventos"]
    n_pos = sum(1 for e in ids if ds["y"][e] == 1)
    n_puntuados = len(ids) - sum(1 for e in ids if ds["n_ventanas"][e] == 0)
    prevalencia_652 = n_pos / len(ids)
    prevalencia_puntuados = n_pos / n_puntuados

    lofo = {f["familia"]: f for f in tabla_lofo}
    only = {f["familia"]: f for f in tabla_only}
    lecturas = {
        "prevalencia": {
            "n_positivos": n_pos,
            "n_eventos": len(ids),
            "prevalencia_652": prevalencia_652,
            "prevalencia_eventos_puntuados": prevalencia_puntuados,
            "nota": "AUPRC de un ranking aleatorio ~ prevalencia del conjunto puntuado",
        },
        "h_i_exposicion_lofo": {
            "hipotesis": (
                "retirar exposición no debe degradar AUPRC y sí reducir rho ADL"
            ),
            "delta_auprc": lofo.get("exposicion_obs", {}).get(
                "delta_auprc_vs_all147"
            ),
            "delta_rho_adl": lofo.get("exposicion_obs", {}).get(
                "delta_rho_adl_vs_all147"
            ),
            "auprc": lofo.get("exposicion_obs", {}).get("auprc_outer"),
            "rho_adl": lofo.get("exposicion_obs", {}).get("rho_adl"),
        },
        "h_ii_concentracion": {
            "hipotesis": (
                "ángulos+relativas concentran la señal: family-only de ángulos "
                "supera a family-only de exposición/confianza"
            ),
            "ranking_family_only_auprc": [
                {
                    "familia": f["familia"],
                    "auprc_outer": f["auprc_outer"],
                    "fp47_indep_tp_fp": [f["fp47_indep_tp"], f["fp47_indep_fp"]],
                    "rho_adl": f["rho_adl"],
                }
                for f in tabla_only
            ],
            "solo_angulos_auprc": only.get("angulos", {}).get("auprc_outer"),
            "solo_exposicion_auprc": only.get("exposicion_obs", {}).get(
                "auprc_outer"
            ),
            "solo_confianza_auprc": only.get("confianza", {}).get("auprc_outer"),
            "solo_relativas_auprc": only.get("relativas", {}).get("auprc_outer"),
        },
        "h_iii_confianza_control": {
            "hipotesis": "confianza por sí sola rinde cerca de prevalencia",
            "solo_confianza_auprc": only.get("confianza", {}).get("auprc_outer"),
            "prevalencia_652": prevalencia_652,
            "prevalencia_eventos_puntuados": prevalencia_puntuados,
            "delta_vs_prevalencia_puntuados": _delta(
                only.get("confianza", {}).get("auprc_outer"), prevalencia_puntuados
            ),
        },
        "control_all147": {
            "auprc_outer": control["auprc_outer"],
            "fp47_indep_tp_fp": [
                control["criterios"]["fp47"]["independiente"]["tp"],
                control["criterios"]["fp47"]["independiente"]["fp"],
            ],
            "f2_indep_tp_fp": [
                control["criterios"]["f2"]["independiente"]["tp"],
                control["criterios"]["f2"]["independiente"]["fp"],
            ],
            "rho_adl": control["rho_adl"],
        },
    }
    return lecturas


# ---------------------------------------------------------------------------
# Ejecución
# ---------------------------------------------------------------------------

def _preparar_base() -> dict:
    datos = mil_s43.cargar_features()
    ds = mil_s43.construir_dataset(datos)
    payload_s43 = _cargar_json(PAYLOAD_S43)
    trunk = mil_s43._trunk_predicciones(ds["orden_eventos"])
    c2 = mil_s43._c2_predicciones(ds["orden_eventos"])
    return {
        "datos": datos,
        "ds": ds,
        "payload_s43": payload_s43,
        "trunk": trunk,
        "c2": c2,
    }


def _metadata_payload(base: dict) -> dict:
    return {
        "experimento": "S44-F1",
        "descripcion": (
            "ablación por familias de features sobre mil_max S43: LOFO x7 y "
            "family-only x7 con las mismas particiones G1 y el mismo protocolo inner"
        ),
        "referencia": "experiments/s43/salidas/mil_s43.json (mil_max all-147, sin reentrenar)",
        "features": "experiments/s43/salidas/features_e66d.npz (solo lectura)",
        "familias": mapeo_familias(base["datos"]["nombres"]),
        "semilla": SEMILLA,
        "n_splits_externo": mil_s43.N_SPLITS_EXTERNO,
        "n_splits_interno": mil_s43.N_SPLITS_INTERNO,
        "criterios": list(mil_s43.CRITERIOS_EVALUACION),
        "criterio_objetivo": mil_s43.CRITERIO_OBJETIVO,
        "tasas_fp": mil_s43.FP_TASAS,
        "politica_fp_primaria": "presupuesto (agota presupuesto; réplica S42 ejecutada en S43)",
        "abstencion_cascada": "no veta (convención primaria S43)",
        "hiperparametros_mil": mil_s43.HIPERPARAMETROS_MIL,
        "presupuesto_s": {"limite_config": LIMITE_CONFIG_S, "limite_total": LIMITE_TOTAL_S},
        "entorno": _entorno(),
    }


def ejecutar(familias=None, tipos=None, stage="ablacion", guardar=True) -> int:
    familias = [f for f in FAMILIAS] if not familias else list(familias)
    tipos = list(TIPOS) if not tipos else list(tipos)
    desconocidas = [f for f in familias if f not in FAMILIAS]
    if desconocidas:
        raise SystemExit(f"familias desconocidas: {desconocidas}")
    base = _preparar_base()
    ds = base["ds"]
    payload_s43 = base["payload_s43"]
    payload = _cargar_payload_s44()
    payload["metadata"] = _metadata_payload(base)

    sanity = verificar_sanity(ds, base["datos"], payload_s43)
    payload["sanity"] = sanity
    print("Familias (rango inclusivo -> n features):", flush=True)
    for familia, datos_f in sanity["familias"].items():
        print(
            f"  {familia}: {datos_f['rango_inclusivo']} -> {datos_f['n_features']} "
            f"({datos_f['nombres'][0]} ... {datos_f['nombres'][-1]})",
            flush=True,
        )
    print(
        f"Saneamiento: X={sanity['forma_X']} eventos={sanity['n_eventos']} "
        f"folds_iguales_S43={sanity['folds_iguales_a_s43']} "
        f"abstenciones_iguales_S43={sanity['abstenciones_iguales_a_s43']}",
        flush=True,
    )
    if not (
        sanity["forma_X"] == sanity["forma_X_esperada"]
        and sanity["n_eventos"] == sanity["n_eventos_binarios_esperados"]
        and sanity["folds_iguales_a_s43"]
        and sanity["abstenciones_iguales_a_s43"]
        and sanity["nombres_npz_iguales_a_s32"]
    ):
        payload["estado"] = "SANITY_FALLA"
        if guardar:
            _guardar_payload(payload)
        return 2
    if stage == "sanity":
        payload["estado"] = "sanity_ok"
        if guardar:
            _guardar_payload(payload)
        return 0

    control = recomputar_control(ds, base["trunk"], base["c2"], payload_s43)
    payload["control"] = control
    print(
        f"Control all-147 recomputado: AUPRC={control['recomputado']['auprc_outer']:.6f} "
        f"(S43={control['almacenado_s43']['auprc_outer']:.6f}, "
        f"delta={control['deltas']['auprc_abs']:.2e}) estado={control['estado']}",
        flush=True,
    )
    if control["estado"] != "OK":
        payload["estado"] = "CONTROL_NO_COINCIDE"
        if guardar:
            _guardar_payload(payload)
        return 4
    if stage == "control":
        payload["estado"] = "control_ok"
        if guardar:
            _guardar_payload(payload)
        return 0

    determinismo = verificar_determinismo_semilla(ds["X"].shape[1])
    payload["determinismo"] = determinismo
    if not determinismo["encoder_init_identico_con_semilla_0"]:
        payload["estado"] = "DETERMINISMO_FALLA"
        if guardar:
            _guardar_payload(payload)
        return 5

    payload.setdefault("configs", {})
    payload["parcial"] = False
    inicio_total = time.perf_counter()
    guarda_parada = None
    pendientes = [
        (tipo, familia)
        for tipo in tipos
        for familia in familias
        if f"{tipo}__{familia}" not in payload.get("configs", {})
    ]
    for tipo, familia in pendientes:
        clave = f"{tipo}__{familia}"
        columnas = columnas_para(tipo, familia, ds["X"].shape[1])
        ds_sub = dict(ds)
        ds_sub["X"] = ds["X"][:, columnas]
        t_config = time.perf_counter()
        nivel = mil_s43.ejecutar_nivel(
            ds_sub,
            ("mil_max",),
            "g1",
            ds["fold"],
            ds["grupo"],
            hacer_prefijo=False,
            trunk=base["trunk"],
            c2=base["c2"],
        )
        tiempo_config = time.perf_counter() - t_config
        resultado = nivel["configs"]["mil_max"]
        resumen = _resumen(resultado)
        entrada = {
            "config": clave,
            "tipo": tipo,
            "familia": familia,
            "rango_familia": list(FAMILIAS[familia]),
            "n_features": int(len(columnas)),
            "columnas": columnas.tolist(),
            "resumen": resumen,
            "verificacion_folds": nivel["verificacion_folds"],
            "folds": resultado["folds"],
            "scores_outer": resultado["scores_outer"],
            "inner_oof_scores_por_fold": resultado["inner_oof_scores_por_fold"],
            "cobertura": resultado["cobertura"],
            "exposicion_adl": resultado["exposicion_adl"],
            "cascada_abstencion_como_veto": resultado[
                "cascada_abstencion_como_veto"
            ],
            "tiempo_s": tiempo_config,
        }
        payload["configs"][clave] = entrada
        control_resumen = _resumen_almacenado_s43(
            payload_s43["g1"]["configs"]["mil_max"]
        )
        payload["tabla_lofo"] = _tabla(payload["configs"], "lofo", control_resumen)
        payload["tabla_only"] = _tabla(payload["configs"], "only", control_resumen)
        payload["lecturas_hipotesis"] = _lecturas_hipotesis(
            ds, payload["tabla_lofo"], payload["tabla_only"], control_resumen
        )
        payload["tiempos"] = {
            "total_s": time.perf_counter() - inicio_total,
            "por_config_s": {
                k: v["tiempo_s"] for k, v in payload["configs"].items()
            },
        }
        print(
            f"[{clave}] AUPRC={resumen['auprc_outer']} "
            f"FP47 indep={resumen['criterios']['fp47']['independiente']} "
            f"rho={resumen['rho_adl']} tiempo={tiempo_config:.1f}s",
            flush=True,
        )
        if guardar:
            _guardar_payload(payload)
        transcurrido = time.perf_counter() - inicio_total
        if tiempo_config > LIMITE_CONFIG_S:
            guarda_parada = (
                f"config {clave} superó {LIMITE_CONFIG_S} s ({tiempo_config:.1f} s); "
                "no se lanzan más configs"
            )
        elif transcurrido > LIMITE_TOTAL_S:
            guarda_parada = (
                f"presupuesto total superado ({transcurrido:.1f} s > {LIMITE_TOTAL_S} s)"
            )
        if guarda_parada:
            payload["parcial"] = True
            payload["parada"] = guarda_parada
            payload["configs_pendientes"] = [
                f"{t}__{f}"
                for t, f in pendientes
                if f"{t}__{f}" not in payload["configs"]
            ]
            break

    payload["desviaciones"] = [
        "Una sola semilla (0), sin intervalos: los deltas son descriptivos.",
        "La referencia all-147 no se reentrena; se recomputa desde scores guardados de S43.",
        "Prefijo causal no recomputado: no forma parte de las métricas de la ablación.",
        (
            "Determinismo: se verifica el init del encoder con semilla 0; no se "
            "doble-entrena (duplicaría coste)."
        ),
        "Outer = solo descripción; ninguna familia se usa para elegir umbrales.",
    ]
    if guarda_parada:
        payload["desviaciones"].append(f"PARCIAL: {guarda_parada}")
        payload["estado"] = "parcial"
        if guardar:
            _guardar_payload(payload)
        return 6
    payload["estado"] = "completo"
    payload["tiempos"]["total_s"] = time.perf_counter() - inicio_total
    if guardar:
        _guardar_payload(payload)
    print(
        f"Ablación completa: {len(payload['configs'])} configs en "
        f"{payload['tiempos']['total_s']:.1f} s",
        flush=True,
    )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="S44-F1: ablación LOFO/family-only sobre mil_max S43"
    )
    parser.add_argument(
        "--stage",
        choices=("sanity", "control", "ablacion"),
        default="ablacion",
        help="sanity: solo controles; control: + recomputo all-147; ablacion: todo",
    )
    parser.add_argument(
        "--families",
        default=None,
        help="lista de familias separadas por comas (por defecto todas)",
    )
    parser.add_argument(
        "--tipos",
        default=None,
        help="tipos de config separados por comas: lofo,only (por defecto ambos)",
    )
    parser.add_argument(
        "--sin-guardar",
        action="store_true",
        help="solo depuración: no escribe el payload",
    )
    args = parser.parse_args(argv)
    familias = args.families.split(",") if args.families else None
    tipos = args.tipos.split(",") if args.tipos else None
    return ejecutar(familias, tipos, stage=args.stage, guardar=not args.sin_guardar)


if __name__ == "__main__":
    sys.exit(main())
