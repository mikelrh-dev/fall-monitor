"""S43-F1: MIL real por bolsa/evento y agregación robusta sobre ventanas causales.

Contrato (``odd/tasks/fall-rule-engine-s43.md`` L1 + prompt del worker F1):

* Features de ventana (147) regeneradas desde la caché DEFINITIVA e66d de
  train, solo lectura, reutilizando ``experiments/temporal_classifier``.
* Outer G1 = folds de S32 (``metadata.eventos[].fold``); inner
  GroupKFold(4) por grupo G1 dentro de cada outer-train. Imputación/escalado
  ajustados SOLO en la parte de train de cada nivel (nunca global).
* 5 poolings MIL (max/mean/topk3/lse/attention con compuerta) + baseline LR
  por ventana heredado de S32 (mediana + StandardScaler + LR balanceada,
  agregación max por evento).
* Umbrales SOLO con scores OOF internos del outer-train: (a) max-F2,
  (b) presupuesto FP por TASA (47/259 objetivo; 30/259 y 60/259
  descriptivos). Outer = evaluación descriptiva.
* Prefijo causal online para mil_max y mil_attention (atención
  renormalizada sobre el prefijo), con aserción de invariancia.
* G2 condicional: solo si el entrenamiento G1 total < 15 min.

Solo escribe en ``experiments/s43/``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path

# CPU acotada: un hilo BLAS/OpenMP antes de importar numpy/torch.
for _variable in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ.setdefault(_variable, "1")

ROOT = Path(__file__).resolve().parents[2]
for _candidate in (ROOT / "src", ROOT / "scripts", ROOT / "experiments"):
    if str(_candidate) not in sys.path:
        sys.path.insert(0, str(_candidate))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.metrics import average_precision_score, roc_auc_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

torch.set_num_threads(1)
torch.manual_seed(0)

from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from evaluar_reglas_cacheadas import (  # noqa: E402
    _detection_from_record,
    _read_event_cache,
)
from motor_prueba import CONFIG_PATH as VISOR_CONFIG_PATH  # noqa: E402
from motor_prueba import crear_motor_prueba  # noqa: E402
from temporal_classifier.caracteristicas import (  # noqa: E402
    ObservacionPose,
    extraer_caracteristicas_track,
)
from temporal_classifier.clasificadores import (  # noqa: E402
    crear_modelo,
    metricas_evento,
)
from temporal_classifier.ventanas import generar_ventanas  # noqa: E402


# ---------------------------------------------------------------------------
# Constantes del protocolo
# ---------------------------------------------------------------------------

CACHE_ID_E66D = "e66d211ffbc21b3d574c2a3822b96aefa39889968385ca29baff23b27e9a1213"
CACHE_ID_B2C1 = "b2c1b714c9664fb466d63c0454589ae4d30a14e0470eca5e36310f883724eb96"
CACHE_ROOT = ROOT / "artifacts" / "prediction_cache"
SPLIT = "train"

SALIDAS = ROOT / "experiments" / "s43" / "salidas"
FEATURES_NPZ = SALIDAS / "features_e66d.npz"
PAYLOAD_JSON = SALIDAS / "mil_s43.json"
S32_PAYLOAD = ROOT / "experiments" / "s32" / "salidas" / "evaluacion_ml_s32.json"
S41_PAYLOAD = ROOT / "experiments" / "s41" / "salidas" / "replay_resumenes_s41.json"

DURACIONES_S = (2.0, 4.0, 8.0)
PASO_S = 1.0
MIN_OBS = 3
N_SPLITS_EXTERNO = 5
N_SPLITS_INTERNO = 4
SEMILLA = 0
VENTANAS_ESPERADAS_E66D = 30261
LIMITE_BENCHMARK_S = 10 * 60
LIMITE_G2_S = 15 * 60

CONFIGS = (
    "mil_max",
    "mil_mean",
    "mil_topk3",
    "mil_lse",
    "mil_attention",
    "baseline_lr_window",
)
CONFIGS_MIL = CONFIGS[:5]
CONFIGS_PREFIJO = ("mil_max", "mil_attention")
POOLING_POR_CONFIG = {
    "mil_max": "max",
    "mil_mean": "mean",
    "mil_topk3": "topk3",
    "mil_lse": "lse",
    "mil_attention": "attention",
}

CRITERIOS = ("f2", "fp47", "fp30", "fp60")
CRITERIOS_EVALUACION = CRITERIOS + ("fp47_literal",)
CRITERIO_OBJETIVO = "fp47"
FP_TASAS = {"fp47": 47 / 259, "fp30": 30 / 259, "fp60": 60 / 259}

HIPERPARAMETROS_MIL = {
    "encoder": "Linear(147->32) + ReLU + Dropout(0.3) + cabeza de instancia Linear(32->1)",
    "poolings": ["max", "mean", "topk3 (media de los 3 mayores)", "lse (tau=1.0)", "attention (compuerta Ilse)"],
    "attention": "A = softmax(w^T (tanh(V h) * sigmoid(U h))), bolsa = sum A h -> Linear(32->1)",
    "perdida": "BCEWithLogits por EVENTO (bolsa), pos_weight = n_neg/n_pos del train del fold, peso por bolsa 1",
    "optimizador": "Adam lr=1e-3, weight_decay=1e-4",
    "batch_bolsas": 32,
    "max_epocas": 30,
    "early_stopping": "AUPRC de validación interna (GroupKFold(4) por G1), paciencia 5, se conserva la mejor época",
    "refit_outer": "épocas = mediana de las mejores épocas internas (redondeada)",
    "semilla": SEMILLA,
    "bolsas_sin_ventanas": "excluidas de entrenamiento y de la AUPRC interna (no pueden contribuir); contadas",
}


# ---------------------------------------------------------------------------
# Utilidades JSON
# ---------------------------------------------------------------------------

def _a_json(obj, decimales=None):
    """Convierte tipos numpy a JSON; redondea floats solo si se pide."""
    if isinstance(obj, dict):
        return {str(k): _a_json(v, decimales) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_a_json(v, decimales) for v in obj]
    if isinstance(obj, (np.floating, float)):
        valor = float(obj)
        if not math.isfinite(valor):
            return None
        return round(valor, decimales) if decimales is not None else valor
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.ndarray):
        return _a_json(obj.tolist(), decimales)
    return obj


def _cargar_payload() -> dict:
    if PAYLOAD_JSON.exists():
        return json.loads(PAYLOAD_JSON.read_text(encoding="utf-8"))
    return {}


def _guardar_payload(payload: dict) -> None:
    SALIDAS.mkdir(parents=True, exist_ok=True)
    PAYLOAD_JSON.write_text(
        json.dumps(_a_json(payload), ensure_ascii=False, indent=1),
        encoding="utf-8",
    )


def _entorno() -> dict:
    return {
        "python": platform.python_version(),
        "plataforma": platform.platform(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "scipy": __import__("scipy").__version__,
        "sklearn": __import__("sklearn").__version__,
        "threads_torch": int(torch.get_num_threads()),
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "mkl_num_threads": os.environ.get("MKL_NUM_THREADS"),
        "cuda_disponible": bool(torch.cuda.is_available()),
    }


# ---------------------------------------------------------------------------
# Etapa benchmark: regenerar ventanas + features desde e66d (solo lectura)
# ---------------------------------------------------------------------------

def _observaciones_por_track(header, frames):
    """Replica el patrón de S32/trazar_evento: motor C2 -> ObservacionPose."""
    event_id = str(header["event_id"])
    motor = crear_motor_prueba()
    observaciones = defaultdict(list)
    for frame in frames:
        timestamp_ns = int(frame["timestamp_ns"])
        detecciones = tuple(
            _detection_from_record(registro)
            for registro in (frame.get("detections") or [])
        )
        actualizacion = motor.update(
            detecciones, event_ns=timestamp_ns, session_id=event_id
        )
        for track in actualizacion.tracks:
            observaciones[track.track_id].append(
                ObservacionPose(
                    event_ns=timestamp_ns,
                    detection=track.detection,
                    continuo=track.continuous,
                    hits=track.hits,
                )
            )
    return observaciones


def _metadatos_s32() -> dict:
    payload = json.loads(S32_PAYLOAD.read_text(encoding="utf-8"))
    return payload["metadata"]["eventos"]


def extraer_features_e66d(*, progreso=True, limite_s=None):
    """Genera ventanas y features de la caché e66d de train (solo lectura).

    Devuelve un dict con matrices por ventana, metadatos por evento y tiempos.
    Si se supera ``limite_s`` se corta y se marca ``parcial`` (puerta benchmark).
    """
    ajustes = load_shadow_rule_settings(VISOR_CONFIG_PATH)
    archivos = sorted((CACHE_ROOT / CACHE_ID_E66D / SPLIT).rglob("*.jsonl"))
    metadatos_s32 = _metadatos_s32()

    nombres = None
    matrices = []
    ventana_evento = []
    ventana_fin_ns = []
    ventana_track = []
    ventana_duracion = []
    eventos = {}
    ids_cache = []
    n_mixed = 0
    inicio = time.perf_counter()
    parcial = False

    for posicion, ruta in enumerate(archivos):
        if limite_s is not None and time.perf_counter() - inicio > limite_s:
            parcial = True
            print(
                f"  puerta benchmark: límite {limite_s:.0f} s superado tras "
                f"{posicion}/{len(archivos)} eventos; se corta y se reporta parcial",
                flush=True,
            )
            break
        header, frames = _read_event_cache(ruta, cache_id=CACHE_ID_E66D, split=SPLIT)
        event_id = str(header["event_id"])
        ids_cache.append(event_id)
        etiqueta = str(header.get("label") or "")
        if etiqueta not in ("fall", "not_fallen"):
            n_mixed += 1
            continue
        meta32 = metadatos_s32.get(event_id, {})
        evento = {
            "event_id": event_id,
            "label": etiqueta,
            "subject": str(header.get("subject") or ""),
            "group": str(header.get("group") or ""),
            "dataset": str(header.get("dataset") or "unknown"),
            "g2": str(meta32.get("g2") or ""),
            "fold": int(meta32["fold"]) if "fold" in meta32 else -1,
        }
        eventos[event_id] = evento
        observaciones = _observaciones_por_track(header, frames)
        ventanas = generar_ventanas(
            observaciones,
            evento=evento,
            duraciones_s=DURACIONES_S,
            paso_s=PASO_S,
            min_obs=MIN_OBS,
            excluir_mixed=True,
        )
        ordenadas = {
            track_id: sorted(historial, key=lambda o: o.event_ns)
            for track_id, historial in observaciones.items()
        }
        for ventana in ventanas:
            subconjunto = [ordenadas[ventana.track_id][i] for i in ventana.indices]
            caracteristicas = extraer_caracteristicas_track(
                subconjunto, ajustes_postura=ajustes.posture
            )
            if nombres is None:
                nombres = list(caracteristicas)
            elif set(caracteristicas) != set(nombres):
                raise ValueError(
                    f"esquema de características inconsistente en {event_id}"
                )
            matrices.append(
                np.array([caracteristicas[n] for n in nombres], dtype=np.float64)
            )
            ventana_evento.append(event_id)
            ventana_fin_ns.append(int(ventana.fin_ns))
            ventana_track.append(int(ventana.track_id))
            ventana_duracion.append(float(ventana.duracion_solicitada_s))
        if progreso and (posicion + 1) % 100 == 0:
            transcurrido = time.perf_counter() - inicio
            print(
                f"  extracción e66d: {posicion + 1}/{len(archivos)} eventos "
                f"({len(matrices)} ventanas, {transcurrido:.1f} s)",
                flush=True,
            )

    X = np.vstack(matrices) if matrices else np.empty((0, len(nombres or [])))
    X[~np.isfinite(X)] = np.nan
    tiempo_s = time.perf_counter() - inicio
    orden_eventos = sorted(eventos)
    indice_evento = {e: i for i, e in enumerate(orden_eventos)}
    ventana_indice_evento = np.array(
        [indice_evento[e] for e in ventana_evento], dtype=np.int32
    )
    duraciones = np.array(ventana_duracion, dtype=np.float64)
    clase_duracion = np.array(
        [DURACIONES_S.index(d) if d in DURACIONES_S else -1 for d in duraciones],
        dtype=np.int8,
    )
    return {
        "X": X,
        "nombres": nombres or [],
        "ventana_evento": ventana_indice_evento,
        "ventana_fin_ns": np.array(ventana_fin_ns, dtype=np.int64),
        "ventana_track": np.array(ventana_track, dtype=np.int32),
        "ventana_duracion_s": duraciones.astype(np.float32),
        "ventana_duracion_clase": clase_duracion,
        "eventos": eventos,
        "orden_eventos": orden_eventos,
        "ids_cache": ids_cache,
        "n_eventos_leidos": len(archivos),
        "n_eventos_binarios": len(eventos),
        "n_eventos_mixed": n_mixed,
        "parcial": parcial,
        "tiempo_s": tiempo_s,
    }


def guardar_features(datos: dict) -> None:
    SALIDAS.mkdir(parents=True, exist_ok=True)
    eventos = datos["eventos"]
    orden = datos["orden_eventos"]
    np.savez_compressed(
        FEATURES_NPZ,
        X=datos["X"].astype(np.float32),
        nombres=np.array(datos["nombres"], dtype=np.str_),
        ventana_evento=datos["ventana_evento"],
        ventana_fin_ns=datos["ventana_fin_ns"],
        ventana_track=datos["ventana_track"],
        ventana_duracion_s=datos["ventana_duracion_s"],
        ventana_duracion_clase=datos["ventana_duracion_clase"],
        eventos=np.array(orden, dtype=np.str_),
        evento_label=np.array([eventos[e]["label"] for e in orden], dtype=np.str_),
        evento_group=np.array([eventos[e]["group"] for e in orden], dtype=np.str_),
        evento_g2=np.array([eventos[e]["g2"] for e in orden], dtype=np.str_),
        evento_dataset=np.array([eventos[e]["dataset"] for e in orden], dtype=np.str_),
        evento_fold=np.array([eventos[e]["fold"] for e in orden], dtype=np.int16),
        n_eventos_leidos=np.int64(datos["n_eventos_leidos"]),
        n_eventos_mixed=np.int64(datos["n_eventos_mixed"]),
        tiempo_s=np.float64(datos["tiempo_s"]),
    )


def cargar_features() -> dict:
    if not FEATURES_NPZ.exists():
        raise FileNotFoundError(
            f"falta {FEATURES_NPZ}; ejecuta antes --stage benchmark"
        )
    with np.load(FEATURES_NPZ) as npz:
        orden = [str(e) for e in npz["eventos"]]
        eventos = {
            e: {
                "label": str(npz["evento_label"][i]),
                "group": str(npz["evento_group"][i]),
                "g2": str(npz["evento_g2"][i]),
                "dataset": str(npz["evento_dataset"][i]),
                "fold": int(npz["evento_fold"][i]),
            }
            for i, e in enumerate(orden)
        }
        return {
            "X": npz["X"].astype(np.float64),
            "nombres": [str(n) for n in npz["nombres"]],
            "ventana_evento": npz["ventana_evento"].astype(np.int64),
            "ventana_fin_ns": npz["ventana_fin_ns"].astype(np.int64),
            "ventana_track": npz["ventana_track"].astype(np.int64),
            "ventana_duracion_s": npz["ventana_duracion_s"].astype(np.float64),
            "ventana_duracion_clase": npz["ventana_duracion_clase"].astype(np.int64),
            "eventos": eventos,
            "orden_eventos": orden,
            "n_eventos_leidos": int(npz["n_eventos_leidos"]),
            "n_eventos_mixed": int(npz["n_eventos_mixed"]),
            "tiempo_s": float(npz["tiempo_s"]),
        }


def verificar_benchmark(datos: dict) -> dict:
    """Controles del benchmark: cobertura, eventos sin ventana, monotonía."""
    eventos = datos["eventos"]
    orden = datos["orden_eventos"]
    ventana_evento = datos["ventana_evento"]
    fin_ns = datos["ventana_fin_ns"]
    track = datos["ventana_track"]
    duraciones = datos["ventana_duracion_s"]

    ids_s32 = set(_metadatos_s32())
    conjunto = set(orden)
    por_duracion = Counter(duraciones.tolist())
    ventanas_por_evento = Counter(orden[int(i)] for i in ventana_evento)
    sin_ventanas = sorted(e for e in orden if ventanas_por_evento[e] == 0)

    monotono = True
    eventos_no_monotonos = []
    for evento in orden:
        filas = np.nonzero(ventana_evento == orden.index(evento))[0]
        if len(filas) == 0:
            continue
        orden_local = np.lexsort((track[filas], fin_ns[filas]))
        serie = fin_ns[filas][orden_local]
        if np.any(np.diff(serie) < 0):
            monotono = False
            eventos_no_monotonos.append(evento)

    return {
        "n_eventos_leidos": datos["n_eventos_leidos"],
        "n_eventos_binarios": datos["n_eventos_binarios"],
        "n_eventos_mixed": datos["n_eventos_mixed"],
        "n_ventanas": int(datos["X"].shape[0]),
        "n_ventanas_esperadas_e66d": VENTANAS_ESPERADAS_E66D,
        "total_coincide_con_esperado": int(datos["X"].shape[0]) == VENTANAS_ESPERADAS_E66D,
        "n_caracteristicas": int(datos["X"].shape[1]),
        "ventanas_por_duracion": {f"{d:g}s": int(por_duracion.get(d, 0)) for d in DURACIONES_S},
        "eventos_sin_ventanas": sin_ventanas,
        "n_eventos_sin_ventanas": len(sin_ventanas),
        "cobertura_652_eventos_s32": ids_s32 == conjunto,
        "eventos_s32_ausentes": sorted(ids_s32 - conjunto),
        "eventos_extra": sorted(conjunto - ids_s32),
        "timestamps_monotonos_por_evento": monotono,
        "eventos_no_monotonos": eventos_no_monotonos,
        "fold_asignado_todos": all(eventos[e]["fold"] >= 0 for e in orden),
        "folds_presentes": sorted({eventos[e]["fold"] for e in orden}),
        "nota_b2c1": (
            "b2c1 (provisional, usada por S32) tenía 29802 ventanas y otros "
            "eventos sin ventana; S43 usa solo e66d"
        ),
    }


def ejecutar_benchmark() -> int:
    print("== S43-F1 benchmark: regenerar ventanas+features desde e66d ==", flush=True)
    datos = extraer_features_e66d(progreso=True, limite_s=LIMITE_BENCHMARK_S)
    checks = verificar_benchmark(datos)
    guardar_features(datos)
    payload = _cargar_payload()
    payload["metadata"] = {
        "experimento": "S43-F1",
        "descripcion": "MIL real (pérdida por bolsa) y agregación robusta en ventanas causales",
        "cache_id": CACHE_ID_E66D,
        "cache_split": SPLIT,
        "cache_id_b2c1_descartada": CACHE_ID_B2C1,
        "duraciones_s": list(DURACIONES_S),
        "paso_s": PASO_S,
        "min_obs": MIN_OBS,
        "n_splits_externo": N_SPLITS_EXTERNO,
        "n_splits_interno": N_SPLITS_INTERNO,
        "semilla": SEMILLA,
        "entorno": _entorno(),
    }
    payload["benchmark"] = {
        "tiempo_extraccion_s": datos["tiempo_s"],
        "parcial": datos["parcial"],
        "limite_s": LIMITE_BENCHMARK_S,
        "puerta_10min_superada": datos["tiempo_s"] > LIMITE_BENCHMARK_S or datos["parcial"],
        "estadisticas": checks,
    }
    _guardar_payload(payload)
    print(json.dumps(_a_json(payload["benchmark"]), ensure_ascii=False, indent=1), flush=True)
    if datos["parcial"] or datos["tiempo_s"] > LIMITE_BENCHMARK_S:
        print("BENCHMARK BLOQUEADO: generación > 10 min; no se entrena", flush=True)
        return 3
    return 0


# ---------------------------------------------------------------------------
# Dataset por evento / bolsas
# ---------------------------------------------------------------------------

def construir_dataset(datos: dict) -> dict:
    eventos = datos["eventos"]
    orden = sorted(eventos)
    ventana_evento = datos["ventana_evento"]
    fin_ns = datos["ventana_fin_ns"]
    track = datos["ventana_track"]

    bolsas: dict[str, np.ndarray] = {}
    for indice, evento_idx in enumerate(ventana_evento):
        bolsas.setdefault(orden[int(evento_idx)], []).append(indice)
    for evento in orden:
        filas = np.array(bolsas.get(evento, []), dtype=np.int64)
        if len(filas):
            orden_local = np.lexsort((track[filas], fin_ns[filas]))
            filas = filas[orden_local]
        bolsas[evento] = filas

    return {
        "X": datos["X"],
        "nombres": datos["nombres"],
        "eventos": eventos,
        "orden_eventos": orden,
        "bags": bolsas,
        "n_ventanas": {e: int(len(bolsas[e])) for e in orden},
        "ventana_fin_ns": datos["ventana_fin_ns"],
        "ventana_track": datos["ventana_track"],
        "ventana_duracion_s": datos["ventana_duracion_s"],
        "y": {e: 1 if eventos[e]["label"] == "fall" else 0 for e in orden},
        "grupo": {e: eventos[e]["group"] for e in orden},
        "g2": {e: eventos[e]["g2"] for e in orden},
        "fold": {e: eventos[e]["fold"] for e in orden},
        "dataset": {e: eventos[e]["dataset"] for e in orden},
    }


# ---------------------------------------------------------------------------
# Preprocesado por nivel (mediana + estandarización SOLO con train)
# ---------------------------------------------------------------------------

def _ajustar_preproceso(X_ventanas: np.ndarray) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        mediana = np.nanmedian(X_ventanas, axis=0)
    mediana = np.where(np.isfinite(mediana), mediana, 0.0)
    relleno = np.where(np.isfinite(X_ventanas), X_ventanas, mediana)
    media = relleno.mean(axis=0)
    desviacion = relleno.std(axis=0)
    desviacion = np.where(desviacion > 0, desviacion, 1.0)
    return {"mediana": mediana, "media": media, "desviacion": desviacion}


def _aplicar_preproceso(X: np.ndarray, ajuste: dict) -> np.ndarray:
    relleno = np.where(np.isfinite(X), X, ajuste["mediana"])
    return (relleno - ajuste["media"]) / ajuste["desviacion"]


# ---------------------------------------------------------------------------
# Red MIL (torch)
# ---------------------------------------------------------------------------

def _max_segmento(valores, segmento, n_bolsas):
    salida = torch.full((n_bolsas,), -torch.inf, dtype=valores.dtype)
    return salida.scatter_reduce(0, segmento, valores, reduce="amax", include_self=True)


def _suma_segmento(valores, segmento, n_bolsas):
    if valores.dim() == 1:
        salida = torch.zeros(n_bolsas, dtype=valores.dtype)
        return salida.scatter_add_(0, segmento, valores)
    salida = torch.zeros((n_bolsas, valores.shape[1]), dtype=valores.dtype)
    indice = segmento.unsqueeze(1).expand_as(valores)
    return salida.scatter_add_(0, indice, valores)


def _cuentas_segmento(segmento, n_bolsas):
    return torch.bincount(segmento, minlength=n_bolsas).to(torch.float32)


class RedMIL(torch.nn.Module):
    """Encoder de instancia compartido + pooling de bolsa (MIL)."""

    def __init__(self, n_caracteristicas, pooling, *, hidden=32, dropout=0.3, tau=1.0):
        super().__init__()
        self.pooling = pooling
        self.tau = tau
        self.encoder = torch.nn.Sequential(
            torch.nn.Linear(n_caracteristicas, hidden),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
        )
        self.cabeza_instancia = torch.nn.Linear(hidden, 1)
        if pooling == "attention":
            self.atencion_v = torch.nn.Linear(hidden, hidden)
            self.atencion_u = torch.nn.Linear(hidden, hidden)
            self.atencion_w = torch.nn.Linear(hidden, 1)
            self.cabeza_bolsa = torch.nn.Linear(hidden, 1)

    def forward(self, x, segmento, cuentas):
        n_bolsas = cuentas.numel()
        h = self.encoder(x)
        if self.pooling == "attention":
            a = self.atencion_w(
                torch.tanh(self.atencion_v(h)) * torch.sigmoid(self.atencion_u(h))
            ).squeeze(-1)
            maximo = _max_segmento(a, segmento, n_bolsas)
            exponencial = torch.exp(a - maximo[segmento])
            denominador = _suma_segmento(exponencial, segmento, n_bolsas)
            pesos = exponencial / denominador[segmento]
            z = _suma_segmento(pesos.unsqueeze(-1) * h, segmento, n_bolsas)
            return self.cabeza_bolsa(z).squeeze(-1)
        logits = self.cabeza_instancia(h).squeeze(-1)
        if self.pooling == "max":
            return _max_segmento(logits, segmento, n_bolsas)
        if self.pooling == "mean":
            return _suma_segmento(logits, segmento, n_bolsas) / cuentas
        if self.pooling == "lse":
            maximo = _max_segmento(logits, segmento, n_bolsas)
            suma = _suma_segmento(
                torch.exp((logits - maximo[segmento]) / self.tau), segmento, n_bolsas
            )
            return self.tau * (maximo / self.tau + torch.log(suma / cuentas))
        if self.pooling == "topk3":
            partes = torch.split(logits, cuentas.tolist())
            valores = [
                p.topk(min(3, p.numel())).values.mean() for p in partes
            ]
            return torch.stack(valores)
        raise ValueError(f"pooling desconocido: {self.pooling!r}")


# ---------------------------------------------------------------------------
# Empaquetado de bolsas y entrenamiento
# ---------------------------------------------------------------------------

def _empaquetar(X, bags, ids, ajuste):
    filas = []
    cuentas = []
    ids_validos = []
    for evento in ids:
        indices = bags[evento]
        if len(indices) == 0:
            continue
        filas.append(indices)
        cuentas.append(len(indices))
        ids_validos.append(evento)
    if not filas:
        return None
    filas = np.concatenate(filas)
    Xz = _aplicar_preproceso(X[filas], ajuste).astype(np.float32)
    cuentas_t = torch.tensor(cuentas, dtype=torch.long)
    return {
        "X": torch.from_numpy(Xz),
        "cuentas": cuentas_t,
        "segmento": torch.repeat_interleave(torch.arange(len(cuentas)), cuentas_t),
        "ids": ids_validos,
        "offsets": np.concatenate([[0], np.cumsum(cuentas)]),
    }


def _subpaquete(paquete, indices):
    offsets = paquete["offsets"]
    filas = [paquete["X"][offsets[j]: offsets[j + 1]] for j in indices]
    cuentas = [int(paquete["cuentas"][j]) for j in indices]
    cuentas_t = torch.tensor(cuentas, dtype=torch.long)
    return {
        "X": torch.cat(filas),
        "cuentas": cuentas_t,
        "segmento": torch.repeat_interleave(torch.arange(len(cuentas)), cuentas_t),
    }


def _puntuar_mil(modelo, paquete):
    modelo.eval()
    with torch.no_grad():
        return modelo(paquete["X"], paquete["segmento"], paquete["cuentas"]).numpy()


def _auprc_validacion(modelo, paquete_val, y):
    if paquete_val is None or len(paquete_val["ids"]) == 0:
        return 0.5, {}
    scores = _puntuar_mil(modelo, paquete_val)
    etiquetas = [y[e] for e in paquete_val["ids"]]
    if len(set(etiquetas)) < 2:
        return 0.5, {e: float(s) for e, s in zip(paquete_val["ids"], scores)}
    return float(average_precision_score(etiquetas, scores)), {
        e: float(s) for e, s in zip(paquete_val["ids"], scores)
    }


def _entrenar_mil(
    X,
    bags,
    ids_train,
    y,
    *,
    pooling,
    ids_val=None,
    max_epocas=30,
    paciencia=5,
    lote=32,
    semilla=SEMILLA,
    epocas_fijas=None,
):
    """Entrena una red MIL por bolsa; early stopping si hay validación."""
    ids_train_bolsa = [e for e in ids_train if len(bags[e])]
    filas_train = np.concatenate([bags[e] for e in ids_train_bolsa])
    ajuste = _ajustar_preproceso(X[filas_train])
    paquete_train = _empaquetar(X, bags, ids_train_bolsa, ajuste)
    paquete_val = _empaquetar(X, bags, ids_val, ajuste) if ids_val else None

    n_pos = sum(y[e] for e in ids_train_bolsa)
    n_neg = len(ids_train_bolsa) - n_pos
    pos_weight = (n_neg / n_pos) if n_pos else 1.0
    if n_pos == 0 or n_neg == 0:
        raise ValueError("el train del fold no tiene las dos clases")

    torch.manual_seed(semilla)
    modelo = RedMIL(X.shape[1], pooling)
    optimizador = torch.optim.Adam(
        modelo.parameters(), lr=1e-3, weight_decay=1e-4
    )
    rng = np.random.default_rng(semilla)
    y_train = torch.tensor([float(y[e]) for e in paquete_train["ids"]])
    peso_pos = torch.where(y_train > 0.5, torch.tensor(pos_weight), torch.tensor(1.0))

    mejor = {"auprc": -1.0, "epoca": 0, "estado": None}
    historia = []
    sin_mejora = 0
    epocas_objetivo = epocas_fijas if epocas_fijas is not None else max_epocas
    for epoca in range(1, epocas_objetivo + 1):
        modelo.train()
        orden = rng.permutation(len(paquete_train["ids"]))
        perdida_ultima = None
        for inicio_lote in range(0, len(orden), lote):
            indices = orden[inicio_lote: inicio_lote + lote]
            sub = _subpaquete(paquete_train, indices)
            optimizador.zero_grad()
            logits = modelo(sub["X"], sub["segmento"], sub["cuentas"])
            objetivo = y_train[indices]
            pesos = peso_pos[indices]
            perdida = torch.nn.functional.binary_cross_entropy_with_logits(
                logits, objetivo, pos_weight=pesos
            )
            perdida.backward()
            optimizador.step()
            perdida_ultima = float(perdida.detach())
        if epocas_fijas is not None:
            historia.append({"epoca": epoca, "perdida": perdida_ultima})
            continue
        auprc, _ = _auprc_validacion(modelo, paquete_val, y)
        historia.append(
            {"epoca": epoca, "auprc_val": auprc, "perdida": perdida_ultima}
        )
        if auprc > mejor["auprc"] + 1e-6:
            mejor = {
                "auprc": auprc,
                "epoca": epoca,
                "estado": {k: v.clone() for k, v in modelo.state_dict().items()},
            }
            sin_mejora = 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break

    if epocas_fijas is None:
        if mejor["estado"] is None:
            mejor = {
                "auprc": mejor["auprc"],
                "epoca": 1,
                "estado": {k: v.clone() for k, v in modelo.state_dict().items()},
            }
        modelo.load_state_dict(mejor["estado"])
    return modelo, ajuste, mejor, historia


def _entrenar_lr(X, bags, ids_train, y):
    filas = np.concatenate([bags[e] for e in ids_train if len(bags[e])])
    etiquetas = np.concatenate(
        [[y[e]] * len(bags[e]) for e in ids_train if len(bags[e])]
    )
    if len(set(etiquetas.tolist())) < 2:
        raise ValueError("el train del fold no tiene las dos clases (ventanas)")
    modelo = crear_modelo("logistica", semilla=SEMILLA, n_jobs=1)
    modelo.fit(X[filas], etiquetas)
    return modelo


def _puntuar_lr(modelo, X, bags, ids):
    salida = {}
    for evento in ids:
        indices = bags[evento]
        if len(indices) == 0:
            continue
        scores = modelo.predict_proba(X[indices])[:, 1]
        salida[evento] = float(np.max(scores))
    return salida


# ---------------------------------------------------------------------------
# Umbrales SOLO con scores internos
# ---------------------------------------------------------------------------

def _umbral_f2(puntuaciones: dict, y: dict) -> dict:
    valores = sorted(set(puntuaciones.values()))
    if len(set(y.values())) < 2 or not valores:
        return {"umbral": 0.5, "tp": None, "fp": None, "fallback": True}
    mejor = None
    for umbral in valores:
        real = [y[e] for e in puntuaciones]
        pred = [1 if puntuaciones[e] >= umbral else 0 for e in puntuaciones]
        metricas = metricas_evento(real, pred)
        clave = (metricas["f2"], metricas["precision"], umbral)
        if mejor is None or clave > mejor[0]:
            mejor = (clave, umbral, metricas)
    return {
        "umbral": float(mejor[1]),
        "tp": int(mejor[2]["tp"]),
        "fp": int(mejor[2]["fp"]),
        "f2": float(mejor[2]["f2"]),
        "fallback": False,
    }


def _umbral_tasa_fp(puntuaciones: dict, y: dict, tasa: float, modo: str) -> dict:
    """Umbral por presupuesto FP usando SOLO scores internos.

    ``modo="presupuesto"`` (primario): máximo TP con FP_inner <= presupuesto,
    es decir, el umbral que agota el presupuesto sin superarlo; replica el
    precedente de S42 (``autopsia_s42.py:128-143``), que sitúa el umbral entre
    el k-ésimo y el (k+1)-ésimo negativo más alto.
    ``modo="literal_mayor"``: lectura literal «mayor umbral con FP <= tasa»
    (se documenta como sensibilidad: degenera al score máximo).
    """
    n_neg = sum(1 for e in puntuaciones if y[e] == 0)
    presupuesto = tasa * n_neg
    negativos = sorted(
        (puntuaciones[e] for e in puntuaciones if y[e] == 0), reverse=True
    )
    if modo == "presupuesto":
        if not negativos:
            umbral = min(puntuaciones.values())
        else:
            budget_int = int(math.floor(presupuesto))
            if budget_int <= 0:
                umbral = math.nextafter(negativos[0], math.inf)
            elif budget_int >= len(negativos):
                umbral = negativos[-1]
            else:
                umbral = (negativos[budget_int] + negativos[budget_int - 1]) / 2.0
    else:
        umbral = None
        for candidato in sorted(set(puntuaciones.values())):
            fp = sum(
                1 for e in puntuaciones if puntuaciones[e] >= candidato and y[e] == 0
            )
            if fp <= presupuesto:
                umbral = float(candidato)
        if umbral is None:
            umbral = float(max(puntuaciones.values()) + 1e-9)
    fp_inner = sum(1 for e in puntuaciones if puntuaciones[e] >= umbral and y[e] == 0)
    tp_inner = sum(1 for e in puntuaciones if puntuaciones[e] >= umbral and y[e] == 1)
    return {
        "umbral": float(umbral),
        "fp_inner": int(fp_inner),
        "tp_inner": int(tp_inner),
        "tasa": tasa,
        "modo": modo,
        "presupuesto_fp_inner": presupuesto,
        "n_neg_inner": n_neg,
    }


def _seleccionar_umbrales(inner_oof: dict, y: dict, ids_entrenamiento, nombre_config) -> dict:
    """Elige umbrales SOLO con scores OOF internos del outer-train.

    Guardia de construcción: ningún evento fuera del outer-train puede entrar
    aquí; las etiquetas outer no se pasan a esta función en ningún camino.
    """
    permitidos = set(ids_entrenamiento)
    if not set(inner_oof) <= permitidos:
        raise AssertionError(
            f"{nombre_config}: scores internos con eventos fuera del outer-train"
        )
    puntuaciones = {e: s for e, s in inner_oof.items() if s is not None}
    y_inner = {e: y[e] for e in puntuaciones}
    resultado = {"f2": _umbral_f2(puntuaciones, y_inner)}
    for nombre, tasa in FP_TASAS.items():
        resultado[nombre] = _umbral_tasa_fp(puntuaciones, y_inner, tasa, "presupuesto")
    sensibilidad = {
        nombre: _umbral_tasa_fp(puntuaciones, y_inner, tasa, "literal_mayor")
        for nombre, tasa in FP_TASAS.items()
    }
    n_pos = sum(y_inner.values())
    n_neg = len(y_inner) - n_pos
    for nombre, datos in list(resultado.items()) + list(sensibilidad.items()):
        datos.update(
            {
                "n_pos_inner": n_pos,
                "n_neg_inner": n_neg,
                "fuente": (
                    "scores OOF internos (GroupKFold(4) por grupo sobre el "
                    "outer-train) de eventos del outer-train; sin etiquetas outer"
                ),
            }
        )
    return resultado, sensibilidad


# ---------------------------------------------------------------------------
# Prefijo causal (mil_max / mil_attention)
# ---------------------------------------------------------------------------

def _detalle_mil(modelo, Xz):
    modelo.eval()
    with torch.no_grad():
        h = modelo.encoder(torch.from_numpy(Xz.astype(np.float32)))
        if modelo.pooling == "attention":
            a = modelo.atencion_w(
                torch.tanh(modelo.atencion_v(h)) * torch.sigmoid(modelo.atencion_u(h))
            ).squeeze(-1)
            return {"h": h.numpy(), "a": a.numpy()}
        return {"logits": modelo.cabeza_instancia(h).squeeze(-1).numpy()}


def _prefijos(detalle, pooling, cabeza_pesos=None, cabeza_sesgo=0.0):
    if pooling == "max":
        return np.maximum.accumulate(detalle["logits"]).astype(np.float64)
    h = detalle["h"].astype(np.float64)
    a = detalle["a"].astype(np.float64)
    salida = np.empty(len(a), dtype=np.float64)
    maximo = -np.inf
    suma = 0.0
    numerador = np.zeros(h.shape[1], dtype=np.float64)
    for i in range(len(a)):
        if a[i] > maximo:
            if np.isfinite(maximo):
                factor = math.exp(maximo - a[i])
                numerador *= factor
                suma *= factor
            maximo = float(a[i])
        exponencial = math.exp(a[i] - maximo)
        suma += exponencial
        numerador += exponencial * h[i]
        z = numerador / suma
        salida[i] = float(z @ cabeza_pesos + cabeza_sesgo)
    return salida


def _prefijo_evento(modelo, ajuste, X, bags, evento):
    indices = bags[evento]
    Xz = _aplicar_preproceso(X[indices], ajuste)
    detalle = _detalle_mil(modelo, Xz)
    if modelo.pooling == "attention":
        pesos = modelo.cabeza_bolsa.weight.detach().numpy()[0].astype(np.float64)
        sesgo = float(modelo.cabeza_bolsa.bias.detach().numpy()[0])
        prefijo = _prefijos(detalle, "attention", pesos, sesgo)
    else:
        prefijo = _prefijos(detalle, "max")
    return prefijo


def _verificar_invarianza_prefijo(modelo, ajuste, X, bags, fin_ns, evento):
    """Truncar el futuro no puede cambiar los scores de prefijo hasta t."""
    indices = bags[evento]
    prefijo_completo = _prefijo_evento(modelo, ajuste, X, bags, evento)
    corte = len(indices) // 2
    t = int(fin_ns[indices[corte]])
    mascara = fin_ns[indices] <= t
    truncados = indices[mascara]
    detalle = _detalle_mil(modelo, _aplicar_preproceso(X[truncados], ajuste))
    if modelo.pooling == "attention":
        pesos = modelo.cabeza_bolsa.weight.detach().numpy()[0].astype(np.float64)
        sesgo = float(modelo.cabeza_bolsa.bias.detach().numpy()[0])
        prefijo_truncado = _prefijos(detalle, "attention", pesos, sesgo)
    else:
        prefijo_truncado = _prefijos(detalle, "max")
    n = int(mascara.sum())
    diferencia = float(np.max(np.abs(prefijo_completo[:n] - prefijo_truncado)))
    return {
        "evento": evento,
        "n_ventanas": int(len(indices)),
        "n_prefijo_comparado": n,
        "t_ns": t,
        "max_abs_diff": diferencia,
        "invariante": diferencia <= 1e-5,
    }


# ---------------------------------------------------------------------------
# Evaluación por config
# ---------------------------------------------------------------------------

def _confusion(ids, y, pred):
    return metricas_evento([y[e] for e in ids], [int(bool(pred[e])) for e in ids])


def _evaluar_config(ds, config, registro, trunk, folds, c2):
    ids = ds["orden_eventos"]
    y = ds["y"]
    scores = {}
    umbrales_por_evento = {criterio: {} for criterio in CRITERIOS_EVALUACION}
    for fold_def in folds:
        fold = registro["folds"][fold_def["fold"]]
        for evento in fold_def["test"]:
            scores[evento] = fold["scores_test"].get(evento)
            for criterio in CRITERIOS_EVALUACION:
                umbrales_por_evento[criterio][evento] = fold["umbrales_evaluacion"][
                    criterio
                ]["umbral"]

    for evento in ids:
        if (scores[evento] is None) != (ds["n_ventanas"][evento] == 0):
            raise AssertionError(
                f"{config}: score None solo permitido para eventos sin ventanas ({evento})"
            )

    base = _confusion(ids, y, trunk)
    base_c2 = _confusion(ids, y, c2)
    resultado = {
        "pooling": POOLING_POR_CONFIG.get(config, "max (LR por ventana)"),
        "folds": [
            {k: v for k, v in fold.items() if k != "scores_test"}
            for fold in registro["folds"]
        ],
        "scores_outer": scores,
        "inner_oof_scores_por_fold": registro["inner_oof"],
        "independiente": {},
        "cascada": {},
        "cascada_abstencion_como_veto": {},
        "base_trunk20": base,
    }
    for criterio in CRITERIOS_EVALUACION:
        pred = {
            e: bool(scores[e] is not None and scores[e] >= umbrales_por_evento[criterio][e])
            for e in ids
        }
        conf = _confusion(ids, y, pred)
        pred_cascada = {
            e: (trunk[e] if scores[e] is None else bool(pred[e] and trunk[e]))
            for e in ids
        }
        conf_cascada = _confusion(ids, y, pred_cascada)
        vetos = {
            "fp": sum(
                1
                for e in ids
                if trunk[e] == 1 and y[e] == 0 and scores[e] is not None and not pred[e]
            ),
            "tp": sum(
                1
                for e in ids
                if trunk[e] == 1 and y[e] == 1 and scores[e] is not None and not pred[e]
            ),
        }
        pred_veto = {e: bool(pred[e] and trunk[e]) for e in ids}
        conf_veto = _confusion(ids, y, pred_veto)
        vetos_veto = {
            "fp": sum(1 for e in ids if trunk[e] == 1 and y[e] == 0 and not pred[e]),
            "tp": sum(1 for e in ids if trunk[e] == 1 and y[e] == 1 and not pred[e]),
        }
        resultado["independiente"][criterio] = conf
        resultado["cascada"][criterio] = {
            **conf_cascada,
            "vetados_fp": vetos["fp"],
            "vetados_tp": vetos["tp"],
            "convencion_abstencion": "abstención (sin ventanas) NO veta: mantiene la regla",
        }
        resultado["cascada_abstencion_como_veto"][criterio] = {
            **conf_veto,
            "vetados_fp": vetos_veto["fp"],
            "vetados_tp": vetos_veto["tp"],
            "convencion_abstencion": "abstención se trata como no-alerta (convención S32)",
        }

    resultado["comparacion_c2"] = {}
    for criterio in CRITERIOS_EVALUACION:
        cascada = resultado["cascada"][criterio]
        resultado["comparacion_c2"][criterio] = {
            "c2_base": {"tp": base_c2["tp"], "fp": base_c2["fp"]},
            "cascada_tp": cascada["tp"],
            "cascada_fp": cascada["fp"],
            "delta_tp_vs_c2": cascada["tp"] - base_c2["tp"],
            "delta_fp_vs_c2": cascada["fp"] - base_c2["fp"],
            "pasa_puerta_descriptiva": bool(
                cascada["fp"] <= 60 and (cascada["tp"] - base_c2["tp"]) >= 8
            ),
            "nota": (
                "puerta L1 descriptiva (in-sample train, sin promoción): "
                "FP<=60 y neto de TP vs C2 >= 8; el delta atribuible al ML "
                "se reporta aparte en cascada.vetados_fp/tp sobre trunk20"
            ),
        }

    puntuados = [e for e in ids if scores[e] is not None]
    etiquetas = [y[e] for e in puntuados]
    resultado["auprc_outer"] = (
        float(average_precision_score(etiquetas, [scores[e] for e in puntuados]))
        if len(set(etiquetas)) == 2
        else None
    )
    resultado["roc_auc_outer"] = (
        float(roc_auc_score(etiquetas, [scores[e] for e in puntuados]))
        if len(set(etiquetas)) == 2
        else None
    )
    abstenciones = sorted(e for e in ids if scores[e] is None)
    resultado["cobertura"] = {
        "n_eventos": len(ids),
        "n_puntuados": len(puntuados),
        "n_abstenciones": len(abstenciones),
        "cobertura": len(puntuados) / len(ids),
        "abstenciones": abstenciones,
    }
    adl = [
        e
        for e in ids
        if y[e] == 0 and scores[e] is not None
    ]
    if len(adl) >= 3:
        rho, p = spearmanr(
            [scores[e] for e in adl],
            np.log1p([ds["n_ventanas"][e] for e in adl]),
        )
        resultado["exposicion_adl"] = {
            "definicion": "Spearman(score OOF, log1p(n_ventanas)) sobre eventos not_fallen puntuados",
            "n": len(adl),
            "spearman_rho": float(rho),
            "p_value": float(p),
            "referencia_s32": "+0.23 a +0.52 (ADL, ventanas; autopsia S42)",
        }
    else:
        resultado["exposicion_adl"] = {"n": len(adl), "spearman_rho": None}
    return resultado


# ---------------------------------------------------------------------------
# Verificación de folds
# ---------------------------------------------------------------------------

def _verificar_folds(folds, grupo_map, etiqueta_grupo, grupo_secundario_map=None):
    informe = {"n_folds": len(folds), "tipo_grupo": etiqueta_grupo, "folds": []}
    for fold in folds:
        grupos_train = {grupo_map[e] for e in fold["train"]}
        grupos_test = {grupo_map[e] for e in fold["test"]}
        solape = sorted(grupos_train & grupos_test)
        fila = {
            "fold": fold["fold"],
            "n_eventos_train": len(fold["train"]),
            "n_eventos_test": len(fold["test"]),
            "n_grupos_train": len(grupos_train),
            "n_grupos_test": len(grupos_test),
            "solape_grupos": solape,
        }
        if grupo_secundario_map is not None:
            claves_train = {grupo_secundario_map[e] for e in fold["train"]}
            claves_test = {grupo_secundario_map[e] for e in fold["test"]}
            fila["solape_grupo_secundario"] = sorted(claves_train & claves_test)
        informe["folds"].append(fila)
        if solape:
            raise AssertionError(
                f"fuga de {etiqueta_grupo} en el fold {fold['fold']}: {solape[:3]}"
            )
    return informe


def _folds_desde_mapa(ids, mapa, n_folds):
    return [
        {
            "fold": k,
            "train": [e for e in ids if mapa[e] != k],
            "test": [e for e in ids if mapa[e] == k],
        }
        for k in range(n_folds)
    ]


def _folds_g2(ds, n_splits=N_SPLITS_EXTERNO):
    ids = ds["orden_eventos"]
    grupos = [ds["g2"][e] for e in ids]
    etiquetas = [ds["y"][e] for e in ids]
    divisor = GroupKFold(n_splits=n_splits)
    mapa = {}
    for k, (_train_idx, test_idx) in enumerate(
        divisor.split(np.zeros(len(ids)), etiquetas, grupos)
    ):
        for j in test_idx:
            mapa[ids[j]] = k
    faltan = [e for e in ids if e not in mapa]
    if faltan:
        raise RuntimeError(f"eventos sin fold G2: {faltan[:3]}")
    return mapa


# ---------------------------------------------------------------------------
# Ejecución de un nivel (G1 o G2)
# ---------------------------------------------------------------------------

def ejecutar_nivel(ds, configs, nivel, outer_map, grupo_map, *, hacer_prefijo=False, trunk=None, c2=None):
    ids = ds["orden_eventos"]
    y = ds["y"]
    n_folds = max(outer_map.values()) + 1
    folds = _folds_desde_mapa(ids, outer_map, n_folds)
    verificacion = _verificar_folds(
        folds,
        grupo_map,
        "G2" if nivel == "g2" else "G1",
        grupo_secundario_map=ds["grupo"] if nivel == "g2" else ds["g2"],
    )
    print(
        f"== nivel {nivel}: {len(folds)} folds externos, "
        f"{len(configs)} configs ==",
        flush=True,
    )
    resultados = {}
    t_nivel = time.perf_counter()
    for config in configs:
        t_config = time.perf_counter()
        registro = {"folds": [], "inner_oof": {}}
        for fold in folds:
            t_fold = time.perf_counter()
            train_ids = fold["train"]
            test_ids = fold["test"]
            grupos_inner = [grupo_map[e] for e in train_ids]
            etiquetas_inner = [y[e] for e in train_ids]
            divisor = GroupKFold(n_splits=N_SPLITS_INTERNO)
            inner_oof = {}
            mejores_epocas = []
            historias = []
            fallbacks = {"inner_sin_clase": 0, "inner_sin_bolsas": 0, "val_sin_clase": 0}
            for idx_in, idx_val in divisor.split(
                np.zeros(len(train_ids)), etiquetas_inner, grupos_inner
            ):
                ids_in = [train_ids[j] for j in idx_in]
                ids_val = [train_ids[j] for j in idx_val]
                if not any(len(ds["bags"][e]) for e in ids_in):
                    fallbacks["inner_sin_bolsas"] += 1
                    continue
                if len({y[e] for e in ids_in}) < 2:
                    fallbacks["inner_sin_clase"] += 1
                    continue
                if config == "baseline_lr_window":
                    etiquetas_ventanas = {
                        y[e] for e in ids_in if len(ds["bags"][e]) for _ in ds["bags"][e]
                    }
                    if len(etiquetas_ventanas) < 2:
                        fallbacks["inner_sin_clase"] += 1
                        continue
                    modelo = _entrenar_lr(ds["X"], ds["bags"], ids_in, y)
                    inner_oof.update(_puntuar_lr(modelo, ds["X"], ds["bags"], ids_val))
                    mejores_epocas.append(None)
                else:
                    modelo, ajuste_inner, mejor, historia = _entrenar_mil(
                        ds["X"],
                        ds["bags"],
                        ids_in,
                        y,
                        pooling=POOLING_POR_CONFIG[config],
                        ids_val=ids_val,
                    )
                    paquete_val = _empaquetar(
                        ds["X"],
                        ds["bags"],
                        [e for e in ids_val if len(ds["bags"][e])],
                        ajuste_inner,
                    )
                    if paquete_val is not None:
                        scores_val = _puntuar_mil(modelo, paquete_val)
                        inner_oof.update(
                            {e: float(s) for e, s in zip(paquete_val["ids"], scores_val)}
                        )
                    mejores_epocas.append(int(mejor["epoca"]))
                    historias.append([h.get("auprc_val") for h in historia])
                    if len({y[e] for e in ids_val if len(ds["bags"][e])}) < 2:
                        fallbacks["val_sin_clase"] += 1

            umbrales, umbrales_mayor = _seleccionar_umbrales(inner_oof, y, train_ids, config)

            if config == "baseline_lr_window":
                modelo = _entrenar_lr(ds["X"], ds["bags"], train_ids, y)
                scores_test = _puntuar_lr(modelo, ds["X"], ds["bags"], test_ids)
                epocas_refit = None
                ajuste = None
            else:
                validas = [e for e in mejores_epocas if e]
                epocas_refit = max(1, int(round(float(np.median(validas))))) if validas else 1
                modelo, ajuste, _mejor, _historia = _entrenar_mil(
                    ds["X"],
                    ds["bags"],
                    train_ids,
                    y,
                    pooling=POOLING_POR_CONFIG[config],
                    epocas_fijas=epocas_refit,
                )
                paquete_test = _empaquetar(
                    ds["X"],
                    ds["bags"],
                    [e for e in test_ids if len(ds["bags"][e])],
                    ajuste,
                )
                scores_test = (
                    {e: float(s) for e, s in zip(paquete_test["ids"], _puntuar_mil(modelo, paquete_test))}
                    if paquete_test is not None
                    else {}
                )

            registro["folds"].append(
                {
                    "fold": fold["fold"],
                    "n_train": len(train_ids),
                    "n_test": len(test_ids),
                    "n_train_con_ventanas": sum(1 for e in train_ids if len(ds["bags"][e])),
                    "n_test_con_ventanas": sum(1 for e in test_ids if len(ds["bags"][e])),
                    "test_sin_ventanas": sorted(e for e in test_ids if len(ds["bags"][e]) == 0),
                    "umbrales": umbrales,
                    "umbrales_mayor_umbral": umbrales_mayor,
                    "umbrales_evaluacion": {
                        **{criterio: umbrales[criterio] for criterio in CRITERIOS},
                        "fp47_literal": umbrales_mayor["fp47"],
                    },
                    "epocas_inner": mejores_epocas,
                    "epocas_refit": epocas_refit,
                    "auprc_val_por_fold_interno": historias,
                    "fallbacks": fallbacks,
                    "scores_test": scores_test,
                    "tiempo_s": time.perf_counter() - t_fold,
                }
            )
            registro["inner_oof"][fold["fold"]] = inner_oof
            if hacer_prefijo and config in CONFIGS_PREFIJO and len(test_ids):
                prefijo = _prefijar_config(
                    ds,
                    config,
                    fold["fold"],
                    modelo,
                    ajuste,
                    test_ids,
                    umbrales["f2"]["umbral"],
                    y,
                    scores_test,
                )
                registro.setdefault("prefijo", {})[fold["fold"]] = prefijo
            print(
                f"  {config}: fold {fold['fold'] + 1}/{len(folds)} "
                f"({time.perf_counter() - t_fold:.1f} s)",
                flush=True,
            )

        resultado = _evaluar_config(ds, config, registro, trunk, folds, c2)
        if hacer_prefijo and config in CONFIGS_PREFIJO:
            resultado["prefijo"] = _resumen_prefijo(registro.get("prefijo", {}))
        resultado["tiempo_entrenamiento_s"] = time.perf_counter() - t_config
        resultados[config] = resultado
        print(
            f"  {config}: F2 indep {resultado['independiente']['f2']['tp']}/"
            f"{resultado['independiente']['f2']['fp']} "
            f"| FP47 indep {resultado['independiente']['fp47']['tp']}/"
            f"{resultado['independiente']['fp47']['fp']} "
            f"| cascada F2 {resultado['cascada']['f2']['tp']}/"
            f"{resultado['cascada']['f2']['fp']} "
            f"| AUPRC {resultado['auprc_outer']} "
            f"| rho ADL {resultado['exposicion_adl'].get('spearman_rho')} "
            f"({resultado['tiempo_entrenamiento_s']:.1f} s)",
            flush=True,
        )
    return {
        "folds_definicion": [{"fold": f["fold"], "test": f["test"]} for f in folds],
        "verificacion_folds": verificacion,
        "configs": resultados,
        "tiempo_entrenamiento_s": time.perf_counter() - t_nivel,
    }


def _prefijar_config(ds, config, fold, modelo, ajuste, test_ids, umbral_f2, y, scores_test):
    tiempos_cruce = {}
    invarianzas = []
    dif_final = 0.0
    fin_ns = ds["ventana_fin_ns"]
    ids_con_ventanas = [e for e in test_ids if len(ds["bags"][e])]
    for evento in ids_con_ventanas:
        if not (
            scores_test.get(evento) is not None
            and scores_test[evento] >= umbral_f2
            and y[evento] == 1
        ):
            continue
        prefijo = _prefijo_evento(modelo, ajuste, ds["X"], ds["bags"], evento)
        indices = ds["bags"][evento]
        diferencia_final = abs(float(prefijo[-1]) - float(scores_test[evento]))
        dif_final = max(dif_final, diferencia_final)
        cruces = np.nonzero(prefijo >= umbral_f2)[0]
        if len(cruces):
            tiempos_cruce[evento] = float(
                (fin_ns[indices[cruces[0]]] - fin_ns[indices[0]]) / 1e9
            )
    if fold == 0 and ids_con_ventanas:
        rng = np.random.default_rng(SEMILLA)
        candidatos = sorted(e for e in ids_con_ventanas if len(ds["bags"][e]) >= 10)
        if candidatos:
            muestra = rng.choice(candidatos, size=min(3, len(candidatos)), replace=False)
            for evento in muestra:
                invarianzas.append(
                    _verificar_invarianza_prefijo(
                        modelo, ajuste, ds["X"], ds["bags"], fin_ns, str(evento)
                    )
                )
    for invarianza in invarianzas:
        if not invarianza["invariante"]:
            raise AssertionError(
                f"prefijo no invariante en {invarianza['evento']}: "
                f"{invarianza['max_abs_diff']}"
            )
    if dif_final > 1e-4:
        raise AssertionError(
            f"prefijo final distinto del score de bolsa ({dif_final:.2e}) en {config}"
        )
    return {
        "tiempos_cruce_tp_s": tiempos_cruce,
        "invarianzas": invarianzas,
        "dif_final_vs_bolsa_max": dif_final,
    }


def _resumen_prefijo(por_fold):
    tiempos = []
    for datos in por_fold.values():
        tiempos.extend(datos["tiempos_cruce_tp_s"].values())
    invarianzas = [i for datos in por_fold.values() for i in datos["invarianzas"]]
    if tiempos:
        cuantiles = {
            f"p{q}": float(np.percentile(tiempos, q)) for q in (25, 50, 75, 90)
        }
    else:
        cuantiles = {}
    return {
        "definicion": (
            "tiempo (s, desde el primer fin de ventana del evento) hasta el primer "
            "cruce del umbral inner-F2 por el score de prefijo; solo TP; descriptivo, "
            "SIN afirmaciones de onset ni latencia desde la caída"
        ),
        "n_tp_con_cruce": len(tiempos),
        "cuantiles_s": cuantiles,
        "dif_final_vs_bolsa_max": max(
            (f.get("dif_final_vs_bolsa_max", 0.0) for f in por_fold.values()),
            default=0.0,
        ),
        "tiempos_cruce_tp_s": {k: v for f in por_fold.values() for k, v in f["tiempos_cruce_tp_s"].items()},
        "invarianza_prefijo": invarianzas,
        "nota_otros_poolings": (
            "mean/topk3/lse no tienen prefijo causal dedicado en F1; su score "
            "final de prefijo = score de bolsa completa por construcción"
        ),
    }


# ---------------------------------------------------------------------------
# Etapas train / g2
# ---------------------------------------------------------------------------

def _trunk_predicciones(ids) -> dict:
    payload = json.loads(S41_PAYLOAD.read_text(encoding="utf-8"))
    perfiles = payload["resumenes"]["trunk20_c8gap"]
    mapa = {str(e["event_id"]): int(e["predicted_any_track"]) for e in perfiles}
    faltan = [e for e in ids if e not in mapa]
    if faltan:
        raise RuntimeError(f"eventos sin predicción trunk20 en S41: {faltan[:3]}")
    return {e: mapa[e] for e in ids}


def _c2_predicciones(ids) -> dict:
    payload = json.loads(S41_PAYLOAD.read_text(encoding="utf-8"))
    perfiles = payload["resumenes"]["c2"]
    mapa = {str(e["event_id"]): int(e["predicted_any_track"]) for e in perfiles}
    faltan = [e for e in ids if e not in mapa]
    if faltan:
        raise RuntimeError(f"eventos sin predicción C2 en S41: {faltan[:3]}")
    return {e: mapa[e] for e in ids}


def _tabla_headline(nivel_resultado):
    filas = []
    for config, datos in nivel_resultado["configs"].items():
        filas.append(
            {
                "config": config,
                "f2_indep_tp_fp": [
                    datos["independiente"]["f2"]["tp"],
                    datos["independiente"]["f2"]["fp"],
                ],
                "fp47_indep_tp_fp": [
                    datos["independiente"]["fp47"]["tp"],
                    datos["independiente"]["fp47"]["fp"],
                ],
                "f2_cascada_tp_fp": [
                    datos["cascada"]["f2"]["tp"],
                    datos["cascada"]["f2"]["fp"],
                ],
                "fp47_cascada_tp_fp": [
                    datos["cascada"]["fp47"]["tp"],
                    datos["cascada"]["fp47"]["fp"],
                ],
                "vetados_fp_f2": datos["cascada"]["f2"]["vetados_fp"],
                "vetados_tp_f2": datos["cascada"]["f2"]["vetados_tp"],
                "auprc_outer": datos["auprc_outer"],
                "rho_adl": datos["exposicion_adl"].get("spearman_rho"),
            }
        )
    return filas


def ejecutar_train(configs=None, *, guardar=True) -> int:
    configs = tuple(configs) if configs else CONFIGS
    print("== S43-F1 train: MIL anidado G1 + baseline LR ==", flush=True)
    datos = cargar_features()
    ds = construir_dataset(datos)
    trunk = _trunk_predicciones(ds["orden_eventos"])
    c2 = _c2_predicciones(ds["orden_eventos"])
    resultado = ejecutar_nivel(
        ds,
        configs,
        "g1",
        ds["fold"],
        ds["grupo"],
        hacer_prefijo=True,
        trunk=trunk,
        c2=c2,
    )
    payload = _cargar_payload()
    payload["metadata"]["hiperparametros_mil"] = HIPERPARAMETROS_MIL
    payload["g1"] = {
        "folds_definicion": resultado["folds_definicion"],
        "verificacion_folds": resultado["verificacion_folds"],
        "configs": resultado["configs"],
        "tiempo_entrenamiento_s": resultado["tiempo_entrenamiento_s"],
        "tabla_headline": _tabla_headline(resultado),
        "nota_prefijo_otros_poolings": (
            "mean/topk3/lse: el score de prefijo final coincide con el score de "
            "bolsa completa por construcción; solo mil_max y mil_attention "
            "tienen cómputo de prefijo dedicado en F1"
        ),
        "contraste_base": {
            "c2_652": "352/47",
            "trunk20_c8gap_652": "363/57",
            "s32_guardado": "referencia cualitativa (b2c1, 29802 ventanas)",
        },
    }
    payload["g2"] = {
        "status": "pendiente",
        "regla": f"se ejecuta solo si el entrenamiento G1 total < {LIMITE_G2_S} s",
        "tiempo_g1_entrenamiento_s": resultado["tiempo_entrenamiento_s"],
    }
    if guardar:
        _guardar_payload(payload)
    print("\nTabla headline G1 (independiente y cascada):", flush=True)
    for fila in payload["g1"]["tabla_headline"]:
        print(json.dumps(fila, ensure_ascii=False), flush=True)
    print(
        f"\nTiempo entrenamiento G1: {resultado['tiempo_entrenamiento_s']:.1f} s "
        f"(G2 {'ELEGIBLE' if resultado['tiempo_entrenamiento_s'] < LIMITE_G2_S else 'NO elegible'})",
        flush=True,
    )
    return 0


def ejecutar_g2() -> int:
    payload = _cargar_payload()
    if "g1" not in payload:
        raise RuntimeError("falta la sección g1 en el payload; ejecuta --stage train")
    tiempo_g1 = payload["g1"]["tiempo_entrenamiento_s"]
    if tiempo_g1 >= LIMITE_G2_S:
        payload["g2"] = {
            "status": "skipped_budget",
            "razon": f"entrenamiento G1 {tiempo_g1:.1f} s >= {LIMITE_G2_S} s",
            "tiempo_g1_entrenamiento_s": tiempo_g1,
            "umbral_s": LIMITE_G2_S,
        }
        _guardar_payload(payload)
        print("G2 omitido por presupuesto", flush=True)
        return 0
    print("== S43-F1 G2: mil_max + mil_attention con partición por clúster G2 ==", flush=True)
    datos = cargar_features()
    ds = construir_dataset(datos)
    trunk = _trunk_predicciones(ds["orden_eventos"])
    c2 = _c2_predicciones(ds["orden_eventos"])
    mapa_g2 = _folds_g2(ds)
    configs = ("mil_max", "mil_attention")
    resultado = ejecutar_nivel(
        ds, configs, "g2", mapa_g2, ds["g2"], hacer_prefijo=False, trunk=trunk, c2=c2
    )
    payload["g2"] = {
        "status": "done",
        "folds_definicion": resultado["folds_definicion"],
        "verificacion_folds": resultado["verificacion_folds"],
        "configs": resultado["configs"],
        "tiempo_entrenamiento_s": resultado["tiempo_entrenamiento_s"],
        "tabla_headline": _tabla_headline(resultado),
        "tiempo_g1_entrenamiento_s": tiempo_g1,
        "n_clusters_g2": len({ds["g2"][e] for e in ds["orden_eventos"]}),
    }
    _guardar_payload(payload)
    print(
        f"G2 completado en {resultado['tiempo_entrenamiento_s']:.1f} s",
        flush=True,
    )
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="S43-F1 MIL real y agregación robusta")
    parser.add_argument(
        "--stage",
        choices=("benchmark", "train", "g2"),
        required=True,
        help="benchmark: regenerar features e66d (puerta 10 min); train: MIL G1; g2: partición G2 condicional",
    )
    parser.add_argument(
        "--configs",
        default=None,
        help="solo depuración: lista de configs separadas por comas (por defecto todas)",
    )
    parser.add_argument(
        "--sin-guardar",
        action="store_true",
        help="solo depuración: no escribe el payload",
    )
    args = parser.parse_args(argv)
    if args.stage == "benchmark":
        return ejecutar_benchmark()
    if args.stage == "train":
        configs = args.configs.split(",") if args.configs else None
        return ejecutar_train(configs, guardar=not args.sin_guardar)
    return ejecutar_g2()


if __name__ == "__main__":
    sys.exit(main())
