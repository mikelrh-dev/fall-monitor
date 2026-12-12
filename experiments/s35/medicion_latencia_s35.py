"""S35/F1: medición de latencia por capas sin persistir predicciones.

Mide, sobre un subconjunto estratificado determinista de la caché train
existente (670 eventos) y con una sola pasada secuencial en CPU:

(a) Latencia de decisión del motor por frame (``ShadowRuleEngine.update``)
    bajo dos configuraciones aplicadas como overlay sobre
    ``configs/visor_prueba.json``: ``C2`` (base del visor) y
    ``c8gap_trunk20`` (la variante ``trunk20`` de la recalibración S29).
    La conversión de registros de caché a ``Detection`` se mide aparte como
    capa de decodificación; la lectura del fichero de caché queda fuera de
    ambas medidas. El primer evento del orden determinista es calentamiento
    y se excluye de las estadísticas (se mide igualmente y cuenta para la
    equivalencia de decisiones).

(b) Simulación aritmética de un consumidor síncrono alimentado a 8 y 16 FPS
    con los tiempos de decisión medidos (servicio cíclico determinista).
    Es aritmética sobre medidas, NO una captura en vivo.

(c) Intento de timing de inferencia YOLO batch-1/imgsz1280 sobre fuentes de
    imagen train, solo si el entorno lo permite; si no, se registra la
    omisión con causa concreta y las rutas comprobadas. Nunca se escriben
    predicciones ni imágenes.

Control de equivalencia: la predicción por evento (algún frame con
``update.fall.event is not None``) debe coincidir con la del payload S29
(``experiments/s29/salidas/recalibracion_s29.json``, etiquetas ``ancla_c2``
y ``trunk20``) sobre el subconjunto; si discrepa, la corrida aborta sin
escribir salidas.

Ejecutar desde la raíz del repositorio (solo CPU, BLAS a 1 hilo):

    $env:PYTHONPATH='src;scripts'; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
    $env:CUDA_VISIBLE_DEVICES=''
    python -B experiments/s35/medicion_latencia_s35.py --paso todo

Salidas (únicas superficies de escritura): ``experiments/s35/salidas/
medicion_latencia_s35.json`` y ``.csv``.
"""

from __future__ import annotations

import argparse
import bisect
import csv
import datetime as _dt
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[2]

PRESUPUESTO_MS = 125.0
FPS_REFERENCIA = 8.0
FPS_ALTERNATIVO = 16.0
EVENTOS_POR_DATASET = 5

SALIDA_JSON = ROOT / "experiments" / "s35" / "salidas" / "medicion_latencia_s35.json"
SALIDA_CSV = ROOT / "experiments" / "s35" / "salidas" / "medicion_latencia_s35.csv"

# Configuraciones medidas, aplicadas sobre configs/visor_prueba.json con
# motor_con_overlay. C2 es la base del visor (overlay vacío); c8gap_trunk20
# reproduce exactamente el overlay de la variante "trunk20" de S29.
CONFIGS: tuple[tuple[str, Mapping[str, Any]], ...] = (
    ("C2", {}),
    (
        "c8gap_trunk20",
        {
            "posture": {
                "lying_wins_side_conflict": True,
                "lying_conflict_min_trunk_margin": 0.0,
                "lying_trunk_min_deg": 20.0,
            },
            "fall": {
                "transition_sequence_enabled": True,
                "transition_min_lying_samples": 2,
                "transition_min_lying_span_ns": 0,
                "max_gap_ns": 750_000_000,
            },
        },
    ),
)

# Payload S29 usado como control de equivalencia de decisiones.
S29_RECALIBRACION = (
    ROOT / "experiments" / "s29" / "salidas" / "recalibracion_s29.json"
)
S29_ETIQUETAS: Mapping[str, str] = {"C2": "ancla_c2", "c8gap_trunk20": "trunk20"}

LIMITE_FRAMES_INFERENCIA = 300
MIN_EVENTOS_INFERENCIA = 5
CALENTAMIENTO_INFERENCIA = 5


# ---------------------------------------------------------------------------
# Helpers puros (testeados sin caché ni modelo en tests/test_medicion_latencia_s35.py)
# ---------------------------------------------------------------------------


def percentil(muestras: Sequence[float], p: float) -> float | None:
    """Percentil por interpolación lineal (rango = p/100*(n-1)).

    None si no hay muestras; ValueError si ``p`` no está en [0, 100].
    """
    if not 0.0 <= p <= 100.0:
        raise ValueError(f"percentil fuera de [0, 100]: {p}")
    valores = sorted(float(muestra) for muestra in muestras)
    if not valores:
        return None
    if len(valores) == 1:
        return valores[0]
    posicion = (p / 100.0) * (len(valores) - 1)
    inferior = math.floor(posicion)
    superior = math.ceil(posicion)
    if inferior == superior:
        return valores[inferior]
    fraccion = posicion - inferior
    return valores[inferior] + fraccion * (valores[superior] - valores[inferior])


def resumen_latencias(
    muestras: Sequence[float], *, presupuesto_ms: float = PRESUPUESTO_MS
) -> dict[str, Any]:
    """Resumen de latencias en ms: n, p50/p95/p99, máximo, media y % > presupuesto."""
    valores = [float(muestra) for muestra in muestras]
    if not valores:
        return {
            "n": 0,
            "p50_ms": None,
            "p95_ms": None,
            "p99_ms": None,
            "max_ms": None,
            "media_ms": None,
            "pct_sobre_presupuesto": None,
        }
    return {
        "n": len(valores),
        "p50_ms": percentil(valores, 50),
        "p95_ms": percentil(valores, 95),
        "p99_ms": percentil(valores, 99),
        "max_ms": max(valores),
        "media_ms": sum(valores) / len(valores),
        "pct_sobre_presupuesto": (
            100.0
            * sum(1 for valor in valores if valor > presupuesto_ms)
            / len(valores)
        ),
    }


def seleccion_estratificada(
    eventos_por_dataset: Mapping[str, Sequence[str]], *, por_dataset: int = EVENTOS_POR_DATASET
) -> list[str]:
    """Selección determinista y estratificada por dataset.

    Para cada dataset (en orden alfabético) ordena sus event_ids y toma
    ``k = min(por_dataset, n)`` con índices ``floor(i*(n-1)/(k-1))``
    (todos si n <= k; índice 0 si k == 1). Documentado en el payload.
    """
    if por_dataset < 1:
        raise ValueError(f"por_dataset debe ser >= 1: {por_dataset}")
    seleccion: list[str] = []
    for dataset in sorted(eventos_por_dataset):
        eventos = sorted(eventos_por_dataset[dataset])
        if not eventos:
            continue
        k = min(por_dataset, len(eventos))
        if k == 1:
            indices = [0]
        else:
            indices = [
                (i * (len(eventos) - 1)) // (k - 1) for i in range(k)
            ]
        seleccion.extend(eventos[indice] for indice in indices)
    return seleccion


def simular_consumidor_sincrono(
    tiempos_servicio_ms: Sequence[float],
    *,
    fps: float,
    n_frames: int | None = None,
) -> dict[str, Any]:
    """Simulación determinista de un consumidor síncrono de un solo servidor.

    Las llegadas son periódicas (``i*1000/fps`` ms) y el servicio de cada
    frame es ``tiempos_servicio_ms[i % len]``. No hay captura ni concurrencia:
    es aritmética sobre tiempos medidos.
    """
    if fps <= 0:
        raise ValueError(f"fps debe ser > 0: {fps}")
    servicios = [float(valor) for valor in tiempos_servicio_ms]
    if not servicios:
        raise ValueError("se necesita al menos un tiempo de servicio")
    if any(valor < 0 for valor in servicios):
        raise ValueError("los tiempos de servicio no pueden ser negativos")
    if n_frames is None:
        n_frames = len(servicios)
    if n_frames < 1:
        raise ValueError(f"n_frames debe ser >= 1: {n_frames}")

    intervalo = 1000.0 / float(fps)
    libre = 0.0
    fines: list[float] = []
    latencias: list[float] = []
    esperas: list[float] = []
    colas: list[int] = []
    for i in range(n_frames):
        llegada = i * intervalo
        servicio = servicios[i % len(servicios)]
        inicio = max(llegada, libre)
        fin = inicio + servicio
        libre = fin
        fines.append(fin)
        latencias.append(fin - llegada)
        esperas.append(inicio - llegada)
        # Frames en espera (sin contar el que está en servicio) al llegar este.
        colas.append(max(0, (i + 1) - bisect.bisect_right(fines, llegada) - 1))

    media_servicio = sum(servicios) / len(servicios)
    return {
        "n_frames": n_frames,
        "fps": float(fps),
        "intervalo_ms": intervalo,
        "duracion_ms": (n_frames - 1) * intervalo,
        "servicio_medio_ms": media_servicio,
        "capacidad_fps": (
            1000.0 / media_servicio if media_servicio > 0 else None
        ),
        "procesados": n_frames,
        "procesados_a_tiempo": sum(
            1 for latencia in latencias if latencia <= intervalo
        ),
        "lateness_p50_ms": percentil(latencias, 50),
        "lateness_p95_ms": percentil(latencias, 95),
        "lateness_max_ms": max(latencias),
        "lateness_media_ms": sum(latencias) / len(latencias),
        "cola_max_frames": max(colas),
        "cola_final_frames": colas[-1],
        "espera_max_ms": max(esperas),
        "espera_final_ms": esperas[-1],
    }


# ---------------------------------------------------------------------------
# Dependencias del repositorio (import diferido: los helpers de arriba no lo
# necesitan y los tests nunca tocan caché ni motor)
# ---------------------------------------------------------------------------


def _importar_dependencias() -> dict[str, Any]:
    for candidato in (ROOT, ROOT / "src", ROOT / "scripts"):
        if str(candidato) not in sys.path:
            sys.path.insert(0, str(candidato))
    from evaluar_reglas_cacheadas import (  # noqa: PLC0415
        _detection_from_record,
        _read_event_cache,
    )
    from experiments.s25_motor.barrido_o4 import (  # noqa: PLC0415
        CACHE_DEFINITIVA_ID,
        CACHE_ROOT,
        N_EVENTOS_ESPERADOS,
        SPLIT,
    )
    from experiments.s25_motor.trazar_cache_tracks import (  # noqa: PLC0415
        motor_con_overlay,
    )

    return {
        "detection_from_record": _detection_from_record,
        "read_event_cache": _read_event_cache,
        "motor_con_overlay": motor_con_overlay,
        "cache_id": CACHE_DEFINITIVA_ID,
        "cache_root": CACHE_ROOT,
        "n_eventos_esperados": N_EVENTOS_ESPERADOS,
        "split": SPLIT,
    }


def _leer_cabecera(ruta: Path) -> dict[str, Any]:
    with ruta.open(encoding="utf-8") as origen:
        return json.loads(origen.readline())


def _preparar_eventos(deps: Mapping[str, Any]) -> tuple[list[tuple[str, Path]], dict[str, int]]:
    """Rutas de caché del split, agrupadas por dataset y seleccionadas."""
    directorio = deps["cache_root"] / deps["cache_id"] / deps["split"]
    rutas = sorted(directorio.rglob("*.jsonl"))
    if len(rutas) != deps["n_eventos_esperados"]:
        raise RuntimeError(
            f"se esperaban {deps['n_eventos_esperados']} eventos en {directorio}; "
            f"hay {len(rutas)}"
        )
    por_dataset: dict[str, list[str]] = {}
    ruta_por_evento: dict[str, Path] = {}
    for ruta in rutas:
        cabecera = _leer_cabecera(ruta)
        dataset = str(cabecera.get("dataset") or "unknown")
        event_id = str(cabecera["event_id"])
        por_dataset.setdefault(dataset, []).append(event_id)
        ruta_por_evento[event_id] = ruta
    seleccion = seleccion_estratificada(por_dataset)
    eventos = [(event_id, ruta_por_evento[event_id]) for event_id in seleccion]
    return eventos, {dataset: len(ids) for dataset, ids in sorted(por_dataset.items())}


# ---------------------------------------------------------------------------
# (a) Medición del motor + (b) simulación
# ---------------------------------------------------------------------------


def _medir_configuracion(
    nombre: str,
    overlay: Mapping[str, Any],
    eventos: Sequence[tuple[str, Path]],
    deps: Mapping[str, Any],
) -> dict[str, Any]:
    motor_con_overlay = deps["motor_con_overlay"]
    read_event_cache = deps["read_event_cache"]
    detection_from_record = deps["detection_from_record"]

    muestras_decision: list[float] = []
    muestras_decodificacion: list[float] = []
    por_evento: list[dict[str, Any]] = []
    predicciones: dict[str, bool] = {}
    total_frames = 0

    for posicion, (event_id, ruta) in enumerate(eventos):
        cabecera, frames = read_event_cache(
            ruta, cache_id=deps["cache_id"], split=deps["split"]
        )
        motor = motor_con_overlay(overlay)
        tiempos_decision: list[float] = []
        tiempos_decodificacion: list[float] = []
        predicho = False
        for frame in frames:
            inicio_decodificacion = time.perf_counter_ns()
            detecciones = tuple(
                detection_from_record(registro)
                for registro in (frame.get("detections") or [])
            )
            fin_decodificacion = time.perf_counter_ns()
            inicio_decision = time.perf_counter_ns()
            update = motor.update(
                detecciones,
                event_ns=frame["timestamp_ns"],
                session_id=event_id,
            )
            fin_decision = time.perf_counter_ns()
            tiempos_decodificacion.append((fin_decodificacion - inicio_decodificacion) / 1e6)
            tiempos_decision.append((fin_decision - inicio_decision) / 1e6)
            if update.fall.event is not None:
                predicho = True
        calentamiento = posicion == 0
        por_evento.append(
            {
                "event_id": event_id,
                "dataset": str(cabecera.get("dataset") or "unknown"),
                "label": cabecera.get("label"),
                "n_frames": len(frames),
                "calentamiento": calentamiento,
                "decision": resumen_latencias(tiempos_decision),
                "decodificacion": resumen_latencias(tiempos_decodificacion),
                "prediccion_fall": predicho,
            }
        )
        predicciones[event_id] = predicho
        total_frames += len(frames)
        if not calentamiento:
            muestras_decision.extend(tiempos_decision)
            muestras_decodificacion.extend(tiempos_decodificacion)

    return {
        "overlay": dict(overlay),
        "n_eventos": len(eventos),
        "n_frames_totales": total_frames,
        "n_frames_estadistica": len(muestras_decision),
        "decision": resumen_latencias(muestras_decision),
        "decodificacion": resumen_latencias(muestras_decodificacion),
        "por_evento": por_evento,
        "muestras_decision_ms": [round(valor, 6) for valor in muestras_decision],
        "muestras_decodificacion_ms": [
            round(valor, 6) for valor in muestras_decodificacion
        ],
        "predicciones_evento": predicciones,
    }


def _simulaciones(muestras_decision: Sequence[float]) -> dict[str, Any]:
    return {
        "descripcion": (
            "Simulación aritmética de un consumidor síncrono de un servidor "
            "alimentado a ritmo fijo con los tiempos de decisión medidos "
            "(servicio cíclico determinista). No es captura en vivo ni "
            "latencia extremo a extremo: solo modela la capa de decisión."
        ),
        "8fps": simular_consumidor_sincrono(
            muestras_decision, fps=FPS_REFERENCIA
        ),
        "16fps": simular_consumidor_sincrono(
            muestras_decision, fps=FPS_ALTERNATIVO
        ),
    }


# ---------------------------------------------------------------------------
# Equivalencia de decisiones contra S29
# ---------------------------------------------------------------------------


def _cargar_referencia_s29(deps: Mapping[str, Any]) -> dict[str, Any]:
    documento = json.loads(S29_RECALIBRACION.read_text(encoding="utf-8"))
    metadata = documento["metadata"]
    if metadata.get("cache_id") != deps["cache_id"] or metadata.get("split") != deps["split"]:
        raise RuntimeError(
            "el payload S29 no corresponde a la caché/split medidos: "
            f"{metadata.get('cache_id')} / {metadata.get('split')}"
        )
    event_ids = list(metadata["event_ids"])
    predicciones: dict[str, dict[str, bool]] = {}
    for resultado in documento["resultados"]:
        for nombre, etiqueta in S29_ETIQUETAS.items():
            if resultado.get("etiqueta") != etiqueta:
                continue
            valores = list(resultado["predicciones_evento"])
            if len(valores) != len(event_ids):
                raise RuntimeError(
                    f"longitud de predicciones inconsistente en S29 ({etiqueta})"
                )
            predicciones[nombre] = dict(zip(event_ids, (bool(v) for v in valores)))
    faltan = set(S29_ETIQUETAS) - set(predicciones)
    if faltan:
        raise RuntimeError(f"faltan referencias S29: {sorted(faltan)}")
    return {
        "ruta": str(S29_RECALIBRACION.relative_to(ROOT)),
        "cache_id": metadata["cache_id"],
        "split": metadata["split"],
        "etiquetas": dict(S29_ETIQUETAS),
        "predicciones": predicciones,
    }


def _verificar_equivalencia(
    mediciones: Mapping[str, Mapping[str, Any]], referencia: Mapping[str, Any]
) -> dict[str, Any]:
    comprobaciones: dict[str, Any] = {}
    for nombre, medicion in mediciones.items():
        esperado = referencia["predicciones"][nombre]
        observado = medicion["predicciones_evento"]
        discrepancias = [
            {
                "event_id": event_id,
                "esperado_s29": bool(esperado[event_id]),
                "observado": bool(valor),
            }
            for event_id, valor in observado.items()
            if bool(esperado[event_id]) != bool(valor)
        ]
        comprobaciones[nombre] = {
            "etiqueta_s29": S29_ETIQUETAS[nombre],
            "n": len(observado),
            "coincidencias": len(observado) - len(discrepancias),
            "discrepancias": discrepancias,
        }
    return comprobaciones


# ---------------------------------------------------------------------------
# (c) Intento de inferencia YOLO (solo timing, predicciones en memoria)
# ---------------------------------------------------------------------------


def _interpretes_candidatos() -> list[Path]:
    candidatos = [Path(sys.executable)]
    venv = ROOT / ".venv" / "Scripts" / "python.exe"
    if venv.exists():
        candidatos.append(venv)
    for entrada in os.environ.get("PATH", "").split(os.pathsep):
        if not entrada:
            continue
        ruta = Path(entrada) / "python.exe"
        if ruta.exists():
            candidatos.append(ruta)
    vistos: set[str] = set()
    unicos: list[Path] = []
    for candidato in candidatos:
        clave = str(candidato).lower()
        if clave not in vistos:
            vistos.add(clave)
            unicos.append(candidato)
    return unicos


def _comprobar_entorno(interprete: Path) -> dict[str, Any]:
    codigo = (
        "import json\n"
        "datos = {}\n"
        "try:\n"
        "    import torch\n"
        "    datos['torch'] = torch.__version__\n"
        "    datos['cuda_disponible'] = bool(torch.cuda.is_available())\n"
        "except Exception as exc:\n"
        "    datos['torch'] = type(exc).__name__ + ': ' + str(exc)\n"
        "try:\n"
        "    import ultralytics\n"
        "    datos['ultralytics'] = ultralytics.__version__\n"
        "except Exception as exc:\n"
        "    datos['ultralytics'] = type(exc).__name__ + ': ' + str(exc)\n"
        "print(json.dumps(datos))\n"
    )
    registro: dict[str, Any] = {"interprete": str(interprete)}
    try:
        proceso = subprocess.run(
            [str(interprete), "-c", codigo],
            capture_output=True,
            text=True,
            timeout=180,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        registro["error"] = f"{type(exc).__name__}: {exc}"
        return registro
    lineas = [linea for linea in proceso.stdout.splitlines() if linea.strip()]
    if proceso.returncode == 0 and lineas:
        try:
            registro.update(json.loads(lineas[-1]))
        except json.JSONDecodeError:
            registro["error"] = f"salida no JSON: {lineas[-1][:200]}"
    else:
        cola = [linea for linea in proceso.stderr.splitlines() if linea.strip()]
        registro["error"] = (
            f"código {proceso.returncode}: {cola[-1] if cola else 'sin stderr'}"
        )
    return registro


def _fuentes_inferencia(
    eventos: Sequence[tuple[str, Path]], deps: Mapping[str, Any]
) -> dict[str, Any]:
    cabecera = _leer_cabecera(eventos[0][1])
    temporal_dataset_id = (
        cabecera.get("settings", {}).get("temporal_dataset_id")
    )
    if not temporal_dataset_id:
        return {"disponible": False, "causa": "la cabecera de caché no identifica temporal_dataset_id"}
    train_root = ROOT / "artifacts" / "temporal_dataset" / str(temporal_dataset_id) / "train"
    if not train_root.is_dir():
        return {"disponible": False, "causa": f"no existe {train_root}", "train_root": str(train_root)}
    eventos_fuente = []
    for event_id, ruta in eventos[:MIN_EVENTOS_INFERENCIA]:
        cabecera_evento = _leer_cabecera(ruta)
        carpeta = (
            train_root
            / str(cabecera_evento.get("dataset") or "unknown")
            / str(cabecera_evento.get("group") or "")
            / event_id
        )
        imagenes = sorted(carpeta.glob("*.jpg")) if carpeta.is_dir() else []
        eventos_fuente.append(
            {"event_id": event_id, "carpeta": str(carpeta), "n_imagenes": len(imagenes)}
        )
    return {
        "disponible": any(item["n_imagenes"] for item in eventos_fuente),
        "train_root": str(train_root),
        "eventos": eventos_fuente,
    }


def _muestrear_imagenes(
    fuentes: Mapping[str, Any], limite: int
) -> list[Path]:
    eventos = [item for item in fuentes.get("eventos", []) if item["n_imagenes"]]
    if not eventos:
        return []
    cupo, resto = divmod(limite, len(eventos))
    seleccion: list[Path] = []
    for posicion, item in enumerate(eventos):
        k = min(cupo + (1 if posicion < resto else 0), item["n_imagenes"])
        if k < 1:
            continue
        imagenes = sorted(Path(item["carpeta"]).glob("*.jpg"))
        if k == 1:
            indices = [0]
        else:
            indices = [(i * (len(imagenes) - 1)) // (k - 1) for i in range(k)]
        seleccion.extend(imagenes[indice] for indice in indices)
    return seleccion


def _ejecutar_inferencia(
    eventos: Sequence[tuple[str, Path]], deps: Mapping[str, Any]
) -> dict[str, Any]:
    registro: dict[str, Any] = {
        "modelo": str((ROOT / "models" / "best.pt").relative_to(ROOT)),
        "modelo_existe": (ROOT / "models" / "best.pt").is_file(),
        "parametros": {
            "batch": 1,
            "imgsz": 1280,
            "conf": 0.25,
            "persistencia": "ninguna: resultados solo en memoria",
        },
        "fuentes": _fuentes_inferencia(eventos, deps),
        "entornos_comprobados": [
            _comprobar_entorno(interprete)
            for interprete in _interpretes_candidatos()
        ],
        "yolo_cli": shutil.which("yolo"),
        "estado": "omitida",
    }

    try:
        import torch  # noqa: PLC0415
        from ultralytics import YOLO  # noqa: PLC0415
    except Exception as exc:  # registrada, nunca oculta
        registro["causa"] = (
            "el intérprete actual no tiene el runtime de inferencia "
            f"({type(exc).__name__}: {exc}); la comprobación de intérpretes "
            "del PATH figura en entornos_comprobados y no se instalan "
            "dependencias en esta tarea"
        )
        return registro

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    imagenes = _muestrear_imagenes(registro["fuentes"], LIMITE_FRAMES_INFERENCIA)
    if len(imagenes) < MIN_EVENTOS_INFERENCIA:
        registro["causa"] = (
            f"fuentes insuficientes para una muestra representativa: {len(imagenes)} imágenes"
        )
        return registro

    modelo = YOLO(str(ROOT / "models" / "best.pt"))
    muestras: list[float] = []
    inicio_total = time.perf_counter()
    for posicion, imagen in enumerate(imagenes):
        inicio = time.perf_counter_ns()
        resultados = modelo.predict(
            str(imagen),
            imgsz=1280,
            conf=0.25,
            batch=1,
            device=dispositivo,
            verbose=False,
            save=False,
        )
        fin = time.perf_counter_ns()
        del resultados  # nunca se persisten predicciones
        if posicion >= CALENTAMIENTO_INFERENCIA:
            muestras.append((fin - inicio) / 1e6)
    registro.update(
        {
            "estado": "medida",
            "dispositivo": dispositivo,
            "n_frames_solicitados": len(imagenes),
            "n_frames_estadistica": len(muestras),
            "calentamiento_frames": CALENTAMIENTO_INFERENCIA,
            "latencia": resumen_latencias(muestras),
            "muestras_ms": [round(valor, 6) for valor in muestras],
            "duracion_total_s": time.perf_counter() - inicio_total,
        }
    )
    return registro


# ---------------------------------------------------------------------------
# Payload y CSV
# ---------------------------------------------------------------------------


def _entorno_registrado() -> dict[str, Any]:
    claves = (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "CUDA_VISIBLE_DEVICES",
    )
    entorno = {clave: os.environ.get(clave) for clave in claves}
    entorno["python"] = sys.version.split()[0]
    entorno["plataforma"] = platform.platform()
    try:
        head = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        entorno["git_head"] = head.stdout.strip() if head.returncode == 0 else None
    except OSError:
        entorno["git_head"] = None
    return entorno


def _metadata_base(
    eventos: Sequence[tuple[str, Path]],
    conteo_dataset: Mapping[str, int],
    deps: Mapping[str, Any],
) -> dict[str, Any]:
    return {
        "descripcion": (
            "S35/F1: latencia por capas (motor y decodificación) sobre "
            "subconjunto estratificado de la caché train, simulación de "
            "consumidor síncrono a 8/16 FPS e intento de timing YOLO. Sin "
            "persistir predicciones: solo agregados y muestras de tiempo."
        ),
        "fecha": _dt.datetime.now().isoformat(timespec="seconds"),
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "cache_id": deps["cache_id"],
        "cache_root": str(Path(deps["cache_root"]).relative_to(ROOT)),
        "split": deps["split"],
        "presupuesto_ms": PRESUPUESTO_MS,
        "fps_referencia": FPS_REFERENCIA,
        "regla_seleccion": (
            "Por dataset: event_ids ordenados; k=min(5, n) índices "
            "floor(i*(n-1)/(k-1)) (todos si n<=5, índice 0 si k=1); "
            "datasets en orden alfabético. 6 datasets con eventos => 30 eventos."
        ),
        "eventos_por_dataset_disponibles": dict(conteo_dataset),
        "event_ids": [event_id for event_id, _ in eventos],
        "configs": [
            {"nombre": nombre, "overlay": dict(overlay)}
            for nombre, overlay in CONFIGS
        ],
        "calentamiento": (
            "Primer evento del orden determinista excluido de las estadísticas "
            "de latencia (se mide igualmente y cuenta para la equivalencia)."
        ),
        "desviaciones": [
            "La decisión mide solo ShadowRuleEngine.update; la lectura de caché "
            "queda fuera y la conversión de registros a Detection se mide como "
            "capa de decodificación separada.",
            "Una sola pasada secuencial por configuración, sin repeticiones.",
            "La simulación es aritmética sobre tiempos medidos, no captura en "
            "vivo; no incluye captura, inferencia ni latencia extremo a extremo.",
            "Stream completo sin early-stop para medir todos los frames; la "
            "predicción por evento es idéntica al criterio con early-stop.",
        ],
        "entorno": _entorno_registrado(),
    }


def _escribir_csv(payload: Mapping[str, Any]) -> None:
    SALIDA_CSV.parent.mkdir(parents=True, exist_ok=True)
    cabecera = [
        "bloque",
        "config",
        "capa",
        "n",
        "p50_ms",
        "p95_ms",
        "p99_ms",
        "max_ms",
        "media_ms",
        "pct_sobre_125",
        "cola_max_frames",
        "cola_final_frames",
        "nota",
    ]
    filas: list[list[Any]] = []
    motor = payload.get("motor", {})
    for nombre in (nombre for nombre, _ in CONFIGS):
        if nombre not in motor:
            continue
        for capa in ("decision", "decodificacion"):
            resumen = motor[nombre][capa]
            filas.append(
                [
                    "motor",
                    nombre,
                    capa,
                    resumen["n"],
                    resumen["p50_ms"],
                    resumen["p95_ms"],
                    resumen["p99_ms"],
                    resumen["max_ms"],
                    resumen["media_ms"],
                    resumen["pct_sobre_presupuesto"],
                    "",
                    "",
                    "",
                ]
            )
    simulacion = payload.get("simulacion", {})
    for nombre in (nombre for nombre, _ in CONFIGS):
        if nombre not in simulacion:
            continue
        for ritmo in ("8fps", "16fps"):
            datos = simulacion[nombre][ritmo]
            filas.append(
                [
                    "simulacion",
                    nombre,
                    ritmo,
                    datos["n_frames"],
                    datos["lateness_p50_ms"],
                    datos["lateness_p95_ms"],
                    "",
                    datos["lateness_max_ms"],
                    datos["lateness_media_ms"],
                    "",
                    datos["cola_max_frames"],
                    datos["cola_final_frames"],
                    f"capacidad={datos['capacidad_fps']:.1f}fps; "
                    f"a_tiempo={datos['procesados_a_tiempo']}/{datos['procesados']}",
                ]
            )
    equivalencia = payload.get("equivalencia_s29", {})
    if "comprobaciones" in equivalencia:
        for nombre, comprobacion in equivalencia["comprobaciones"].items():
            filas.append(
                [
                    "equivalencia",
                    nombre,
                    "eventos",
                    comprobacion["n"],
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    f"{comprobacion['coincidencias']}/{comprobacion['n']} "
                    f"coinciden con S29 ({comprobacion['etiqueta_s29']})",
                ]
            )
    inferencia = payload.get("inferencia_yolo", {})
    if inferencia:
        if inferencia.get("estado") == "medida":
            latencia = inferencia["latencia"]
            filas.append(
                [
                    "inferencia",
                    "yolo",
                    "predict",
                    latencia["n"],
                    latencia["p50_ms"],
                    latencia["p95_ms"],
                    latencia["p99_ms"],
                    latencia["max_ms"],
                    latencia["media_ms"],
                    "",
                    "",
                    "",
                    f"dispositivo={inferencia['dispositivo']}",
                ]
            )
        else:
            filas.append(
                [
                    "inferencia",
                    "yolo",
                    "omitida",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    str(inferencia.get("causa", ""))[:200],
                ]
            )
    with SALIDA_CSV.open("w", encoding="utf-8", newline="") as destino:
        escritor = csv.writer(destino)
        escritor.writerow(cabecera)
        escritor.writerows(filas)


def _escribir_payload(payload: Mapping[str, Any]) -> None:
    SALIDA_JSON.parent.mkdir(parents=True, exist_ok=True)
    SALIDA_JSON.write_text(
        json.dumps(payload, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    _escribir_csv(payload)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "S35/F1: mide latencia del motor por frame, simula un consumidor "
            "síncrono a 8/16 FPS e intenta timing YOLO sin persistir "
            "predicciones."
        )
    )
    parser.add_argument(
        "--paso",
        choices=("todo", "motor", "inferencia"),
        default="todo",
        help="paso a ejecutar; 'inferencia' reutiliza el payload existente",
    )
    args = parser.parse_args(argv)

    deps = _importar_dependencias()
    eventos, conteo_dataset = _preparar_eventos(deps)

    if args.paso == "inferencia":
        if not SALIDA_JSON.is_file():
            print(
                f"ERROR: --paso inferencia necesita un payload previo en {SALIDA_JSON}",
                file=sys.stderr,
            )
            return 1
        payload = json.loads(SALIDA_JSON.read_text(encoding="utf-8"))
    else:
        payload = {"metadata": _metadata_base(eventos, conteo_dataset, deps)}
        inicio = time.perf_counter()
        mediciones: dict[str, Any] = {}
        simulaciones: dict[str, Any] = {}
        for nombre, overlay in CONFIGS:
            medicion = _medir_configuracion(nombre, overlay, eventos, deps)
            mediciones[nombre] = medicion
            simulaciones[nombre] = _simulaciones(medicion["muestras_decision_ms"])
        referencia = _cargar_referencia_s29(deps)
        comprobaciones = _verificar_equivalencia(mediciones, referencia)
        discrepancias = [
            (nombre, item)
            for nombre, comprobacion in comprobaciones.items()
            for item in comprobacion["discrepancias"]
        ]
        if discrepancias:
            print(
                "ERROR: la medición no reproduce las decisiones de S29; "
                f"abortada sin salidas: {discrepancias[:5]}",
                file=sys.stderr,
            )
            return 1
        payload["motor"] = mediciones
        payload["simulacion"] = simulaciones
        payload["equivalencia_s29"] = {
            "fuente": referencia["ruta"],
            "cache_id": referencia["cache_id"],
            "split": referencia["split"],
            "comprobaciones": comprobaciones,
        }
        payload["metadata"]["duracion_motor_s"] = time.perf_counter() - inicio

    if args.paso in ("todo", "inferencia"):
        payload["inferencia_yolo"] = _ejecutar_inferencia(eventos, deps)

    _escribir_payload(payload)
    print(f"OK: escrito {SALIDA_JSON} y {SALIDA_CSV}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
