"""H6.7: secuencias por track (canales v2 de R2) desde la caché corregida.

Reutiliza `_canales` de generar_secuencias_r2.py y el tracker de
trazar_cache_tracks, pero la fuente es la caché corregida H6 derivada a la
frecuencia objetivo con rejilla entera (8 FPS o máxima ≤30). Misma duración
real de ventana en ambas frecuencias (ver ventanas_h6 en gru_h6.py).

Uso: python secuencias_h6.py --fps 8|max [--max-eventos N] [--salida nombre.npz]
"""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / "experiments/revision",
          ROOT / "experiments/s25_motor", ROOT / "experiments/s43", HERE):
    sys.path.insert(0, str(p))

import numpy as np  # noqa: E402
from evaluar_reglas_cacheadas import _read_event_cache  # noqa: E402
from generar_secuencias_r2 import _canales  # noqa: E402
from experiments.s25_motor.trazar_cache_tracks import motor_con_overlay, trazar_evento  # noqa: E402
from rejilla_h6 import seleccionar_registros  # noqa: E402

DERIVED_ID = "e2ac23d3e277491b40c36f07e8400f37a799e198aa212d5997953f34f041c0e6"
DERIVED_DIR = HERE / "cache_corregida" / DERIVED_ID / "train"
GAP_MAX_S = 1.0
N_CANALES = 65


def cargar_eventos():
    eventos = []
    with (HERE / "folds_h6.csv").open(encoding="utf-8") as fh:
        for fila in csv.DictReader(fh):
            eventos.append(fila)
    return eventos


def construir(fps_objetivo, ids_eventos):
    """Devuelve dict tipo secuencias_r2.npz para los eventos pedidos."""
    rutas = {}
    for ruta in DERIVED_DIR.rglob("*.jsonl"):
        if not ruta.name.endswith(".partial"):
            rutas[ruta.stem] = ruta
    info = {f["event_id"]: f for f in cargar_eventos()}
    orden = [e for e in ids_eventos if e in rutas]
    indice_evento = {e: i for i, e in enumerate(orden)}
    pasos_x, pasos_ts, seg_evento, seg_offsets = [], [], [], [0]
    seg_frame_fin, seg_ts_fin, seg_ts_ini = [], [], []
    for event_id in orden:
        header, frames = _read_event_cache(rutas[event_id], cache_id=DERIVED_ID, split="train")
        frames = seleccionar_registros(list(frames), fps_objetivo)
        por_track = defaultdict(list)
        ultimo_ts, vel_previa = {}, defaultdict(dict)
        for record in trazar_evento(header, frames, lambda: motor_con_overlay(None)):
            if record["record_kind"] != "track":
                continue
            tid = record["track_id"]
            ts = record["timestamp_ns"]
            dt_s = (ts - ultimo_ts[tid]) / 1e9 if tid in ultimo_ts else 0.0
            ultimo_ts[tid] = ts
            canales = _canales(record, dt_s, vel_previa[tid])
            por_track[tid].append((record["frame_index"], ts, canales))
        for _tid, pasos in sorted(por_track.items()):
            inicio = 0
            for i in range(1, len(pasos) + 1):
                corte = i == len(pasos) or (pasos[i][1] - pasos[i - 1][1]) / 1e9 > GAP_MAX_S
                if corte:
                    segmento = pasos[inicio:i]
                    if len(segmento) >= 2:
                        for _fi, _ts, vec in segmento:
                            pasos_x.append(vec)
                            pasos_ts.append(_ts)
                        seg_evento.append(indice_evento[event_id])
                        seg_offsets.append(len(pasos_x))
                        seg_frame_fin.append(segmento[-1][0])
                        seg_ts_fin.append(segmento[-1][1])
                        seg_ts_ini.append(segmento[0][1])
                    inicio = i
    X = np.stack(pasos_x).astype(np.float32) if pasos_x else np.zeros((0, N_CANALES), np.float32)
    return {
        "X": X,
        "pasos_ts": np.array(pasos_ts, dtype=np.int64),
        "seg_evento": np.array(seg_evento, dtype=np.int32),
        "seg_offsets": np.array(seg_offsets, dtype=np.int64),
        "seg_frame_fin": np.array(seg_frame_fin, dtype=np.int64),
        "seg_ts_fin": np.array(seg_ts_fin, dtype=np.int64),
        "seg_ts_ini": np.array(seg_ts_ini, dtype=np.int64),
        "eventos": np.array(orden),
        "evento_label": np.array([int(info[e]["label"] == "fall") for e in orden], dtype=np.int8),
        "evento_group": np.array([info[e]["group_g1"] for e in orden]),
        "evento_g2": np.array([info[e]["group_g2"] for e in orden]),
        "evento_fold": np.array([int(info[e]["fold_g1"]) for e in orden], dtype=np.int16),
        "evento_fold_g2": np.array([int(info[e]["fold_g2"]) for e in orden], dtype=np.int16),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fps", choices=("8", "max"), required=True)
    parser.add_argument("--max-eventos", type=int, default=None)
    parser.add_argument("--salida", default=None)
    args = parser.parse_args()
    ids = [f["event_id"] for f in cargar_eventos()]
    if args.max_eventos:
        ids = ids[:args.max_eventos]
    fps_obj = 8.0 if args.fps == "8" else None
    datos = construir(fps_obj, ids)
    nombre = args.salida or f"secuencias_h6_{args.fps}.npz"
    salida = HERE / "salidas" / nombre
    salida.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(salida, **datos)
    print(f"pasos={datos['X'].shape} segmentos={len(datos['seg_evento'])} eventos={len(datos['eventos'])} -> {salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
