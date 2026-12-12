"""Verificación FPS piloto: configurado (header) vs nativo (cabecera)
vs efectivo (caché: frames/span, dt p50, stride de frame_index)."""

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from evaluar_reglas_cacheadas import _read_event_cache  # noqa: E402

CACHE_ID = "0ce6e8d9346355031352fdbf496e7a4713a56f5e12d7d9d6987217cd43bb2254"
CACHE_DIR = HERE / "cache_maestra" / CACHE_ID / "train"

inv = {r["event_id"]: r for r in json.loads(
    (HERE / "inventario_fuentes.json").read_text(encoding="utf-8"))["eventos"]}

import csv as _csv
with (HERE / "manifest_piloto48.csv").open(encoding="utf-8") as _fh:
    PILOTO = {f["event_id"] for f in _csv.DictReader(_fh)}

filas = []
settings_global = None
for ruta in sorted(CACHE_DIR.rglob("*.jsonl")):
    if ruta.name.endswith(".partial") or ruta.stem not in PILOTO:
        continue
    header, frames = _read_event_cache(ruta, cache_id=CACHE_ID, split="train")
    settings_global = header.get("settings")
    eid = str(header["event_id"])
    ts = [int(f["timestamp_ns"]) for f in frames]
    idx = [int(f["frame_index"]) for f in frames]
    dts = [(b - a) / 1e6 for a, b in zip(ts, ts[1:])]
    strides = [b - a for a, b in zip(idx, idx[1:])]
    span = (ts[-1] - ts[0]) / 1e9 if len(ts) > 1 else 0.0
    nativo = inv.get(eid, {})
    filas.append({
        "event_id": eid, "dataset": header.get("dataset"),
        "fps_nativo_cabecera": nativo.get("fps_cabecera") or nativo.get("fps_efectivo_csv"),
        "frames_cache": len(frames), "span_s": round(span, 2),
        "fps_efectivo_span": round(len(frames) / span, 2) if span > 0 else None,
        "dt_p50_ms": round(statistics.median(dts), 2) if dts else None,
        "stride_mediano": statistics.median(strides) if strides else None,
        "esperado_rejilla30": round(span * 30) if span > 0 else None,
    })

print("settings en header:", json.dumps(settings_global, sort_keys=True)[:300])
por_ds = defaultdict(list)
for f in filas:
    por_ds[f["dataset"]].append(f)
for ds in sorted(por_ds):
    sub = por_ds[ds]
    nat = [f["fps_nativo_cabecera"] for f in sub if f["fps_nativo_cabecera"]]
    eff = [f["fps_efectivo_span"] for f in sub if f["fps_efectivo_span"]]
    dts = [f["dt_p50_ms"] for f in sub if f["dt_p50_ms"]]
    print(f"{ds}: n={len(sub)} nativo[min/med/max]={min(nat):.1f}/{statistics.median(nat):.1f}/{max(nat):.1f} "
          f"efectivo_span_med={statistics.median(eff):.2f} dt_p50_med={statistics.median(dts):.2f}ms "
          f"(~{1000/statistics.median(dts):.1f} FPS por dt)")

print("\nFuentes nativas >30 FPS en el piloto:")
for f in filas:
    if (f["fps_nativo_cabecera"] or 0) > 30.5:
        print(f"  {f['event_id']} nativo={f['fps_nativo_cabecera']:.1f} cacheados={f['frames_cache']} "
              f"efectivo={f['fps_efectivo_span']} dt_p50={f['dt_p50_ms']}ms stride={f['stride_mediano']} "
              f"esperado~{f['esperado_rejilla30']}")

print("\nDesviación vs rejilla 30 (efectivo vs span*30):")
for f in filas:
    if f["esperado_rejilla30"] and abs(f["frames_cache"] - f["esperado_rejilla30"]) > max(3, 0.12 * f["esperado_rejilla30"]):
        print(f"  {f['event_id']} ({f['dataset']}) nativo={f['fps_nativo_cabecera']} "
              f"frames={f['frames_cache']} esperado~{f['esperado_rejilla30']} efectivo={f['fps_efectivo_span']}")

print("\nPrimeros pares (frame_index, dt_ms) en las 3 irregulares + B_M_102:")
for ruta in sorted(CACHE_DIR.rglob("*.jsonl")):
    if ruta.stem in ("fallvision__f_raw_b_1__B_D_0016", "fallvision__f_raw_b_1__B_D_0027",
                     "fallvision__f_raw_s_2__S_M_106", "fallvision__nf_raw_b_3__B_M_102"):
        _h, _frames = _read_event_cache(ruta, cache_id=CACHE_ID, split="train")
        _idx = [int(f["frame_index"]) for f in _frames]
        _ts = [int(f["timestamp_ns"]) for f in _frames]
        _pares = [( _idx[i], round((_ts[i] - _ts[i-1]) / 1e6, 2) if i else 0.0) for i in range(min(24, len(_idx)))]
        print(f"  {_h['event_id']}: ts0={_ts[0]} pares={_pares}")

print("\nDetalle por evento (orden dataset):")
for f in sorted(filas, key=lambda x: (x["dataset"], x["event_id"])):
    print(f"  {f['dataset']:10s} nat={f['fps_nativo_cabecera']!s:>7} eff={f['fps_efectivo_span']!s:>7} "
          f"dt_p50={f['dt_p50_ms']!s:>7}ms stride={f['stride_mediano']!s:>5} frames={f['frames_cache']}")
