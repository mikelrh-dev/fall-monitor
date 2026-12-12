"""H6: caché derivada corregida (rejilla entera) desde la maestra flotante.

La maestra `cache_maestra/<MASTER_ID>` se extrajo con la rejilla flotante de
src (sample_fps=30): en bordes exactos retiene de más (superconjunto). Aquí
se re-seleccionan los frames almacenados con rejilla racional exacta
(rejilla_h6) SIN nueva inferencia y se escribe una caché NUEVA con identidad
propia (settings + sampling_policy + derived_from). La maestra no se toca;
nunca se mezclan políticas bajo el mismo identificador.

Uso:
  python derivar_cache_corregida.py --ids piloto [--solo-auditar]
  python derivar_cache_corregida.py --ids full   [--solo-auditar]
"""

import argparse
import csv
import hashlib
import json
import statistics
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "src", ROOT / "scripts", HERE):
    sys.path.insert(0, str(p))

from evaluar_reglas_cacheadas import _read_event_cache  # noqa: E402
from entrega_v2.experimentacion.prediction_cache import write_prediction_event  # noqa: E402
from entrega_v2.experimentacion.predicciones import manifest_events_sha256  # noqa: E402
from rejilla_h6 import indices_seleccionados  # noqa: E402
import extraer_maestra_h6 as ex  # noqa: E402

MASTER_ID = "0ce6e8d9346355031352fdbf496e7a4713a56f5e12d7d9d6987217cd43bb2254"
MASTER_DIR = HERE / "cache_maestra" / MASTER_ID / "train"
DERIVED_ROOT = HERE / "cache_corregida"
POLICY = "h6_integer_grid_v1"


def identidad_derivada(settings_master, manifest_sha):
    settings = dict(settings_master)
    settings["sampling_policy"] = POLICY
    settings["derived_from_cache_id"] = MASTER_ID
    identity = {"schema_version": 1, "settings": settings, "manifest_sha256": manifest_sha}
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode()).hexdigest(), settings


def localizar(ids):
    rutas = {}
    for ruta in MASTER_DIR.rglob("*.jsonl"):
        if not ruta.name.endswith(".partial") and ruta.stem in ids:
            rutas[ruta.stem] = ruta
    return rutas


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", choices=("piloto", "full"), required=True)
    parser.add_argument("--solo-auditar", action="store_true")
    args = parser.parse_args()

    if args.ids == "piloto":
        with (HERE / "manifest_piloto48.csv").open(encoding="utf-8") as fh:
            ids = [f["event_id"] for f in csv.DictReader(fh)]
    else:
        with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
            ids = [f["event_id"] for f in csv.DictReader(fh)]

    congelados = ex.cargar_congelados()
    manifest_sha = manifest_events_sha256(congelados)
    rutas = localizar(set(ids))
    pendientes = [i for i in ids if i not in rutas]

    # Settings maestros desde una cabecera real (verificación de política).
    algun_header, _ = _read_event_cache(next(iter(rutas.values())), cache_id=MASTER_ID, split="train")
    settings_master = algun_header["settings"]
    assert settings_master["sample_fps"] == 30.0 and settings_master["confidence"] == 0.1, settings_master
    derived_id, settings_derived = identidad_derivada(settings_master, manifest_sha)
    print(f"master={MASTER_ID}\nderived={derived_id} policy={POLICY}")
    print(f"ids pedidos={len(ids)} presentes={len(rutas)} pendientes={len(pendientes)}")

    auditoria = []
    for eid in ids:
        if eid not in rutas:
            continue
        header, frames = _read_event_cache(rutas[eid], cache_id=MASTER_ID, split="train")
        ts = [int(f["timestamp_ns"]) for f in frames]
        pos = indices_seleccionados(ts, 30.0)
        elegidos = [frames[i] for i in pos]
        ts_d = [int(f["timestamp_ns"]) for f in elegidos]
        span = (ts_d[-1] - ts_d[0]) / 1e9 if len(ts_d) > 1 else 0.0
        dts = [(b - a) / 1e6 for a, b in zip(ts_d, ts_d[1:])]
        strides = [int(elegidos[i]["frame_index"]) - int(elegidos[i - 1]["frame_index"])
                   for i in range(1, len(elegidos))]
        registro = {
            "event_id": eid, "dataset": header.get("dataset"), "label": header.get("label"),
            "frames_master": len(frames), "frames_derivada": len(elegidos),
            "descartados_por_correccion": len(frames) - len(elegidos),
            "afectado": len(frames) != len(elegidos),
            "fps_efectivo_derivada": round(len(elegidos) / span, 2) if span > 0 else None,
            "dt_p50_derivada_ms": round(statistics.median(dts), 2) if dts else None,
            "stride_mediano_derivada": statistics.median(strides) if strides else None,
        }
        auditoria.append(registro)
        if not args.solo_auditar:
            event = {k: header.get(k) for k in
                     ("event_id", "dataset", "subject", "group", "split", "label")}
            event["source_type"] = "video"
            def gen(elegidos=elegidos):
                for f in elegidos:
                    yield int(f["frame_index"]), int(f["timestamp_ns"]), list(f.get("detections") or [])
            write_prediction_event(
                cache_root=DERIVED_ROOT, cache_id=derived_id, event=event,
                source_sha256=header["source_sha256"], settings=settings_derived,
                frames=gen())

    afectados = [a for a in auditoria if a["afectado"]]
    salida = HERE / "salidas" / f"auditoria_rejilla_{args.ids}.json"
    salida.write_text(json.dumps({
        "master_cache_id": MASTER_ID, "derived_cache_id": derived_id, "policy": POLICY,
        "ids_pedidos": len(ids), "pendientes": pendientes,
        "n_auditados": len(auditoria), "n_afectados": len(afectados),
        "afectados": afectados, "detalle": auditoria,
    }, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"auditados={len(auditoria)} afectados={len(afectados)}")
    for a in afectados:
        print(f"  AFECTADO {a['event_id']} master={a['frames_master']} derivada={a['frames_derivada']} "
              f"fps_eff_derivada={a['fps_efectivo_derivada']} dt_p50={a['dt_p50_derivada_ms']}ms stride={a['stride_mediano_derivada']}")
    print(f"escrito {salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
