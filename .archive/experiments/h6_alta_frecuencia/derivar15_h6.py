"""Deriva caché a 15 FPS (rejilla entera) desde la corregida ≤30, sin inferencia.

Identidad nueva y política declarada (nunca mezcla con la maestra):
settings = settings maestros con sample_fps=15.0 + sampling_policy
h6_integer_grid_15fps_v1 + derived_from_cache_id (corregida e2ac23d3…).
Escribe cache15/<nuevo_id>/ vía write_prediction_event (header/footer validos).
"""

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "src", ROOT / "scripts", HERE):
    sys.path.insert(0, str(p))

from evaluar_reglas_cacheadas import _read_event_cache  # noqa: E402
from entrega_v2.experimentacion.prediction_cache import write_prediction_event  # noqa: E402
from entrega_v2.experimentacion.predicciones import manifest_events_sha256  # noqa: E402
from rejilla_h6 import seleccionar_registros  # noqa: E402
import extraer_maestra_h6 as ex  # noqa: E402

DERIVED_ID = "e2ac23d3e277491b40c36f07e8400f37a799e198aa212d5997953f34f041c0e6"
DERIVED_DIR = HERE / "cache_corregida" / DERIVED_ID / "train"
ROOT15 = HERE / "cache15"
POLICY = "h6_integer_grid_15fps_v1"


def main() -> int:
    inicio = time.perf_counter()
    with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
        ids = [f["event_id"] for f in csv.DictReader(fh)]
    congelados = ex.cargar_congelados()
    manifest_sha = manifest_events_sha256(congelados)
    rutas = {}
    for ruta in DERIVED_DIR.rglob("*.jsonl"):
        if not ruta.name.endswith(".partial"):
            rutas[ruta.stem] = ruta
    assert len(rutas) == 670, len(rutas)
    header0, _ = _read_event_cache(next(iter(rutas.values())), cache_id=DERIVED_ID, split="train")
    settings = dict(header0["settings"])
    settings.update({"sample_fps": 15.0, "sampling_policy": POLICY,
                     "derived_from_cache_id": DERIVED_ID})
    identidad = {"schema_version": 1, "settings": settings, "manifest_sha256": manifest_sha}
    cache_id = hashlib.sha256(json.dumps(
        identidad, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()).hexdigest()
    print(f"cache15_id={cache_id}", flush=True)
    total = 0
    for i, eid in enumerate(ids, 1):
        header, frames = _read_event_cache(rutas[eid], cache_id=DERIVED_ID, split="train")
        elegidos = seleccionar_registros(list(frames), 15.0)
        total += len(elegidos)
        event = {k: header.get(k) for k in
                 ("event_id", "dataset", "subject", "group", "split", "label")}
        event["source_type"] = "video"

        def gen(elegidos=elegidos):
            for f in elegidos:
                yield int(f["frame_index"]), int(f["timestamp_ns"]), list(f.get("detections") or [])
        write_prediction_event(cache_root=ROOT15, cache_id=cache_id, event=event,
                               source_sha256=header["source_sha256"],
                               settings=settings, frames=gen())
        if i % 100 == 0:
            print(f"{i}/670 frames={total} ({time.perf_counter() - inicio:.0f}s)", flush=True)
    print(f"total frames15={total} cache_id={cache_id} en {time.perf_counter() - inicio:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
