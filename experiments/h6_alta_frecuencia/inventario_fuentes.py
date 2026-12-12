"""H6.0: inventario de fuentes train (solo cabeceras) y allowlist H6 congelada.

No decodifica fotogramas completos: FPS/conteo de cabecera OpenCV para vídeo
y estadística del CSV de tiempos para URFall. Escribe en el namespace H6:
manifest_train670.csv, inventario_fuentes.json.
"""

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from entrega_v2.experimentacion.predicciones import load_video_events  # noqa: E402
from entrega_v2.experimentacion.fuentes_video import read_timestamp_table  # noqa: E402

VIDEO_ROOT = Path(r"C:\Users\mikel\Documents\pose-fall-monitor\data")
EXCLUIDOS = {
    "le2i__Coffee_room_01_video_3", "le2i__Coffee_room_01_video_30",
    "le2i__Coffee_room_01_video_46", "le2i__Coffee_room_01_video_5",
}
CACHE_E66D = ROOT / "artifacts/prediction_cache/e66d211ffbc21b3d574c2a3822b96aefa39889968385ca29baff23b27e9a1213/train"


def main() -> int:
    import cv2

    eventos = load_video_events(
        ROOT / "data/manifests/splits_v4.csv", VIDEO_ROOT, split="train",
        event_allowlist_path=ROOT / "data/manifests/keypoints_l1280_split_v4.csv",
    )
    cache_ids = {p.stem for p in CACHE_E66D.rglob("*.jsonl") if not p.name.endswith(".partial")}
    congelados = [e for e in eventos if e["event_id"] in cache_ids and e["event_id"] not in EXCLUIDOS]
    assert len(congelados) == 670, len(congelados)
    assert not (set(EXCLUIDOS) & cache_ids)

    filas = []
    man_path = HERE / "manifest_train670.csv"
    with man_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["event_id", "dataset", "subject", "group", "split", "label", "source_type"])
        for e in congelados:
            w.writerow([e["event_id"], e["dataset"], e["subject"], e["group"], e["split"], e["label"], e["source_type"]])

    inventario = []
    for e in congelados:
        reg = {"event_id": e["event_id"], "dataset": e["dataset"], "label": e["label"],
               "subject": e["subject"], "group": e["group"], "source_type": e["source_type"],
               "n_frames_source_manifest": e.get("n_frames_source"), "duracion_s_manifest": e.get("duracion_s")}
        if e["source_type"] == "urfall_zip_sequence":
            ts = read_timestamp_table(e["timestamp_path"])
            vals = sorted(ts.values())
            with ZipFile(e["video_path"]) as z:
                pngs = sum(1 for m in z.infolist() if m.filename.lower().endswith(".png"))
            span_s = (vals[-1] - vals[0]) / 1000.0 if len(vals) > 1 else 0.0
            reg.update({"png_en_zip": pngs, "frames_con_ts": len(vals),
                        "fps_efectivo_csv": round(len(vals) / span_s, 3) if span_s > 0 else None,
                        "duracion_s_csv": round(span_s, 3)})
        else:
            cap = cv2.VideoCapture(str(e["video_path"]))
            reg.update({
                "fps_cabecera": float(cap.get(cv2.CAP_PROP_FPS)),
                "n_frames_cabecera": int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                "ancho": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                "alto": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            })
            cap.release()
        inventario.append(reg)

    man_sha = hashlib.sha256(man_path.read_bytes()).hexdigest()
    salida = HERE / "inventario_fuentes.json"
    salida.write_text(json.dumps({
        "n_eventos": len(inventario), "manifest_sha256": man_sha,
        "excluidos_fuera_de_cache": sorted(EXCLUIDOS),
        "por_dataset": dict(Counter(r["dataset"] for r in inventario)),
        "por_label": dict(Counter(r["label"] for r in inventario)),
        "eventos": inventario,
    }, indent=1, ensure_ascii=False), encoding="utf-8")

    fps_vals = [r["fps_cabecera"] for r in inventario if r.get("fps_cabecera")]
    fps_vals += [r["fps_efectivo_csv"] for r in inventario if r.get("fps_efectivo_csv")]
    fps_vals = sorted(v for v in fps_vals if v > 0)
    def pct(p):
        return round(fps_vals[min(len(fps_vals) - 1, int(p * len(fps_vals)))], 2)
    print(f"eventos={len(inventario)} manifest_sha256={man_sha}")
    print("por_dataset:", dict(Counter(r["dataset"] for r in inventario)))
    print("por_label:", dict(Counter(r["label"] for r in inventario)))
    print(f"fps efectivos: min={fps_vals[0]} p25={pct(.25)} p50={pct(.5)} p75={pct(.75)} p95={pct(.95)} max={fps_vals[-1]}")
    print("eventos fps>30.5:", sum(1 for v in fps_vals if v > 30.5), "| fps<14:", sum(1 for v in fps_vals if v < 14))
    for ds in sorted(set(r["dataset"] for r in inventario)):
        sub = [r.get("fps_cabecera") or r.get("fps_efectivo_csv") for r in inventario if r["dataset"] == ds]
        sub = sorted(v for v in sub if v)
        print(ds, "n=", len(sub), "fps min/max:", sub[0], sub[-1], "unicos:", sorted(set(round(v,1) for v in sub))[:8])
    print(f"escrito {salida}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
