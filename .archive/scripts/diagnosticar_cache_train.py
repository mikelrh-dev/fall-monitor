"""Diagnóstico inicial en CPU sobre la caché completa de train.

Lee la caché JSONL en streaming (una línea por fotograma), convierte cada
registro a ``Detection`` con el mismo conversor que ``evaluar_reglas_cacheadas``
y alimenta el ``ShadowRuleEngine`` actual sin modificar sus parámetros.
No carga YOLO ni usa GPU. Escribe un CSV resumido por evento para elegir
la selección definitiva del reproductor cacheado.

La salida por defecto se escribe en ``data/manifests/diagnostico_eventos_train.csv``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from entrega_v2.contracts import Detection, Keypoint  # noqa: E402
from entrega_v2.reglas.clasificador_postura import Posture  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402

CACHE_ROOT = ROOT / "artifacts" / "prediction_cache" / "b2c1b714c9664fb466d63c0454589ae4d30a14e0470eca5e36310f883724eb96" / "train"
SPLITS = ROOT / "data" / "manifests" / "splits_v4.csv"
DEFAULT_OUT = ROOT / "data" / "manifests" / "diagnostico_eventos_train.csv"
BODY_IDX = (5, 6, 11, 12, 13, 14, 15, 16)


def detection_from_record(record):
    return Detection(
        bbox=tuple(record["bbox_xyxy"]),
        confidence=record["confidence"],
        keypoints=tuple(Keypoint(x=p[0], y=p[1], confidence=p[2]) for p in record["keypoints"]),
    )


def diagnose_file(path, *, expected_cache_id, engine_factory=ShadowRuleEngine):
    engine = engine_factory()
    header = None
    frames = 0
    pred_fall = False
    first_event_ns = None
    raw = Counter(); stab = Counter(); fall_status = Counter()
    reasons = Counter(); track_reasons = Counter()
    no_det = 0; multi = 0; low_body = 0; tracked = 0
    min_body_conf_sum = None
    transitions = 0; prev_stab = None
    max_gap_ns = 0; prev_ts = None
    fall_event_ns = None
    lying_frames = 0
    kconf = 0.5
    try:
        with path.open(encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                t = rec.get("type")
                if t == "header":
                    header = rec
                    if header.get("cache_id") != expected_cache_id:
                        raise ValueError(f"cache_id distinto en {path}")
                    if header.get("split") != "train":
                        raise ValueError(f"split no train en {path}")
                    continue
                if t == "complete":
                    if rec.get("frame_count") != frames:
                        raise ValueError(f"frame_count no coincide en {path}")
                    break
                if t != "frame":
                    continue
                ts = int(rec["timestamp_ns"])
                if prev_ts is not None:
                    if ts <= prev_ts:
                        raise ValueError(f"timestamp no monotono en {path}")
                    max_gap_ns = max(max_gap_ns, ts - prev_ts)
                prev_ts = ts
                if first_event_ns is None:
                    first_event_ns = ts
                frames += 1
                dets_raw = rec.get("detections") or []
                dets = tuple(detection_from_record(r) for r in dets_raw)
                if not dets:
                    no_det += 1
                if len(dets) > 1:
                    multi += 1
                # keypoints poco fiables: cuerpo < kconf en la mejor deteccion
                if dets:
                    best = max(dets, key=lambda d: d.confidence)
                    body = [best.keypoints[i].confidence for i in BODY_IDX if i < len(best.keypoints)]
                    if body:
                        s = sum(body)
                        min_body_conf_sum = s if min_body_conf_sum is None else min(min_body_conf_sum, s)
                        if sum(1 for c in body if c < kconf) >= 4:
                            low_body += 1
                upd = engine.update(dets, event_ns=ts, session_id=header["event_id"] if header else str(path))
                if upd.tracking.detection is not None:
                    tracked += 1
                if upd.tracking.reason:
                    track_reasons[upd.tracking.reason] += 1
                if upd.raw_posture is not None:
                    raw[upd.raw_posture.posture.value] += 1
                    if upd.raw_posture.reason:
                        reasons[upd.raw_posture.reason] += 1
                else:
                    raw["ABSTAIN"] += 1
                stab[upd.stabilized_posture.posture.value] += 1
                fall_status[upd.fall.status.value] += 1
                if upd.fall.reason:
                    reasons[f"fall:{upd.fall.reason}"] += 1
                if upd.fall.event is not None and not pred_fall:
                    pred_fall = True
                    fall_event_ns = upd.fall.event.event_ns
                cur = upd.stabilized_posture.posture.value
                if prev_stab is not None and cur != prev_stab:
                    transitions += 1
                prev_stab = cur
                if cur == "LYING":
                    lying_frames += 1
    except Exception as e:
        return {"event_id": path.stem, "error": repr(e), "frames": frames}
    total = frames or 1
    label = header.get("label", "") if header else ""
    unknown_rate = raw.get("UNKNOWN", 0) / total
    abstain_rate = raw.get("ABSTAIN", 0) / total
    # clasificacion por evento (solo train, para diagnostico visual; no calibracion)
    if label == "fall":
        outcome = "fall_detectada" if pred_fall else "fall_no_detectada"
    elif label == "not_fallen":
        outcome = "falso_positivo" if pred_fall else "adl_sin_aviso"
    elif label == "mixed":
        outcome = "mixed_con_aviso" if pred_fall else "mixed_sin_aviso"
    else:
        outcome = "sin_etiqueta"
    flags = []
    if unknown_rate >= 0.30: flags.append("exceso_unknown")
    if abstain_rate >= 0.30: flags.append("exceso_abstencion")
    if no_det / total >= 0.30: flags.append("sin_deteccion_frecuente")
    if multi / total >= 0.20: flags.append("multideteccion")
    if low_body / total >= 0.30: flags.append("keypoints_poco_fiables")
    if tracked / total < 0.70 and frames: flags.append("perdida_seguimiento")
    if transitions >= 8: flags.append("transiciones_frecuentes")
    if outcome == "fall_no_detectada" and lying_frames == 0: flags.append("fall_sin_lying")
    if outcome == "fall_no_detectada" and lying_frames > 0: flags.append("fall_lying_sin_confirmar")
    return {
        "event_id": header["event_id"] if header else path.stem,
        "dataset": header.get("dataset", "") if header else "",
        "label": label,
        "subject": header.get("subject", "") if header else "",
        "group": header.get("group", "") if header else "",
        "frames": frames,
        "pred_fall": pred_fall,
        "fall_event_s": round(fall_event_ns / 1e9, 3) if fall_event_ns is not None else "",
        "outcome": outcome,
        "unknown_rate": round(unknown_rate, 4),
        "abstain_rate": round(abstain_rate, 4),
        "no_det_rate": round(no_det / total, 4),
        "multi_rate": round(multi / total, 4),
        "low_body_rate": round(low_body / total, 4),
        "tracked_rate": round(tracked / total, 4),
        "lying_frames": lying_frames,
        "transitions": transitions,
        "max_gap_ms": round(max_gap_ns / 1e6, 1),
        "raw_postures": json.dumps(dict(raw), ensure_ascii=False),
        "stab_postures": json.dumps(dict(stab), ensure_ascii=False),
        "fall_status": json.dumps(dict(fall_status), ensure_ascii=False),
        "top_reasons": json.dumps(reasons.most_common(5), ensure_ascii=False),
        "track_reasons": json.dumps(track_reasons.most_common(5), ensure_ascii=False),
        "flags": ";".join(flags),
        "ruta_cache": str(path),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="Diagnóstico CPU streaming de la caché train con motor sombra actual (sin cambiar parámetros).")
    p.add_argument("--cache-root", type=Path, default=CACHE_ROOT)
    p.add_argument("--splits", type=Path, default=SPLITS)
    p.add_argument("--output", type=Path, default=DEFAULT_OUT)
    p.add_argument("--cache-id", default="b2c1b714c9664fb466d63c0454589ae4d30a14e0470eca5e36310f883724eb96")
    args = p.parse_args(argv)
    files = sorted(args.cache_root.rglob("*.jsonl"))
    print(f"eventos en caché: {len(files)}")
    # stratum desde splits_v4 (solo lectura, train)
    stratum = {}
    if args.splits.is_file():
        with args.splits.open(encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                if r.get("split") == "train":
                    stratum[r["event_id"]] = r.get("stratum", "")
    fieldnames = ["event_id","dataset","label","stratum","subject","group","frames","pred_fall","fall_event_s","outcome","unknown_rate","abstain_rate","no_det_rate","multi_rate","low_body_rate","tracked_rate","lying_frames","transitions","max_gap_ms","raw_postures","stab_postures","fall_status","top_reasons","track_reasons","flags","ruta_cache","error"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter(); outcomes = Counter()
    with args.output.open("w", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=fieldnames)
        w.writeheader()
        for i, path in enumerate(files, 1):
            row = diagnose_file(path, expected_cache_id=args.cache_id)
            row.setdefault("stratum", stratum.get(row.get("event_id",""), ""))
            row.setdefault("error", "")
            for k in fieldnames:
                row.setdefault(k, "")
            w.writerow({k: row.get(k, "") for k in fieldnames})
            counts[row.get("dataset","")] += 1
            outcomes[row.get("outcome","error")] += 1
            if i % 100 == 0:
                print(f"  {i}/{len(files)}")
    print("por dataset:", dict(counts))
    print("por outcome:", dict(outcomes))
    print(f"escrito: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
