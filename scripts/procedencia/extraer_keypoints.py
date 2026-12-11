#!/usr/bin/env python3
"""Extrae los 17 keypoints de los frames YA extraidos del dataset congelado.

Importante: este script NO extrae fotogramas de video, NO usa ffmpeg y NO toca
los mp4. Lee los ficheros de imagen que ya existen y estan verificados en
`frozen/` (segun `manifests/splits.csv`) y les pasa yolo26n-pose.

Eso NO es etiquetado manual ni etiquetas de verdad: es inferencia del modelo,
pseudo-etiquetas guardadas aparte (`keypoints_auto_v1`). No toca Roboflow ni
escribe .txt de YOLO.

Salida por video (formato largo, superconjunto del CSV de FallVision):
    work/keypoints/keypoints_auto_v1/<dataset>/<split>/<grupo>/<video>_keypoints.csv
    Frame,Person,Keypoint,X,Y,Confidence

    - `Frame` es el indice real que aparece en el nombre del fichero de imagen,
      para poder unirlo a `frames_path` sin ambiguedad (0-based en los frames
      extraidos con ffmpeg, 1-based en los PNG nativos de UR Fall).
    - `Person` empieza en 1 y va ordenada por confianza de la caja, descendente.
      Se guardan TODAS las personas detectadas: descartar es irreversible.
    - Un frame sin detecciones no escribe filas. Por eso el manifiesto lleva
      `n_frames` y `frames_con_pose`, para saber cuantos faltan.

Manifiesto agregado:
    datasets/manifests/keypoints_auto_v1.csv

Checkpoint por video: se escribe a `.tmp` y se renombra con `os.replace`, asi un
corte no deja un CSV a medias. Al relanzar, se saltan los videos cuyo event_id ya
esta en el manifiesto y cuyo CSV existe.

Check de esqueleto: results/check_keypoints/, unas pocas imagenes por bloque.

Requiere el entorno con torch (pia-gpu), no el python del sistema.

Uso:
    python src/extraer_keypoints.py --bench          # 20 frames/bloque + ETA
    python src/extraer_keypoints.py                  # simulacion: cuenta trabajo
    python src/extraer_keypoints.py --apply          # extrae todo (resumible)
    python src/extraer_keypoints.py --apply --limit 5
    python src/extraer_keypoints.py --apply --block urfall
"""
from __future__ import annotations

import csv
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
D05 = ROOT / "frozen"
# splits.csv original (congelado); el operativo es rutas.SPLITS (splits_v2.csv)
SPLITS = D05 / "manifests" / "splits.csv"
from rutas import KEYPOINTS  # noqa: E402
OUT = KEYPOINTS / "keypoints_auto_v1"
MANIFEST = ROOT / "datasets" / "manifests" / "keypoints_auto_v1.csv"
CHECK = ROOT / "results" / "check_keypoints"
ERRORES = ROOT / "results" / "keypoints_errores.csv"
PESOS = ROOT / "models" / "pesos" / "yolo26n-pose.pt"

MODELO = "yolo26n-pose.pt"
IMGSZ = 640
CONF = 0.25          # umbral de deteccion de persona (default de Ultralytics)
CONF_KPT = 0.5      # umbral para contar un keypoint como valido en pose_rate_real
BATCH = 16
FLUSH_CADA = 10     # videos entre volcados del manifiesto

EXT = (".jpg", ".png", ".jpeg")

# Orden y nombres COCO de Ultralytics, con la misma grafia que el CSV de
# FallVision para que ambas fuentes sean comparables.
KEYPOINTS = [
    "Nose", "Left Eye", "Right Eye", "Left Ear", "Right Ear",
    "Left Shoulder", "Right Shoulder", "Left Elbow", "Right Elbow",
    "Left Wrist", "Right Wrist", "Left Hip", "Right Hip",
    "Left Knee", "Right Knee", "Left Ankle", "Right Ankle",
]

MAN_COLS = ["event_id", "dataset", "split", "fps_muestreo", "duracion_s", "n_frames",
            "frames_con_pose", "pose_rate_real", "modelo", "imgsz", "conf"]

FULL_TOTAL = 66376


# ------------------------------------------------------------------ rutas
def filas_manifiesto() -> list[dict]:
    with SPLITS.open(encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def imagenes(frames_path: str) -> list[Path]:
    p = ROOT / frames_path
    if not p.is_dir():
        return []
    return sorted((f for f in p.iterdir() if f.suffix.lower() in EXT), key=lambda f: f.name)


def rel_sin_dataset(frames_path: str, dataset: str) -> Path:
    """Ruta relativa al bloque, conservando subcarpetas (ADL/Fall, view1/rgb...)."""
    p = Path(frames_path)
    parts = p.parts
    try:
        i = parts.index("frozen")
    except ValueError:
        return Path(p.name)
    rest = parts[i + 1:]
    # bloques de OmniFall viven bajo frozen/nuevos/<dataset>/...
    if rest and rest[0] == "nuevos":
        rest = rest[2:] if len(rest) > 1 and rest[1] == dataset else rest[1:]
    elif rest and rest[0] == dataset:
        rest = rest[1:]
    # fallvision ya lleva el split en la ruta: no duplicarlo
    if rest and rest[0] in ("train", "holdout", "val", "test", "test_real"):
        rest = rest[1:]
    return Path(*rest) if rest else Path(p.name)


def dest_csv(r: dict) -> Path:
    rel = rel_sin_dataset(r["frames_path"], r["dataset"])
    return OUT / r["dataset"] / r["split"] / rel.parent / f"{rel.name}_keypoints.csv"


_IDX_RE = re.compile(r"(\d+)(?=\.\w+$)")


def frame_index(p: Path) -> int:
    m = _IDX_RE.search(p.name)
    return int(m.group(1)) if m else -1


# ------------------------------------------------------------------ modelo
def cargar_modelo():
    from ultralytics import YOLO  # import local: el resto del script corre sin torch
    if not PESOS.is_file():
        raise SystemExit(f"[ABORTA] no existe {PESOS.relative_to(ROOT)}")
    return YOLO(str(PESOS))


def _predecir_lote(model, trozo: list[Path]) -> list[tuple[Path, object, str | None]]:
    """Predice un lote; si falla, reintenta imagen a imagen para aislar la rota."""
    try:
        res = model.predict([str(p) for p in trozo], verbose=False, conf=CONF, imgsz=IMGSZ)
        return [(p, r, None) for p, r in zip(trozo, res)]
    except Exception:
        salida = []
        for p in trozo:
            try:
                r = model.predict(str(p), verbose=False, conf=CONF, imgsz=IMGSZ)[0]
                salida.append((p, r, None))
            except Exception as e:
                salida.append((p, None, f"{type(e).__name__}: {e}"))
        return salida


def procesar(model, frames: list[Path], dest: Path, guardar_check: bool = False,
             errores: list | None = None, event_id: str = "") -> dict:
    """Calcula keypoints de un video, escribe su CSV y devuelve sus estadisticas."""
    import numpy as np
    if errores is None:
        errores = []

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")

    check_targets = set()
    if guardar_check and frames:
        for frac in (0.25, 0.5, 0.75):
            check_targets.add(frames[min(len(frames) - 1, int(len(frames) * frac))])

    filas = 0
    personas_total = 0
    con_pose = 0
    no_leidos = 0

    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["Frame", "Person", "Keypoint", "X", "Y", "Confidence"])

        for i in range(0, len(frames), BATCH):
            trozo = frames[i:i + BATCH]
            for p, res, error in _predecir_lote(model, trozo):
                if res is None:
                    no_leidos += 1
                    errores.append([event_id, dest.name, p.name, error])
                    continue
                idx = frame_index(p)
                kp = res.keypoints
                n = 0 if kp is None or kp.data is None else len(kp.data)
                mejor = 0.0
                if n:
                    data = kp.data.cpu().numpy()            # (n, 17, 3)
                    confs = res.boxes.conf.cpu().numpy()
                    orden = np.argsort(-confs)
                    for rango, pi in enumerate(orden, start=1):
                        for k in range(data.shape[1]):
                            x, y, c = data[pi, k]
                            w.writerow([idx, rango, KEYPOINTS[k],
                                        round(float(x), 2), round(float(y), 2),
                                        round(float(c), 4)])
                            filas += 1
                            if float(c) > mejor:
                                mejor = float(c)
                    personas_total += n
                    if mejor > CONF_KPT:
                        con_pose += 1

                if p in check_targets:
                    CHECK.mkdir(parents=True, exist_ok=True)
                    import cv2
                    cv2.imwrite(str(CHECK / f"{dest.stem}__{p.stem}.jpg"), res.plot())

    os.replace(tmp, dest)
    return {"filas": filas, "personas": personas_total, "con_pose": con_pose,
            "n_frames": len(frames), "no_leidos": no_leidos}


# ------------------------------------------------------------------ manifiesto
def leer_manifiesto() -> dict[str, dict]:
    if not MANIFEST.is_file():
        return {}
    with MANIFEST.open(encoding="utf-8") as fh:
        return {r["event_id"]: r for r in csv.DictReader(fh)}


def escribir_errores(errores: list) -> None:
    if not errores:
        return
    ERRORES.parent.mkdir(parents=True, exist_ok=True)
    with ERRORES.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["event_id", "csv", "imagen", "error"])
        w.writerows(errores)


def escribir_manifiesto(done: dict[str, dict]) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    tmp = MANIFEST.with_suffix(".csv.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=MAN_COLS)
        w.writeheader()
        for k in sorted(done):
            w.writerow({c: done[k].get(c, "") for c in MAN_COLS})
    os.replace(tmp, MANIFEST)


# ------------------------------------------------------------------ bench
def bench(model, filas: list[dict], por_bloque: int) -> int:
    por_ds: dict[str, list[dict]] = defaultdict(list)
    for r in filas:
        por_ds[r["dataset"]].append(r)

    # calentamiento, no se mide
    primero = next((imagenes(r["frames_path"]) for r in filas if imagenes(r["frames_path"])), [])
    if primero:
        model.predict([str(p) for p in primero[:4]], verbose=False, conf=CONF, imgsz=IMGSZ)

    print(f"bench: {por_bloque} frames por bloque | modelo={MODELO} imgsz={IMGSZ} conf={CONF}")
    print(f"{'bloque':11} {'frames':>6} {'seg':>7} {'fps':>7}  frames_totales   ETA")
    eta_total = 0.0
    for ds in sorted(por_ds):
        rs = por_ds[ds]
        muestra: list[Path] = []
        for r in rs:
            ims = imagenes(r["frames_path"])
            if not ims:
                continue
            for j in range(por_bloque):
                if len(muestra) >= por_bloque:
                    break
                muestra.append(ims[min(len(ims) - 1, int(len(ims) * (j + 0.5) / por_bloque))])
            if len(muestra) >= por_bloque:
                break
        if not muestra:
            continue
        t0 = time.perf_counter()
        model.predict([str(p) for p in muestra], verbose=False, conf=CONF, imgsz=IMGSZ)
        dt = time.perf_counter() - t0
        fps = len(muestra) / dt if dt else 0.0
        tot_bloque = sum(int(r["n_frames"]) for r in rs)
        eta = tot_bloque / fps if fps else 0.0
        eta_total += eta
        print(f"{ds:11} {len(muestra):6d} {dt:7.2f} {fps:7.1f} {tot_bloque:15d} "
              f"{eta/60:8.1f} min")
    print(f"\nETA total (suma por bloque): {eta_total/60:.1f} min = {eta_total/3600:.2f} h")
    print(f"referencia de frames: {FULL_TOTAL}")
    return 0


# ------------------------------------------------------------------ main
def main(argv: list[str]) -> int:
    # Overrides opcionales. Sin flags, el comportamiento es el de siempre:
    # yolo26n-pose @640 -> work/keypoints/keypoints_auto_v1, todos los splits.
    global PESOS, MODELO, IMGSZ, OUT, MANIFEST, CHECK, ERRORES, SPLITS, BATCH
    if "--splits" in argv:
        SPLITS = ROOT / argv[argv.index("--splits") + 1]
    if "--batch" in argv:
        BATCH = int(argv[argv.index("--batch") + 1])

    filas = filas_manifiesto()
    if len(filas) != 2463:
        print(f"[AVISO] splits tiene {len(filas)} filas, se esperaban 2463")

    if "--model" in argv:
        MODELO = argv[argv.index("--model") + 1]
        PESOS = ROOT / "models" / "pesos" / MODELO
    if "--imgsz" in argv:
        IMGSZ = int(argv[argv.index("--imgsz") + 1])
    if "--out" in argv:
        OUT = ROOT / argv[argv.index("--out") + 1]
        MANIFEST = ROOT / "datasets" / "manifests" / f"{OUT.name}.csv"
        CHECK = ROOT / "results" / f"check_keypoints_{OUT.name}"
        ERRORES = ROOT / "results" / f"keypoints_errores_{OUT.name}.csv"
    if "--split" in argv:
        permitidos = {s.strip() for s in argv[argv.index("--split") + 1].split(",")}
        filas = [r for r in filas if r["split"] in permitidos]

    bloque = None
    if "--block" in argv:
        bloque = argv[argv.index("--block") + 1]
        filas = [r for r in filas if r["dataset"] == bloque]

    if "--bench" in argv:
        return bench(cargar_modelo(), filas, 20)

    limit = None
    if "--limit" in argv:
        limit = int(argv[argv.index("--limit") + 1])

    apply = "--apply" in argv
    done = leer_manifiesto()

    pendientes = []
    total_frames = 0
    for r in filas:
        ims = imagenes(r["frames_path"])
        dest = dest_csv(r)
        if r["event_id"] in done and dest.is_file():
            continue
        pendientes.append((r, ims, dest))
        total_frames += len(ims)
    if limit:
        pendientes = pendientes[:limit]
        total_frames = sum(len(ims) for _, ims, _ in pendientes)

    print(f"videos ya hechos: {len(done)} | pendientes: {len(pendientes)} | frames: {total_frames}")
    print(f"modelo: {MODELO} @{IMGSZ} conf={CONF} -> {OUT.relative_to(ROOT)}")
    if not apply:
        print("(simulacion: usa --apply para extraer)")
        for r, ims, dest in pendientes[:5]:
            print(f"   {r['event_id']:40} {len(ims):4d} frames -> {dest.relative_to(ROOT)}")
        return 0

    model = cargar_modelo()
    t0 = time.perf_counter()
    hechos = 0
    vacios = []
    checks: set[str] = set()
    errores: list = []
    for r, ims, dest in pendientes:
        if not ims:
            vacios.append(r["event_id"])
            continue
        # una imagen de esqueleto por bloque, en un video con ventana suficiente
        con_check = r["dataset"] not in checks and len(ims) >= 8
        try:
            st = procesar(model, ims, dest, guardar_check=con_check, errores=errores,
                          event_id=r["event_id"])
        except Exception as e:
            errores.append([r["event_id"], "", "", f"{type(e).__name__}: {e}"])
            print(f"  [ERROR] {r['event_id']}: {e}", flush=True)
            continue
        if con_check:
            checks.add(r["dataset"])
        done[r["event_id"]] = {
            "event_id": r["event_id"],
            "dataset": r["dataset"],
            "split": r["split"],
            "fps_muestreo": r["fps_muestreo"],
            "duracion_s": r["duracion_s"],
            "n_frames": st["n_frames"],
            "frames_con_pose": st["con_pose"],
            "pose_rate_real": round(st["con_pose"] / st["n_frames"], 4) if st["n_frames"] else 0.0,
            "modelo": MODELO,
            "imgsz": IMGSZ,
            "conf": CONF,
        }
        hechos += 1
        if hechos % FLUSH_CADA == 0:
            escribir_manifiesto(done)
            escribir_errores(errores)
            el = time.perf_counter() - t0
            ritmo = hechos / el if el else 0
            resto = (len(pendientes) - hechos) / ritmo if ritmo else 0
            print(f"  {hechos}/{len(pendientes)} videos ({ritmo:.2f} vid/s, "
                  f"ETA {resto/60:.1f} min)", flush=True)

    escribir_manifiesto(done)
    escribir_errores(errores)
    el = time.perf_counter() - t0
    print(f"\nhecho: {hechos} videos en {el/60:.1f} min")
    print(f"manifiesto: {MANIFEST.relative_to(ROOT)} ({len(done)} filas)")
    if errores:
        print(f"[AVISO] {len(errores)} incidencias -> {ERRORES.relative_to(ROOT)}")
    if vacios:
        print(f"[AVISO] {len(vacios)} videos sin imagenes: {vacios[:5]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
