"""Plan (and, later, runner) for comparing YOLO pose weights fairly.

Methodology frozen here so the future comparison isolates the weights:

* Same events (one manifest, split ``train`` in this phase), same temporal
  dataset, same resolution (``imgsz=1280``), same 8 FPS sampling, same
  confidence/IoU/max-det and the *same frozen rule-engine configuration*
  (``configs/visor_prueba.json``, recorded by hash).
* Each weights file gets its own prediction cache through the existing
  ``scripts/cache_video_predictions.py``: the existing
  ``entrega_v2.experimentacion.predicciones.cache_identity`` already keys
  the cache by weights hash + inference settings + manifest, so caches can
  never be confused between models.
* First compare with the frozen engine (isolates the pose model), then —
  only with fresh authorization — calibrate the engine per model.

By default ``main`` is a dry run: it only writes the plan JSON. Running
inference requires the explicit ``--ejecutar`` flag and is out of scope for
the current phase (the definitive specialized training is still running).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from entrega_v2.experimentacion.predicciones import (  # noqa: E402
    InferenceSettings,
    cache_identity,
    load_video_events,
    manifest_events_sha256,
    sha256_file,
)

CACHE_ID_ACTUAL = "b2c1b714c9664fb466d63c0454589ae4d30a14e0470eca5e36310f883724eb96"
MODELOS_ORIGINALES = (
    ("yolo26n_original", ROOT / "models" / "yolo26n-pose.pt"),
    ("yolo26s_original", ROOT / "models" / "pesos" / "yolo26s-pose.pt"),
)
MOTOR_CONFIG_DEFECTO = ROOT / "configs" / "visor_prueba.json"
SALIDA_DEFECTO = (
    ROOT / "experiments" / "temporal_classifier" / "salidas" / "plan_comparacion_yolo.json"
)


def _normalizar_modelos(modelos) -> list[tuple[str, Path]]:
    normalizados = []
    for modelo in modelos:
        if isinstance(modelo, tuple):
            nombre, ruta = modelo
            normalizados.append((str(nombre), Path(ruta)))
        else:
            ruta = Path(modelo)
            normalizados.append((ruta.stem, ruta))
    return normalizados


def construir_plan(
    modelos,
    *,
    manifest_sha256: str,
    temporal_dataset_id: str | None,
    motor_config_path: Path = MOTOR_CONFIG_DEFECTO,
    imgsz: int = 1280,
    sample_fps: float = 8.0,
    confidence: float = 0.25,
    iou: float = 0.7,
    max_det: int = 300,
    batch_size: int = 1,
    device: str = "cpu",
    split: str = "train",
) -> dict:
    """Build the comparison plan without running any inference."""
    if split not in ("train", "val", "both"):
        raise ValueError(f"split no reconocido: {split!r}")
    motor_path = Path(motor_config_path)
    motor_sha = sha256_file(str(motor_path)) if motor_path.is_file() else None
    motor_documento = (
        json.loads(motor_path.read_text(encoding="utf-8")) if motor_sha else {}
    )

    entradas_modelos = []
    for nombre, ruta in _normalizar_modelos(modelos):
        existe = ruta.is_file()
        weights_sha = sha256_file(str(ruta)) if existe else None
        settings = InferenceSettings(
            weights_sha256=weights_sha or "",
            imgsz=imgsz,
            sample_fps=sample_fps,
            confidence=confidence,
            iou=iou,
            device=device,
            max_det=max_det,
            batch_size=batch_size,
            input_mode="extracted-images",
            temporal_dataset_id=temporal_dataset_id,
        )
        cache_id = (
            cache_identity(settings, manifest_sha256=manifest_sha256)
            if weights_sha
            else None
        )
        entradas_modelos.append(
            {
                "nombre": nombre,
                "ruta": str(ruta),
                "existe": existe,
                "weights_sha256": weights_sha,
                "cache_id": cache_id,
                "comando_cache_futuro": (
                    f"python scripts/cache_video_predictions.py --split {split} "
                    f"--input-mode extracted-images "
                    f"--temporal-dataset-id {temporal_dataset_id} "
                    f"--weights \"{ruta}\" --imgsz {imgsz} --sample-fps {sample_fps} "
                    f"--confidence {confidence} --iou {iou} --device {device}"
                    if temporal_dataset_id
                    else None
                ),
            }
        )

    return {
        "schema_version": 1,
        "objetivo": "comparar YOLO26n original, YOLO26s original y YOLO26n especializado con el motor de reglas congelado",
        "split": split,
        "temporal_dataset_id": temporal_dataset_id,
        "manifest_sha256": manifest_sha256,
        "inferencia": {
            "imgsz": imgsz,
            "sample_fps": sample_fps,
            "confidence": confidence,
            "iou": iou,
            "max_det": max_det,
            "batch_size": batch_size,
            "device": device,
            "input_mode": "extracted-images",
        },
        "motor_congelado": {
            "ruta": str(motor_path),
            "sha256": motor_sha,
            "multi_track_enabled": motor_documento.get("tracking", {}).get(
                "multi_track_enabled"
            ),
            "multi_track_min_hits": motor_documento.get("tracking", {}).get(
                "multi_track_min_hits"
            ),
        },
        "modelos": entradas_modelos,
        "fases": [
            "1) generar una cache separada por modelo (identidad por hash de pesos)",
            "2) evaluar las tres caches con el motor congelado (aisla el efecto del modelo de pose)",
            "3) solo con autorizacion: calibracion independiente por modelo y segundo veredicto",
        ],
        "advertencias": [
            etiqueta
            for etiqueta, condicion in (
                (
                    "falta el identificador del dataset temporal; completar antes de ejecutar",
                    temporal_dataset_id is None,
                ),
            )
            if condicion
        ],
    }


def _manifest_sha256(manifest: Path, video_root: Path, split: str) -> tuple[str, str]:
    try:
        eventos = load_video_events(manifest, video_root, split=split)
        return manifest_events_sha256(eventos), "eventos_del_manifiesto"
    except Exception:
        return sha256_file(str(manifest)), "archivo_manifiesto"


def _temporal_dataset_id_existente(cache_root: Path) -> str | None:
    carpeta = cache_root / CACHE_ID_ACTUAL / "train"
    for ruta in sorted(carpeta.rglob("*.jsonl"))[:1]:
        with ruta.open(encoding="utf-8") as fuente:
            cabecera = json.loads(fuente.readline())
        settings = cabecera.get("settings", {})
        valor = settings.get("temporal_dataset_id")
        return str(valor) if valor else None
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Planifica la comparacion YOLO26n/YOLO26s/especializado con el motor "
            "congelado. Por defecto es dry-run: no ejecuta inferencia."
        )
    )
    parser.add_argument("--modelo", type=Path, action="append", default=[],
                        help="pesos a comparar (repetible); por defecto los originales n y s")
    parser.add_argument("--especializado", type=Path, default=None,
                        help="ruta del YOLO26n especializado definitivo cuando exista")
    parser.add_argument("--temporal-dataset-id", default=None)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data" / "manifests" / "splits_v4.csv")
    parser.add_argument("--video-root", type=Path, default=Path(r"C:\Users\mikel\Documents\pose-fall-monitor\data"))
    parser.add_argument("--cache-root", type=Path, default=ROOT / "artifacts" / "prediction_cache")
    parser.add_argument("--motor-config", type=Path, default=MOTOR_CONFIG_DEFECTO)
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--sample-fps", type=float, default=8.0)
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.7)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--split", default="train", choices=("train", "val", "both"))
    parser.add_argument("--salida", type=Path, default=SALIDA_DEFECTO)
    parser.add_argument("--ejecutar", action="store_true",
                        help="ejecuta de verdad las inferencias (NO usar en la fase actual)")
    args = parser.parse_args(argv)

    modelos = list(MODELOS_ORIGINALES)
    for ruta in args.modelo:
        modelos.append((ruta.stem, ruta))
    if args.especializado is not None:
        modelos.append(("yolo26n_especializado", args.especializado))

    temporal_id = args.temporal_dataset_id or _temporal_dataset_id_existente(args.cache_root)
    manifest_sha, origen_sha = _manifest_sha256(args.manifest, args.video_root, args.split)
    plan = construir_plan(
        modelos,
        manifest_sha256=manifest_sha,
        temporal_dataset_id=temporal_id,
        motor_config_path=args.motor_config,
        imgsz=args.imgsz,
        sample_fps=args.sample_fps,
        confidence=args.confidence,
        iou=args.iou,
        device=args.device,
        split=args.split,
    )
    plan["manifest_sha256_origen"] = origen_sha
    args.salida.parent.mkdir(parents=True, exist_ok=True)
    args.salida.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    print(f"plan guardado en {args.salida} (dry-run, sin inferencia)", flush=True)

    if not args.ejecutar:
        return 0
    if temporal_id is None:
        print("error: --ejecutar requiere --temporal-dataset-id", file=sys.stderr)
        return 2
    for entrada in plan["modelos"]:
        if not entrada["existe"]:
            print(f"error: no existe el peso {entrada['ruta']}", file=sys.stderr)
            return 2
        comando = [
            sys.executable,
            str(ROOT / "scripts" / "cache_video_predictions.py"),
            "--split", args.split,
            "--input-mode", "extracted-images",
            "--temporal-dataset-id", temporal_id,
            "--weights", entrada["ruta"],
            "--imgsz", str(args.imgsz),
            "--sample-fps", str(args.sample_fps),
            "--confidence", str(args.confidence),
            "--iou", str(args.iou),
            "--device", args.device,
            "--cache-root", str(args.cache_root),
        ]
        print("ejecutando:", " ".join(comando), flush=True)
        resultado = subprocess.run(comando, cwd=str(ROOT), check=False)
        if resultado.returncode != 0:
            return resultado.returncode
    print("evaluacion futura (motor congelado): scripts/evaluar_reglas_cacheadas.py "
          "con una variante por cache_id y la configuracion de configs/visor_prueba.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
