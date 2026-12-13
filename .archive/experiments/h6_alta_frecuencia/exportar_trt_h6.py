"""Preparación (NO ejecutado mientras entrena GRU): export FP16 a TensorRT.

Uso futuro, con autorización expresa de una tarea GPU libre:
    python exportar_trt_h6.py --confirmado
Crea best_fp16.engine (imgsz fijo 1280) + sidecar JSON con hashes/versiones.
Context7 (Ultralytics): model.export(format="engine", quantize=16) crea el
.engine; INT8 no usar sin validación propia (caídas de mAP en pose).
Se niega a sobrescribir un engine existente.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PESO_ESPERADO = "62bb56ea4d5c3d2969bb4418ccfb99cb705412f8b87eff5b1fa260e8494e855d"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for bloque in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(bloque)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, default=ROOT / "models/best.pt")
    parser.add_argument("--out", type=Path, default=HERE / "best_fp16.engine")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--confirmado", action="store_true",
                        help="obligatorio: esto ejecuta exportacion GPU/TensorRT")
    args = parser.parse_args()
    if not args.confirmado:
        print("PREPARADO, no ejecutado: falta --confirmado (no lanzar con GRU en curso).")
        return 0
    if sha256(args.weights) != PESO_ESPERADO:
        print(f"ERROR: hash de pesos distinto del ancla; se detiene", file=sys.stderr)
        return 2
    if args.out.exists():
        print(f"ERROR: ya existe {args.out}; no se sobrescribe", file=sys.stderr)
        return 2
    from ultralytics import YOLO
    import torch
    import ultralytics
    modelo = YOLO(str(args.weights))
    # dynamic=True: el engine acepta batch 1..N e imgsz variable (Context7);
    # sin el, solo aceptaria el batch/imgsz exactos del export.
    ruta_engine = modelo.export(format="engine", quantize=16, imgsz=args.imgsz,
                                dynamic=True, device=0)
    engine = Path(ruta_engine)
    if engine.resolve() != args.out.resolve():
        engine.rename(args.out)
        engine = args.out
    meta = {"weights_sha256": PESO_ESPERADO, "engine_sha256": sha256(engine),
            "imgsz": args.imgsz, "quantize": 16,
            "ultralytics": ultralytics.__version__, "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}
    (HERE / "best_fp16.engine.meta.json").write_text(
        json.dumps(meta, indent=1), encoding="utf-8")
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
