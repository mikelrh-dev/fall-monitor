"""Enlaza (hardlink) los 80 videos seleccionados en expansion120/videos."""

import csv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(r"C:\Users\mikel\Documents\pose-fall-monitor\data")
OUT = ROOT / "experiments/motor_simplificado/expansion120"
DEST = OUT / "videos"


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    enlazados = 0
    omitidos = 0
    with (OUT / "seleccion80.csv").open(encoding="utf-8") as fh:
        for fila in csv.DictReader(fh):
            origen = SRC / fila["src_rel"]
            destino = DEST / fila["local_name"]
            if destino.exists():
                continue
            if not origen.exists():
                print("NO EXISTE:", origen)
                omitidos += 1
                continue
            try:
                destino.hardlink_to(origen)
            except OSError:
                import shutil
                shutil.copy2(origen, destino)
            enlazados += 1
    print(f"enlazados={enlazados} omitidos={omitidos} total_destino={len(list(DEST.glob('*.mp4')))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
