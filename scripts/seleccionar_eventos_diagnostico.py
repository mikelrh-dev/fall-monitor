"""Selecciona eventos de train para el diagnóstico visual (sin inferencia).

La selección es provisional: usa solo metadatos (manifiesto temporal
definitivo a 8 FPS y `splits_v4.csv`) y el estado de la caché en disco. No
abre vídeos ni ejecuta YOLO. Cuando la caché termine, se revisará y se
añadirán los casos problemáticos reales (fallos, falsos positivos y
abstenciones) observados con las predicciones cacheadas.

Cuotas por estrato (total 40): GMDCSA24 8, fallvision 8, mcfd 8, le2i 7,
urfall 6, edf 3. Dentro de cada estrato se eligen eventos espaciados
uniformemente ordenando por `event_id`, con un tope blando de 2 por
sujeto/grupo (se relaja solo si no hay candidatos, y queda anotado).
Los clips actuales de `assets/videos/` que están en train y en el temporal
se incluyen siempre.

No se lee ningún split distinto de train.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DEFAULT_TEMPORAL_ID = "d748a393d7a907b5baac66ce393dddb67e4e89211a539bbacff237bc647a69f4"
DEFAULT_CACHE_ID = "b2c1b714c9664fb466d63c0454589ae4d30a14e0470eca5e36310f883724eb96"
DEFAULT_VIDEO_ROOT = Path("C:/Users/mikel/Documents/pose-fall-monitor/data")

# Clips actuales de assets/videos/ cuyo evento está en train temporal.
ACTUALES_TRAIN = (
    "gmdcsa24__Subject_1_Fall_03",
    "gmdcsa24__Subject_1_Fall_07",
    "gmdcsa24__Subject_3_Fall_05",
    "gmdcsa24__Subject_3_Fall_07",
    "gmdcsa24__Subject_1_ADL_04",
    "gmdcsa24__Subject_3_ADL_19",
)
# Clips actuales excluidos a propósito: no están en train temporal.
ACTUALES_EXCLUIDOS = (
    ("gmdcsa24__Subject_2_ADL_06", "val en splits_v4, fuera del temporal train"),
    ("gmdcsa24__Subject_4_ADL_18", "test en splits_v4, fuera del temporal train"),
)

# Cuota por estrato de splits_v4. Suma 40.
CUOTAS = {
    "gmdcsa24_fall": 4,
    "gmdcsa24_adl": 4,
    "fallvision_bed_fall": 2,
    "fallvision_bed_intentional": 1,
    "fallvision_chair_fall": 1,
    "fallvision_chair_intentional": 2,
    "fallvision_standing_fall": 1,
    "fallvision_standing_intentional": 1,
    "mcfd_fall": 8,
    "le2i_fall": 4,
    "le2i_adl": 3,
    "urfall_fall": 3,
    "urfall_adl": 3,
    "edf_fall": 3,
}
MAX_POR_SUJETO = 2


def _camara_o_vista(evento: dict) -> str:
    """Extrae cámara/vista solo cuando el propio event_id la lleva."""
    event_id = evento["event_id"]
    if evento["dataset"] == "mcfd" and "_cam" in event_id:
        return "cam" + event_id.rsplit("_cam", 1)[1]
    if evento["dataset"] == "edf" and "_view" in event_id:
        return "view" + event_id.split("_view", 1)[1].split("_")[0]
    return ""


def _orden_candidatos(eventos: list[dict], estrato: str) -> list[dict]:
    """Orden determinista; en edf se alterna vista para no repetir view1."""
    if estrato == "edf_fall":
        return sorted(eventos, key=lambda e: (_camara_o_vista(e), e["event_id"]))
    return sorted(eventos, key=lambda e: e["event_id"])


def _espaciados(candidatos: list[dict], cantidad: int) -> list[dict]:
    """Elige `cantidad` eventos uniformemente espaciados de la lista ordenada."""
    if cantidad >= len(candidatos):
        return list(candidatos)
    if cantidad == 1:
        return [candidatos[len(candidatos) // 2]]
    elegidos = []
    vistos = set()
    for paso in range(cantidad):
        indice = int(paso * (len(candidatos) - 1) / (cantidad - 1) + 0.5)
        while indice < len(candidatos) and candidatos[indice]["event_id"] in vistos:
            indice += 1
        if indice >= len(candidatos):
            break
        elegidos.append(candidatos[indice])
        vistos.add(candidatos[indice]["event_id"])
    return elegidos


def _elegir_estrato(eventos: list[dict], estrato: str, cuota: int) -> tuple[list[dict], bool]:
    """Espaciados con tope blando por sujeto. Devuelve (elegidos, tope_relejado)."""
    ordenados = _orden_candidatos(eventos, estrato)
    if estrato == "edf_fall":
        # Solo 6 eventos (3 sujetos x 2 vistas): espaciar sobre la lista
        # ordenada por vista cubre ambas vistas sin repetir sujeto en vano.
        return _espaciados(ordenados, cuota), False
    forzados = [e for e in ordenados if e["event_id"] in ACTUALES_TRAIN]
    elegidos = list(forzados)
    resto = [e for e in ordenados if e["event_id"] not in ACTUALES_TRAIN]
    faltan = cuota - len(elegidos)
    if faltan <= 0:
        return elegidos[:cuota], False

    por_sujeto = Counter(e["subject"] for e in elegidos)
    relajado = False
    # Pool espaciado y, en cada paso, el candidato de un sujeto aún no
    # elegido (o menos elegido): así el tope blando reparte entre sujetos
    # en vez de quedarse con los primeros ids de un solo sujeto.
    pool = _espaciados(resto, min(len(resto), max(faltan * 4, faltan)))
    while len(elegidos) < cuota and pool:
        pool.sort(key=lambda e: por_sujeto[e["subject"]])
        candidato = next(
            (e for e in pool if por_sujeto[e["subject"]] < MAX_POR_SUJETO), None
        )
        if candidato is None:
            break
        pool.remove(candidato)
        elegidos.append(candidato)
        por_sujeto[candidato["subject"]] += 1
    if len(elegidos) < cuota:  # sin candidatos bajo el tope: se relaja y se anota
        relajado = True
        restantes = [e for e in resto if e not in elegidos]
        for candidato in _espaciados(restantes, cuota - len(elegidos)):
            elegidos.append(candidato)
    return elegidos, relajado


def _estado_cache(ruta: Path) -> str:
    if ruta.is_file():
        try:
            lineas = ruta.read_text(encoding="utf-8").splitlines()
            ultimo = json.loads(lineas[-1]) if lineas else {}
            return "completada" if ultimo.get("type") == "complete" else "jsonl_sin_cierre"
        except (OSError, ValueError):
            return "jsonl_ilegible"
    parcial = ruta.with_name(ruta.name + ".partial")
    return "parcial" if parcial.is_file() else "sin_generar"


def seleccionar(
    *,
    splits_path: Path,
    temporal_manifest_path: Path,
    temporal_root: Path,
    temporal_id: str,
    cache_root: Path,
    cache_id: str,
    video_root: Path | None,
) -> list[dict]:
    documento = json.loads(temporal_manifest_path.read_text(encoding="utf-8"))
    temporales_train = {
        evento["event_id"]: evento
        for evento in documento.get("included_events", [])
        if evento.get("split") == "train"
    }
    with splits_path.open(encoding="utf-8-sig", newline="") as fuente:
        filas_splits = {fila["event_id"]: fila for fila in csv.DictReader(fuente)}

    por_estrato: dict[str, list[dict]] = defaultdict(list)
    for event_id, evento in temporales_train.items():
        fila = filas_splits.get(event_id)
        if fila is None or fila.get("split") != "train":
            continue
        por_estrato[fila["stratum"]].append(
            {
                "event_id": event_id,
                "dataset": evento["dataset"],
                "subject": evento["subject"],
                "group": evento["group"],
                "label": evento["label"],
                "stratum": fila["stratum"],
                "camara_o_vista": _camara_o_vista(evento),
                "duracion_s": fila.get("duracion_s", ""),
            }
        )

    videos: dict[str, dict] = {}
    if video_root is not None:
        from entrega_v2.experimentacion.predicciones import load_video_events

        with tempfile.NamedTemporaryFile(
            "w", suffix=".csv", delete=False, encoding="utf-8", newline=""
        ) as temporal:
            temporal.write("event_id,split\n")
            for event_id in sorted(temporales_train):
                temporal.write(f"{event_id},train\n")
            allowlist_path = Path(temporal.name)
        try:
            resueltos = load_video_events(
                splits_path,
                video_root,
                split="train",
                event_allowlist_path=allowlist_path,
            )
        finally:
            allowlist_path.unlink(missing_ok=True)
        videos = {evento["event_id"]: evento for evento in resueltos}

    filas: list[dict] = []
    for estrato, cuota in CUOTAS.items():
        elegidos, relajado = _elegir_estrato(por_estrato.get(estrato, []), estrato, cuota)
        for evento in elegidos:
            directorio_temporal = (
                temporal_root / temporal_id / "train" / evento["dataset"]
                / evento["group"] / evento["event_id"]
            )
            ruta_cache = (
                cache_root / cache_id / "train" / evento["dataset"]
                / evento["group"] / f"{evento['event_id']}.jsonl"
            )
            resuelto = videos.get(evento["event_id"], {})
            ruta_video = resuelto.get("video_path")
            notas = []
            if evento["event_id"] in ACTUALES_TRAIN:
                notas.append("clip actual de assets/videos")
            if relajado:
                notas.append("tope por sujeto relajado en este estrato")
            if video_root is None:
                notas.append("video_original sin resolver (sin --video-root)")
            filas.append(
                {
                    "dataset": evento["dataset"],
                    "stratum": evento["stratum"],
                    "label": evento["label"],
                    "event_id": evento["event_id"],
                    "subject": evento["subject"],
                    "group": evento["group"],
                    "camara_o_vista": evento["camara_o_vista"],
                    "duracion_s": evento["duracion_s"],
                    "video_original": str(ruta_video) if ruta_video else "",
                    "fuente_video": resuelto.get("source_type", ""),
                    "carpeta_temporal": str(directorio_temporal),
                    "ruta_cache": str(ruta_cache),
                    "estado_cache": _estado_cache(ruta_cache),
                    "es_clip_actual": "si" if evento["event_id"] in ACTUALES_TRAIN else "no",
                    "notas": "; ".join(notas),
                }
            )
    orden_dataset = {nombre: indice for indice, nombre in enumerate(
        ("GMDCSA24", "fallvision", "mcfd", "le2i", "urfall", "edf"))}
    filas.sort(key=lambda f: (orden_dataset.get(f["dataset"], 99), f["stratum"], f["event_id"]))
    return filas


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Selecciona ~40 eventos train de diagnóstico (solo metadatos)."
    )
    parser.add_argument("--splits", type=Path, default=ROOT / "data/manifests/splits_v4.csv")
    parser.add_argument(
        "--temporal-manifest", type=Path,
        default=ROOT / "artifacts/temporal_dataset" / DEFAULT_TEMPORAL_ID / "dataset_manifest.json",
    )
    parser.add_argument("--temporal-root", type=Path, default=ROOT / "artifacts/temporal_dataset")
    parser.add_argument("--temporal-id", default=DEFAULT_TEMPORAL_ID)
    parser.add_argument("--cache-root", type=Path, default=ROOT / "artifacts/prediction_cache")
    parser.add_argument("--cache-id", default=DEFAULT_CACHE_ID)
    parser.add_argument(
        "--video-root", type=Path, default=DEFAULT_VIDEO_ROOT,
        help="raíz de vídeos originales; '' para no resolverlos",
    )
    parser.add_argument(
        "--salida", type=Path, default=ROOT / "data/manifests/diagnostico_train.csv"
    )
    parser.add_argument(
        "--permitir-incompleto", action="store_true",
        help="no falla si algún estrato no alcanza su cuota (pruebas)"
    )
    args = parser.parse_args(argv)

    video_root = None if str(args.video_root) == "" else args.video_root
    try:
        filas = seleccionar(
            splits_path=args.splits,
            temporal_manifest_path=args.temporal_manifest,
            temporal_root=args.temporal_root,
            temporal_id=args.temporal_id,
            cache_root=args.cache_root,
            cache_id=args.cache_id,
            video_root=video_root,
        )
    except (OSError, ValueError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    faltantes = {
        estrato: cuota - sum(1 for f in filas if f["stratum"] == estrato)
        for estrato, cuota in CUOTAS.items()
    }
    faltantes = {k: v for k, v in faltantes.items() if v > 0}
    if faltantes and not args.permitir_incompleto:
        print(f"error: cuotas sin cubrir {faltantes}", file=sys.stderr)
        return 2

    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with args.salida.open("w", encoding="utf-8", newline="") as destino:
        escritor = csv.DictWriter(destino, fieldnames=list(filas[0].keys()) if filas else [])
        escritor.writeheader()
        escritor.writerows(filas)

    print(f"selección provisional: {len(filas)} eventos -> {args.salida}")
    for dataset in sorted({f['dataset'] for f in filas}):
        sub = [f for f in filas if f["dataset"] == dataset]
        print(f"  {dataset}: {len(sub)} "
              f"({Counter(f['label'] for f in sub)}, caché={Counter(f['estado_cache'] for f in sub)})")
    for event_id, motivo in ACTUALES_EXCLUIDOS:
        print(f"  clip actual excluido {event_id}: {motivo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
