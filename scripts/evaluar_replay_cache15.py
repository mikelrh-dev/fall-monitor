"""Re-evalua el motor sobre la cache15 (670 eventos) sin cargar YOLO.

Restaura el papel del antiguo evaluacion_simple.py: corre el perfil
motor_simple_v1 (configs/motor_simple_v1_experimental.json) sobre las
predicciones cacheadas de la cache15 y reporta metricas por evento.
Tambien aplica las simulaciones de cadencia del README (stride2,
stride3, random20 y hueco de 1 s) conservando los timestamps originales
de los frames retenidos.

Uso:
    python scripts/evaluar_replay_cache15.py --cache-dir <dir/train>
    python scripts/evaluar_replay_cache15.py --cache-dir <dir/train> --sin-veto
"""

import argparse
import hashlib
import json
import random
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from evaluar_reglas_cacheadas import _detection_from_record, _read_event_cache  # noqa: E402
from fallmonitor.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from fallmonitor.reglas.motor_simple import SimpleRuleEngine  # noqa: E402

CACHE_ID_DEFECTO = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
CONFIG_DEFECTO = ROOT / "configs" / "motor_simple_v1_experimental.json"
ESCENARIOS = ("regular", "stride2", "stride3", "random20", "burst1s")
VENTANA_BURST_NS = 500_000_000  # mitad de la ventana de 1 s


def seleccionar_frames(frames, modo, rng):
    """Filtra los frames de un evento segun el escenario de cadencia.

    Los timestamps de los frames retenidos no se modifican: la simulacion
    entrega menos observaciones al motor, no un tiempo reescalado.
    """
    if modo == "regular":
        return list(frames)
    if modo == "stride2":
        return list(frames[0::2])
    if modo == "stride3":
        return list(frames[0::3])
    if modo == "random20":
        descartados = set(rng.sample(range(len(frames)), k=int(len(frames) * 0.20)))
        return [f for i, f in enumerate(frames) if i not in descartados]
    if modo == "burst1s":
        if not frames:
            return []
        primero = frames[0]["timestamp_ns"]
        ultimo = frames[-1]["timestamp_ns"]
        centro = (primero + ultimo) / 2
        return [
            f for f in frames
            if not (centro - VENTANA_BURST_NS <= f["timestamp_ns"] <= centro + VENTANA_BURST_NS)
        ]
    raise ValueError(f"escenario desconocido: {modo!r}; validos: {list(ESCENARIOS)}")


def metricas_binarias(outcomes: Iterable[tuple[str, bool]]) -> dict[str, Any]:
    """TP/FP/FN/TN sobre eventos binarios; el resto cuenta como excluido."""
    tp = fp = fn = tn = excluidos = 0
    for etiqueta, predicho in outcomes:
        if etiqueta == "fall":
            if predicho:
                tp += 1
            else:
                fn += 1
        elif etiqueta == "not_fallen":
            if predicho:
                fp += 1
            else:
                tn += 1
        else:
            excluidos += 1
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "mixtos_excluidos": excluidos,
    }


def evaluar_evento(frames, *, crear_engine, modo, rng, session_id) -> bool:
    """Corre un motor fresco sobre un evento y dice si emite alguna caida."""
    engine = crear_engine()
    predicho = False
    for frame in seleccionar_frames(frames, modo, rng):
        detecciones = tuple(
            _detection_from_record(record) for record in frame["detections"]
        )
        update = engine.update(
            detecciones, event_ns=frame["timestamp_ns"], session_id=session_id
        )
        if update.fall.event is not None:
            predicho = True
    # Cierre de secuencia: un stream continuo emitiria los eventos que el
    # veto de sentado retiene al vencer su ventana.
    for flushed in engine.flush_sitting_veto():
        if flushed.fall.event is not None:
            predicho = True
    return predicho


def cargar_eventos(cache_dir: Path, cache_id: str) -> list[tuple[dict, list]]:
    """Lee y valida los eventos cacheados (cabecera, frames, cierre)."""
    ficheros = sorted(cache_dir.rglob("*.jsonl"))
    if not ficheros:
        raise ValueError(f"sin JSONL en {cache_dir}")
    eventos = []
    ajustes = None
    for path in ficheros:
        header, frames = _read_event_cache(path, cache_id=cache_id, split="train")
        if ajustes is None:
            ajustes = header.get("settings", {})
            if not (
                ajustes.get("confidence") == 0.1
                and ajustes.get("imgsz") == 1280
                and ajustes.get("weights_sha256")
                == "62bb56ea4d5c3d2969bb4418ccfb99cb705412f8b87eff5b1fa260e8494e855d"
                and ajustes.get("input_mode") == "direct-video"
            ):
                raise ValueError(
                    f"ajustes de cache inesperados: confianza={ajustes.get('confidence')} "
                    f"imgsz={ajustes.get('imgsz')} input_mode={ajustes.get('input_mode')} "
                    f"weights={str(ajustes.get('weights_sha256'))[:12]}..."
                )
        eventos.append((header, frames))
    return eventos


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Evalua el perfil motor_simple_v1 sobre la cache15 (sin YOLO)."
    )
    parser.add_argument("--cache-dir", type=Path, required=True,
                        help="directorio train de la cache (con los JSONL por evento)")
    parser.add_argument("--cache-id", default=CACHE_ID_DEFECTO)
    parser.add_argument("--config", type=Path, default=CONFIG_DEFECTO)
    parser.add_argument("--escenarios", default=",".join(ESCENARIOS),
                        help="escenarios separados por comas (regular,stride2,...)")
    parser.add_argument("--semilla", type=int, default=12345,
                        help="semilla del descarte aleatorio random20")
    parser.add_argument("--sin-veto", action="store_true",
                        help="desactiva el veto de sentado (ablacion)")
    parser.add_argument("--salida", type=Path,
                        help="escribe el informe JSON tambien en este fichero")
    args = parser.parse_args(argv)

    escenarios = [e.strip() for e in args.escenarios.split(",") if e.strip()]
    desconocidos = [e for e in escenarios if e not in ESCENARIOS]
    if desconocidos:
        parser.error(f"escenarios desconocidos: {desconocidos}")

    settings = load_shadow_rule_settings(args.config)
    if args.sin_veto:
        settings = replace(
            settings,
            fall=replace(settings.fall, sitting_veto_enabled=False),
        )
    veto = bool(settings.fall.sitting_veto_enabled)

    def crear_engine():
        return SimpleRuleEngine(settings=settings)

    eventos = cargar_eventos(args.cache_dir, args.cache_id)
    resultados = {}
    for modo in escenarios:
        rng = random.Random(args.semilla)
        outcomes = [
            (
                str(header.get("label")),
                evaluar_evento(
                    frames, crear_engine=crear_engine, modo=modo, rng=rng,
                    session_id=str(header["event_id"]),
                ),
            )
            for header, frames in eventos
        ]
        resultados[modo] = metricas_binarias(outcomes)

    informe = {
        "cache_id": args.cache_id,
        "eventos": len(eventos),
        "config_sha256": hashlib.sha256(args.config.read_bytes()).hexdigest(),
        "veto_sitting_enabled": veto,
        "semilla_random20": args.semilla,
        "escenarios": resultados,
    }
    serializado = json.dumps(informe, ensure_ascii=False, indent=2)
    if args.salida:
        args.salida.write_text(serializado + "\n", encoding="utf-8")
    print(serializado)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
