"""Interfaz de línea de comandos de `fallmonitor`.

`doctor`, `demo`, `camera` y `bench` ejecutan trabajo real. `evaluate` lee
artefactos ya anotados y produce un informe offline; no abre cámara ni carga
pesos.

`camera` y `bench` exigen un perfil con pesos y verifican su hash **antes** de
abrir la cámara; si algo falla, no se toca el dispositivo. Ningún comando
descarga pesos ni adapta nada a la sala: el suelo es todo el fotograma.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from fallmonitor.app import (
    DEFAULT_DEMO_TIMING,
    Pipeline,
    format_bench_report,
    run_bench,
    run_camera,
    run_trace,
    timer_from_timing,
)
from fallmonitor.contracts import ContractError, read_trace
from fallmonitor.config import (
    ConfigError,
    Profile,
    load_profile,
    verify_weights_hash,
)
from fallmonitor.evaluation import EvaluationError, evaluate_files
from fallmonitor.pose import PoseAdapter
from fallmonitor.reglas import (
    CRITERIOS_AGNOSTICOS,
    GeometryCriteria,
    GeometryEvaluator,
)
from fallmonitor.source import FrameSource, FrameStatus, OpenCvBackend, SourceError

EXIT_OK = 0
EXIT_ERROR = 2

VERSION_PYTHON_MINIMA = (3, 12)


def _construir_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fallmonitor",
        description=(
            "Detector local de permanencia en el suelo (prototipo TFG). "
            "Modo de prueba: no graba imágenes ni emite avisos operativos."
        ),
    )
    subcomandos = parser.add_subparsers(dest="comando", metavar="COMANDO")

    doctor = subcomandos.add_parser(
        "doctor",
        help="verifica entorno, perfil y, si se dan, los pesos locales",
    )
    doctor.add_argument(
        "--profile",
        required=True,
        type=Path,
        help="perfil de ejecución con pesos",
    )
    doctor.add_argument(
        "--weights",
        type=Path,
        default=None,
        help="ruta local del peso; no se descarga nada",
    )

    demo = subcomandos.add_parser(
        "demo",
        help="recorre una traza sintética con el temporizador real, sin cámara",
    )
    demo.add_argument("--trace", required=True, type=Path)
    demo.add_argument(
        "--profile",
        type=Path,
        default=None,
        help=(
            "perfil de donde tomar persistence_s, rearm_s y max_gap_s; "
            "si se omite se usa la temporización sintética incorporada"
        ),
    )

    camera = subcomandos.add_parser(
        "camera",
        help="modo sombra con cámara local, sin grabación",
    )
    camera.add_argument(
        "--profile",
        required=True,
        type=Path,
        help="perfil de ejecución con pesos",
    )
    camera.add_argument("--weights", required=True, type=Path)
    camera.add_argument(
        "--shadow-rules",
        action="store_true",
        help="activa el motor optativo de posturas y eventos en modo sombra",
    )
    camera.add_argument(
        "--perfil-reglas",
        type=str,
        default=None,
        help=(
            "perfil de reglas explícito para el motor sombra (allowlist o "
            "ruta .json); sin valor se declara el perfil de la superficie"
        ),
    )
    camera.add_argument(
        "--session-id",
        type=str,
        default=None,
        help=(
            "identificador de sesión, el mismo que usará el inventario de "
            "evaluación; si se omite se deriva de la fuente"
        ),
    )
    camera.add_argument(
        "--events-out",
        type=Path,
        default=None,
        help=(
            "escribe los avisos en un JSON evaluable por `evaluate`; "
            "no sobrescribe un fichero existente"
        ),
    )
    fuente_camera = camera.add_mutually_exclusive_group(required=True)
    fuente_camera.add_argument(
        "--device-index",
        type=int,
        help="índice de una cámara local enumerada por el sistema",
    )
    fuente_camera.add_argument(
        "--camera-url",
        type=str,
        help="URL de una cámara IP, por ejemplo http://host:8080/video",
    )

    bench = subcomandos.add_parser(
        "bench",
        help="mide cadencia, descartes y latencia p95 con cámara local",
    )
    bench.add_argument(
        "--profile",
        required=True,
        type=Path,
        help="perfil de ejecución con pesos",
    )
    bench.add_argument("--weights", required=True, type=Path)
    fuente_bench = bench.add_mutually_exclusive_group(required=True)
    fuente_bench.add_argument(
        "--device-index",
        type=int,
        help="índice de una cámara local enumerada por el sistema",
    )
    fuente_bench.add_argument(
        "--camera-url",
        type=str,
        help="URL de una cámara IP, por ejemplo http://host:8080/video",
    )
    bench.add_argument("--duration-s", required=True, type=int)
    bench.add_argument("--output", required=True, type=Path)

    evaluate = subcomandos.add_parser(
        "evaluate",
        help="evalúa episodios anotados sin cámara ni pesos",
    )
    evaluate.add_argument("--inventory", required=True, type=Path)
    evaluate.add_argument("--annotations", required=True, type=Path)
    evaluate.add_argument("--events", required=True, type=Path)
    evaluate.add_argument("--output", required=True, type=Path)

    return parser


def _versiones_instaladas() -> dict[str, str]:
    """Versiones declaradas en el entorno, sin importar los paquetes."""
    versiones: dict[str, str] = {}
    for nombre in ("ultralytics", "torch", "opencv-python"):
        try:
            versiones[nombre] = importlib.metadata.version(nombre)
        except importlib.metadata.PackageNotFoundError:
            versiones[nombre] = "no instalado"
    return versiones


def _cargar_perfil(args: argparse.Namespace) -> Profile:
    """Carga el perfil de ejecución indicado en `--profile`."""
    return load_profile(args.profile)


def _comando_doctor(args: argparse.Namespace) -> int:
    version_python = sys.version_info[:2]
    print(f"Python {platform.python_version()} ({sys.executable})")
    if version_python < VERSION_PYTHON_MINIMA:
        print(
            "error: se requiere Python "
            f"{VERSION_PYTHON_MINIMA[0]}.{VERSION_PYTHON_MINIMA[1]} o superior",
            file=sys.stderr,
        )
        return EXIT_ERROR

    for nombre, version in _versiones_instaladas().items():
        print(f"  {nombre}: {version}")
    print(
        "  (la capacidad CPU/GPU y CUDA se mide en la fase 2 con los pesos; "
        "doctor no infiere rendimiento)"
    )

    perfil = _cargar_perfil(args)
    print(f"Perfil: {perfil.profile_id} ({perfil.profile_kind})")
    if perfil.description:
        print(f"  {perfil.description}")
    print(
        "  timing: "
        f"persistence_s={perfil.timing.persistence_s}, "
        f"rearm_s={perfil.timing.rearm_s}, "
        f"max_gap_s={perfil.timing.max_gap_s}, "
        f"target_decisions_per_s={perfil.timing.target_decisions_per_s}"
    )

    print("  suelo: fotograma completo, sin adaptación a la sala")

    if perfil.weights is not None:
        if args.weights is None:
            print(
                "error: el perfil declara pesos con hash; indique --weights "
                "con la ruta local para verificarlos",
                file=sys.stderr,
            )
            return EXIT_ERROR
        verify_weights_hash(perfil, args.weights)
        print(f"  pesos: SHA-256 verificado en {args.weights}")
        print(
            f"  inferencia: imgsz={perfil.weights.imgsz}, "
            f"conf={perfil.weights.conf}, kconf={perfil.weights.kconf}, "
            f"batch={perfil.weights.batch}, "
            f"device={perfil.weights.inference_device}"
        )
    elif args.weights is not None:
        print(
            "  AVISO: el perfil no declara hash de pesos; no se puede "
            "verificar la ruta indicada"
        )
    else:
        print("  pesos: el perfil no declara pesos (demostración sintética)")

    problemas = perfil.problems_for_camera()
    if problemas:
        print("  AVISO: este perfil no puede arrancar en modo cámara:")
        for problema in problemas:
            print(f"    - {problema}")
    else:
        print("  perfil completo para modo cámara")

    print("doctor: OK")
    return EXIT_OK


def _comando_demo(args: argparse.Namespace) -> int:
    traza = read_trace(args.trace)

    if args.profile is None:
        temporizacion = DEFAULT_DEMO_TIMING
        origen_temporizacion = "sintética incorporada"
    else:
        perfil = load_profile(args.profile)
        temporizacion = perfil.timing
        origen_temporizacion = str(perfil.source_path)

    resultado = run_trace(traza, timer=timer_from_timing(temporizacion))
    duracion_s = traza.duration_ns / 1e9

    print(f"Traza: {traza.source_path}")
    print(f"  sesión: {traza.header.session_id}")
    print(f"  base de tiempo: {traza.header.time_base}")
    print(f"  duración: {duracion_s:.3f} s")
    print(f"  observaciones: {resultado.observations}")
    for estado, cantidad in resultado.counts_by_state.items():
        print(f"    {estado}: {cantidad}")
    print(f"  temporización: {origen_temporizacion}")
    print(
        f"  tiempo máximo acreditado: {resultado.max_credited_ns / 1e9:.3f} s"
    )
    print(f"  tiempo acreditado final: {resultado.credited_ns / 1e9:.3f} s")
    print(f"  estado final: {resultado.final_status.value}")
    print(f"  avisos: {len(resultado.alerts)}")
    for aviso in resultado.alerts:
        print(
            f"    - {aviso.message} a los {aviso.event_ns / 1e9:.3f} s "
            f"de fuente (episodio {aviso.episode_key})"
        )
    print("demo: OK (sin cámara, sin pesos y sin backend de visión)")
    return EXIT_OK


def _perfil_y_pesos_verificados(args: argparse.Namespace) -> tuple[Profile, str]:
    """Valida perfil y pesos sin tocar la cámara ni cargar el modelo."""
    perfil = _cargar_perfil(args)
    perfil.require_camera_ready()
    sha256 = verify_weights_hash(perfil, args.weights)
    return perfil, sha256


def _id_de_sesion(args: argparse.Namespace) -> str:
    """Identificador estable que comparten avisos, inventario y anotaciones."""
    solicitado = getattr(args, "session_id", None)
    if solicitado is not None:
        if not solicitado.strip():
            raise ConfigError("--session-id no puede estar vacío")
        return solicitado
    if args.camera_url is not None:
        return "camera-url"
    return f"camera-{args.device_index}"


def _pipeline_de_camara(perfil: Profile, args: argparse.Namespace) -> Pipeline:
    """Construye la cadena completa; solo se llama tras validar perfil y pesos."""
    if perfil.weights is None:  # ya lo garantiza require_camera_ready
        raise ConfigError(f"el perfil '{perfil.profile_id}' no declara pesos")

    # No se adapta nada a la sala: se acepta la resolución que entregue la
    # cámara y todo el fotograma cuenta como suelo.
    criterios = (
        GeometryCriteria.from_thresholds(perfil.geometry)
        if perfil.geometry is not None
        else CRITERIOS_AGNOSTICOS
    )
    geometria = GeometryEvaluator(criterios)

    if args.camera_url is not None:
        # Cámara IP: OpenCV recibe la URL directamente.
        def abrir_backend():
            return OpenCvBackend(args.camera_url)
    else:
        def abrir_backend():
            return OpenCvBackend(args.device_index)

    session_id = _id_de_sesion(args)

    # Los pesos se cargan antes de abrir el dispositivo: un fallo de carga
    # no debe dejar la cámara abierta.
    adaptador = PoseAdapter.from_weights(args.weights)
    fuente = FrameSource(
        abrir_backend,
        clock_ns=time.monotonic_ns,
        # La misma tolerancia que el temporizador: una imagen más vieja que
        # max_gap no puede sostener evidencia continua.
        max_frame_age_ns=int(perfil.timing.max_gap_s * 1e9),
        session_id=session_id,
    )
    return Pipeline(
        source=fuente,
        pose=adaptador,
        geometry=geometria,
        timer=timer_from_timing(perfil.timing),
        conf=perfil.weights.conf,
        imgsz=perfil.weights.imgsz,
        device=perfil.weights.inference_device,
        session_id=session_id,
        target_decisions_per_s=perfil.timing.target_decisions_per_s,
        enable_shadow_rules=getattr(args, "shadow_rules", False),
        shadow_perfil=getattr(args, "perfil_reglas", None),
    )


def _escribir_registro_avisos(
    ruta: Path,
    *,
    session_id: str,
    ancla_ns: int | None,
    ancla_utc: str | None,
    avisos: list,
) -> None:
    """Registro evaluable: una sesión y tiempos desde su primer frame.

    `event_ns` se escribe relativo al primer fotograma publicado para que
    `evaluate` pueda compararlo con anotaciones de la misma sesión. El
    instante absoluto se conserva como procedencia, no como base de medida.
    """
    documento: dict = {}
    documento["schema_version"] = 1
    documento["session_id"] = session_id
    if ancla_ns is not None:
        documento["time_base"] = "session_relative"
        documento["session_start_ns"] = ancla_ns
        if ancla_utc is not None:
            documento["session_start_utc"] = ancla_utc

    alertas = []
    for indice, aviso in enumerate(avisos, start=1):
        relativo_ns = 0 if ancla_ns is None else max(aviso.event_ns - ancla_ns, 0)
        alerta = {
            "alert_id": f"{session_id}-aviso-{indice:03d}",
            "session_id": session_id,
            "event_ns": relativo_ns,
        }
        alertas.append(alerta)
    documento["alerts"] = alertas

    ruta.write_text(
        json.dumps(documento, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _comando_camera(args: argparse.Namespace) -> int:
    # No se sobrescribe un registro anterior: se comprueba antes de validar
    # el perfil o abrir la cámara.
    if args.events_out is not None and args.events_out.exists():
        print(
            f"error: {args.events_out} ya existe; camera no sobrescribe",
            file=sys.stderr,
        )
        return EXIT_ERROR

    perfil, _ = _perfil_y_pesos_verificados(args)
    pipeline = _pipeline_de_camara(perfil, args)
    session_id = _id_de_sesion(args)

    fuente_descrita = (
        "URL de cámara" if args.camera_url is not None else f"índice {args.device_index}"
    )
    print(
        f"camera: perfil {perfil.profile_id}, {fuente_descrita}; "
        "modo sombra, sin grabación"
    )
    estado_previo = None
    # Ancla temporal de la sesión: el primer fotograma publicado. Sin ella no
    # se puede escribir un registro comparable con las anotaciones.
    ancla_ns: int | None = None
    ancla_utc: str | None = None
    avisos: list = []

    def mostrar(actualizacion) -> None:
        nonlocal estado_previo, ancla_ns, ancla_utc
        observacion = actualizacion.observation
        if ancla_ns is None and actualizacion.status is FrameStatus.OK:
            ancla_ns = observacion.event_ns
            ancla_utc = datetime.now(timezone.utc).isoformat(timespec="seconds")
        # El estado solo se imprime cuando cambia, pero un aviso puede
        # emitirse en una actualización con la misma postura: se muestra
        # siempre, y una sola vez por evento.
        if observacion.state is not estado_previo:
            estado_previo = observacion.state
            motivo = f" ({observacion.reason})" if observacion.reason else ""
            print(
                f"  {observacion.event_ns / 1e9:.3f} s: "
                f"{observacion.state.value}{motivo}"
            )
        aviso = actualizacion.timer.alert
        if aviso is not None:
            avisos.append(aviso)
            print(
                f"  AVISO: {aviso.message} a los "
                f"{aviso.event_ns / 1e9:.3f} s de fuente "
                f"(episodio {aviso.episode_key})"
            )

    try:
        run_camera(pipeline, on_update=mostrar)
    except KeyboardInterrupt:
        print("camera: detenido por el operador")

    resumen = pipeline.telemetry.summary()
    print(
        "camera: frames publicados "
        f"{resumen.frames_published}, descartes {resumen.discarded_frames}, "
        f"lecturas fallidas {resumen.read_failures}, "
        f"caducadas {resumen.stale_frames}"
    )

    if args.events_out is not None:
        if ancla_ns is None:
            print(
                "  AVISO: no se publicó ningún frame; el registro queda sin "
                "ancla temporal y no debe usarse para evaluar",
                file=sys.stderr,
            )
        _escribir_registro_avisos(
            args.events_out,
            session_id=session_id,
            ancla_ns=ancla_ns,
            ancla_utc=ancla_utc,
            avisos=avisos,
        )
        print(
            f"camera: sesión {session_id}, ancla {ancla_utc or 'sin frames'}, "
            f"{len(avisos)} aviso(s) en {args.events_out}"
        )
    return EXIT_OK


def _comando_bench(args: argparse.Namespace) -> int:
    if args.duration_s <= 0:
        print("error: --duration-s debe ser positivo", file=sys.stderr)
        return EXIT_ERROR
    # No se sobrescribe un informe anterior: se comprueba antes de abrir nada.
    if args.output.exists():
        print(
            f"error: {args.output} ya existe; bench no sobrescribe",
            file=sys.stderr,
        )
        return EXIT_ERROR

    perfil, sha256 = _perfil_y_pesos_verificados(args)
    pipeline = _pipeline_de_camara(perfil, args)
    print(f"bench: midiendo {args.duration_s} s con perfil {perfil.profile_id}...")
    reporte = run_bench(
        pipeline,
        duration_ns=args.duration_s * 1_000_000_000,
        simulated=False,
    )
    lineas = list(
        format_bench_report(
            reporte, profile_id=perfil.profile_id, weights_sha256=sha256
        )
    )
    args.output.write_text("\n".join(lineas) + "\n", encoding="utf-8")
    for linea in lineas:
        print(linea)
    print(f"bench: informe en {args.output}")
    return EXIT_OK


def _comando_evaluate(args: argparse.Namespace) -> int:
    if args.output.exists():
        raise EvaluationError(f"el informe ya existe y no se sobrescribe: {args.output}")

    informe = evaluate_files(args.inventory, args.annotations, args.events)
    args.output.write_text(
        json.dumps(informe, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    global_metrics = informe["overall"]
    recall = global_metrics["recall"]
    recall_texto = (
        f"{recall:.3f}" if recall is not None else "no estimable (sin positivos adjudicables)"
    )
    cobertura = global_metrics["observable_ratio"]
    cobertura_texto = (
        f"{cobertura:.3f}" if cobertura is not None else "no disponible"
    )
    demora = global_metrics["delay_median_ns"]
    demora_texto = f"{demora / 1e9:.3f} s" if demora is not None else "no disponible"
    p95 = global_metrics["delay_p95_ns"]
    p95_texto = f"{p95 / 1e9:.3f} s" if p95 is not None else "no disponible"
    fa_hora = global_metrics["false_alarms_per_hour"]
    fa_texto = f"{fa_hora:.3f}" if fa_hora is not None else "no estimable"

    print("evaluate: informe F5a")
    print(
        f"  salas: {len(informe['by_scene'])}, "
        f"sesiones: {len(informe['by_session'])}"
    )
    print(
        f"  positivos adjudicables: {global_metrics['positive_adjudicable']}, "
        f"TP: {global_metrics['tp']}, FN: {global_metrics['fn']}, recall: {recall_texto}"
    )
    print(
        f"  falsas alarmas: {global_metrics['false_alarms']}, "
        f"duplicados: {global_metrics['duplicates']}, "
        f"anticipados: {global_metrics['early']}, "
        f"tardíos: {global_metrics['late']}, "
        f"fuera de episodio: {global_metrics['unmatched_alerts']}"
    )
    print(f"  FA por hora negativa: {fa_texto}")
    print(
        f"  cobertura observable: {cobertura_texto}; "
        f"episodios no adjudicables: {global_metrics['episodes_not_adjudicable']}"
    )
    print(f"  demora mediana: {demora_texto}; p95: {p95_texto}")
    print(f"evaluate: informe en {args.output}")
    return EXIT_OK


def main(argv: list[str] | None = None) -> int:
    """Punto de entrada; devuelve el código de salida en vez de abortar."""
    parser = _construir_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as salida:  # argparse ya imprimió su mensaje
        return salida.code if isinstance(salida.code, int) else EXIT_ERROR

    if args.comando is None:
        parser.print_help(sys.stderr)
        return EXIT_ERROR

    despacho = {
        "doctor": _comando_doctor,
        "demo": _comando_demo,
        "camera": _comando_camera,
        "bench": _comando_bench,
        "evaluate": _comando_evaluate,
    }
    try:
        return despacho[args.comando](args)
    except (ConfigError, ContractError, SourceError, EvaluationError) as error:
        print(f"error: {error}", file=sys.stderr)
        return EXIT_ERROR


if __name__ == "__main__":
    sys.exit(main())
