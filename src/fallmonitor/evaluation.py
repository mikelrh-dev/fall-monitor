"""Evaluador offline de permanencia en suelo (F5a).

Este módulo no abre cámara, no carga pesos y no reconfigura el detector. Lee
tres artefactos sintéticos o anotados y produce un informe con denominadores:

- inventario: sesiones, escena, participante pseudónimo y horas programadas u
  observables.
- anotaciones: episodios positivos o negativos con inicio y fin.
- avisos: alertas del sistema, con sesión y, opcionalmente, episodio.

Contrato del evaluador (resumen de `docs/EVALUACION.md`):

- Un aviso válido en un positivo está en `[inicio+120 s, inicio+130 s]` y
  antes de `fin`.
- Un positivo completo perdido es FN, aunque el sistema no haya tenido pose.
- Un positivo cortado antes de los 120 s es no adjudicable.
- Si no hay positivos adjudicables, el recall es `null` (no estimable), no 0.
- Se informa por escena y por sesión, sin mezclar denominadores.

Los formatos son deliberadamente estrictos y no incluyen imágenes ni
coordenadas corporales.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

EVALUATION_SCHEMA_VERSION = 1
MIN_ALERT_NS = 120_000_000_000
MAX_ALERT_NS = 130_000_000_000
NS_PER_HOUR = 3_600_000_000_000

_RE_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_LABELS = ("positive", "negative")


class EvaluationError(ValueError):
    """Inventario, anotaciones o avisos inválidos para evaluar."""


@dataclass(frozen=True)
class Session:
    session_id: str
    scene_id: str
    participant_id: str | None
    programmed_ns: int
    observable_ns: int


@dataclass(frozen=True)
class Episode:
    episode_id: str
    session_id: str
    scene_id: str
    participant_id: str | None
    label: str
    start_ns: int
    end_ns: int
    complete: bool

    @property
    def duration_ns(self) -> int:
        return self.end_ns - self.start_ns


@dataclass(frozen=True)
class Alert:
    alert_id: str
    session_id: str
    event_ns: int
    episode_id: str | None


@dataclass(frozen=True)
class EvaluationData:
    sessions: tuple[Session, ...]
    episodes: tuple[Episode, ...]
    alerts: tuple[Alert, ...]
    profile_sha256: str | None
    inventory_sha256: str
    annotations_sha256: str
    alerts_sha256: str


@dataclass(frozen=True)
class EpisodeResult:
    episode: Episode
    outcome: str
    alert_count: int
    duplicates: int
    early: int
    late: int
    delay_ns: int | None


def _objeto(valor: object, contexto: str) -> dict:
    if not isinstance(valor, dict):
        raise EvaluationError(f"{contexto} debe ser un objeto JSON")
    return valor


def _revisar_claves(objeto: dict, permitidas: set[str], contexto: str) -> None:
    desconocidas = sorted(set(objeto) - permitidas)
    if desconocidas:
        raise EvaluationError(
            f"{contexto}: campo(s) no permitido(s) {', '.join(desconocidas)}"
        )


def _exigir(objeto: dict, claves: tuple[str, ...], contexto: str) -> None:
    faltan = [clave for clave in claves if clave not in objeto]
    if faltan:
        raise EvaluationError(
            f"{contexto}: falta(n) el/los campo(s) {', '.join(faltan)}"
        )


def _texto(valor: object, campo: str) -> str:
    if not isinstance(valor, str) or not valor.strip():
        raise EvaluationError(f"{campo} debe ser texto no vacío")
    return valor


def _entero(valor: object, campo: str, *, minimo: int = 0) -> int:
    if isinstance(valor, bool) or not isinstance(valor, int):
        raise EvaluationError(f"{campo} debe ser un entero, no {valor!r}")
    if valor < minimo:
        raise EvaluationError(f"{campo} debe ser >= {minimo}, no {valor}")
    return valor


def _booleano(valor: object, campo: str) -> bool:
    if not isinstance(valor, bool):
        raise EvaluationError(f"{campo} debe ser true o false")
    return valor


def _leer_json(ruta: Path, contexto: str) -> object:
    ruta = Path(ruta)
    if not ruta.is_file():
        raise EvaluationError(f"no existe el {contexto}: {ruta}")
    try:
        return json.loads(ruta.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise EvaluationError(
            f"{ruta}: JSON inválido en la línea {error.lineno}: {error.msg}"
        ) from error


def _sha256(ruta: Path) -> str:
    digest = hashlib.sha256()
    with Path(ruta).open("rb") as fichero:
        for bloque in iter(lambda: fichero.read(1024 * 1024), b""):
            digest.update(bloque)
    return digest.hexdigest()


def _leer_inventario(ruta: Path) -> tuple[tuple[Session, ...], str | None]:
    raiz = _objeto(_leer_json(ruta, "inventario"), "inventario")
    _revisar_claves(raiz, {"schema_version", "profile_sha256", "sessions"}, "inventario")
    _exigir(raiz, ("schema_version", "sessions"), "inventario")
    if raiz["schema_version"] != EVALUATION_SCHEMA_VERSION:
        raise EvaluationError(
            f"inventario: schema_version no soportada: {raiz['schema_version']!r}"
        )

    perfil = raiz.get("profile_sha256")
    if perfil is not None:
        if not isinstance(perfil, str) or not _RE_SHA256.match(perfil):
            raise EvaluationError(
                "inventario.profile_sha256 debe ser un SHA-256 hexadecimal "
                "de 64 caracteres en minúsculas"
            )

    sesiones_brutas = raiz["sessions"]
    if not isinstance(sesiones_brutas, list) or not sesiones_brutas:
        raise EvaluationError("inventario.sessions debe ser una lista no vacía")

    sesiones: list[Session] = []
    vistas: set[str] = set()
    for indice, bruto in enumerate(sesiones_brutas):
        contexto = f"inventario.sessions[{indice}]"
        objeto = _objeto(bruto, contexto)
        _revisar_claves(
            objeto,
            {
                "session_id",
                "scene_id",
                "participant_id",
                "programmed_ns",
                "observable_ns",
            },
            contexto,
        )
        _exigir(
            objeto,
            ("session_id", "scene_id", "programmed_ns", "observable_ns"),
            contexto,
        )
        session_id = _texto(objeto["session_id"], f"{contexto}.session_id")
        if session_id in vistas:
            raise EvaluationError(f"sesión duplicada en inventario: {session_id}")
        vistas.add(session_id)
        programado = _entero(
            objeto["programmed_ns"], f"{contexto}.programmed_ns", minimo=1
        )
        observable = _entero(
            objeto["observable_ns"], f"{contexto}.observable_ns"
        )
        if observable > programado:
            raise EvaluationError(
                f"{contexto}: observable_ns no puede superar programmed_ns"
            )
        participante = objeto.get("participant_id")
        if participante is not None:
            participante = _texto(participante, f"{contexto}.participant_id")
        sesiones.append(
            Session(
                session_id=session_id,
                scene_id=_texto(objeto["scene_id"], f"{contexto}.scene_id"),
                participant_id=participante,
                programmed_ns=programado,
                observable_ns=observable,
            )
        )
    return tuple(sesiones), perfil


def _leer_anotaciones(
    ruta: Path, sesiones: dict[str, Session]
) -> tuple[Episode, ...]:
    raiz = _objeto(_leer_json(ruta, "anotaciones"), "anotaciones")
    _revisar_claves(raiz, {"schema_version", "episodes"}, "anotaciones")
    _exigir(raiz, ("schema_version", "episodes"), "anotaciones")
    if raiz["schema_version"] != EVALUATION_SCHEMA_VERSION:
        raise EvaluationError(
            f"anotaciones: schema_version no soportada: {raiz['schema_version']!r}"
        )
    brutos = raiz["episodes"]
    if not isinstance(brutos, list):
        raise EvaluationError("anotaciones.episodes debe ser una lista")

    episodios: list[Episode] = []
    vistos: set[str] = set()
    for indice, bruto in enumerate(brutos):
        contexto = f"anotaciones.episodes[{indice}]"
        objeto = _objeto(bruto, contexto)
        _revisar_claves(
            objeto,
            {
                "episode_id",
                "session_id",
                "scene_id",
                "participant_id",
                "label",
                "start_ns",
                "end_ns",
                "complete",
            },
            contexto,
        )
        _exigir(
            objeto,
            ("episode_id", "session_id", "label", "start_ns", "end_ns"),
            contexto,
        )
        episode_id = _texto(objeto["episode_id"], f"{contexto}.episode_id")
        if episode_id in vistos:
            raise EvaluationError(f"episodio duplicado: {episode_id}")
        vistos.add(episode_id)

        session_id = _texto(objeto["session_id"], f"{contexto}.session_id")
        sesion = sesiones.get(session_id)
        if sesion is None:
            raise EvaluationError(
                f"{contexto}: sesión desconocida en inventario: {session_id}"
            )
        scene_id = objeto.get("scene_id", sesion.scene_id)
        scene_id = _texto(scene_id, f"{contexto}.scene_id")
        if scene_id != sesion.scene_id:
            raise EvaluationError(
                f"{contexto}: scene_id no coincide con la sesión {session_id}"
            )
        participante = objeto.get("participant_id")
        if participante is not None:
            participante = _texto(participante, f"{contexto}.participant_id")

        label = objeto["label"]
        if label not in _LABELS:
            raise EvaluationError(
                f"{contexto}.label debe ser 'positive' o 'negative', no {label!r}"
            )
        start_ns = _entero(objeto["start_ns"], f"{contexto}.start_ns")
        end_ns = _entero(objeto["end_ns"], f"{contexto}.end_ns")
        if end_ns <= start_ns:
            raise EvaluationError(f"{contexto}: end_ns debe ser mayor que start_ns")
        complete = objeto.get("complete", True)
        complete = _booleano(complete, f"{contexto}.complete")

        episodios.append(
            Episode(
                episode_id=episode_id,
                session_id=session_id,
                scene_id=scene_id,
                participant_id=participante,
                label=label,
                start_ns=start_ns,
                end_ns=end_ns,
                complete=complete,
            )
        )

    # Solapamientos en la misma sesión hacen ambiguo el emparejamiento por
    # tiempo; el evaluador no elige por conveniencia.
    por_sesion: dict[str, list[Episode]] = {}
    for episodio in episodios:
        por_sesion.setdefault(episodio.session_id, []).append(episodio)
    for session_id, lista in por_sesion.items():
        ordenados = sorted(lista, key=lambda episodio: episodio.start_ns)
        for anterior, siguiente in zip(ordenados, ordenados[1:]):
            if siguiente.start_ns < anterior.end_ns:
                raise EvaluationError(
                    f"anotaciones: episodios solapados en la sesión {session_id}: "
                    f"{anterior.episode_id} y {siguiente.episode_id}"
                )
    return tuple(episodios)


def _leer_avisos(
    ruta: Path,
    sesiones: dict[str, Session],
    episodios: dict[str, Episode],
) -> tuple[Alert, ...]:
    raiz = _objeto(_leer_json(ruta, "avisos"), "avisos")
    _revisar_claves(
        raiz,
        {
            "schema_version",
            "alerts",
            # Procedencia que escribe `camera`: una sola sesión, tiempos
            # relativos a su primer fotograma publicado. El evaluador no la
            # necesita para emparejar, pero debe rechazarla si es ambigua.
            "session_id",
            "time_base",
            "session_start_ns",
            "session_start_utc",
        },
        "avisos",
    )
    _exigir(raiz, ("schema_version", "alerts"), "avisos")
    if raiz["schema_version"] != EVALUATION_SCHEMA_VERSION:
        raise EvaluationError(
            f"avisos: schema_version no soportada: {raiz['schema_version']!r}"
        )

    sesion_documento = raiz.get("session_id")
    if sesion_documento is not None:
        sesion_documento = _texto(sesion_documento, "avisos.session_id")
    base_temporal = raiz.get("time_base")
    if base_temporal is not None and base_temporal != "session_relative":
        raise EvaluationError(
            "avisos.time_base debe ser 'session_relative': los tiempos del "
            "registro se miden desde el primer fotograma de la sesión"
        )
    inicio_ns = raiz.get("session_start_ns")
    if inicio_ns is not None:
        _entero(inicio_ns, "avisos.session_start_ns")
    inicio_utc = raiz.get("session_start_utc")
    if inicio_utc is not None:
        _texto(inicio_utc, "avisos.session_start_utc")

    brutos = raiz["alerts"]
    if not isinstance(brutos, list):
        raise EvaluationError("avisos.alerts debe ser una lista")

    avisos: list[Alert] = []
    vistos: set[str] = set()
    for indice, bruto in enumerate(brutos):
        contexto = f"avisos.alerts[{indice}]"
        objeto = _objeto(bruto, contexto)
        _revisar_claves(
            objeto,
            {"alert_id", "session_id", "scene_id", "event_ns", "episode_id"},
            contexto,
        )
        _exigir(objeto, ("session_id", "event_ns"), contexto)
        session_id = _texto(objeto["session_id"], f"{contexto}.session_id")
        if sesion_documento is not None and session_id != sesion_documento:
            raise EvaluationError(
                f"{contexto}: la sesión {session_id} no coincide con la sesión "
                f"declarada por el documento: {sesion_documento}"
            )
        sesion = sesiones.get(session_id)
        if sesion is None:
            raise EvaluationError(
                f"{contexto}: sesión desconocida en inventario: {session_id}"
            )
        scene_id = objeto.get("scene_id")
        if scene_id is not None and scene_id != sesion.scene_id:
            raise EvaluationError(
                f"{contexto}: scene_id no coincide con la sesión {session_id}"
            )

        alert_id = objeto.get("alert_id", f"aviso-{indice + 1}")
        alert_id = _texto(alert_id, f"{contexto}.alert_id")
        if alert_id in vistos:
            raise EvaluationError(f"aviso duplicado: {alert_id}")
        vistos.add(alert_id)

        episode_id = objeto.get("episode_id")
        if episode_id is not None:
            episode_id = _texto(episode_id, f"{contexto}.episode_id")
            episodio = episodios.get(episode_id)
            if episodio is None:
                raise EvaluationError(
                    f"{contexto}: episodio desconocido: {episode_id}"
                )
            if episodio.session_id != session_id:
                raise EvaluationError(
                    f"{contexto}: el episodio {episode_id} pertenece a otra sesión"
                )

        avisos.append(
            Alert(
                alert_id=alert_id,
                session_id=session_id,
                event_ns=_entero(objeto["event_ns"], f"{contexto}.event_ns"),
                episode_id=episode_id,
            )
        )
    return tuple(avisos)


def load_evaluation_data(
    inventory_path: Path,
    annotations_path: Path,
    alerts_path: Path,
) -> EvaluationData:
    """Carga y valida los tres documentos de evaluación."""
    sesiones, perfil = _leer_inventario(inventory_path)
    sesiones_por_id = {sesion.session_id: sesion for sesion in sesiones}
    episodios = _leer_anotaciones(annotations_path, sesiones_por_id)
    episodios_por_id = {episodio.episode_id: episodio for episodio in episodios}
    avisos = _leer_avisos(alerts_path, sesiones_por_id, episodios_por_id)
    return EvaluationData(
        sessions=sesiones,
        episodes=episodios,
        alerts=avisos,
        profile_sha256=perfil,
        inventory_sha256=_sha256(Path(inventory_path)),
        annotations_sha256=_sha256(Path(annotations_path)),
        alerts_sha256=_sha256(Path(alerts_path)),
    )


def _es_adjudicable(episodio: Episode) -> bool:
    if not episodio.complete:
        return False
    if episodio.label == "positive":
        return episodio.duration_ns >= MIN_ALERT_NS
    return True


def _emparejar_avisos(
    data: EvaluationData,
) -> tuple[dict[str, list[Alert]], list[Alert]]:
    """Asigna cada aviso a un episodio o lo deja como fuera de episodio."""
    por_id = {episodio.episode_id: episodio for episodio in data.episodes}
    por_sesion: dict[str, list[Episode]] = {}
    for episodio in data.episodes:
        por_sesion.setdefault(episodio.session_id, []).append(episodio)

    asignados: dict[str, list[Alert]] = {}
    fuera: list[Alert] = []
    for aviso in data.alerts:
        episodio = None
        if aviso.episode_id is not None:
            vinculado = por_id[aviso.episode_id]
            # episode_id no sustituye al tiempo: si el aviso cae fuera del
            # episodio que declara, se resuelve como si no lo llevara. Así el
            # resultado coincide con el emparejamiento puramente temporal.
            if vinculado.start_ns <= aviso.event_ns < vinculado.end_ns:
                episodio = vinculado

        if episodio is None:
            candidatos = [
                episodio
                for episodio in por_sesion[aviso.session_id]
                if episodio.start_ns <= aviso.event_ns < episodio.end_ns
            ]
            if not candidatos:
                fuera.append(aviso)
                continue
            if len(candidatos) > 1:
                raise EvaluationError(
                    "aviso dentro de varios episodios solapados"
                )
            episodio = candidatos[0]
        asignados.setdefault(episodio.episode_id, []).append(aviso)

    for lista in asignados.values():
        lista.sort(key=lambda aviso: aviso.event_ns)
    return asignados, fuera


def _resultados_por_episodio(
    data: EvaluationData,
) -> tuple[dict[str, EpisodeResult], list[Alert]]:
    asignados, fuera = _emparejar_avisos(data)
    resultados: dict[str, EpisodeResult] = {}
    for episodio in data.episodes:
        avisos = asignados.get(episodio.episode_id, [])
        adjudicable = _es_adjudicable(episodio)
        duplicados = max(len(avisos) - 1, 0)

        if not adjudicable:
            resultados[episodio.episode_id] = EpisodeResult(
                episode=episodio,
                outcome="not_adjudicable",
                alert_count=len(avisos),
                duplicates=duplicados,
                early=0,
                late=0,
                delay_ns=None,
            )
            continue

        if episodio.label == "negative":
            resultados[episodio.episode_id] = EpisodeResult(
                episode=episodio,
                outcome="false_alarm" if avisos else "negative_clear",
                alert_count=len(avisos),
                duplicates=duplicados,
                early=0,
                late=0,
                delay_ns=None,
            )
            continue

        if not avisos:
            resultados[episodio.episode_id] = EpisodeResult(
                episode=episodio,
                outcome="fn",
                alert_count=0,
                duplicates=0,
                early=0,
                late=0,
                delay_ns=None,
            )
            continue

        primero = avisos[0]
        en_ventana = (
            episodio.start_ns + MIN_ALERT_NS
            <= primero.event_ns
            <= episodio.start_ns + MAX_ALERT_NS
            and primero.event_ns < episodio.end_ns
        )
        if en_ventana:
            resultados[episodio.episode_id] = EpisodeResult(
                episode=episodio,
                outcome="tp",
                alert_count=len(avisos),
                duplicates=duplicados,
                early=0,
                late=0,
                delay_ns=primero.event_ns - episodio.start_ns,
            )
        else:
            anticipado = primero.event_ns < episodio.start_ns + MIN_ALERT_NS
            resultados[episodio.episode_id] = EpisodeResult(
                episode=episodio,
                outcome="fn",
                alert_count=len(avisos),
                duplicates=duplicados,
                early=1 if anticipado else 0,
                late=0 if anticipado else 1,
                delay_ns=None,
            )
    return resultados, fuera


def _mediana(valores: list[int]) -> int | None:
    if not valores:
        return None
    ordenados = sorted(valores)
    mitad = len(ordenados) // 2
    if len(ordenados) % 2:
        return ordenados[mitad]
    return (ordenados[mitad - 1] + ordenados[mitad]) // 2


def _p95(valores: list[int]) -> int | None:
    if not valores:
        return None
    ordenados = sorted(valores)
    indice = max(0, math.ceil(0.95 * len(ordenados)) - 1)
    return ordenados[indice]


def _metricas(
    sesiones: list[Session],
    episodios: list[Episode],
    resultados: dict[str, EpisodeResult],
    avisos_fuera: list[Alert],
) -> dict:
    """Agrega un grupo sin mezclar denominadores con otros grupos."""
    ids_sesiones = {sesion.session_id for sesion in sesiones}
    resultados_grupo = [resultados[episodio.episode_id] for episodio in episodios]

    positivos = [episodio for episodio in episodios if episodio.label == "positive"]
    positivos_adjudicables = [
        episodio for episodio in positivos if _es_adjudicable(episodio)
    ]
    positivos_no_adjudicables = [
        episodio for episodio in positivos if not _es_adjudicable(episodio)
    ]
    negativos_adjudicables = [
        episodio
        for episodio in episodios
        if episodio.label == "negative" and _es_adjudicable(episodio)
    ]

    tp = sum(1 for resultado in resultados_grupo if resultado.outcome == "tp")
    fn = sum(1 for resultado in resultados_grupo if resultado.outcome == "fn")
    # Cada aviso emitido en un negativo evaluable cuenta como carga, aunque
    # sea el segundo del mismo episodio. `duplicates` lo etiqueta aparte y no
    # lo descuenta de las falsas alarmas.
    falsas_alarmas = sum(
        resultado.alert_count
        for resultado in resultados_grupo
        if resultado.outcome == "false_alarm"
    )
    duplicados = sum(resultado.duplicates for resultado in resultados_grupo)
    anticipados = sum(resultado.early for resultado in resultados_grupo)
    tardios = sum(resultado.late for resultado in resultados_grupo)
    no_adjudicables = sum(
        1 for resultado in resultados_grupo if resultado.outcome == "not_adjudicable"
    )
    avisos_no_adjudicables = sum(
        resultado.alert_count
        for resultado in resultados_grupo
        if resultado.outcome == "not_adjudicable"
    )
    fuera = sum(1 for aviso in avisos_fuera if aviso.session_id in ids_sesiones)

    demoras = [
        resultado.delay_ns
        for resultado in resultados_grupo
        if resultado.outcome == "tp" and resultado.delay_ns is not None
    ]

    programado_ns = sum(sesion.programmed_ns for sesion in sesiones)
    observable_ns = sum(sesion.observable_ns for sesion in sesiones)
    negativo_ns = sum(episodio.duration_ns for episodio in negativos_adjudicables)

    denominador_recall = tp + fn
    recall = tp / denominador_recall if denominador_recall else None
    horas_negativas = negativo_ns / NS_PER_HOUR
    fa_por_hora = (
        falsas_alarmas / horas_negativas if horas_negativas > 0 else None
    )
    # Aproximación unilateral de Poisson solo si no hubo FA; no es una
    # garantía de ausencia de error.
    fa_limite_95 = (
        -math.log(0.05) / horas_negativas
        if falsas_alarmas == 0 and horas_negativas > 0
        else None
    )

    return {
        "programmed_ns": programado_ns,
        "observable_ns": observable_ns,
        "observable_ratio": (
            observable_ns / programado_ns if programado_ns > 0 else None
        ),
        "episodes_annotated": len(episodios),
        "episodes_adjudicable": len(episodios) - no_adjudicables,
        "episodes_not_adjudicable": no_adjudicables,
        "not_adjudicable_ratio": (
            no_adjudicables / len(episodios) if episodios else None
        ),
        "positive_total": len(positivos),
        "positive_adjudicable": len(positivos_adjudicables),
        "positive_not_adjudicable": len(positivos_no_adjudicables),
        "negative_adjudicable": len(negativos_adjudicables),
        "negative_ns": negativo_ns,
        "negative_hours": horas_negativas,
        "tp": tp,
        "fn": fn,
        "recall": recall,
        "false_alarms": falsas_alarmas,
        "duplicates": duplicados,
        "early": anticipados,
        "late": tardios,
        "unmatched_alerts": fuera,
        "not_adjudicable_alerts": avisos_no_adjudicables,
        "alerts_total": sum(resultado.alert_count for resultado in resultados_grupo)
        + fuera,
        "delay_count": len(demoras),
        "delay_median_ns": _mediana(demoras),
        "delay_p95_ns": _p95(demoras),
        "false_alarms_per_hour": fa_por_hora,
        "false_alarms_upper_95_per_hour": fa_limite_95,
    }


def evaluate_data(data: EvaluationData) -> dict:
    """Calcula el informe global y los desgloses por escena y sesión."""
    resultados, fuera = _resultados_por_episodio(data)

    escenas: dict[str, list[Session]] = {}
    sesiones: dict[str, list[Session]] = {}
    for sesion in data.sessions:
        escenas.setdefault(sesion.scene_id, []).append(sesion)
        sesiones.setdefault(sesion.session_id, []).append(sesion)

    by_scene = {}
    for scene_id, lista_sesiones in escenas.items():
        ids = {sesion.session_id for sesion in lista_sesiones}
        episodios = [episodio for episodio in data.episodes if episodio.session_id in ids]
        by_scene[scene_id] = _metricas(lista_sesiones, episodios, resultados, fuera)

    by_session = {}
    for session_id, lista_sesiones in sesiones.items():
        episodios = [
            episodio for episodio in data.episodes if episodio.session_id == session_id
        ]
        by_session[session_id] = _metricas(
            lista_sesiones, episodios, resultados, fuera
        )

    return {
        "schema_version": EVALUATION_SCHEMA_VERSION,
        "evaluator": "f5a",
        "hashes": {
            "profile_sha256": data.profile_sha256,
            "inventory_sha256": data.inventory_sha256,
            "annotations_sha256": data.annotations_sha256,
            "alerts_sha256": data.alerts_sha256,
        },
        "overall": _metricas(
            list(data.sessions), list(data.episodes), resultados, fuera
        ),
        "by_scene": by_scene,
        "by_session": by_session,
    }


def evaluate_files(
    inventory_path: Path,
    annotations_path: Path,
    alerts_path: Path,
) -> dict:
    """Carga los tres artefactos y devuelve el informe de F5a."""
    return evaluate_data(
        load_evaluation_data(inventory_path, annotations_path, alerts_path)
    )
