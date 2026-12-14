"""Modelo de configuración validado de `fallmonitor`.

Un perfil es un JSON inmutable que declara pesos, umbrales de postura y
temporización. El esquema es estricto: un campo desconocido no se ignora,
porque podría estar escondiendo un detector de muebles u otra dependencia fuera
del contrato.

El sistema no se adapta a la sala: un perfil no declara polígonos de suelo ni
exclusiones de muebles, y todo el fotograma cuenta como suelo. Si el perfil no
declara `geometry`, el runtime usa los umbrales provisionales de
`reglas.CRITERIOS_AGNOSTICOS`.

Tipos de perfil:

- `synthetic`: demostración con traza, sin cámara ni pesos.
- `template`: perfil de ejecución con pesos, apto para cámara.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

SCHEMA_VERSION = 1

PROFILE_KINDS = ("synthetic", "template")

CLAVES_PERFIL = {
    "schema_version",
    "profile_id",
    "profile_kind",
    "description",
    "weights",
    "geometry",
    "timing",
}

_RE_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_RE_DISPOSITIVO = re.compile(r"^(cpu|cuda(:\d+)?)$")


class ConfigError(ValueError):
    """Perfil de configuración inválido o incompleto para el modo pedido."""


def _numero(
    valor: object,
    campo: str,
    *,
    minimo: float | None = None,
    maximo: float | None = None,
) -> float:
    if isinstance(valor, bool) or not isinstance(valor, (int, float)):
        raise ConfigError(f"{campo} debe ser un número, no {valor!r}")
    numero = float(valor)
    if not math.isfinite(numero):
        raise ConfigError(f"{campo} debe ser finito")
    if minimo is not None and numero < minimo:
        raise ConfigError(f"{campo} debe ser >= {minimo}, no {numero}")
    if maximo is not None and numero > maximo:
        raise ConfigError(f"{campo} debe ser <= {maximo}, no {numero}")
    return numero


def _entero(valor: object, campo: str, *, minimo: int = 1) -> int:
    if isinstance(valor, bool) or not isinstance(valor, int):
        raise ConfigError(f"{campo} debe ser un entero, no {valor!r}")
    if valor < minimo:
        raise ConfigError(f"{campo} debe ser >= {minimo}, no {valor}")
    return valor


def _texto(valor: object, campo: str) -> str:
    if not isinstance(valor, str) or not valor.strip():
        raise ConfigError(f"{campo} debe ser texto no vacío")
    return valor


def _objeto(valor: object, campo: str) -> dict:
    if not isinstance(valor, dict):
        raise ConfigError(f"{campo} debe ser un objeto JSON")
    return valor


def _revisar_claves(objeto: dict, permitidas: set[str], contexto: str) -> None:
    desconocidas = sorted(set(objeto) - permitidas)
    if desconocidas:
        raise ConfigError(
            f"{contexto}: campo(s) no permitido(s) {', '.join(desconocidas)}. "
            "El perfil solo admite los campos declarados en el contrato."
        )


def _exigir(objeto: dict, claves: tuple[str, ...], contexto: str) -> None:
    faltan = [clave for clave in claves if clave not in objeto]
    if faltan:
        raise ConfigError(
            f"{contexto}: falta(n) el/los campo(s) {', '.join(faltan)}"
        )


@dataclass(frozen=True)
class WeightSettings:
    """Ajustes del peso local: ruta y hash esperado."""
    sha256: str
    imgsz: int
    conf: float
    kconf: float
    batch: int
    inference_device: str


@dataclass(frozen=True)
class GeometryThresholds:
    """Umbrales de postura y asociación, sin valores por defecto.

    Si el perfil no los declara, el runtime usa los provisionales de
    `reglas.CRITERIOS_AGNOSTICOS`.
    """

    min_trunk_keypoint_conf: float
    min_leg_keypoint_conf: float
    box_aspect_min: float
    trunk_angle_max_deg: float
    min_leg_extension_deg: float
    min_association_iou: float


@dataclass(frozen=True)
class Timing:
    """Temporización del motor: persistencias y huecos máximos."""
    persistence_s: float
    rearm_s: float
    max_gap_s: float
    target_decisions_per_s: float


@dataclass(frozen=True)
class Profile:
    """Perfil completo ya validado (peso, geometría y tiempos)."""
    schema_version: int
    profile_id: str
    profile_kind: str
    description: str | None
    weights: WeightSettings | None
    geometry: GeometryThresholds | None
    timing: Timing
    source_path: Path

    def problems_for_camera(self) -> list[str]:
        """Lista de carencias que impiden arrancar en modo cámara.

        El suelo es siempre el fotograma completo, así que lo único que puede
        faltar son los pesos: sin ellos no hay detecciones que decidir.
        """
        problemas: list[str] = []
        if self.weights is None:
            problemas.append("falta el bloque weights de pesos y umbrales")
        return problemas

    def require_camera_ready(self) -> None:
        """Falla explícitamente si el perfil no sirve para cámara."""
        problemas = self.problems_for_camera()
        if problemas:
            raise ConfigError(
                f"perfil '{self.profile_id}' incompleto para cámara: "
                + "; ".join(problemas)
            )


def _leer_pesos(valor: object) -> WeightSettings:
    """Valida el bloque weights; sha256 exige 64 hex y batch debe ser 1."""
    objeto = _objeto(valor, "weights")
    _revisar_claves(
        objeto,
        {"sha256", "imgsz", "conf", "kconf", "batch", "inference_device"},
        "weights",
    )
    _exigir(
        objeto,
        ("sha256", "imgsz", "conf", "kconf", "batch", "inference_device"),
        "weights",
    )

    sha = objeto["sha256"]
    if not isinstance(sha, str) or not _RE_SHA256.match(sha):
        raise ConfigError(
            "weights.sha256 debe ser un SHA-256 hexadecimal de 64 caracteres "
            "en minúsculas"
        )

    lote = _entero(objeto["batch"], "weights.batch")
    if lote != 1:
        raise ConfigError(
            "weights.batch debe ser 1: este prototipo no procesa lotes "
            "mayores (contrato S3)"
        )

    dispositivo = _texto(objeto["inference_device"], "weights.inference_device")
    if not _RE_DISPOSITIVO.match(dispositivo):
        raise ConfigError(
            "weights.inference_device debe ser 'cpu' o 'cuda'/'cuda:N'"
        )

    return WeightSettings(
        sha256=sha,
        imgsz=_entero(objeto["imgsz"], "weights.imgsz"),
        conf=_numero(objeto["conf"], "weights.conf", minimo=0.0, maximo=1.0),
        kconf=_numero(objeto["kconf"], "weights.kconf", minimo=0.0, maximo=1.0),
        batch=lote,
        inference_device=dispositivo,
    )


def _leer_geometria(valor: object) -> GeometryThresholds:
    """Valida el bloque geometry con la cota de cada umbral."""
    objeto = _objeto(valor, "geometry")
    claves = (
        "min_trunk_keypoint_conf",
        "min_leg_keypoint_conf",
        "box_aspect_min",
        "trunk_angle_max_deg",
        "min_leg_extension_deg",
        "min_association_iou",
    )
    _revisar_claves(objeto, set(claves), "geometry")
    _exigir(objeto, claves, "geometry")
    return GeometryThresholds(
        min_trunk_keypoint_conf=_numero(
            objeto["min_trunk_keypoint_conf"],
            "geometry.min_trunk_keypoint_conf",
            minimo=0.0,
            maximo=1.0,
        ),
        min_leg_keypoint_conf=_numero(
            objeto["min_leg_keypoint_conf"],
            "geometry.min_leg_keypoint_conf",
            minimo=0.0,
            maximo=1.0,
        ),
        box_aspect_min=_numero(
            objeto["box_aspect_min"], "geometry.box_aspect_min", minimo=0.0
        ),
        trunk_angle_max_deg=_numero(
            objeto["trunk_angle_max_deg"],
            "geometry.trunk_angle_max_deg",
            minimo=0.0,
            maximo=90.0,
        ),
        min_leg_extension_deg=_numero(
            objeto["min_leg_extension_deg"],
            "geometry.min_leg_extension_deg",
            minimo=0.0,
            maximo=180.0,
        ),
        min_association_iou=_numero(
            objeto["min_association_iou"],
            "geometry.min_association_iou",
            minimo=1e-9,
            maximo=1.0,
        ),
    )


def _leer_temporizacion(valor: object) -> Timing:
    objeto = _objeto(valor, "timing")
    claves = ("persistence_s", "rearm_s", "max_gap_s", "target_decisions_per_s")
    _revisar_claves(objeto, set(claves), "timing")
    _exigir(objeto, claves, "timing")
    return Timing(
        persistence_s=_numero(
            objeto["persistence_s"], "timing.persistence_s", minimo=1e-6
        ),
        rearm_s=_numero(objeto["rearm_s"], "timing.rearm_s", minimo=0.0),
        max_gap_s=_numero(
            objeto["max_gap_s"], "timing.max_gap_s", minimo=1e-9, maximo=1.0
        ),
        target_decisions_per_s=_numero(
            objeto["target_decisions_per_s"],
            "timing.target_decisions_per_s",
            minimo=1e-6,
        ),
    )


def perfilar(datos: object, source_path: Path) -> Profile:
    """Valida el diccionario ya deserializado y devuelve un perfil inmutable."""
    objeto = _objeto(datos, "perfil")
    _revisar_claves(objeto, CLAVES_PERFIL, str(source_path))
    _exigir(
        objeto,
        ("schema_version", "profile_id", "profile_kind", "timing"),
        "perfil",
    )

    version = objeto["schema_version"]
    if version != SCHEMA_VERSION:
        raise ConfigError(
            f"schema_version no soportada: {version!r} (se esperaba {SCHEMA_VERSION})"
        )

    tipo = _texto(objeto["profile_kind"], "profile_kind")
    if tipo not in PROFILE_KINDS:
        raise ConfigError(
            f"profile_kind debe ser uno de {PROFILE_KINDS}, no {tipo!r}"
        )

    descripcion = objeto.get("description")
    if descripcion is not None and not isinstance(descripcion, str):
        raise ConfigError("description debe ser texto o null")

    pesos = _leer_pesos(objeto["weights"]) if objeto.get("weights") else None
    geometria = (
        _leer_geometria(objeto["geometry"]) if objeto.get("geometry") else None
    )

    return Profile(
        schema_version=version,
        profile_id=_texto(objeto["profile_id"], "profile_id"),
        profile_kind=tipo,
        description=descripcion,
        weights=pesos,
        geometry=geometria,
        timing=_leer_temporizacion(objeto["timing"]),
        source_path=Path(source_path),
    )


def _leer_json(ruta: Path, contexto: str) -> object:
    ruta = Path(ruta)
    if not ruta.is_file():
        raise ConfigError(f"no existe el {contexto}: {ruta}")
    try:
        return json.loads(ruta.read_text(encoding="utf-8"))
    except json.JSONDecodeError as error:
        raise ConfigError(
            f"{ruta}: JSON inválido en la línea {error.lineno}: {error.msg}"
        ) from error


def load_profile(ruta: Path) -> Profile:
    """Carga y valida un perfil desde disco."""
    ruta = Path(ruta)
    return perfilar(_leer_json(ruta, "perfil"), ruta)


def sha256_file(ruta: Path) -> str:
    """Huella SHA-256 de un fichero, leído por bloques."""
    digest = hashlib.sha256()
    with Path(ruta).open("rb") as fichero:
        for bloque in iter(lambda: fichero.read(1024 * 1024), b""):
            digest.update(bloque)
    return digest.hexdigest()


def verify_weights_hash(perfil: Profile, ruta_pesos: Path) -> str:
    """Comprueba que los pesos locales coinciden con el hash del perfil."""
    if perfil.weights is None:
        raise ConfigError(
            f"el perfil '{perfil.profile_id}' no declara hash de pesos; "
            "no hay nada que verificar"
        )
    ruta_pesos = Path(ruta_pesos)
    if not ruta_pesos.is_file():
        raise ConfigError(f"no existe el fichero de pesos: {ruta_pesos}")

    observada = sha256_file(ruta_pesos)
    if observada != perfil.weights.sha256:
        raise ConfigError(
            "el hash SHA-256 de los pesos no coincide con el perfil: "
            f"esperado {perfil.weights.sha256}, observado {observada}"
        )
    return observada
