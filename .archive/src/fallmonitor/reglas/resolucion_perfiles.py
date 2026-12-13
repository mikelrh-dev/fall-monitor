"""Resolución explícita de perfiles de reglas con procedencia (C1, opt-in).

Ninguna superficie obtiene settings a escondidas: cada resolución declara
`superficie` y `fuente`. Sin perfil explícito, `app` usa los defaults de
código declarados (comportamiento histórico de Pipeline, sin imponer C2) y
`visor`/`lab` usan la base del visor (C2) igual que hasta ahora. Un nombre
fuera de la allowlist falla (nunca fallback silencioso), como en
scripts/motor_prueba.py, cuya allowlist se espeja aquí como fuente única
para el código de entrega (verificado por test contra motor_prueba).
"""

from dataclasses import dataclass
from pathlib import Path

from fallmonitor.reglas.configuracion import (
    ShadowRuleSettings,
    load_shadow_rule_settings,
)

RAIZ = Path(__file__).resolve().parents[3]  # src/fallmonitor/reglas/<este> -> raíz
# Espejo de scripts/motor_prueba.py:19-26 (allowlist de perfiles de reglas).
PERFILES = {
    "c2": RAIZ / "configs" / "visor_prueba.json",
    "c8": RAIZ / "configs" / "candidata_s27_c8_experimental.json",
    "c8gap": RAIZ / "configs" / "candidata_s28_c8gap_experimental.json",
    "trunk20": RAIZ / "configs" / "candidata_s29_c8gap_trunk20_experimental.json",
    "shift20": RAIZ / "configs" / "candidata_s29_shift20_experimental.json",
}
PERFIL_POR_DEFECTO_VISOR = "c2"


@dataclass(frozen=True)
class PerfilResuelto:
    settings: ShadowRuleSettings
    superficie: str
    fuente: str


def resolver_perfil(superficie: str, explicito: str | Path | None = None) -> PerfilResuelto:
    """Resuelve settings para una superficie declarando su procedencia.

    - explicito None + superficie "app": defaults de código declarados.
    - explicito None + "visor"/"lab": base del visor (perfil c2).
    - explicito nombre de allowlist: ese JSON (fail-closed si no existe).
    - explicito ruta a .json existente: ese fichero, fuente = la ruta.
    """
    if explicito is None:
        if superficie == "app":
            return PerfilResuelto(ShadowRuleSettings(), superficie,
                                  "defaults-declarados:app")
        if superficie in ("visor", "lab", "s37"):
            ruta = PERFILES[PERFIL_POR_DEFECTO_VISOR]
            return PerfilResuelto(load_shadow_rule_settings(ruta), superficie,
                                  f"{ruta} (base visor por defecto)")
        raise ValueError(f"superficie desconocida: {superficie!r}")
    if isinstance(explicito, Path) or str(explicito).endswith(".json"):
        ruta = Path(explicito)
        if not ruta.is_file():
            raise ValueError(f"perfil explícito inexistente: {ruta}")
        return PerfilResuelto(load_shadow_rule_settings(ruta), superficie, str(ruta))
    try:
        ruta = PERFILES[str(explicito)]
    except KeyError as error:
        raise ValueError(
            f"perfil desconocido: {explicito!r}; válidos: {sorted(PERFILES)}"
        ) from error
    return PerfilResuelto(load_shadow_rule_settings(ruta), superficie, str(ruta))
