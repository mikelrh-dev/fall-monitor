"""Shared fall-rule engine factory for the existing validation viewers."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "visor_prueba.json"

# Allowlist opt-in de perfiles (S51): C2 es el visor actual y el único
# default; el resto son candidatas experimentales que solo se usan si el
# operador las elige explícitamente. Ninguna queda promocionada por este
# selector. Un nombre fuera de la lista falla: nunca hay fallback a C2.
PERFILES = {
    "c2": CONFIG_PATH,
    "c8": ROOT / "configs" / "candidata_s27_c8_experimental.json",
    "c8gap": ROOT / "configs" / "candidata_s28_c8gap_experimental.json",
    "trunk20": ROOT / "configs" / "candidata_s29_c8gap_trunk20_experimental.json",
    "shift20": ROOT / "configs" / "candidata_s29_shift20_experimental.json",
}
PERFIL_POR_DEFECTO = "c2"


def ruta_perfil(perfil: str) -> Path:
    """Ruta del perfil permitido; un nombre desconocido lanza ``ValueError``."""
    try:
        return PERFILES[perfil]
    except KeyError as error:
        raise ValueError(
            f"perfil desconocido: {perfil!r}; válidos: {sorted(PERFILES)}"
        ) from error


def crear_motor_prueba(perfil: str = PERFIL_POR_DEFECTO) -> ShadowRuleEngine:
    """Load the selected, shared configuration for both local viewers.

    ``perfil`` elige un JSON de la allowlist (C2 por defecto). Un error de
    lectura o de parseo del JSON se propaga tal cual: no se sustituye por C2.
    """
    return ShadowRuleEngine(settings=load_shadow_rule_settings(ruta_perfil(perfil)))
