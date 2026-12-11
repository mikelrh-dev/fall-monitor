"""Shared fall-rule engine factory for the existing validation viewers."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402

CONFIG_PATH = ROOT / "configs" / "visor_prueba.json"


def crear_motor_prueba() -> ShadowRuleEngine:
    """Load the selected, shared configuration for both local viewers."""
    return ShadowRuleEngine(settings=load_shadow_rule_settings(CONFIG_PATH))
