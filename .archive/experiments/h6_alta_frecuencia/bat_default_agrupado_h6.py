"""Pone el perfil acumulativo agrupado como default en los 4 BAT de inferencia."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = ["probar_web.bat", "probar_web_red.bat", "probar_web_camara.bat", "probar_camara.bat"]
for nombre in FILES:
    ruta = ROOT / "lanzadores" / nombre
    texto = ruta.read_text(encoding="utf-8")
    nuevo = texto.replace(
        "--perfil h6_equilibrado ^",
        "--perfil h6_equilibrado_estatico_sentado_d005_agrupado ^",
    ).replace(
        "Default de doble click: equilibrado (opt-in en codigo;",
        "Default de doble click: acumulativo agrupado (opt-in en codigo;",
    ).replace(
        "Default de doble click: equilibrado @15 (opt-in en codigo;",
        "Default de doble click: acumulativo agrupado @15 (opt-in en codigo;",
    )
    assert nuevo != texto, nombre
    ruta.write_text(nuevo, encoding="utf-8", newline="")
    print(f"{nombre}: actualizado")
