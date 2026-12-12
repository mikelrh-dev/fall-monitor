"""BAT de inferencia: default de doble clic pasa al perfil con dedup."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = ["probar_web.bat", "probar_web_red.bat", "probar_web_camara.bat", "probar_camara.bat"]
for nombre in FILES:
    ruta = ROOT / "lanzadores" / nombre
    texto = ruta.read_text(encoding="utf-8")
    nuevo = texto.replace(
        "--perfil h6_equilibrado_estatico_sentado_d005_agrupado ^",
        "--perfil h6_equilibrado_estatico_sentado_d005_agrupado_dedup ^",
    )
    assert nuevo != texto, nombre
    ruta.write_text(nuevo, encoding="utf-8", newline="")
    print(f"{nombre}: actualizado")
