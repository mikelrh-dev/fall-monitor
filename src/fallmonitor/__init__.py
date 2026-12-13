"""fallmonitor · detector local de permanencia en el suelo (prototipo TFG).

Convierte detecciones de pose en un aviso único cuando una persona permanece
tumbada. La cadena se apoya en tres piezas:

- `pose`: adaptador de Ultralytics (caja y 17 keypoints por persona).
- `reglas`: estado por fotograma (`postura`) y permanencia (`permanencia`).

Los puntos de entrada son los visores de `scripts/` (`probar_web`,
`probar_camara`) y las herramientas de grabación/replay. El paquete no
depende del repositorio padre: solo usa la biblioteca estándar y las
dependencias de `pyproject.toml`.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
