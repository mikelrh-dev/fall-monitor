"""fallmonitor · detector local de permanencia en el suelo (prototipo TFG).

Convierte detecciones de pose en observaciones de estado y, cuando una persona
permanece tumbada, en un evento «Permanencia en suelo» por episodio. La cadena
se apoya en dos piezas:

- `pose`: adaptador de Ultralytics (caja y 17 keypoints por persona).
- `reglas`: estado por fotograma (`postura`), permanencia (`permanencia`) y el
  motor de reglas que produce los eventos.

Los puntos de entrada son los visores de `scripts/` (`probar_web`,
`probar_camara`) y las herramientas de grabación/replay. El paquete no
depende del repositorio padre: solo usa la biblioteca estándar y las
dependencias de `pyproject.toml`.
"""

__all__ = ["__version__"]

__version__ = "0.1.0"
