# Scripts que produjeron los keypoints

Estos dos ficheros son copias **idénticas** (mismo SHA-256) de:

- `src/extraer_keypoints.py` → `extraer_keypoints.py`
- `src/experimentos/reubicar_keypoints_v3.py` → `reubicar_keypoints_v3.py`

Están aquí para que la procedencia de `data/keypoints_l1280_split_v4/` se pueda
comprobar sin salir del paquete. **No están pensados para ejecutarse desde
`entrega_v2`**: el original da por hecho que se lanza desde la raíz del
repositorio y necesita `src/rutas.py`, `frozen/manifests/splits.csv`,
`frozen/` y `models/pesos/`. Se han copiado sin tocar una línea precisamente
para que no parezca que son otra cosa.

## Cadena que se siguió

```bash
# 1. Extraer con el modelo grande a 1280 sobre los fotogramas congelados
python src/extraer_keypoints.py --model yolo26l-pose.pt --imgsz 1280 \
    --out work/keypoints/keypoints_l1280 --split train,val --apply

# 2. Recolocar esos CSV en la estructura de split_v3 y sembrar el manifiesto
python src/experimentos/reubicar_keypoints_v3.py --apply
```

El segundo paso no ejecuta el modelo: mueve los CSV ya calculados y escribe
`datasets/manifests/keypoints_l1280_v3.csv` con los eventos copiados.

## Qué hace falta para repetirlo

- Las imágenes de `frozen/` (fuera del paquete).
- Los pesos `yolo26l-pose.pt`.
- `src/rutas.py`, que solo define dónde están las carpetas.

Si alguien quisiera que estos scripts funcionasen dentro de `entrega_v2`, habría
que sustituir esas rutas por las del paquete. Eso ya sería otro script, no una
copia del original.
