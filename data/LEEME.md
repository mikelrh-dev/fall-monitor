# Datos de entrenamiento de pose

Aquí están las piezas que necesita el cuaderno `notebooks/entrenar_pose_split_v4.ipynb`.
Están copiadas en este repositorio para que el paquete no dependa de carpetas
sueltas del repositorio padre.

Ojo en un clon limpio: `keypoints_l1280_split_v4/` y `pose_split_v4/` **no están
en git** (son material local ignorado, igual que `frozen/`). El cuaderno no es
ejecutable en un clon hasta tener esas piezas en local; este documento describe
el material de entrenamiento del autor, no el contenido del repositorio.

## Qué hay

```
data/
  manifests/
    splits_v4.csv                     eventos de train y val con su reparto y ruta de imágenes
    keypoints_l1280_split_v4.csv      cobertura de pose por evento y ruta del CSV de keypoints
  keypoints_l1280_split_v4/
    <dataset>/<split>/...             un CSV de keypoints por vídeo
  pose_split_v4/
    data.yaml                         lo reescribe el cuaderno antes de entrenar
    images|labels/{train,val}         19.473 + 6.789 imágenes y sus etiquetas
```

## Por qué `v4` y no `v3`

En `splits_v3.csv` cada chute de mcfd tiene `cam1` en `train` y `cam3` en `val`.
Son la misma caída, de la misma persona, en el mismo segundo: aparecía en los dos
lados vista desde otra cámara, así que el modelo podía reconocer un evento que ya
había visto.

`splits_v4.csv` mete las ocho cámaras de cada chute en el mismo split. El resto
de datasets conserva el reparto de v3, que ya separaba por sujeto (GMDCSA24,
edf), por sala (le2i) o por fold (urfall).

Lo que queda: en `urfall` los grupos `adl` y `caidas` siguen apareciendo en
`train` y en `val`, porque solo tiene dos escenarios y no hay forma de separarlos
más. Está dicho aquí para que nadie lo descubra después.

## De dónde sale

Las tres piezas son copias derivadas de:

- `datasets/manifests/splits_v4.csv`
- `datasets/manifests/keypoints_l1280_v3.csv`
- `work/keypoints/keypoints_l1280_v3/`

De la tercera solo se copian los eventos que `splits_v4` pone en `train` o
`val`. En el repositorio esos CSV están guardados bajo el reparto de v3, así que
algunos cambian de carpeta: `mcfd/chute01/cam3` estaba en `val` y ahora va a
`train`.

Los keypoints los generó `yolo26l-pose.pt` con `imgsz=1280` y `conf=0.25` sobre
los fotogramas de `frozen/`. No son etiquetas humanas: son predicciones del
modelo. Se usan como etiquetas de entrenamiento a sabiendas, porque la
alternativa disponible hasta ahora eran predicciones del modelo pequeño a 640,
que son peores.

## Qué se ha filtrado

- Solo `train` y `val`. No se ha copiado nada de `test`, `holdout` ni
  `test_real`.
- Fuera `omnisyn`, que es sintético. Suponía 554 de los 1.363 eventos de ajuste
  de `splits_v4`.
- A cada fila de `keypoints_l1280_split_v4.csv` se le ha añadido la columna
  `csv_entrega` con la ruta del CSV dentro de este paquete.

## Recuento

| Dato | Valor |
|---|---|
| Eventos | 809 (674 train / 135 val) |
| Fotogramas | 31.584 |
| Fotogramas con pose | 26.662 (84,4 %) |
| Tamaño de los CSV | 22 MB |

Por dataset: `fallvision` 321 eventos, `mcfd` 160, `le2i` 141, `GMDCSA24` 123,
`urfall` 56, `edf` 8.

## Qué queda fuera

Las imágenes de entrenamiento ya están copiadas en `data/pose_split_v4/`
(19.473 en `train` y 6.789 en `val`, con sus etiquetas). Lo que no viaja es
`frozen/`, de donde salieron.

El cuaderno lee las imágenes de `frozen/` en la raíz del proyecto
(`FUENTE_IMAGENES = ENTREGA / "frozen"`) y lo comprueba al arrancar. Mientras
el dataset esté completo no se lee: solo se usaría para reconstruirlo si se
borrase `data/pose_split_v4/` o se pidiese `RECREAR_DATA`. Si el paquete se
entrega suelto, deja `frozen/` en su raíz y ajusta `FUENTE_IMAGENES` solo si
cambia de sitio.

## Cómo se regenera

Desde la raíz del repositorio, copiando los eventos de `train` y `val` de
`splits_v4.csv` cuyo dataset no sea `omnisyn`, respetando el árbol
`<dataset>/<split>/<resto>` y rellenando `csv_entrega` con la ruta relativa. El
cuaderno comprueba al empezar que los 809 CSV existen; si alguno falta, se para
y lo dice.
