# Pesos

Hay cuatro ficheros y no son intercambiables.

| Fichero | Tamaño | Para qué |
|---|---|---|
| `models/best.pt` | 7,6 MB | **El modelo canónico único.** Checkpoint definitivo de la corrida `n1280_split_v4_lr001_final` (mejor época 27, parada anticipada en la 35). Es el que usan la evaluación (caché definitiva), `camera`, `bench`, `doctor` y los visores. |
| `models/pesos/yolo26s-pose.pt` | 24 MB | Peso anterior del perfil `s1280`. Ya no es el canónico; su hash quedó sustituido en el perfil. |
| `models/pesos/yolo26l-pose.pt` | 56 MB | El modelo grande. No lo usa el runtime; sirve para regenerar las etiquetas de `data/keypoints_l1280_v3/`. |
| `models/yolo26n-pose.pt` | 7,6 MB | El peso base del cuaderno de entrenamiento. No es el modelo del producto. |

## Por qué el hash importa

`configs/s1280.json` declara:

```
"sha256": "62bb56ea4d5c3d2969bb4418ccfb99cb705412f8b87eff5b1fa260e8494e855d"
```

Ese hash es el de `models/best.pt`, idéntico al `weights/best.pt` de la corrida
`runs/pose_split_v4/n1280_split_v4_lr001_final`. El runtime lo verifica antes de
abrir la cámara y se niega a arrancar si no coincide. No se puede sustituir por
otro fichero del mismo nombre sin cambiar también el perfil.

Para comprobarlo:

```bash
sha256sum models/best.pt
```

## Rutas

Las rutas documentadas (`--pesos models/best.pt`) funcionan tanto desde la
raíz del repositorio como desde dentro de `entrega_v2`, porque la estructura
`models/` se repite en los dos sitios.
