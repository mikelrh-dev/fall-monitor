# Pesos

Hay tres ficheros y no son intercambiables.

| Fichero | Tamaño | Para qué |
|---|---|---|
| `models/pesos/yolo26s-pose.pt` | 24 MB | **El modelo del runtime.** Es el que usan `camera`, `bench`, `doctor` y los visores. |
| `models/pesos/yolo26l-pose.pt` | 56 MB | El modelo grande. No lo usa el runtime; sirve para regenerar las etiquetas de `data/keypoints_l1280_v3/`. |
| `models/yolo26n-pose.pt` | 7,6 MB | El peso base del cuaderno de entrenamiento. No es el modelo del producto. |

## Por qué el hash importa

`configs/s1280.json` declara:

```
"sha256": "a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646"
```

Ese hash es el de `models/pesos/yolo26s-pose.pt`. El runtime lo verifica antes de
abrir la cámara y se niega a arrancar si no coincide. No se puede sustituir por
otro fichero del mismo nombre sin cambiar también el perfil.

Para comprobarlo:

```bash
sha256sum models/pesos/yolo26s-pose.pt
```

## Rutas

Las rutas documentadas (`--pesos models/pesos/yolo26s-pose.pt`) funcionan tanto
desde la raíz del repositorio como desde dentro de `entrega_v2`, porque la
estructura `models/pesos/` se repite en los dos sitios.
