# Demo guiada — no es una evaluación

Esta selección es una **muestra de presentación**, no un conjunto de evaluación: el orden es un guion (primero los aciertos, al final los fallos conocidos) y nadie debe sacar de ella ninguna métrica. La selección de diagnóstico honesta sigue siendo la de `data/manifests/diagnostico_train.csv` (40 vídeos), intacta.

## Cómo se ha elegido

Cada vídeo se ejecutó con el pipeline actual del visor (`models/best.pt` de la Release v0.1.0, YOLO a 1280, `conf=0.10`, muestreo a 15 FPS, perfil `motor_simple_v1`) y se cruzó el resultado con su etiqueta. Sobre los 40 del diagnóstico, el resultado de hoy es:

| | Detecta caída | No detecta caída |
|---|---:|---:|
| Etiqueta `fall` (23) | TP 22 | FN 1 |
| Etiqueta `not_fallen` (14) | FP 1 | TN 13 |

Los 3 eventos `mixed` de URFall quedan fuera de esta tabla (tienen predicción de caída en los 3). Hay exactamente **un** falso negativo (`fallvision__f_raw_b_1__B_D_0001`, caída en cama) y **un** falso positivo (`urfall__adl-23`, actividad cotidiana con caída confirmada) entre los 40; por eso la demo muestra un fallo de cada tipo, no dos: no hay más en esta selección sin falsear etiquetas.

## Orden de la demo

| Orden | Vídeo | Grupo | Veredicto medido hoy |
|---:|---|---|---|
| 1 | `gmdcsa24__Subject_1_Fall_03` | éxito | TP — 1 caída confirmada |
| 2 | `fallvision__f_raw_c_2__C_N_05` | éxito | TP — 1 caída confirmada |
| 3 | `fallvision__f_raw_s_3__S_N_02` | éxito | TP — 1 caída confirmada |
| 4 | `le2i__Coffee_room_01_video_45` | éxito | TP — 1 caída confirmada |
| 5 | `mcfd__chute08_cam3` | éxito | TP — 1 caída confirmada |
| 6 | `gmdcsa24__Subject_1_ADL_04` | éxito | TN — sin caída confirmada |
| 7 | `fallvision__nf_raw_c_1__C_D_0001` | éxito | TN — sin caída confirmada |
| 8 | `urfall__adl-01` | éxito | TN — sin caída confirmada |
| 9 | `fallvision__f_raw_b_1__B_D_0001` | **fallo conocido** | FN — caída en cama no detectada |
| 10 | `urfall__adl-23` | **fallo conocido** | FP — actividad cotidiana con caída confirmada |

Los casos de éxito se eligieron, entre los TP/TN medidos, por ser cortos y de fuentes distintas. Los dos fallos cierran la presentación etiquetados como «casos que el sistema todavía falla».

## Cómo lanzarla

Doble clic en `lanzadores\probar_web_demo.bat`, o a mano:

```bat
python scripts\probar_web.py --manifiesto data\manifests\demo_seleccion.csv ^
  --pesos models\best.pt --dispositivo cuda --perfil motor_simple_v1 ^
  --conf 0.10 --imgsz 1280 --fps-objetivo 15 --tolerar-huecos ^
  --puerto 8765 --abrir
```

En un clon limpio no viene ningún mp4: copia los vídeos de tu dataset en `assets/videos/` (ver `assets/videos/README.md`) para que las rutas de la lista existan. La lista (`data/manifests/demo_seleccion.csv`) solo referencia rutas relativas; no se ha copiado ni movido ningún vídeo para crearla.
