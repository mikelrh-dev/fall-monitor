# Resolución y unificación v2 — medición 1280 vs 640 y contraste Playwright

## Regla de decisión (corregida por el usuario en esta feature)

El p95 ≤66,7 ms **no** es criterio excluyente para mantener `imgsz=1280`.
La decisión se toma en conjunto: FPS efectivos sostenidos, distribución de
huecos, latencia, descartes, calidad de keypoints y comportamiento funcional
del motor. Se miden costes por etapa y rendimiento extremo a extremo, teniendo
en cuenta el solapamiento (el lector de cámara trabaja en su propio hilo).
Solo se consideran 960/768 si existe un cuello de botella demostrado.

## Costes por etapa (offline sobre vídeo, sin cámara)

Benchmark en `medicion_costes.json` (fuera del repo): 5 vídeos `fall` de
expansion120 (uno por dataset: edf, fallvision, gmdcsa24, le2i, mcfd), frames
en rejilla de 15 FPS sobre el stream nativo, inferencia CUDA real con el
`PoseAdapter` y el `Procesador` del repo, `conf=0,10`. Calentamiento excluido.

| Etapa (media de medias, 5 vídeos) | 1280 | 640 |
|---|---:|---:|
| `Procesador.procesar` (detect+geometría+temporizador) | 29,47 ms | 24,40 ms |
| `detect` a solas (predict + conversión) | 29,51 ms | 24,31 ms |
| Resto geometría/temporizador (procesar − detect) | ≈0 ms | ≈0 ms |
| Render `dibujar_resultado` | 1,41 ms | 1,30 ms |
| JPEG q90 (`imencode`, bytes según resolución) | 2,19 ms | 2,09 ms |
| **Total web secuencial** | **33,07 ms** | **27,80 ms** |
| Decodificación por frame seleccionado | 0,4–10,0 ms según vídeo (peor: fallvision 1100×1080, 9,96 ms) | igual |

Por vídeo a 1280, el total secuencial medio va de 18,7 ms (mcfd) a 47,3 ms
(fallvision, frames grandes: incluso sumando su decodificación ×≈57 ms, bajo
el presupuesto de 66,7 ms sin contar solapamiento). La inferencia domina el
coste en ambas resoluciones; geometría/temporizador es despreciable y el
render/JPEG suman ≈3,5 ms. En vivo manda además el solapamiento: el lector de
cámara corre en su hilo y descarta frames viejos, así que la decodificación
no se suma al procesado como en este benchmark secuencial.

FPS en vivo ya observados a 1280 (visor web, T11/T13): 19,7/19,2 fps en el
clip EDF, 13,9 fps en el ADL de fallvision y 14,9 fps en GMDCSA24. El peor
caso observado (13,9) queda un 7 % bajo el objetivo de 15 y lo absorbe la
rejilla descartando exceso; el motor se comportó correctamente en ese clip
(SIN CAÍDA con la persona acostada).

## Calidad de keypoints y resultado del motor (mismos frames)

Benchmark en `medicion_calidad.json` (fuera del repo): mismos frames en
rejilla de 15 FPS, detección a 1280 y a 640, y cada conjunto al motor actual.

| Vídeo | kp-conf media 1280 / 640 | kp visibles ≥0,15 (1280 / 640) | Episodios motor (1280 / 640) |
|---|---|---:|---:|
| edf jinhui view1 (320×240) | 0,267 / 0,265 | 6,2 / 6,2 | 0 / 1 (segmento inicial, 240 frames) |
| fallvision B_D_0008 (1100×1080) | 0,711 / 0,804 | 13,1 / 14,9 | 0 / 0 |
| gmdcsa24 Fall 17 (1280×720) | 0,797 / 0,811 | 16,0 / 16,2 | 1 / 1 |
| le2i Coffee_room 26 (320×240) | 0,849 / 0,848 | 15,3 / 15,5 | 1 / 1 |
| mcfd chute02 (720×480) | 0,725 / 0,687 | 13,8 / 13,3 | 2 / 2 |

Lectura conjunta: a 1280 no hay ganancia donde la fuente es 320×240 (subir
una imagen pequeña no crea detalle) y en el frame cuadrado grande de
fallvision la confianza es mejor a 640. En fuentes ≥720p la confianza es
comparable o ligeramente mejor a 1280. El resultado del motor coincide en
4 de 5 vídeos; difiere en un episodio del segmento inicial de EDF, donde
ambas resoluciones detectan muy poco (0,29 detecciones/frame). Ningún dato
demuestra superioridad universal de 1280 en calidad. La razón para unificar
en 1280 es de coherencia: todo el replay validado (352/32) y la caché
definitiva usan detecciones a 1280, así que la cámara a 640 alimentaba una
distribución distinta de la medida. Con 1280 no hay degradación temporal
relevante demostrada (costes y FPS en vivo arriba) y se elimina ese cambio
de distribución entre rutas.

## Cambios aplicados (unificación)

- `lanzadores/probar_camara.bat`: `--imgsz 640` → `--imgsz 1280`.
- `lanzadores/probar_web_camara.bat`: `--imgsz 640` → `--imgsz 1280`.
- `lanzadores/probar_web.bat` y `probar_web_red.bat`: perfil por defecto
  `h6_equilibrado_estatico_sentado_d005_agrupado_dedup` → `motor_simple_v1`
  (el acumulativo queda como opt-in histórico explícito en comentarios) y
  `--imgsz 1280` explícito.
- `lanzadores/probar_web_simple.bat`: `--imgsz 1280` explícito (era el
  default del visor, ahora visible en el BAT).
- `lanzadores/probar_web_cacheado.bat`: `--perfil motor_simple_v1` explícito
  (antes quedaba al default del código).
- Sin cambios de código del motor, perfiles ni pesos. 960/768 no se
  consideran: no se ha demostrado cuello de botella a 1280 (ver arriba).

## Contraste Playwright antes/después (web ordinaria, CUDA real, sin caché)

Mismo vídeo completo `GMDCSA24__Subject_2__Fall__17.mp4` (fall, dev),
`best.pt`, CUDA, conf 0,10, imgsz 1280, objetivo 15 FPS. Antes = parámetros
del antiguo default de `probar_web.bat`; después = nuevo default unificado.

| | Antes (acumulativo) | Después (motor_simple_v1) |
|---|---|---|
| Estado | CAÍDA DETECTADA, Tumbada ID 1 | CAÍDA DETECTADA, Tumbada ID 1 |
| Avisos en el vídeo | 1 | 1 |
| Proceso (UI) | 15,4 fps | 14,8 fps |
| Config activa visible | overlay del visor | overlay «perfil motor_simple_v1» en captura |
| Captura | `capturas/v2_antes_acumulativo_1280.png` | `capturas/v2_despues_simple_1280.png` |

Ninguna regresión funcional en esta ruta: mismo evento, misma persona
seguida (ID 1), cadencia comparable. Tests de los BAT afectados: 4/4 OK;
suite completa tras el cambio: 824 tests, mismos 4 fallos conocidos.

## Límites de esta medición

- Sin cámara física: los costes de captura son de decodificación de fichero,
  no de un sensor real con su latencia y oleaje de timestamps (eso es T3/T4).
- El segmento de calidad cubre los primeros 240 frames en rejilla de cada
  vídeo, no el vídeo entero; el resultado por evento completo está en el
  contraste Playwright de arriba y en el replay cacheado.
- Una sola GPU (RTX del equipo de desarrollo) y un solo peso (`best.pt`).
