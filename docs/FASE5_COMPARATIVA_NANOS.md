# Fase 5 — Comparativa de los tres Nano con el motor congelado (S24)

Modelos comparados sobre las **mismas 68.492 imágenes train** (670 eventos, dataset temporal
`d748a393…`, muestras a 8 FPS) y con **idénticas condiciones experimentales**, reproducidas de la
cabecera de la caché provisional: imgsz 1280, conf 0,25, IoU 0,7, max_det 300, CUDA dispositivo 0,
batch 2, Ultralytics 8.4.218 / torch 2.14.1+cu132, entrada de imágenes ya extraídas. La única
variable entre cachés son los pesos; la identidad de cada caché (`cache_identity`) liga hash de
pesos + settings + manifiesto.

| Modelo | Pesos | SHA-256 (recortado) | Caché |
|---|---|---|---|
| YOLO26n original | `models/yolo26n-pose.pt` | `eb3bb826…` | `7cc44514…` (generada en esta fase) |
| Provisional especializado | `old_model/best_old.pt` | `98aebe2a…` | `b2c1b714…` (existente) |
| Definitivo especializado | `models/best.pt` | `62bb56ea…` | `e66d211f…` (Fase 3) |

Motor para todas: `calibrar_permanencia.py` + `crear_motor_prueba()` (`configs/visor_prueba.json`),
sin calibrar nada. Detalle por evento y transiciones en
`experiments/temporal_classifier/salidas/fase5_comparativa_nanos_s24.json`; tabla plana en el CSV
homónimo. Los informes de calibración por modelo están en
`experiments/permanencia/salidas/calibracion_{train,definitiva_s24,norig_s24}.json`.

## Detector de caídas

| Modelo | TP | FP | FN | TN | Precisión | Recall | Especif. | F1 | F2 | F3 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| n original | 305 | 78 | 88 | 181 | 0,7963 | 0,7761 | 0,6988 | 0,7861 | 0,7801 | 0,7781 |
| Provisional | 352 | 60 | 41 | 199 | 0,8544 | 0,8957 | 0,7683 | 0,8745 | 0,8871 | 0,8914 |
| Definitivo | 341 | 58 | 52 | 201 | 0,8546 | 0,8677 | 0,7761 | 0,8611 | 0,8650 | 0,8664 |

Lectura: especializar explica la mayor parte de la ganancia (original→especializados:
+36/+47 TP y +9/+12 pp de recall), pero es *in-sample* en train para los dos especializados.
Entre ellos manda el provisional en detector (ver Fase 4); el definitivo empata precisión y
permanencia (abajo). Por dataset, el original se hunde donde la especialización más enseña:
MCFD pasa de TP84/FN36 (original) a TP118/FN2 y TP117/FN3 (especializados), y en FallVision
mantiene TP≈123 pero con FP35 frente a 16/10. EDF (6/6 en los tres) y URFall (sin TP en ninguno)
no discriminan.

Transiciones de caída (discordantes): provisional→definitivo 2 resueltos / 13 empeorados;
definitivo→original 20 que el original sí resuelve / 56 que pierde; provisional→original
15 / 62. Listas completas de IDs en el JSON de la comparativa.

## Permanencia bilateral (35°/0,4, persistencia demo 3 s)

| Modelo | Propio evaluable | Sobre conjunto fijo anterior (217) | Falsas |
|---|---:|---:|---:|
| n original | 69/142 | 69/217 | 25/259 |
| Provisional | 193/217 | 193/217 | 44/259 |
| Definitivo | 195/217 | 194/217 | 43/259 |

El original apenas genera frames LYING aprovechables (13.626 frente a ~21,5–21,8 mil de los
especializados) y acumula `tronco_no_fiable` en LYING ×3,5 frente al provisional (1.459 frente a 411; ×4,0 frente a los 361 del definitivo): sus
keypoints de tronco fallan mucho más el criterio de confianza del motor. Las falsas del original
(25) son menos porque alerta mucho menos en todo —no es mejor, es más ciego—.

## Caché y cómputo

| Medida | n original | Provisional | Definitivo |
|---|---:|---:|---:|
| Frames sin detecciones | 26,32 % | 14,97 % | 14,43 % |
| Frames multi-detección | 21,10 % | 18,60 % | 19,00 % |
| Conf. keypoints media / mediana | 0,6791 / 0,8852 | 0,7221 / 0,9646 | 0,7220 / 0,9664 |
| Latencia batch-1 (41 frames Fall_07, CUDA) | 16,9 ms | 19,9 ms | 18,8 ms |
| Span de generación primer→último evento | 28,8 min | 32,8 min | 22,8 min |

Las latencias batch-1 de los tres Nano son equivalentes a efectos prácticos (16,9–19,9 ms,
p95 ≤23,5 ms), muy por debajo del presupuesto de 125 ms a 8 FPS; el span de generación difiere
más, pero mezcla carga del sistema entre días y no debe leerse como coste del modelo. Fantasmas
conocidos: `Fall_07` multi en 7/41 (original), 37/41 (provisional) y 24/41 (definitivo) frames —
la especialización detecta más la segunda «persona» (la silla), no menos—; `Subject_3_ADL_07`
27/27 en provisional/definitivo y 2/27 en original.

Vídeos representativos de discrepancia (para revisión visual cuando se autorice): los 13
empeorados y 2 resueltos de la Fase 4 (IDs en `docs/FASE4_MODELO_DEFINITIVO.md`), los eventos
MCFD donde el original pierde 34 TP frente al provisional (33 frente al definitivo), y `Fall_07`/`Subject_3_ADL_07`
para el fantasma.

## Small original: experimento opcional pendiente (NO ejecutado)

Por decisión del usuario (objetivo: Nano especializado eficiente), **no se ha generado** la caché
del YOLO26s original. Queda preparada para el futuro sin tocar nada:

- Pesos: `models/pesos/yolo26s-pose.pt` (SHA-256 `a083adb4…`).
- Identidad prevista con las mismas condiciones CUDA/batch 2:
  `9ede0bf4ec4d19d1be194dce3902e8d684ff4eeae6abc490cb680f1ead92eb33` (no existe en disco).
- Comando exacto: `python scripts/cache_video_predictions.py --split train --input-mode extracted-images --temporal-dataset-id d748a393d7a907b5baac66ce393dddb67e4e89211a539bbacff237bc647a69f4 --weights models/pesos/yolo26s-pose.pt --imgsz 1280 --sample-fps 8 --confidence 0.25 --iou 0.7 --max-det 300 --batch-size 2 --device 0`
- Después: `calibrar_permanencia.py --cache-id 9ede0bf4…` con salidas nuevas y el mismo análisis.
  Ojo: el antiguo `plan_comparacion_yolo.json` preveía CPU/batch 1 (caché `20dcb2e6…`); para que
  la comparación principal sea estrictamente equivalente hay que usar la identidad CUDA/batch 2
  de arriba, no aquella. Infraestructura intacta: `scripts/cache_video_predictions.py`,
  `experiments/temporal_classifier/comparar_yolo.py` y el plan citado.

Verificación pendiente de cierre de fase: recomputación independiente (`gentle-ai-verify`) de la
tabla de los tres Nano. Sin commits y sin tocar el motor.
