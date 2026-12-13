# Fase 4 — Modelo definitivo con el motor congelado (S24)

Evaluación del YOLO26n-pose especializado definitivo (`models/best.pt`, SHA-256 `62bb56ea…e855d`)
contra la referencia provisional especializada (`old_model/best_old.pt`, `98aebe2a…a605`),
sobre la **misma caché de imágenes train** (670 eventos, 68.492 fotogramas muestreados a 8 FPS,
dataset temporal `d748a393…`) y con **idénticos parámetros de inferencia** reproducidos de la
cabecera provisional: imgsz 1280, conf 0,25, IoU 0,7, max_det 300, CUDA dispositivo 0, batch 2
(Ultralytics 8.4.218, torch 2.14.1+cu132). Cachés: provisional
`b2c1b714c9664fb466d63c0454589ae4d30a14e0470eca5e36310f883724eb96`, definitiva
`e66d211ffbc21b3d574c2a3822b96aefa39889968385ca29baff23b27e9a1213` (identidad calculada antes de
generar y confirmada por el proceso). Solo train; los 18 eventos `mixed` se excluyen de las
métricas de detector, como en la baseline.

Pipeline principal (la que reproduce la baseline): `experiments/permanencia/calibrar_permanencia.py`
con `crear_motor_prueba()` → `configs/visor_prueba.json`. Sobre la provisional reproduce exactamente
TP352/FP60/FN41/TN199 y bilateral 193/217 con 44 falsas (control ejecutado en esta fase). Salidas:
`experiments/permanencia/salidas/calibracion_definitiva_s24.json` + informe MD homónimo,
`experiments/temporal_classifier/salidas/eval_definitiva_s24.json` (secundaria) y diagnóstico unido
`experiments/temporal_classifier/salidas/fase4_diagnosticos_s24.json`.

## Resumen

El definitivo **no mejora al provisional en el detector con el motor congelado**: precisión
prácticamente igual, recall −2,80 pp concentrado en FallVision, y permanencia bilateral casi
empatada (+1 alerta sobre el denominador fijo anterior, −1 falsa). Es un resultado en train:
ambos modelos especializados se entrenaron sobre este reparto, así que no es una medida de
generalización (Fase 6 lo trata en profundidad).

## Detector de caídas (sombra del visor, motor congelado)

| Métrica | Provisional (best_old) | Definitivo (best.pt) | Δ |
|---|---:|---:|---:|
| TP / FP / FN / TN | 352 / 60 / 41 / 199 | 341 / 58 / 52 / 201 | −11 TP, −2 FP, +11 FN |
| Precisión | 0,8544 | 0,8546 | +0,0002 |
| Recall | 0,8957 | 0,8677 | −0,0280 |
| Especificidad | 0,7683 | 0,7761 | +0,0078 |
| F1 | 0,8745 | 0,8611 | −0,0134 |
| F2 | 0,8871 | 0,8650 | −0,0221 |
| F3 | 0,8914 | 0,8664 | −0,0250 |

Por dataset (TP/FP/FN/TN, provisional → definitivo):

| Dataset | Provisional | Definitivo |
|---|---|---|
| edf | 6/0/0/0 | 6/0/0/0 |
| fallvision | 134/16/28/143 | 124/10/38/149 |
| GMDCSA24 | 34/16/3/22 | 34/18/3/20 |
| le2i | 60/17/8/22 | 60/18/8/21 |
| mcfd | 118/0/2/0 | 117/0/3/0 |
| urfall | 0/11/0/12 (+18 mixed) | 0/12/0/11 (+18 mixed) |

Transiciones por evento (fall): **resueltos FN→TP = 2**
(`fallvision__f_raw_b_2__B_N_177_resized`, `fallvision__f_raw_c_2__C_N_105`);
**empeoran TP→FN = 13** (12 de FallVision —`f_raw_b_1__B_D_0015`, `B_D_0017`, `f_raw_b_2__B_N_190`,
`B_N_192_resized`, `B_N_195_resized`, `f_raw_b_4__B_M_12`, `f_raw_c_2__C_N_101_resized`,
`C_N_104`, `C_N_107_resized`, `C_N_108_resized`, `f_raw_c_3__C_D_0007_resized`,
`f_raw_s_3__S_N_116_resized`— y `mcfd__chute01_cam4`). Discordantes de caída 2 frente a 13
(McNemar exacto bilateral p=0,0074, solo diagnóstico). FP nuevos = 5, FP resueltos = 7
(el saldo FP −2 viene de ahí).

Lista completa de FP (58) y FN (52) del definitivo en
`experiments/temporal_classifier/salidas/fase4_diagnosticos_s24.json`
(`fp_definitivo` / `fn_definitivo`).

## Permanencia horizontal (persistencia demo 3 s)

| Referencia | Provisional | Definitivo |
|---|---:|---:|
| Bilateral `35°/0,4`, denominador propio | 193/217 (88,9 %) | 195/217 (89,9 %) |
| Bilateral sobre el **conjunto fijo anterior** (217) | 193/217 | **194/217** |
| Falsas alertas en no-caídas | 44/259 | 43/259 |

El denominador propio definitivo también suma 217, pero no es el mismo conjunto: 216 de los
anteriores siguen siendo TP de sombra en el definitivo (y entra 1 nuevo). Sobre el conjunto fijo,
el definitivo alerta en 194, es decir **+1 evento** frente a la provisional, con 1 falsa menos:
diferencia de ruido, no una mejora declarable. Falsas por dataset (definitivo): FallVision 36,
GMDCSA24 4, URFall 3 (provisional: 37/4/3). IDs de falsas en el JSON de diagnóstico.

## Caché: fotogramas, detecciones y keypoints

| Medida (68.492 frames en ambas) | Provisional | Definitivo |
|---|---:|---:|
| Frames sin detecciones | 10.251 (14,97 %) | 9.885 (14,43 %) |
| Frames con >1 detección | 12.740 (18,60 %) | 13.013 (19,00 %) |
| Detecciones/frame | 1,141 | 1,152 |
| Conf. keypoints media / mediana / p10 | 0,7221 / 0,9646 / 0,0254 | 0,7220 / 0,9664 / 0,0239 |
| Keypoints con conf < 0,5 | 26,78 % | 26,88 % |
| Violaciones de timestamp no creciente | 0 | 0 |

Casi idéntico: el definitivo detecta algo más (menos frames vacíos, más multi) con la misma
calidad de confianza de keypoints. El deterioro de recall no viene de que «vea menos» en general,
sino de *qué* posturas/hechos concretos deja de cerrar el motor en FallVision.

## Posturas, seguimiento y fantasmas

- En fotogramas LYING de la sombra, la variante bilateral clasifica FLOOR 21.065/21.509
  (provisional) y 21.462/21.854 (definitivo). Motivos de no-FLOOR restantes en LYING:
  `tronco_no_fiable` 411 → 361 y `continuidad_rechazada` 33 → 31 (condicionados a los frames
  LYING de cada modelo; denominadores distintos). La caché no almacena la postura por fotograma
  (UNKNOWN solo es observable vía replay), así que no se inventan tasas de UNKNOWN desde la caché.
- Pérdidas de seguimiento: no observables directamente desde la caché (sin IDs); el proxy
  disponible es `continuidad_rechazada` anterior y la tasa multi-detección, prácticamente igual.
- Fantasmas conocidos: `gmdcsa24__Subject_1_Fall_07` con ≥2 detecciones en 37/41 frames
  (provisional) → **24/41** (definitivo) y `gmdcsa24__Subject_3_ADL_07` (ropa colgando) en
  **27/27 en ambos**. En el reproductor web con el definitivo se observó igualmente una segunda
  tarjeta candidata (ID 2) sobre esa escena: el fantasma de la silla persiste, reducido en
  frames multi pero no eliminado.

## Secundaria: variantes de tracking del evaluador

`evaluar_reglas_cacheadas` con sus variantes por defecto (configuración conservadora, **no** el
motor del visor ni la baseline TP352): baseline provisional TP102/FP0/FN291/TN259 → definitivo
TP103/FP0/FN290/TN259; combined 115/0/278/259 en ambos. Con la geometría conservadora el
definitivo incluso empata/mejora +1 TP; el deterioro aparece con la geometría agresiva del visor.
Se reporta solo como ablación, no como la comparación principal.

## Limitaciones metodológicas

- Train es el split de entrenamiento de ambos especializados: estas tasas son *in-sample* y no
  estiman rendimiento en despliegue; `val` se usó en su día para early stopping del definitivo.
- «Evaluable» = TP de sombra con span LYING (proxy) ≥3 s en la propia caché; no hay instante de
  caída anotado. Persistencia demo de 3 s, no el contrato de 120 s.
- La permanencia acredita «horizontal persistente», no suelo literal (cama/sofá también cuentan).
- 18 eventos `mixed` fuera de las métricas de detector; 670 eventos pero 39 grupos independientes
  (auditoría O3), así que diferencias de ±1–2 eventos no son declarables como mejora.

Sin calibración nueva, sin cambios de umbrales/geometría/seguimiento/huecos y sin commits.
Pendiente de cierre: recomputación independiente (`gentle-ai-verify`) de estas cifras.
