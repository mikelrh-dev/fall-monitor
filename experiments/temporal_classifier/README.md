# Fase experimental aislada: características temporales y clasificadores

> **Estado: preparatoria y exploratoria. Nada de esto está integrado en el sistema funcional.**
> No se ha modificado el motor de reglas, el seguimiento, la permanencia ni los visores;
> no se ha entrenado ningún clasificador; no se ha ejecutado ninguna inferencia YOLO nueva;
> solo se ha leído la caché `train` existente, en CPU. Sin commits en esta fase.

## 1. Resumen en 30 segundos

- La configuración seleccionada (`aggr2`, multi-track, `min_hits=2`) se reproduce exactamente:
  **TP 352 / FP 60 / FN 41 / TN 199** sobre 652 eventos puntuados de train (18 `mixed` excluidos).
- Los **FN** se concentran en FallVision (28/41) y en dos patrones: la geometría/keypoints no
  llegan a clasificarse como tumbado (mediana de fotogramas sin postura conocida: FN 0,562 vs TP 0,162)
  y el candidato no llega a confirmarse (27/41).
- Los **FP** son sobre todo acciones con tumbado persistente en eventos negativos (24/60):
  esforzarse en tumbarse/sentarse en el suelo dispara la misma evidencia que una caída.
  URFall es el peor caso: 11 FP de 23 negativos puntuados.
- Este paquete deja listas (sin ejecutarlas) las piezas para comprobar experimentalmente si
  características temporales + un clasificador sencillo pueden reducir FP sin perder recall,
  y un plan con hashes para comparar YOLO26n/YOLO26s/especializado con el motor congelado.

## 2. Análisis de errores (`analizar_errores.py` → `ANALISIS_ERRORES.md` + JSON en `salidas/`)

Replay de solo lectura de la caché train con la configuración congelada. Las «causas probables»
son heurísticas multi-etiqueta sobre señales observables por evento (no etiquetas humanas):
un evento puede tener varias, por eso los conteos se solapan (33/41 FN tienen más de una).

### Resultados por dataset

| Dataset | TP | FP | FN | TN | Mixed | Recall | Precisión |
|---|---:|---:|---:|---:|---:|---:|---:|
| GMDCSA24 | 34 | 16 | 3 | 22 | 0 | 0,919 | 0,680 |
| EDF | 6 | 0 | 0 | 0 | 0 | 1,000 | 1,000 |
| FallVision | 134 | 16 | 28 | 143 | 0 | 0,827 | 0,893 |
| LE2I | 60 | 17 | 8 | 22 | 0 | 0,882 | 0,779 |
| MCFD | 118 | 0 | 2 | 0 | 0 | 0,983 | 1,000 |
| URFall | 0 | 11 | 0 | 12 | 18 | — | 0,000 |

### Qué separa cada clase (medianas por evento)

| Señal | TP | FP | FN | TN |
|---|---:|---:|---:|---:|
| Fracción sin postura conocida | 0,162 | 0,156 | **0,562** | 0,000 |
| Fracción tumbado (raw) | 0,419 | 0,203 | 0,042 | 0,000 |
| Fracción ≥2 detecciones | 0,106 | 0,000 | 0,062 | 0,000 |
| Tasa de tracks no continuos | 0,031 | 0,019 | 0,056 | 0,031 |
| Hueco máximo de timestamps (s) | 0,133 | 0,144 | 0,133 | 0,133 |

### Diagnóstico por capas (hipótesis ordenadas por evidencia)

**Falsos negativos (41)**

1. **Lógica temporal — candidato sin confirmación: 27/41.** El detector activa candidato pero no
   confirma: persisten los `UNKNOWN` (`pose_no_fiable` es el motivo interno dominante también en FN,
   507 ocurrencias track-fotograma) o aparece una recuperación aparente
   (`recuperacion_observada`, 74). Es el patrón que más cabe esperar que una segunda etapa
   temporal bien construida pueda rescatar *si* se evalúa como clasificador independiente, no
   como verificador en cascada (ver §5).
2. **Calidad de keypoints / geometría no concluyente: 22/41.** La mediana de fotogramas sin postura
   conocida en FN es 0,562 (TP: 0,162). En FallVision afecta a 16/28 FN: perspectiva de cama/silla
   con tronco o aspecto ambiguos. Relacionado: 9/41 con `rasgos_de_movimiento_no_disponibles`
   frecuentes (tasa media 0,157 en FN vs 0,049 en TP).
3. **Geometría corporal — nunca tumbado: 14/41** (6 de ellos en LE2I) y **tumbado sin llegar a
   candidato: 11/41** (todos en FallVision): la clasificación de postura no produce `LYING`
   persistente en caídas de cama/silla o con ángulos límite.
4. **Seguimiento/multiplicidad: 11/41**, todos en FallVision (11/28). Ojo: el hueco máximo entre
   timestamps es prácticamente idéntico en las cuatro clases (~0,133 s), así que el problema no
   son huecos largos sino asociación ambigua con varias personas/detecciones por fotograma
   (la mediana de tracks no continuos sí duplica: FN 0,056 vs TP 0,031).
5. **Detección YOLO ausente: minoritario.** Solo 4/41 FN tienen ≥50 % de fotogramas sin detección;
   la mediana es 0 en todas las clases. La ausencia total de persona no explica el grueso de los FN.

**Falsos positivos (60)**

1. **Tumbado persistente en no-caídas: 24/60.** ADL que implican tumbarse o ir al suelo
   (ejercicios, sentarse/tumbarse en cama o suelo) generan la misma evidencia postural que una
   caída. En URFall, 11 de 23 negativos puntuados son FP y en la mayoría la confirmación llega
   0,1–0,3 s tras el primer fotograma tumbado: la bajada controlada al suelo dispara la activación
   igual que una caída. Ya se conocían dos de estos ADL (`urfall__adl-34/40`, ver logbook L52).
2. **Baja calidad/ambigüedad de keypoints: 13/60** (6 en LE2I): poses ambiguas que aun así
   producen descenso + tumbado suficientes para confirmar.
3. **Multiplicidad de tracks: 11/60** (6 en GMDCSA24): cada track extra es otra oportunidad de
   falsa confirmación; es el coste conocido del multi-track.
4. **Activación recumbente probable: 4/60** (3 en GMDCSA24): el candidato nace ya tumbado,
   patrón más propio de tumbarse voluntariamente que de una caída de pie — pero la muestra es
   pequeña y no debe sobreinterpretarse.

### Qué podría distinguir una caída de sentarse/agacharse/tumbarse/levantarse (hipótesis)

Ninguna está demostrada en este repo todavía; son las que la infraestructura de §3 permite medir:

- **Perfil de descenso** (velocidad/aceleración de cadera y hombro normalizadas): una caída es
  abrupta; tumbarse voluntariamente es controlado y lento. Es la candidata principal contra los
  24 FP por tumbado persistente y los FP de URFall.
- **Secuencia previa**: de qué postura viene y cómo — de pie→suelo directo/empuje frente a
  sentado→tumbado (cama) o agachado→suelo (flexión de tronco con piernas extendidas). Las
  transiciones y persistencias previas codifican esta historia.
- **Rotación y compresión corporales**: ángulo de tronco y su velocidad; compresión (altura de
  caja/torso) al impactar frente al desplome controlado.
- **Movimiento posterior**: tras tumbarse, una persona que se tumba voluntariamente se recoloca,
  se incorpora o sigue activa; quien cae suele quedarse quieto o moverse poco. Ojo al compromiso
  con la latencia: esperar más mejora esta señal pero retrasa el aviso.
- **Calidad del track**: tracks breves, muchos tracks simultáneos o keypoints ambiguos modulan
  cuánto fiarse de la evidencia (relevante para los 11 FP multi-track y 13 de baja calidad).

## 3. Infraestructura experimental (este directorio)

| Pieza | Qué hace | Estado |
|---|---|---|
| `caracteristicas.py` | Agregados causales por track: ángulos (tronco/cadera/rodilla/muslo y desacuerdo entre lados), aspecto y altura de caja relativos, torso relativo (compresión), descenso/velocidad/aceleración de cadera y hombro normalizados por la mediana del torso, confianza y disponibilidad de keypoints, fracciones/persistencia/transiciones de postura, movimiento y recuperación tras el primer tumbado, calidad del seguimiento (huecos, continuos, hits). | Implementado y probado |
| `ventanas.py` | Ventanas temporales causales (2/4/8 s) por track: una ventana solo contiene observaciones ≤ su fin. Etiqueta débil de evento heredada por ventana (supervisión tipo MIL), `mixed` excluido por defecto, grupo = sujeto para splits. | Implementado y probado |
| `clasificadores.py` | Fábricas *sin ajustar*: logística (imputación+escalado+regresión balanceada), Random Forest y XGBoost (import opcional, `n_jobs=1`), especificaciones TCN/GRU (no entrenables aún), métricas de evento (precisión/recall/especificidad/F1/F2/F3), agregación de puntuaciones por evento y guardia anti-fugas por grupos. | Implementado y probado |
| `analizar_errores.py` | Replay train de solo lectura + informe de errores (este análisis). | Ejecutado: reproduce TP352/FP60/FN41/TN199 |
| `comparar_yolo.py` | Plan de comparación de modelos con hashes (ver §6). Por defecto *dry-run*; `--ejecutar` queda para una fase autorizada. | Dry-run verificado |
| `salidas/` | JSON/MD regenerables (ignorados por el `.gitignore` local de esta carpeta). | Generados |

Decisiones de diseño de las características:

- **Normalización corporal constante por ventana** (mediana del torso o de la altura de caja):
  dividir por una escala variable fotograma a fotograma introduciría ruido en velocidades.
  Los píxeles crudos no se usan como características (dependen de distancia/cámara).
- **NaN antes que 0** para estadísticos indefinidos: la imputación va dentro del `Pipeline` del
  clasificador, ajustada por fold (nunca antes del split).
- **Todo causal y calculable en tiempo real** con el historial del track hasta el instante de
  decisión; nada requiere fotogramas futuros.
- Postura y geometría se reutilizan del motor actual por importación de solo lectura
  (`classify_posture`, ajustes de `configs/visor_prueba.json` cuando se pasan).

## 4. Metodología sin fugas (obligatoria en la fase de entrenamiento)

- **Etiquetas**: solo por evento. No hay instante de caída ni etiquetas posturales por fotograma;
  no se inventan. Una ventana de un evento `fall` **no** es necesariamente una ventana de caída
  (supervisión débil / MIL): las estrategias a probar son agregación por evento/track y *top-k*
  sobre ventanas, comparadas contra el motor de reglas como referencia.
- **Prohibido** convertir las decisiones del motor en etiquetas verdaderas, y prohibido usar
  información futura (centrar ventanas en el futuro, escalar/imputar antes del split, elegir el
  umbral mirando la evaluación).
- **Splits**: los oficiales se mantienen intactos. Para calibración interna en train se usa
  validación cruzada **por grupos** (sujeto/linaje de secuencia; `GroupKFold` +
  `comprobar_sin_fugas`), nunca fotogramas del mismo evento/sujeto a ambos lados.
  `val/test/holdout/test_real` quedan fuera de esta fase.
- **`mixed`**: excluido de la evaluación binaria (18 eventos en train) hasta que exista una
  metodología justificada; se reporta su conteo siempre.
- **Métricas de evento**: TP/FP/FN/TN, precisión, recall, especificidad, F1, F2 y F3 (las β altas
  priorizan recall, coherente con una residencia: perder una caída cuesta más que una falsa alarma,
  pero la especificidad actual ya es solo 0,768). La **latencia** real hasta la caída no es medible
  hoy (falta el instante anotado); de transición a transición solo cabe reportar el tiempo desde el
  inicio del evento/candidato como proxy, etiquetado como tal. El **coste computacional**
  (ms/fotograma-track en CPU objetivo) se medirá cuando exista un modelo entrenado.
- **Punto de operación**: elegir por presupuesto de FP y curvas recall/FP sobre la misma partición,
  comparando siempre contra el motor de reglas en los mismos eventos. Ningún clasificador se da
  por mejor sin esa comparación experimental.

## 5. Arquitecturas a comparar (cuando se autorice entrenar)

| Arquitectura | Qué es | Techo de recall (train) | Riesgo principal |
|---|---|---:|---|
| A. Motor de reglas (referencia) | El actual, congelado | 0,896 (medido) | 60 FP |
| B. Clasificador temporal independiente | Puntúa ventanas/tracks y decide por evento | Sin techo de reglas: podría rescatar parte de los 27 FN «candidato sin confirmación» | Etiquetas débiles: aprender «evento fall» ≠ aprender caída |
| C. Híbrido en cascada | Las reglas proponen; el clasificador verifica cada alerta | **≤ 0,896**: nunca recupera un FN que las reglas no confirmaron | Si el verificador es blando, FP apenas bajan; si es duro, se comen TP |

La cascada (C) es la opción más segura operativamente y la que mejor encaja con el objetivo
«reducir FP sin sacrificar recall de forma significativa», pero su techo está fijado por el
recall de reglas: con los números actuales, un verificador perfecto mantendría TP 352 y FP 0;
uno realista deberá demostrar en train cuántos de los 60 FP rechaza perdiendo como máximo unos
pocos TP. La opción B es la única que podría superar ese techo, a cambio de toda la dificultad
de la supervisión débil. Ambas se preparan aquí; ninguna está entrenada.

Para TCN/GRU hará falta una variante de extracción **por fotograma** (secuencias, no filas
agregadas): `especificacion_red_temporal` deja fijadas arquitectura (TCN causal con dilataciones
1/2/4; GRU oculta 64) y agregación. Se compararán contra logística/RF/XGBoost por coste en CPU
antes de preferirlas.

## 6. Comparación de modelos YOLO (`comparar_yolo.py`, solo plan)

Protocolo congelado para cuando termine el entrenamiento definitivo:

- Modelos: `yolo26n-pose` original (`models/yolo26n-pose.pt`), `yolo26s-pose` original
  (`models/pesos/yolo26s-pose.pt`) y el especializado (ruta futura vía `--especializado`).
- Mismos eventos y manifiesto, `imgsz=1280`, muestreo 8 FPS, confidence/IoU/max-det por defecto de
  la caché actual, mismo dataset temporal (`d748a393…`, detectado de la cabecera de la caché actual)
  y **motor congelado** (`configs/visor_prueba.json`, hash registrado en el plan).
- Cada modelo genera su propia caché con `scripts/cache_video_predictions.py`; la identidad
  (`cache_identity`) ya incluye hash de pesos + ajustes de inferencia + manifiesto, así que las
  cachés nunca se mezclan. El dry-run ya calculó IDs provisionales para los dos originales con
  `device=cpu` (cambian si cambian los ajustes): n=`d13ac825…`, s=`20dcb2e6…`
  (detalle en `salidas/plan_comparacion_yolo.json`).
- Fase 1: comparar las tres cachés con el motor congelado (aísla el efecto del modelo de pose).
  Fase 2 (autorización aparte): calibración independiente por modelo.

## 7. Fuentes consultadas (títulos/URL; sus métricas son de sus datasets, no transferibles)

- PIFR: pose-angle features (ángulos corporales y centro de masas desde 17 keypoints de YOLO),
  SVM y validación temporal por secuencia — PLoS One, 2025.
  https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0325253
- «The two-stage discriminative fall detection method» — Scientific Reports, 2026.
  https://www.nature.com/articles/s41598-026-83100-6
- DeepPoseCare: marco TCN esquelético en tiempo real para pacientes — Scientific Reports, 2026.
  https://www.nature.com/articles/s41598-026-63300-w
- «A real-time skeleton-based fall detection algorithm based on temporal convolutional networks
  and transformer encoder» — ScienceDirect, 2025.
  https://www.sciencedirect.com/science/article/pii/S1574119225000057
- «Robust fall detection in video surveillance based on weakly supervised learning» (MIL con
  etiquetas de vídeo) — ScienceDirect, 2023. https://www.sciencedirect.com/science/article/pii/S0893608023001776
- «Person fall detection using weakly supervised methods» (MIL, etiquetas de vídeo) — IEEE.
  https://ieeexplore.ieee.org/abstract/document/10495604/
- Documentación oficial de scikit-learn (pipelines, `GroupKFold`) y XGBoost:
  https://scikit-learn.org/stable/ · https://xgboost.readthedocs.io/

## 8. Limitaciones y próximos pasos

1. Las «causas» son heurísticas sobre señales del motor, sin inspección fotograma a fotograma;
   el siguiente paso honesto es revisar visualmente una muestra estratificada de FP/FN.
2. No hay instante de caída anotado: sin él no hay latencia real ni ventanas «de caída» limpias.
   Valorar una micro-anotación de instantes en una submuestra (autorización aparte).
3. Extraer el conjunto de características versionado para todos los tracks de train y entrenar
   primero logística (baseline explicable) con CV por grupos; después RF/XGBoost; medir la
   cascada contra su techo (recall ≤ 0,896) antes de hablar de mejoras.
4. Construir el extractor por fotograma para TCN/GRU solo si los clásicos no bastan.
5. Al terminar el entrenamiento definitivo: ejecutar el plan de §6 (cachés separadas por hash,
   motor congelado) antes de cualquier recalibración.
6. Si se commitea esta fase, ignorar también `experiments/temporal_classifier/salidas/`
   (ya cubierto por su `.gitignore` local) y versionar solo código, tests y docs.
