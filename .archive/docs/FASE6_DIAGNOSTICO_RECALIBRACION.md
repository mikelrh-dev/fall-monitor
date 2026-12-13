# Fase 6 — Diagnóstico de errores y propuesta de recalibración (sin implementar)

Con el definitivo ya evaluado con el motor congelado (Fases 4–5), el objetivo declarado es
alcanzar el **techo práctico del motor de reglas** con el YOLO26n especializado definitivo antes
de incorporar clasificadores temporales. Este documento clasifica los errores restantes y propone
un orden de trabajo. **No se ha modificado ninguna regla**; cualquier cambio requiere autorización
nueva. Restricciones vigentes: solo train, sin val/test/holdout/test_real, sin commits.

## Dónde están los errores (definitivo, motor congelado)

### 1. FN del detector: 52, concentrados en caídas cortas desde cama/silla
- Por dataset: FallVision 38, le2i 8, GMDCSA24 3, MCFD 3.
- Por escenario (proxy del informe): desde cama 19, desde silla 12, de pie 7, sin etiqueta 11, colchoneta 3.
- Por span LYING de la propia sombra: **<1 s en 41 de 52**, 1–3 s en 8, 3–10 s en 3
  (en el provisional: 33/7/1 sobre 41 FN). Los 13 eventos que el definitivo pierde frente al
  provisional son 12 de FallVision (6 cama, 5 silla, 1 de pie) y 1 de MCFD; en los de FallVision
  el span definitivo es ≤1,9 s salvo dos excepciones (2,88 s y 3,63 s).
- Lectura descriptiva (causalidad NO atribuible con el span agregado): los FN se concentran en
  spans LYING cortos y en cama/silla, con volumen/calidad de detección global casi idéntico entre
  modelos (sin detecciones 14,43 % vs 14,97 %; conf. media de keypoints idéntica). Pero el span es
  LYING *raw* sin estabilizar, máximo por track y con huecos incluidos, mientras el detector
  consume postura estabilizada solo tras activarse un candidato de movimiento: es un proxy
  indirecto y parcialmente circular (3 eventos que cambian TP→FN tienen span idéntico entre
  modelos). El mecanismo —LYING nunca estabilizado, candidato no activado/caducado/limpiado, o
  truncamiento al final del clip— no puede atribuirse con agregados; requiere el análisis por
  fotograma de P2. Tampoco es necesario ni suficiente: 28 TP definitivos tienen span <1 s.

### 2. FP del detector: 58, en ADL que imitan una caída
- Por dataset: GMDCSA24 18, le2i 18, URFall 12, FallVision 10. Por escenario: sin etiqueta 48,
  cama intencional 7, silla intencional 3.
- Lectura: solo 10 de los 58 FP tienen etiqueta de intención (`nf_*`: cama intencional 7, silla
  intencional 3; de pie intencional 0); los 48 sin etiqueta son ADL no etiquetados, no probados
  como «tumbarse/sentarse intencionado». Separarlos del resto exige mirar la *dinámica* previa
  (descenso controlado vs caída), no solo la postura final.

### 3. Permanencia: el problema es la superficie, no el umbral
- Falsas alertas bilaterales: 43 (cama intencional 28, silla intencional 5, de pie 3, sin etiqueta
  de superficie 7 —GMDCSA24 4, URFall 3—).
- Sobre el denominador fijo anterior el definitivo empata con el provisional (194 vs 193).
- Lectura (ya establecida en auditoría/README de permanencia): aflojar umbrales compra sensibilidad
  a costa de acreditar cama/sofá como si fuera suelo. El techo aquí lo pone la **zona/contacto**,
  no la geometría. Hasta que existan zonas por cámara, todo es «horizontal persistente».

### 4. Fantasmas y multi-detección
- 19,0 % de frames con >1 detección. Fantasmas conocidos persisten: silla de
  `gmdcsa24__Subject_1_Fall_07` (multi en 24/41 frames con definitivo; también visible como
  segunda tarjeta candidata en el reproductor) y ropa colgando de
  `gmdcsa24__Subject_3_ADL_07` (multi en 27/27 con ambos especializados).
- No dominan las métricas actuales, pero una segunda detección estática puede competir por el
  track de referencia en directo; merece análisis de higiene de tracks, no un parche de umbral.

### 5. Lo que NO es el cuello de botella
- Asociación/seguimiento en los especializados: `continuidad_rechazada` en LYING bilateral es
  marginal (31 definitivo / 33 provisional) frente a `tronco_no_fiable` (361/411). En el original
  sí explotan ambos (106 / 1.459) junto con solo 142 eventos evaluables: la especialización
  arregló sobre todo la generación de LYING aprovechable y la fiabilidad de tronco. Ojo al
  alcance: estos motivos solo se cuentan *dentro* de frames LYING bajo el evaluador de
  permanencia; este proxy no ve fallos de asociación que impiden llegar a LYING ni de tronco
  fuera de LYING.
- Cómputo: los tres Nano van a 17–20 ms/batch-1 en GPU; la eficiencia no decide entre ellos.

## Estrategia de recalibración propuesta (ordenada por impacto/complejidad/riesgo)

### P1. Barrido del detector sobre la caché definitiva con validación por grupos
- **Qué:** rejilla offline (sin tocar `src/`) sobre la caché `e66d211f…` con las perillas reales
  de la sombra: geometría (`lying_trunk_min_deg`, `lying_bbox_aspect_min`), confianza de keypoints
  **única** `keypoint_confidence_threshold` (0,15 en el visor, no 0,5: ese es el default del
  dataclass), duración de confirmación `lying_confirmation_ns` (son ns, no conteos; el visor ya usa
  62,5 ms), `candidate_timeout_ns`, ventanas de movimiento (`min/max_motion_window_ns`),
  tolerancias de hueco/candidato (respetando «no abonar huecos»: el barrido no debe convertir la
  tolerancia en tiempo acreditado) y compuertas de tracking (`min_iou`, `max_center_shift`,
  `max_gap_ns`, `multi_track_min_hits`). No existen en la sombra: confianza separada tronco/pierna
  (solo en `GeometryCriteria` de permanencia, hardcodeada en el calibrador), extensión de pierna
  para LYING ni perilla de confianza de detección (la caché ya viene filtrada a conf 0,25; solo un
  re-filtrado experimental ≥0,25 sería posible). Objetivo: frontera de Pareto recall@FP
  (presupuestos FP≤30/45/60/75) con la permanencia fija como secundaria. Infra: el evaluador acepta
  cualquier JSON de variantes sin tocar `src/` (verificado: reproduce TP341 y una variante laxa
  trunk 30°/confirmación 31 ms da TP352/FP68 en ese espacio conservador), pero **no existe** script
  de barrido: hace falta un fichero de variantes nuevo + un post-procesador experimental (el
  evaluador no emite `group` ni lista TP por evento; se reconstruye desde su failure-analysis) y,
  para la secundaria de permanencia conjunta, glue nuevo (el calibrador congela
  `crear_motor_prueba()` por diseño).
- **Anti-sobreajuste (clave):** selección con **StratifiedGroupKFold por grupo×etiqueta** (39
  grupos verificados; 34 son puros por etiqueta y MCFD/edf no tienen no-caídas ni URFall caídas
  puntuables, así que el GroupKFold simple puede dar folds degenerados y el leave-one-dataset-out
  solo sirve como sensibilidad, no como estimación). Además, tokens de actor de FallVision se
  repiten entre grupos (grupo-disjunto ≠ actor-disjunto). Y el GroupCV sobre cachés **no** elimina
  el sesgo *in-sample* del modelo de pose (ambos especializados se entrenaron con este train):
  solo evita la fuga entre grupos al elegir umbrales de reglas. Sin tocar val/test (restricción).
- **Impacto:** alto —es la vía directa al techo del motor—; **complejidad:** media;
  **riesgo:** sobreajuste si se elige por train completo (mitigado con grupos).

### P2. Evidencia de transición para caídas cortas (el hueco concreto del definitivo)
- **Qué:** primero, análisis frame a frame de los 52 FN. Es viable con infra existente sin tocar
  `src/`: el failure-analysis del evaluador exporta `candidate_observed`, conteos de postura raw y
  de razones, y traza de transición (sonda del juez sobre los 52 FN: 32 con candidato observado y
  18 nunca LYING raw en el track primario), y `analizar_errores.py --cache-id` ya clasifica causas
  (`nunca_clasificado_tumbado` / `tumbado_sin_llegar_a_candidato` / `candidato_sin_confirmacion`)
  sobre todos los tracks. Hay que separar **tres** causas: (a) nunca hay LYING suficiente por
  keypoints no fiables en la transición, (b) hay LYING breve pero la confirmación no se alcanza
  antes del fin del clip (mirando la distancia del último LYING al final), o (c) hay LYING
  estabilizado suficiente pero el candidato nunca se activó, caducó (timeout 4 s) o se limpió.
  Después, según la causa: la «evidencia bilateral solo para candidato» mezcla subsistemas
  (lo bilateral es de permanencia; la sombra exige lados acordes y secuencia
  erguido→descenso→LYING sostenido), así que una confirmación por secuencia de transición sería
  cambio de `src/` con autorización separada, no recalibración; por perillas, el visor ya va a
  62,5 ms de confirmación, así que el margen restante es el barrido de P1.
- **Impacto:** alto sobre el hueco FallVision cama/silla (31 de los 52 FN);
  **complejidad:** media-alta; **riesgo:** subir FP en ADL de descenso controlado (gatear con P1).

### P3. Dinámica anti-FP: caída vs acostarse/sentarse intencionado
- **Qué:** estudiar en la caché qué separa FP (58) de TP en la ventana previa a la confirmación:
  velocidad vertical de cadera/centro, Δaltura, duración en erguido previo, trayectoria. Las
  velocidades y el descenso máximo ya se calculan en `caracteristicas.py`; la duración explícita
  en erguido no existe como rasgo (solo `frac_standing`, añadible en experimental sin datos
  nuevos). Falta el glue caché→tracks (`observaciones_por_track` hoy solo lo construyen tests;
  la caché no trae track_id): sin esa asociación no hay velocidades por track. Rasgos de regla
  primero (sin clasificador): solo si un rasgo simple separa con margen en grupos, pasa a P1; si
  hubiera que promoverlo a regla nueva en el motor, sería cambio de `src/` con autorización propia.
- **Impacto:** medio-alto en precisión sin tocar recall; **complejidad:** media; **riesgo:** bajo-medio.

### P4. Permanencia: mantener bilateral y preparar zonas, no aflojar más umbrales
- **Qué:** recalibrar permanencia solo dentro de P1 (persistencia demo 3 s vs contrato 120 s
  separados; los sub-umbrales bilaterales 35°/0,4 y afines están hardcodeados en el calibrador,
  así que barrerlos exige variantes experimentales nuevas, sin tocar el motor), con el denominador
  fijo anterior y desglose por superficie. El salto estructural
  (polígonos por cámara + evidencia de contacto) queda como diseño ya documentado en
  `experiments/permanencia/README.md`; no se improvisa por umbrales.
- **Impacto:** alto en falsas (28/43 son cama); **complejidad:** alta (zonas) / media (umbrales);
  **riesgo:** declarar «suelo» sin zonas sería incorrecto.

### P5. Higiene de tracks fantasma (análisis antes que parche)
- **Qué:** caracterizar en la caché definitiva los tracks secundarios estáticos (desplazamiento
  ~0 —aunque clasifiquen STANDING, como muestran las sondas: track2 de `Fall_07` con rango de
  centro 9×11 px y 17/17 STANDING—, sin historial de movimiento/transición, presencia multi
  persistente) en eventos multi-detección y en los dos fantasmas conocidos; solo entonces proponer
  una regla de supresión de referencia. Ojo: lo que separa al fantasma de una persona real quieta
  tras caer no es la quietud, sino su historial previo; y la caché sola no trae track_id (hace
  falta el mismo glue caché→tracks que en P3). La supresión en sí sería cambio de `src/` posterior.
- **Impacto:** medio (robusto en directo); **complejidad:** media; **riesgo:** suprimir personas
  reales quietas tras una caída — la lista heurística de auditoría ya avisó de ese falso amigo.

### P6. Decisión de pesos si la recalibración no recupera el recall
- Si tras P1–P3 el definitivo no alcanza al provisional en validación por grupos a FP comparable,
  hay dos opciones honestas (decisión del usuario, no de este documento): adoptar `best_old.pt`
  como pesos de trabajo para el motor, o reentrenar/ajustar la receta del definitivo. La eficiencia
  no desempata (los tres Nano son equivalentes en latencia); el Small original queda como
  experimento opcional ya documentado en Fase 5, no por prioridad.

### Clasificadores temporales: después del techo de reglas
- La infraestructura experimental existe (`experiments/temporal_classifier/`; features/ventanas/
  clasificadores implementados y con guardas anti-fugas y GroupKFold, TCN/GRU solo especificados),
  pero con 39 grupos el riesgo de fuga/sobreajuste es el principal enemigo —y hoy ni siquiera
  existe el glue caché→tracks para construir `observaciones_por_track` fuera de tests—. Solo
  tendría sentido si tras P1–P4 quedan errores patrón-separables.
  **Complejidad:** alta; **riesgo:** alto sin splits por grupo.

## Puerta de aceptación sugerida para la recalibración (a autorizar)
Candidata solo si, en **predicciones pooled out-of-fold** (no por fold: los denominadores por fold
varían de 33 a 113 caídas y «FP≤60» solo tiene sentido agregado), mejora el recall del definitivo
congelado a FP≤60 con una **ganancia neta mínima en eventos discordantes** (un +1 TP no basta:
está dentro del ruido de ±1–2 eventos visto en F4) y con intervalo por bootstrap **por grupos**;
la permanencia sobre el conjunto fijo de IDs del provisional (217 clavados, no «el conjunto
anterior» ambiguo) actúa solo como guarda de no-regresión (perder ≤2 alertas), no como evidencia
de mejora; y con reproducción exacta del replay antes/después. El leave-one-dataset-out queda
solo como sensibilidad (hay datasets sin una de las clases). Sin esa mejora, el techo del motor
con este modelo es el actual (TP341) y la decisión pasa a P6.

## Limitaciones
Train *in-sample* para ambos especializados; 39 grupos; span LYING como proxy de lo observable;
persistencia demo de 3 s; 18 `mixed` excluidos; fantasmas cuantificados solo en eventos conocidos
y tasas globales de multi-detección. Sin cambios implementados en esta fase.
