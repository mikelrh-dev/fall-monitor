# Auditoría transversal del sistema de reglas — mapa y hallazgos

Alcance: solo lectura (CodeGraph + lectura directa de rangos concretos +
experimentos H6 y memoria Engram). Sin modificaciones de código, sin
barridos, sin inferencia. GRU en curso no interferido.
Etiquetas: **[D]** defecto demostrado en código/datos · **[L]** limitación
inherente a la evidencia disponible · **[H]** hipótesis no verificada.

## 1. Mapa arquitectónico (flujo completo)

```
PoseAdapter (src/entrega_v2/pose.py:146-161,163+,217+)
  YOLO(...).predict -> Detection(bbox, conf, 17 keypoints)  [sin elegir persona]
        |
ShadowRuleEngine.update (motor_sombra.py:146-167)
  |-- grouping opt-in agrupar_duplicadas (154-160) [sobre detections crudas]
  |-- SinglePersonTracker (seguimiento_postura.py:84+)      [si no multi]
  `-- MultiPersonTracker -> _update_multi (169-263)
        por track: _TrackContext{PostureStabilizer, FallDetector} (71-76, 200-207)
        |
classify_posture -> PostureResult RAW (clasificador_postura.py:96)
PostureStabilizer (seguimiento_postura.py:456-570)
  candidato raw persistente confirmation_ns (C2: 125 ms) -> estabilizada;
  UNKNOWN/hueco -> limpia candidato, devuelve estable reciente o UNKNOWN
        |
MotionSample(posture=RAW, hip_y..., ) (motor_sombra.py:385-433; multi:288-293)
        |
FallDetector (evento_caida.py:112+)
  activación motion (single/paired_vertical) o recumbent (600-678)
  confirmación: continuidad LYING cruda >= lying_confirmation_ns (523-562)
                o conteo transition_sequence [opt-in, desactivado en C2]
  latch + recuperación solo con erecta sostenida recovery_ns (705-719)
        |
ShadowRuleUpdate: primaria por (_FALL_RANK, bbox_area) (245-251)
Consumidores (¡tres superficies distintas!):
  - src/entrega_v2/app.py:151  Pipeline -> ShadowRuleEngine() DEFAULTS
  - scripts/motor_prueba.py:45 visor -> settings de configs/visor_prueba.json (C2)
  - tools/lab (adaptador motor_con_overlay) -> overlays sobre visor
Permanencia (camino paralelo e independiente):
  PermanenciaMultiTrack (permanencia_multi.py:61+) con GeometryEvaluator
  propio (postura.py) + FloorTimer por track; NO consume la postura del
  clasificador de caídas ni el FallDetector (docstring:17-18).
```

Configuración efectiva C2 (visor_prueba.json): postura trunk 25°/aspect 0,8/
kconf 0,15 · tracking bootstrap dominant 1,05, pose_eligibility **false**,
min_iou 0,05, max_center_shift 1,5, max_gap 750 ms, multi_track_min_hits **2**
(muestras) · estabilización 125/750 ms · fall: ventana mín 100 ms,
lying_confirmation 62,5 ms, descenso 0,01, rotación 5°, compresión 0,05,
unknown_tolerance 2,5 s, recovery_tolerance 750 ms, timeout 4 s,
pose_gap_tolerance 2,5 s, require_cue=false, recumbent on ratio 0,1,
single_vertical_cue. Defaults de código muy distintos (recumbent off,
confirmación 500 ms, cue requerido, ratio 0,6).

## 2. Hallazgos por gravedad

### S1 [D] Doble reloj sobre dos señales: confirmación cruda vs estado estabilizado
Evidencia: `MotionSample.posture` se construye desde la postura **raw**
(motor_sombra.py:288-301 y _motion_sample:424-433); el detector confirma con
continuidad raw LYING de 62,5 ms (evento_caida.py:523-562), mientras el
estabilizador tarda 125 ms (C2) en asentar la misma postura
(seguimiento_postura.py:548-570).
Impacto medido (H6.6 L10/L11): a 30 FPS solo el 5,0 % de las confirmaciones
motion tienen estabilizada=LYING al confirmar (a 8 FPS: 63,6 %); de ahí la
invalidación de H3 a alta frecuencia y el cambio de mezcla
motion/recumbent. Es la causa raíz confirmada de la dependencia de FPS, no
falta de información en la trayectoria.
Propuesta: ver P2 (§4).

### S2 [D] Fragmentación de configuración entre superficies (producción ≠ visor)
Evidencia: `app.py:151` instancia `ShadowRuleEngine()` **sin settings**
(defaults de código: recumbent desactivado, confirmación 500 ms, cue
requerido — configuracion.py:204-234), mientras visor/lab/scripts cargan
`visor_prueba.json` (C2 agresiva: recumbent on, 62,5 ms, sin cue). Solo hay
esas dos construcciones en `src/` (grep: app.py:151 y el loader en
configuracion.py:385).
Impacto: «C2 activo» es cierto en visor/lab y falso en el Pipeline de la
app; cualquier resultado de laboratorio no transfiere a ese camino sin
verificar qué settings inyecta cada superficie. Riesgo operativo alto y
silencioso.
Propuesta: P1.

### S3 [D] Selección de track primario por área de bbox, no por calidad de pose
Evidencia: primaria = max por `(_FALL_RANK, _bbox_area)` (motor_sombra.py:245-251);
la elegibilidad por pose existe (`pose_eligibility_enabled`,
`minimum_body_keypoints`) pero C2 la tiene apagada (visor:10-11).
Impacto: con dos personas/duplicados, el resumen primario puede ser la
persona más grande con peor pose (caso histórico C_N_104: la selección por
caja/confianza descartó la mejor pose → FN, documentado en R4/H6.1).
Propuesta: P3 (el mecanismo ya existe como setting).

### S4 [D] Semántica por conteo de muestras conviviendo con relojes en ns
Evidencia: `multi_track_min_hits=2` (visor tracking): el detector no recibe
muestras hasta 2 hits — 66 ms a 30 FPS frente a 250 ms a 8 FPS (misma
configuración, latencia/semántica distinta). `transition_sequence`
(min_lying_samples=2 por conteo, evento_caida.py:535-542) está desactivado
en C2 pero es el único mecanismo de confirmación por conteo, y su
acumulación **no se borra** al resetearse la continuidad por UNKNOWN
(comentario explícito 524-528): la misma evidencia LYING intermitente se
suma tras interrupciones.
Impacto: deuda de coherencia temporal; cualquier activación futura de
transition_sequence introduce dependencia de FPS por diseño.
Propuesta: P4 (min_hits en ms o documentar como deuda con test de tasa).

### S5 [D] Tolerancias C2 desproporcionadas frente a la ventana de evidencia
Evidencia: visor fall unknown_tolerance=2,5 s, pose_gap_tolerance=2,5 s,
candidate_timeout=4 s, frente a max_motion_window por defecto 1,2 s (no
sobreescrito en visor). UNKNOWN resetea `lying_since` pero conserva el
candidato (evento_caida.py:414-442): la continuidad se rompe por diseño
pero el candidato sobrevive 2,5 s de pose no fiable y hasta 4 s de timeout.
Impacto: confirmaciones con evidencia fragmentada entrecortada (suma de
segmentos LYING separados por huecos UNKNOWN largos) a las que la traza
llama continuidad; a 8 FPS 2,5 s son 20 muestras ausentes «perdonadas».
Propuesta: revisar alineación de tolerancias entre sí y con la ventana de
movimiento (P6, medir antes de tocar).

### S6 [D] Doble clasificador de postura: caídas y permanencia pueden discrepar
Evidencia: el camino de permanencia usa `GeometryEvaluator` de `postura.py`
(permanencia_multi.py:28,73) con `GeometryCriteria` propios, mientras las
caídas usan `classify_posture` (clasificador_postura.py:96). Son dos
implementaciones con umbrales separados sobre la misma detección.
Impacto: una misma persona-muestra puede ser LYING para un camino y
`FLOOR`/no-FLOOR para el otro; las falsas permanencias del arnés se
mantienen en 46 invariantes a través de todas las configs de caída
probadas en H6 (c2/shift20/ratio06/V1@15 y @max dan exactamente 46 con la
misma descomposición por superficie), señal de que ese contador no está
gobernado por los overlays de caída. La invarianza exacta es [D]; su
causa interna en el arnés es [H] (no leída en esta auditoría).
Propuesta: P5.

### S7 [D] Pérdida total de historia al expirar un track; reaparición = identidad nueva
Evidencia: `_update_multi` borra `_TrackContext` al expirar el track
(motor_sombra.py:181-194, solo queda snapshot diagnóstico en esa actualización);
tracks ausentes solo reciben `observe_missing` si pose_gap_tolerance>0
(229-232, en C2 sí: 2,5 s). Una persona re-detectada tras expiración nace
con estabilizador/detector a cero y `track_joven` (hits<min_hits, 285-286).
Impacto: fragmentación de episodios (contribuyente a 795 episodios @max vs
576 @8f025 en H6) y FN por reinicio tras oclusiones en el instante crítico.
Mitigación existente y correcta: la permanencia multi-track tampoco
transfiere acreditación entre IDs (permanencia_multi.py:10-13) — coherente
con no inventar identidad, pero el coste en continuidad no está medido
por separado. [L] en parte: sin re-identificación visual no hay arreglo
sin riesgo de transferir evidencia entre personas.

### S8 [D] Asimetría single-track vs multi-track ante huecos
Evidencia: single resetea tracker+estabilizador ante sin_detección,
hueco>max_gap o timestamp no monótono (seguimiento_postura.py:147-174;
motor_sombra.py:324-336 con matiz pose_gap), mientras multi conserva
contextos por track y solo expira por el tracker. El mismo fenómeno
(una ausencia de 1 frame) tiene efectosestructurales distintos según el
modo. Impacto: el comportamiento ante pérdida breve de pose depende del
modo, no de una política única declarada. [D] en el código; impacto
cuantitativo [H].

### S9 [D] Evidencia reutilizada entre mecanismos (doble/triple conteo)
Evidencia: las mismas muestras `_samples` (ventana 1,2 s) alimentan
activación (comparación por pares), `prior_upright` para la confirmación
condicional y la traza; al confirmar se limpian (evento_caida.py:553-554)
pero tras recuperación observada se conserva la muestra actual (507-518) y
`_remember` mantiene la ventana durante tolerancias (515). La acumulación
de transition_sequence persiste tras resets de continuidad (524-528).
Impacto: un mismo descenso puede sostener activación + traza + conteo;
con mecanismos opt-in combinados el doble conteo crece sin que ningún
test lo acote por defecto (por defecto están apagados: equivalencia OK).

### S10 [L] Límites inherentes de la evidencia de pose 2D
LYING ≠ suelo ni caída (clasificador lo advierte en su docstring);
sin onset etiquetado no existe latencia caída→alarma medible (solo
activación→confirmación); cama/sofá/suelo no son deducibles de la pose.
Las 4 RED sintéticas de cama/sofa/flexión siguen rojas por diseño
(esperan un comportamiento que la evidencia de pose sola no sostiene sin
contexto/transición inequívoca): son requisitos pendientes honestos, no
fallos ocultos. Ninguna re-arquitectura de relojes resuelve S10.

### S11 [H] Activaciones motion prematuras a alta frecuencia
Con single_vertical_cue basta un descenso o velocidad vertical; a 30 FPS
la cruda alcanza umbrales durante la transición antes de asentar postura
(mecanismo de S1). Que esto explique por sí solo el exceso de FP@max
(+17 FP puros) es consistente con H6 (diagnóstico H3, cambio de mezcla de
fuentes) pero la atribución causal fina cue-a-cue no está medida.

### S12 [D] Superficie de configuración con mecanismos experimentales dormidos
`conditional_confirmation_*` (3 campos), `transition_sequence_*`,
`lying_score_*` (posture F5) y `pose_eligibility_*` existen y están
validados, pero C2 no activa ninguno (defaults off). Beneficio: opt-in
seguro con equivalencia por defecto (verificado en H6 V1: apagarlos
reproduce el ancla). Riesgo: combinaciones no probadas entre sí y deuda
de comprensión (la semántica real de cada uno exige leer evento_caida).
No es defecto de comportamiento; es deuda de superficie.

### Cobertura de tests (inventario del subagente explore ses_d94d2d4f…, solo lectura)
Directa por mecanismo: clasificador (test_posture_classifier.py:33-114:
claras/ocluidas/conflictivas/umbrales), geometría/asociación
(test_postura.py:86-234), FallDetector (test_evento_caida.py:70-185
persistencia/opt-in/FP; 215-236 sesión/UNKNOWN; 418-439 timestamps;
476-496 ausencias), motor single (test_motor_sombra.py:66-150 huecos
default/opt-in, continuidad, pérdidas), motor multi (test_motor_sombra.py:
152-187 IDs estables y supresión de tracks jóvenes), permanencia single
(test_permanencia.py:51-139) y multi (test_permanencia_multi.py:105-137,
139-177,179-191,208-271: acumulación independiente, oclusión, rearme,
fantasma; 288-317 contraste bilateral focalizado), opt-ins
(test_confirmacion_condicionada_s27.py:79-140 defaults/diferencia/
validación; test_agrupacion_duplicadas_s55.py:70-86,121-138 default off,
activación, no-fusión de personas distintas) y regresión de cama
(test_regresion_cama_36b117d.py:71-160, con el pin conservador en 108-113
conviviendo con los casos visor sin contradicción).
Huecos confirmados por el inventario: no existe test_seguimiento_postura
ni de estabilizador como unidad localizada (se cubre integrado vía motor);
sin prueba específica de jitter entre clasificaciones, de reaparición de
track tras expiración en motor sombra, de UNKNOWN sostenido, ni de
equivalencia por defecto para transition_sequence/lying_score (no
confirmada en la suite — cautela: el inventario no prueba ausencia total);
ningún test de tasa de muestreo sobre el motor completo (8/15/30 del mismo
caso — los de robustez H6 viven en el namespace, no en tests/); ningún test
de equivalencia de configuración entre superficies app/visor (S2); y
ningún test que fije la selección de primaria por calidad de pose (S3).
La expiración de candidato tiene cobertura parcial no verificada en detalle.

## 3. Qué conservar (no reescribir)

- Estabilizador por tiempo con UNKNOWN fail-closed y huecos sin acreditar
  (seguimiento_postura.py:520-570): correcto y ya alineado a ns.
- Latch de recuperación solo con erecta positiva sostenida
  (evento_caida.py:705-719): semánticamente bien puesto — el problema no
  está ahí sino en qué señal confirma antes del latch (S1).
- Aislamiento por track en multi (contextos independientes, sin transferir
  evidencia entre IDs) y la disciplina de no acreditar ausencias en
  permanencia (permanencia_multi.py:8-13).
- Trazabilidad CandidateTrace y los RED sintéticos como requisitos
  pendientes explícitos; la equivalencia por defecto de los opt-in.
- Grouping pre-tracking opt-in (motor_sombra.py:153-160) como punto único
  de deduplicación.

## 4. Propuestas priorizadas (beneficio × riesgo × esfuerzo)

- **P1 — Unificar la configuración activa entre superficies** (S2).
  Beneficio alto (elimina una clase entera de errores silenciosos),
  riesgo bajo (cableado + test de equivalencia app≡visor con la config
  elegida), esfuerzo bajo. Primero: hacer explícito y asertado qué
  settings usa cada superficie; el cambio de valores es decisión humana
  separada.
- **P3 — Selección de primaria por calidad de pose** (S3): activar la
  elegibilidad/ranking por pose ya existente como variante medida en
  multi-persona. Beneficio medio (FN clase C_N_104), riesgo medio,
  esfuerzo bajo-medio (el setting existe; falta medirlo en replay).
- **P2 — Sincronizar relojes de confirmación** (S1): que la confirmación
  corra sobre la misma señal que fija el estado (variante medida V2 en
  H6.6-b: −6 TP/−1 FP@max, latencia +130 ms mediana — tradeo desfavorable
  hoy; por eso es propuesta de diseño medido, no adopción). Beneficio
  medio (coherencia FPS), riesgo medio, esfuerzo medio (opt-in + tests).
- **P4 — min_hits como tiempo, no como conteo** (S4): semántica de tasa
  independiente. Beneficio bajo-medio, riesgo bajo, esfuerzo bajo.
- **P5 — Unificar o explicitar la doble postura** (S6): que permanencia y
  caídas compartan clasificador o que su divergencia sea un contrato
  testeado con casos comunes. Beneficio medio (falsas invariantes),
  riesgo medio, esfuerzo medio-alto.
- **P6 — Alinear tolerancias C2** (S5): unknown/pose-gap/timeout frente a
  ventana de movimiento, medido en replay antes de tocar. Beneficio
  medio-bajo, riesgo medio (mueve FP/FN ya medidos), esfuerzo bajo.
- **P7 — Archiviar/documentar mecanismos dormidos** (S12): dueño y estado
  experimental por campo en la doc de configuración; sin borrar código.
  Beneficio bajo, riesgo nulo, esfuerzo bajo.

Nada de lo anterior requiere reescritura: el esqueleto (tracks aislados,
estabilizador temporal, latch con erecta, grouping pre-tracking, trazas)
es sólido; los defectos son de acoplamiento entre relojes/señales y de
configuración por superficie, no de estructura básica.
