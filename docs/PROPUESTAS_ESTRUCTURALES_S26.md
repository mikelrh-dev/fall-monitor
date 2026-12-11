# Oleada 6 (S26) — Causas demostradas, hipótesis y propuestas estructurales

Estado: diagnóstico repetido con instrumentación sobre la caché definitiva bajo C2 (adoptado en
el visor en la Oleada 4) y verificado de forma independiente (taxonomía recomputada con 0 diffs
por evento). **Ninguna propuesta de este documento está implementada**; cada una requiere su
propia autorización porque implica cambios de lógica en `src/`. Sin barridos de parámetros nuevos
salvo micro-experimentos justificados abajo. Sin commits nuevos.

## Causas demostradas (evidencia de trazas, no agregados)

**FN bajo C2 = 41** (verificador: taxonomía propia idéntica evento a evento):
A nunca-LYING-raw 15 · B raw sin estabilizar 6 · C estabilizado sin candidato 7 ·
D candidato tardío sin confirmar 3 · E candidato caducado/rechazado 3 · NV 7 (5 track perdido
antes del fin —sin posición de desaparición almacenada; los proxies del JSON se contradicen—
+ 2 candidato abierto en el último frame) · flag F fragmentación 13.
Cama/silla concentran C y D enteros (7/7 y 3/3) y 5 de los NV.

**FP bajo C2 = 47:** fuente confirmante recumbent 18, single-cue 29, paired 0; categoría de
racha estabilizada ≤1 frame al confirmar en 32/47 (exactamente 1 en 17, 0 en 15); sin erguido
previo en 24/47. Lo recumbent no es específico de FP (15/53 TP control bajo C2 confirman vía
recumbent).

**Transiciones BASE→C2:** recuperados 14 (5 sin activación en BASE; 4 por recumbent nuevo en C2)
y empeorados 3 (`le2i__Coffee_room_01_video_14`, `le2i__Coffee_room_01_video_8` —ambos A bajo C2— y
`mcfd__chute10_cam8`, mismo onset pos 3 pero 30 ciclos activado/recuperación con racha máx. 5).
Mediana del delta de onset entre ambos-activados: **0 frames** (n=12). En los flips de runs
idénticos de O2, el mecanismo fina es el onset tardío en el definitivo (candidato en el último
frame, sin muestra confirmante).

**Confirmación <62,5 ms:** sin efecto posible en esta caché (0/14.157 intervalos <62,5 ms en
los 181 seleccionados —15.683 era el denominador de O2/BASE—;
el mínimo elapsed a confirmar observado es 95,9 ms por la rejilla irregular). El elapsed mínimo
no es un cuello de botella: lo son la activación y la continuidad del LYING estabilizado.

**Permanencia:** invariante por construcción a los overlays de detector (Oleada 4/O6 de S25);
las 43 falsas siguen dominadas por cama intencional (28).

## Hipótesis no demostradas (a no confundir con causas)
- Que los C (estabilizado sin candidato) fallen por cues de movimiento internos concretos:
  los ratios evaluados en activación ya son observables en la traza nueva, pero el juez de O2
  mostró que ni siquiera así se separa siempre (eventos con runs idénticos y distinto resultado
  por timing del onset). Toda propuesta sobre cues debe medirse por replay, no por inspección.
- Que un track perdido tras activarse (NV5) sea «recuperable» asociando un track nuevo: sin
  identidad de persona en la caché no se puede demostrar que sea la misma persona sin revisión
  visual caso a caso.
- Que las 3 secundarias dentro del combo fantasma sean fantasmas: están sin etiquetar.

## Propuestas estructurales (ordenadas por impacto esperado × evidencia ÷ riesgo)

### S-A. Instrumentación de tracks ausentes (diagnóstico, sin cambio de decisiones)
- **Evidencia:** NV5 + expiraciones invisibles: el contexto se borra al expirar el track
  (`motor_sombra.py:157-162`, antes del bucle de ausentes) y los retornos de `observe_missing`
  para tracks aún vivos se descartan (`:187-192`); es la ceguera aceptada en la Oleada 2.
- **Cambio:** snapshot de solo lectura construido con `_candidate_trace` (nunca llamar a
  `observe_missing`, que muta estado), capturado en el bucle de expiración **antes** del borrado
  del contexto, más el transporte motor→glue para filas de ausencia (hoy el tuple de tracks solo
  lleva presentes). Sin escribir estado del detector.
- **Impacto:** nulo en métricas (es observabilidad); **riesgo:** bajo; **coste:** bajo-medio
  (incluye el transporte motor→glue, no solo la propiedad).
  *Prerequisito de S-C/S-D para atribuir sin hipótesis.*

### S-B. Confirmación por secuencia de transición (para D + NV-abiertos; techo 5 FN)
- **Evidencia:** D3 + NV2 (candidato abierto al final, elapsed ≥266 ms sin confirmar). Techo
  direccional: **5 de 41 FN**. Los C7 (estabilizado sin candidato) **no** pertenecen a esta
  propuesta: nunca hubo activación, y la rama de confirmación la presupone; van en S-C.
- **Cambio (`evento_caida.py`, rama de confirmación actual :452-469):** acumular muestras
  LYING **raw** dentro de la ventana del candidato (el detector consume postura raw; la
  estabilizada es solo diagnóstico en la traza — alimentarla al detector sería un cambio de
  motor mayor, fuera de esta propuesta) y confirmar por el acumulado/secuencia en lugar de la
  continuidad desde `_lying_since_ns`. No está localizado solo en esa rama: `_lying_since_ns`
  también se resetea en la rama UNKNOWN (~:362) y en recovery STANDING/SITTING (~:443), y
  cualquier diseño debe decidir qué ocurre ahí. Debe definirse con los campos de la traza
  (onset, cues, runs raw) antes de codificar, y ni siquiera así garantiza rescate: un candidato
  sin muestras LYING tras activarse no se salva acumulando.
- **Impacto:** alto si la hipótesis es correcta; **riesgo:** FP en descensos intencionados
  (acumular *relaja* la continuidad que hoy frena, y los FP ya confirman con rachas de 1 frame
  en 32/47: podría bajar FN y subir FP a la vez). **Autorización:** cambio de lógica aparte,
  con replay completo BASE/C2 como puerta (ningún TP puede perderse sin justificación).

### S-C. Activación: rebalanceo recumbent vs motion (micro-experimento justificado, no barrido)
- **Evidencia:** C7 = estabilizado sin candidato (los cues no dispararon nunca); 4 recuperados
  entraron por recumbent nuevo en C2; FP recumbent ya son 18/47.
- **Cambio:** primero, solo experimento fuera de `src/`: rejilla mínima sobre
  `recumbent_min_descent_ratio` (0,05/0,1/0,2), `min_descent_ratio` (0,005/0,02) y
  `min_shoulder_speed_ratio_per_s` (0,2/0,5) con el resto en C2, evaluada con la misma puerta
  agrupada de S25 (G1+G2). Si ningún punto supera la puerta, no se toca la lógica.
- **Impacto:** medio (hasta ~7 FN); **riesgo:** medio (FP recumbent); **coste:** bajo (12 configs: 3×2×2).

### S-D. Candidato durmiente tras pérdida de track (para NV5) — rediseño necesario, no factible tal cual
- **Evidencia:** 5 NV con track activado perdido antes del fin (posición de desaparición no
  almacenada en el JSON; los proxies disponibles se contradicen entre sí). Visual de apoyo (no
  todos son NV: `B_M_12` sí; `Office_video_3` es causa A y `chute05_cam5` causa E): det=0 en
  frames finales con la persona ya tumbada en los tres casos.
- **Veredicto del juez funcional: NOT-FEASIBLE-AS-WRITTEN.** El snapshot de S-A no basta para
  restaurar un candidato: le faltan `_samples`, `_latched`, estado unknown/recovery y
  `_last_event_ns`, y `FallDetector` no tiene API pública de restauración. Tampoco hay velocidad
  en el tracker (solo la última bbox: «posición predicha» = última caja), la expiración del
  tracker es uniforme (750 ms en el visor) y el puente del detector topa a 2,5 s
  (`pose_gap_tolerance`) / 350 ms (`max_gap` del detector) según la ruta.
- **Rediseño necesario (si se autoriza):** S-A (captura pre-borrado) + API de transferencia de
  estado del detector + arbitraje de re-asociación cross-id frente al matching greedy 1-1 del
  tracker. La «alternativa barata» (gap mayor solo para tracks con candidato) también exige una
  exención nueva en el tracker: no es una perilla existente.
- **Impacto:** medio (hasta 5 FN, más robustez en directo); **riesgo:** alto (re-asociaciones
  falsas entre personas; identidad no demostrable sin revisión). Requiere S-A antes incluso para medirlo.

### S-E. Confirmación condicionada por fuente (para FP de racha breve)
- **Evidencia:** 32/47 FP en la categoría racha estabilizada ≤1 frame al confirmar (exactamente
  1 en 17, 0 en 15); 24/47 sin erguido previo; en TP control bajo C2 también hay rachas de 1
  frame (32/169 runs TP de longitud 1; `confirmacion_racha==1` en 22/53 eventos), así que exigir
  ≥2 muestras perdería TP reales.
- **Cambio (`evento_caida.py`):** `lying_confirmation` efectiva mayor solo cuando la activación
  fue recumbent o sin erguido previo observable en la ventana. Ojo: la traza guarda la **fuente**,
  pero **no** ningún campo de erguido previo (es derivado del resumen del glue desde filas
  estabilizadas, no un campo del detector); y no existe knob de overlay para confirmación
  condicionada, así que medirlo «sin tocar `src/`» vía overlay no es posible tal cual.
- **Impacto:** medio en precisión; **riesgo:** medio en recall de caídas cortas (el solape
  TP 1-frame × recumbent/sin-erguido no está cuantificado: es el primer número a obtener).
  Medir primero como experimento offline desde las trazas (fuente + erguido previo derivados en
  el glue, etiquetados como tales); implementarlo como regla exigiría un flag en el detector
  (fuente ya almacenada y legible en confirmación; el erguido previo requiere un privado nuevo
  capturado en activación) — cambio de `src/` aparte, no un re-filtrado.

### S-F. Zonas de superficie para permanencia (estructural, ya diseñada)
- **Evidencia:** 28/43 falsas son cama intencional y la rejilla bilateral no las mueve
  (30°: cama sigue en 28, el resto de falsas sube fuera de la cama).
- **Cambio:** el diseño existente (polígonos por cámara + contacto) en
  `experiments/permanencia/README.md`. Fuera del alcance de umbrales; requiere datos de zona
  nuevos (hoy no existen etiquetas de superficie salvo proxies de FallVision/MCFD).

### Diferidas explícitamente
- **Fantasmas:** sin filtro; n=3 conocidos y combo con 3 contraejemplos sin etiquetar.
- **Clasificadores ML:** tras agotar el techo en cascada de las reglas (no «techo alcanzado» en
  abstracto: el encuadre del README del clasificador §5); el glue ya da tracks, pero la fuga por
  actor y el sesgo in-sample del YOLO (las trazas derivan de un modelo entrenado con este train)
  siguen abiertos.
- **Cambio de checkpoint:** C2 se mantiene en el visor experimental; `best_old` queda como
  referencia reproducible vía snapshot y predicciones, sin re-etiquetado ni datasets nuevos.

## Puerta para cualquier implementación futura
Replay completo sobre la caché definitiva con la lógica nueva: ningún TP de BASE/C2 puede
perderse sin que el informe lo declare y lo justifique; la mejora debe superar la puerta
agrupada de S25 (G1 y G2) o declararse exploratoria. Sin commits sin autorización nueva.
