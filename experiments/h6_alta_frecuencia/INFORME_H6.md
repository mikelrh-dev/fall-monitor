# INFORME H6 — Resolución temporal, actividades cotidianas y modelos secuenciales

Campaña experimental sobre **train únicamente** (670 eventos anclados;
393 fall / 259 not_fallen / 18 mixed). Nada de lo aquí medido es validación
independiente ni rollout: no se promovió ninguna configuración (C2 sigue
siendo la referencia activa).

## Veredicto en una frase

Subir de 8 a 15–30 FPS **sí aporta TP reales** (+23 TP a @max vs ancla) pero
**también FP** (+20 netos): ninguna puerta predeclarada (histórica ni vía
P0) se supera con la frecuencia máxima, y 15 FPS es la rodilla práctica
(captura casi todo el TP con menos FP y es la única cadencia que la
latencia batch-1 medida puede sostener). La configuración operativa
recomendada para probar supervisado es **equilibrado (ratio 0,3) @15 FPS**,
sin promoverla.

## 1. Extracción y equivalencias (H6.0–H6.3)

- Caché maestra ≤30 FPS reales (direct-video, sin JPG nuevos, best.pt
  `62bb56ea…`, imgsz1280, conf0,10): **246.621 frames, 670/670 validados**
  (lector estricto, 0 errores); inferencia 14,5 ms/frame batch-8 (~53 min
  GPU de extracción; campaña total de GPU ≈70 min de 300 presupuestados).
- **Puente conf empírico:** filtrar ≥0,25 desde conf0,10 ≡ inferencia
  directa 0,25 en los mismos frames (28.726/28.726 detecciones, decisiones
  48/48 en el piloto).
- **Puente fuente:** directa@8 filtrada vs JPG e66d: decisiones 47/48 en el
  piloto (único discordante B_N_141); a escala completa, la derivada@8_f025
  reproduce el ancla **352/47 exacta**.
- **Defecto de rejilla flotante corregido:** la selección muestral flotante
  retenía frames extra en bordes exactos (fuentes 60/120 FPS con POS
  uniforme). Auditoría de los 670: **38 afectados** (1.262 frames
  descartados). Caché derivada corregida con rejilla racional exacta
  (`e2ac23d3…`, policy `h6_integer_grid_v1`, identidad propia; la maestra
  quedó intacta como superconjunto). Tests sintéticos 9/9 (stride exacto
  4@120, 2@60; entera(superconjunto flotante)==entera(nativos) en uniformes
  y VFR). Verificación independiente: CONFIRMED.

## 2. Reglas por frecuencia (H6.4/H6.5, C2/shift20 congelados, conf0,10)

| Config | TP | FP | Recall | Precisión | F1 | Episodios |
|---|---|---|---|---|---|---|
| C2 @8 f025 (=ancla e66d) | 352 | 47 | 0,896 | 0,882 | 0,889 | 576 |
| C2 @8 c010 | 363 | 52 | 0,924 | 0,875 | 0,899 | 626 |
| C2 @15 c010 | 374 | 62 | 0,952 | 0,858 | 0,902 | 725 |
| C2 @max c010 | 375 | 67 | 0,954 | 0,848 | 0,898 | 795 |
| shift20 @max c010 | 381 | 77 | 0,970 | 0,832 | — | 874 |
| C2+ratio0,6 @15 | 351 | 40 | 0,893 | 0,898 | 0,895 | 573 |
| C2+ratio0,3 @15 (equilibrado) | 363 | 47 | 0,924* | 0,885* | 0,904 | 632 |
| shift20+ratio0,3 @15 | 368 | 50 | — | — | 0,908 | — |
| shift20+grouping @15 | 378 | 63 | 0,962 | 0,857 | 0,907 | 692 |

*equilibrado: TP/FP de stage1; recall/precisión derivados.

Frecuencia pura (30 vs 8 a igual conf, C2): **+12 TP ganados / 0 perdidos y
+17 FP nuevos / 0 eliminados** (2 de los 17 son eventos `mixed`, excluidos
de la confusión binaria: ΔFP binario +15). Bootstrap agrupado G1/G2 (10k):
ΔTP IC95% excluye 0 y ΔFP también → la frecuencia ayuda y cuesta a la vez.
Las ganancias se concentran en fuentes nativas ≥29 FPS.
**Puertas:** histórica (ΔTP≥8 ✓, IC>0 ✓, FP≤60 ✗ con 67) y P0 (FP≤39 ✗)
fallan para @max. A 15 FPS, ratio0,3 (363/47) y ratio0,6@125+grouping
(350/38, etapa 2) se acercan a la vía P0 sin superarla por la puerta
completa (permanencia: fijo 197/217 ✓ pero falsas 46 > 43 ✗ en **todas**
las configs de arnés probadas). Frontera de Pareto completa en
`salidas/pareto_h6.json`.
Overlays @max: grouping −2 FP sin perder TP; lying250 −11TP/−10FP;
ratio0,6 −16TP/−25FP; conf adaptativa −4/−3. Ninguno pasa P0.
Búsqueda multivariable (etapa 1+2, selección LOFO G1): sin ganancia de
selección sobre la config fija ratio0,3@15 (LOFO agregado 365/61 < fija).

## 3. Hipótesis físicas H1–H3 a alta frecuencia (H6.6)

Mismo código de rasgos y mismos criterios predeclarados que refutaron
H1–H3 a 8 FPS, sobre trayectorias a ≤30 FPS, separando conf de FPS:
- **H1 (descenso):** pareado 0,739 → 0,619 al subir FPS. Refutada también a máxima.
- **H2 (desaceleración):** la cobertura colapsa (273/626 filas con rasgo @8
  → 27/795 @max) porque a 30 FPS el motor confirma antes de que exista
  spell estabilizado; AUC entre cubiertos no interpretable (n=22).
  Refutada bajo la operacionalización predeclarada.
- **H3 (recuperación):** diagnóstico de la anomalía (11 % → 90 %): a 30 FPS
  solo el 5,0 % de las confirmaciones motion tienen estabilizada=LYING al
  confirmar (a 8 FPS: 63,6 %): el detector confirma sobre la **cruda**
  (62,5 ms) antes de que el estabilizador (125 ms) asiente LYING, y la
  «recuperación» era el frame siguiente. Con recuperación **erecta
  sostenida** (evidencia positiva, cobertura, sin UNKNOWN): TP 12,7%@8 vs
  22,6%@max — sigue fallando la puerta (≤5 %) y no mejora. Contraste visual
  pareado: a confirm+0,1 s la persona está a mitad de la caída; a +1,5 s
  sigue tumbada. **Sin capacidad discriminante adicional de H1–H3 a ≤30 FPS.**
- Auditoría transversal de arquitectura (S1–S12) en
  `AUDITORIA_ARQUITECTURA_REGLAS.md`: desacople cruda/estabilizada,
  fragmentación app/visor/lab de configuración, primaria por área,
  conteos por muestra, tolerancias desproporcionadas, doble clasificador
  caídas/permanencia, fragmentación de tracks, reutilización de evidencia.

## 4. Modelos temporales (H6.7)

GRU (canales v2 R2, ventanas causales 4 s en tiempo real, folds persistidos,
norma/umbrales inner, semilla 0, control sin_orden):
- @8: AUPRC G1 0,9189 / G2 0,9232 · @max: G1 0,8906 / G2 0,8813.
- ΔAUPRC −0,028/−0,042; ΔTP@fp47 +2/−10. **Puerta de ampliación no cumplida**
  (verificado independientemente desde scores_outer): no se amplía a más
  semillas, ni GRU@15, ni TCN/LSTM. A igual duración de ventana, más
  resolución temporal **no** ayuda a este GRU.
- Complementariedad con OOF MIL S59 existente: rescate ≈6 TP por +5 FP
  (exploratorio) y veto de solo 1 FP sin coste (C_D_0025); coherente con
  la cascada marginal de S32. Sin clasificador nuevo justificado.

## 5. Rendimiento operativo (H6.9)

Batch-1 end-to-end (decode+inferencia+motor, corregido tras auditoría):
p50 33,8 ms, p95 51,3 ms, **p99 57,0 ms** → no sostiene 25 ni 30 FPS
(presupuestos 40/33,3 ms) en RTX 4060 a imgsz1280; por fuente, MCFD/GMDCSA15
sí caben, EDF/Le2i/FallVision-120 no. **15 FPS (66,7 ms) sí es defendible.**
La extracción offline batch-8 costó 14,5 ms/frame (~53 min GPU los 670).

## 6. Correcciones arquitectónicas implementadas (opt-in, sin promover)

- **C1 Perfiles:** `resolucion_perfiles.py` (fuente única con procedencia;
  app conserva defaults declarados sin imponer C2), cableado en Pipeline
  (`shadow_perfil`/`shadow_rules_settings`, CLI `--perfil-reglas`) y
  replicado en la allowlist del visor. Equivalencia verificada.
- **C4 Geometría compartida:** `geometria_compartida.py` sobre
  `rasgos_pose.extract_pose_features` (decisiones aún separadas).
- **C5 Primaria por calidad:** `seleccion_primaria.py` (modos area/
  pose_quality; cableado al motor incluído tras backup del WIP).
- **C2/C3 cableados en el motor (defaults apagados=equivalencia):**
  `candidate_unknown_expiry_ns` (expiración ante UNKNOWN largo),
  `multi_track_min_age_ns` (madurez por edad). Medidos individualmente
  @15 sobre equilibrado: expiry 362/45, edad 361/46, pose_quality 363/47
  (idéntico en eventos; primaria distinta en 12,4 % de frames multitrack).
- **Tests:** nuevos 18 OK (API/componentes/cableado/integración);
  suite 859 con solo los 4 RED cotidianos conocidos; los 4 RED
  comportamentales de corrección siguen rojos *por diseño* con defaults
  (verdes solo con flags activados en sus tests de cableado).
- Verificación independiente del cableado: CONFIRMED (aditividad vs
  backup, equivalencia diferencial 51/51, ningún default cambiado).

## 7. Perfiles operativos y visor

- Registrados y seleccionables: `c2` (referencia y default en código),
  `h6_equilibrado` (ratio0,3 — primer candidato operativo), `h6_conservador`
  (ratio0,6+125 ms), `h6_sensible` (shift20+grouping), en visor (webcam y
  web, `--perfil … --conf 0.10`, webcam además `--fps-objetivo 15`) y en el
  lab (overlays exactos; caché conmutable por entorno). Los BAT de
  inferencia/webcam/cacheado15 arrancan por defecto en equilibrado
  (doble-click); `--perfil c2` vuelve al original.
- **Modo cacheado15** en el visor existente: 670 eventos sobre la caché
  derivada `f2d423dc…` con imágenes de los originales, procedencia visible
  (perfil, cache_id, pesos, conf, fps efectivo) y equivalencia de decisiones
  vs replay verificada 48/48 en los 4 perfiles. El cacheado clásico lee la
  caché diagnóstico `b2c1b714…` (otros pesos, 8 FPS): no usarlo para
  contrastar números H6.
- **UI rediseñada por semántica:** banner único de estado actual
  (CAÍDA / POSIBLE CAÍDA / SIN CAÍDA / SIN EVIDENCIA, con icono y postura en
  lenguaje claro), chips de permanencia/seguimiento/recuperación
  sincronizados al mismo fotograma, historial de avisos separado y
  etiquetado como tal, detalle técnico plegado, y palabra de estado también
  en el overlay del vídeo. Verificado con Playwright en secuencias reales
  (TP cama, FP voluntarios, permanencia, recuperación).
- Hallazgo Playwright: tracks duplicados sobre la misma persona (p. ej.
  B_N_121, B_N_141) generan avisos de permanencia duplicados; el grouping
  opt-in mitiga en parte los episodios.

## 8. Limitaciones honestas

- Todo es **train actuado** (desarrollo interno): ninguna cifra es
  validación independiente ni rendimiento en campo. La vía P0 completa
  sigue sin superarse (falsas de permanencia 46 > 43 en todo el arnés).
- H1–H3 se refutan *bajo su operacionalización* acoplada al motor; rasgos
  puros de trayectoria cruda sin estabilizador serían hipótesis nueva.
- La equivalencia visor↔replay está verificada sobre la caché derivada;
  la inferencia live (batch-1, muestreo propio) puede diverger en eventos
  frontera (caso ADL_04: FP en vivo, TN en replay equilibrado).
- TensorRT queda aparcado (sin paquete `tensorrt` en el entorno; decisión
  expresa). Sin commits en esta línea salvo el inicial de la campaña.

## 9. Recomendación y siguientes pasos

1. **Operativo supervisado:** `h6_equilibrado` @15 FPS en webcam
   (`probar_camara.bat` ya lo deja por defecto) para medir falsas alarmas/
   hora y latencia reales con personas; C2 como referencia A/B cuando
   quieras comparar sin cambiar de entorno.
2. **No subir a 30 FPS operativos** con la evidencia actual ( batch-1 no
   sostiene la cadencia y FP suben con el TP).
3. Correcciones: cablear C6 (sincronía) solo si se acepta su coste medido
   (~130 ms medianos, tradeo desfavorable hoy); consolidar el WIP ajeno
   con el plan de `PLAN_CABLEADO_WIP.md` antes de seguir tocando el motor.
4. Contexto visual: seguir el protocolo del lab (§4 de
   `INTEGRACION_CONTEXTO_LAB.md`) solo si se autoriza la pista de muebles;
   nunca como veto.

## 10. Adenda post-cierre: auditoría visual de casos (Fall_07 / ADL_04 / ADL_01)

Gratuita en L32 del ledger; trazas en `salidas/trazas_eventos_h6.json` y
`salidas/analisis_casos_h6.json`, capturas en `salidas/playwright_h6/`.

- **Fall_07 (TP real con fantasma):** track 1 = persona (conf 0,86, confirma
  @1,54 s en los 4 perfiles). Track 2 = **la silla** como persona erguida:
  74 frames STANDING, conf de caja mediana 0,28 pero fracción de keypoints
  fiables 0,71. En vivo llega a CANDIDATE sostenido; nunca confirma. La
  «recuperación» vista con la persona aún tumbada era el cambio de track
  primario/estado entre ambos tracks, no una recuperación del detector
  sobre la persona. La elegibilidad por pose actual NO lo filtra (variante
  medida: idéntica a base; además en multi-track ni siquiera aplica).
  Corrección candidata (medir antes de adoptar): supresión de tracks
  estáticos sin movimiento (centro de caja casi fijo durante segundos y
  sin cambio postural) o umbral de conf de caja para *bootstrapping* de
  tracks nuevos — ambas arriesgan personas caídas inmóviles si se aplican
  tras la activación; deben limitarse al nacimiento de track.
- **ADL_04 (sentado no reconocido):** ángulos por lado lo explican sin
  residuo: rodilla 149–176° en la pierna extendida (fuera de SITTING
  65–135° y de STANDING ≥150°) y 96–123° en la flexionada (SITTING), con
  caderas 72–171° asimétricas → lados en conflicto → UNKNOWN en 43/87
  frames raw pese a keypoints excelentes (conf 0,97, frac fiables 0,94).
  No hay regla de «sentado en cama»: el clasificador solo conoce ángulos
  articulares. Corrección candidata: evidencia de sentado independiente
  de la rodilla (altura de cadera respecto a rodilla/tobillo) como señal
  opt-in medida, o resolución de conflicto ponderada por calidad de lado
  — ambas exigen medición de regresión antes de tocar umbrales.
- **ADL_01 (voluntario → confirmado en los 4 perfiles):** activación
  `single_vertical_cue` a 1,62 s con descent_ratio 0,014 (manda la
  velocidad de hombro); el ratio recumbent no interviene. Exigir cue de
  postura solo recorta 1 TP/1 FP en agregado y no lo apaga. El discriminante
  que falta es de **transición** (descenso controlado a superficie blanda
  conocida), no de umbral.
- **Puntos ciegos del binario por evento:** 66/670 eventos con >1 track
  confirmante, 41 con track confirmante de conf mediana <0,4 y hasta 17
  confirmaciones en un evento. La predicción por vídeo oculta duplicidad y
  confirma-sobre-el-track-equivocado; cualquier mejora debe evaluarse
  también por track (episodios, tiempo hasta la primera confirmación del
  track correcto), no solo TP/FP por evento.
- **Divergencia vivo↔replay en frontera:** ADL_04 con equilibrado es TN en
  replay/cacheado15 y FP en vivo (confirmación a 1,5 s en inferencia):
  distinto muestreo batch-1 en vivo frente a la rejilla offline basta para
  girar casos borde. La equivalencia verificada cubre la caché derivada,
  no la pasada live.

### Correcciones verificadas en vivo (metodología nueva)

Desde L34 la prueba final de cada corrección es el visor ordinario con
inferencia real (best.pt, imgsz1280, conf0,10, 15 FPS; `/estado` expone
perfil/pesos/imgsz/conf/dispositivo en vivo). La caché queda para medir
regresiones reproducibles.

- **Fantasma (supresión de estáticos):** en vivo, la silla de Fall_07 queda
  suprimida y nunca confirma; la persona confirma igual. Replay sin cambio
  (363/47).
- **Sentado (L34):** desempate opt-in `sitting_wins_side_conflict` (SITTING
  gana a STANDING, nunca a LYING). Ampliar la rodilla sentado a 170° se
  midió y se rechazó (460 LYING→UNKNOWN nuevos). ADL_04: SITTING 1→32/87
  detecciones en caché; en vivo se reconoce sentada y no confirma. Coste
  en replay: +1 FP (`le2i__Home_02_video_48`). Limitación abierta: el
  CANDIDATE de la transición permanece visible unos segundos estando
  sentada, sin confirmar.
- **Transiciones voluntarias (L35):** ADL_01 activaba por un descenso de
  0,014 frente a un umbral del visor de 0,01 (el default del código es
  0,18). Subir `min_descent_ratio` a 0,05 elimina 7 FP —ADL_01/02/03,
  B_N_121, S_N_117, urfall adl-22/23— a costa de 1 TP (B_D_0014). En vivo,
  ADL_01 ya no genera ni CANDIDATE; Fall_07 sigue confirmando.
- **Perfil acumulativo experimental:**
  `h6_equilibrado_estatico_sentado_d005` (TP362/FP40/FN31 en replay @15,
  frente a 363/47 del equilibrado). Opt-in; ningún default cambió.
  Accesible en los BAT con `--perfil
  h6_equilibrado_estatico_sentado_d005` (el `%*` final manda sobre el
  default de doble-click `h6_equilibrado`).

## Artefactos y reproducibilidad

Namespace `experiments/h6_alta_frecuencia/` (scripts, cachés derivadas
`cache_corregida/e2ac23d3…` y `cache15/f2d423dc…`, `salidas/*.json`,
capturas Playwright), ledger `odd/tasks/h6-alta-frecuencia.md` (L1–L30),
backups verificables en `fall-monitor-backups/` (pre-H6-reglas, pre-F1,
pre-cableado WIP, pre-cacheado15, pre-fps15-visor, pre-ui-estado).
Comandos clave: `make_perfiles_h6.py`, `extraer_maestra_h6.py`,
`derivar_cache_corregida.py`, `replay_h6.py`, `metricas_h6.py`,
`secuencias_h6.py` + `gru_h6.py`, `bench_batch1_h6.py`,
suite `python -m unittest discover -s tests` (PYTHONPATH=src;scripts).
