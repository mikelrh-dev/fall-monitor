# Optimización del motor de reglas con el definitivo — Informe final (S25, fases O1–O7)

Objetivo: alcanzar el techo práctico del motor de reglas con el YOLO26n especializado definitivo
(`models/best.pt`, caché `e66d211f…`) **antes** de incorporar clasificadores temporales.
Todo el trabajo es experimental (fuera de `src/`), solo sobre train, sin cambiar defaults ni
configuraciones activas, sin commits nuevos en esta fase (el checkpoint previo es `27bf8c2`) y sin
cambiar de checkpoint. Baseline congelada de referencia en todo el documento (train in-sample
para ambos modelos especializados): detector
TP341/FP58/FN52/TN201 (P0,8546/R0,8677) y permanencia bilateral 194/217 sobre el conjunto fijo,
43 falsas. Suite completa fresca al cierre: **415 tests OK**.

## O1 · Infraestructura caché→tracks (`experiments/s25_motor/trazar_cache_tracks.py`)

Glue reutilizable que pasa cada evento de la caché por un motor recién creado con la config del
visor (`crear_motor_prueba`) y registra, por frame, una fila explícita (incluso sin detecciones:
`tracks_empty`, `empty_reason`) y, por track presente, bbox/confianza/keypoints verbatim,
posturas raw y estabilizadas con motivos, estado de caída, geometría verbatim de
`raw_posture.features` y derivados etiquetados `glue_` (dt/edad del track, transición de candidato
inferida). Sin asociaciones inventadas ni interpolación: un track ausente no produce fila, y tras
una expiración real (>750 ms) nace un track nuevo sin `glue_dt`. Trampa evitada por diseño: el
overlay parte de `visor_prueba.json` (las variantes del evaluador parten de defaults del dataclass
y NO heredan el visor). Cegueras documentadas: onset/elapsed del candidato, `_lying_since_ns` y
los cuatro ratios de movimiento internos no son observables sin tocar `src/`; también se registra
ahora el criterio primario (`fall_primario_*`/`predicted_fall_primario`), porque el criterio
any-track puede divergir de él por enmascaramiento de un track confirmado mayor (divergencia de
frame probada en 4 eventos; a nivel de evento, 670/670 en la caché definitiva; censo del verificador O1, logbook L76). Verificado 5/5
con censo completo de equivalencia.

## O2 · Diagnóstico causal (52 FN / 58 FP + controles)

Replay con el glue sobre 192 eventos seleccionados (verificado 6/6: replay propio 192/192 contra
el informe). Causas primarias FN: **A nunca-LYING-raw 14, B LYING sin estabilizar 12,
C estabilizado sin candidato 14, D candidato sin confirmar al final 6, E candidato
caducado/limpiado 6** (flag de fragmentación en 14). FP: activación recumbente-inferida 19/58
(también 16/42 en TP control: no específica) y racha estabilizada de 1 frame al confirmar en
40/58. Los 13 empeorados frente al provisional son 3B/4C/4D/2E; en tres de ellos
(`B_N_190`, `C_N_104`, `B_M_12`) los runs raw/estabilizados son idénticos entre modelos y lo que
cambia es el **onset del candidato** (en el definitivo llega en el último frame, sin muestra
confirmante): los cues internos de movimiento que deciden la activación no son observables en
las trazas, así que esa atribución es hipótesis acotada, no causa demostrada. Revisión visual
del padre: caída al final del clip en `B_N_190`, esqueleto cruzado en `B_D_0015`, cero
detecciones sobre la persona ya tumbada en el plano lejano de `chute01_cam4`. **Confirmación
<62,5 ms:** sin efecto posible a 8 FPS (0/15.683 intervalos <62,5 ms; el detector solo confirma
en una muestra LYING posterior con `dt >= lying_confirmation_ns`).

## O3 · Fantasmas (sin filtros)

Con n=3 tracks fantasma conocidos no hay rasgo único separador frente a ambos controles
(23 primarios caídos-quietos y 77 secundarios multi). El combo exacto del JSON (fracción
estática ≥0,71 ∧ STANDING ≥0,857 ∧ camino previo ≤18,2 px) retiene a los 3 fantasmas y a 0/23
primarios, pero deja 3 secundarios sin etiquetar dentro. (Rangos descriptivos de los 3 tracks:
centro ≤13 px, h_rel ≤0,088, STANDING 0,86–0,96, nunca confirmantes, det_conf 0,32–0,44 —sin
cota de tamaño en la definición del combo—.)
Los caídos reales se separan por movimiento previo, no por la quietud. Sin implementar nada.

## O4 · Barrido progresivo sobre la caché definitiva (104 configuraciones únicas; coste en la sección Costes)

Sensibilidad (70) → interacciones (18) → refinamiento (16 nuevas). Frontera unión completa
verificada (verificaciones independientes A/B/C 6/6 en cada etapa, logbook L72–L79):
FP36/TP339/R0,8626 (`asp0.8+kp0.05`) → FP39/TP341/R0,8677 (`asp0.8+win100M`) →
FP42/TP345/R0,8779 (`trunk30+asp0.8`) → FP43/TP348/R0,8855 (`trunk25+asp0.8+kp0.05`) →
FP45/TP349/R0,8880 (`trunk25+asp0.8`) → FP47/TP352/R0,8957 (`trunk25+asp0.8+win100M`) →
FP50/TP353/R0,8982 (`trunk20+asp0.8`) → FP60/TP357/R0,9084 (`trunk20+asp0.7`) →
FP67/TP359/R0,9135 (`trunk25+asp0.6+win100M`) → FP73/TP363/R0,9237 (`trunk20+asp0.6`) →
FP81/TP365/R0,9288 (`trunk20`). Presupuestos: **FP≤30 inalcanzable** (mínimo FP36);
FP≤45 `trunk25+aspect0.8` (TP349/FP45); FP≤60 `trunk20+aspect0.7` (TP357/FP60);
FP≤75 `trunk20+aspect0.6` (TP363/FP73). Palanca dominante: bajar `lying_trunk_min_deg`;
palanca de FP: subir `lying_bbox_aspect_min`; `min_motion_window_ns=100M` suma TP con poco FP.
Registradas **todas** las configuraciones en `salidas/barrido_*_s24.{json,csv}` y las
predicciones por evento en `predicciones_por_config_s24.json` (104×670, métricas asertadas).

## O5 · Validación agrupada (selección solo intra-fold)

Colapso a 77 representantes por vector de predicciones (21 comparten el vector baseline).
Protocolo fijado en S25: StratifiedGroupKFold(5, seed 20261211), presupuesto FP rate-matched
intra-fold, pooled-OOF y bootstrap por grupos (2000). Verificado 8/8 por recomputación tabular.

- **G1 (39 grupos header):** pooled-OOF TP354/FP56/R0,9008 frente a baseline TP341/FP58/R0,8677;
  discordantes +16/−3 (neto **+13**), ΔFP −2; IC95% Δrecall **[+0,0044, +0,0638]** → puerta
  detector **PASS marginal** (margen FP de 4, una sola semilla).
- **G2 (actor FallVision estricto, 32 clusters):** pooled TP352/**FP65**, neto +11,
  IC **[0,0, +0,0525]** → puerta **FAIL** determinista por FP (el componente IC es sensible al
  stream RNG: punto de masa en 0). Descomposición del neto G1: FallVision +13, GMDCSA24 +2,
  le2i −2 — toda la ganancia viene del dataset cuyas parejas f/nf G1 mezcla y G2 no.
- Contraste in-sample: mejor FP≤60 `trunk20+asp0.7` R0,9084 (brecha OOF pequeña: +0,0076/+4 FP).
- El pooled-OOF **no es una configuración**: mezcla 4 selecciones de fold. Ninguna candidata
  prospectiva hereda TP354/FP56.

## O6 · Permanencia (guarda invariante por construcción)

Conjuntos fijos recomputados (217 IDs, hash verificado). BASE reproduce 194/217 y 43 falsas.
Las cinco configuraciones (BASE + 4 candidatas) dan **el mismo conjunto de 194 alertas** y las
mismas 43 falsas: la permanencia re-deriva FLOOR desde detecciones crudas con su propio
evaluador y no consume la postura del detector; estos overlays de postura no tocan el tracking
(la asociación es solo IoU/centro; otra configuración —p. ej. el umbral de confianza de keypoints—
sí alcanzaría al constructor del tracker).
La guarda (≥192; la lectura ≥191 frente a la referencia provisional de 193 no cambia ningún
veredicto: ningún valor vale 191) certifica no-interferencia, no discrimina candidatas ni valida sus umbrales
dentro de la permanencia. Rejilla bilateral aislada (bajo BASE): 30° gana +3 fijas con +8 falsas
(51); 35°/0,8 y 40°/* caen bajo la guarda. Sin acreditación de huecos (verificado en código).
Las falsas siguen dominadas por cama intencional (28/43): la palanca estructural es la
superficie/zonas, no el umbral.

## Candidatas prospectivas (ninguna declarada ganadora)

Las cuatro son las selecciones distintas de los folds G1 (C1 en F0/F3, C2 en F1, C3 en F2 y C4 en
F4, donde C4 es también la mejor in-sample a FP≤60); el orden de filas no es un ranking.

| Config | Detector in-sample (train completo) | Permanencia fija | Notas |
|---|---|---|---|
| BASE `{}` | TP341/FP58 R0,8677 | 194/217, FA43 | Referencia congelada |
| C2 trunk25+asp0,8+win100M | TP352/FP47 R0,8957 | 194/217, FA43 | Igual TP que el provisional (`best_old` con reglas BASE) con −13 FP in-sample |
| C4 trunk20+asp0,7 | TP357/FP60 R0,9084 | 194/217, FA43 | Mejor in-sample a FP≤60 (exactamente en el límite: margen FP cero); seleccionada en F4 (G1) |
| C3 trunk20+asp0,6 | TP363/FP73 R0,9237 | 194/217, FA43 | Máximo recall a FP≤75 (supera el presupuesto FP≤60 de la puerta O5) |
| C1 trunk20+asp0,8 | TP353/FP50 R0,8982 | 194/217, FA43 | Seleccionada en F0/F3 (G1) |

Todas empatan en permanencia por construcción (O6); la elección entre ellas es de detector y
de riesgo de generalización: la evidencia agrupada es G1-marginal y G2-negativa, con la ganancia
concentrada en FallVision. Por eso **no se adopta ninguna** sin tu autorización.

## Propuestas estructurales (justificadas, no implementadas)
1. **Instrumentar el candidato en el motor (cambio de `src/`, autorización separada):** exponer
   onset/cues de movimiento en las salidas del motor para cerrar la causa de los flips de runs
   idénticos (hoy no observable ni desde el glue).
2. **Confirmación por secuencia de transición:** solo tendría sentido tras (1) y con la evidencia
   P2; es lógica nueva en `evento_caida.py`, no recalibración.
3. **Superficie/zonas:** polígonos por cámara + evidencia de contacto (diseño ya documentado);
   es la palanca de las 28 falsas de cama.
4. **Fantasmas:** etiquetar secundarios a escala antes de cualquier supresión; hoy n=3.
5. **Clasificadores temporales:** el glue O1 ya da tracks; aun así quedan tras el techo de reglas
   y exigen splits por grupo/actor y el mismo presupuesto experimental que el barrido. Ojo: las
   trazas derivan de un YOLO entrenado con este train y las etiquetas son por evento, así que los
   splits por grupo tampoco eliminan el optimismo *in-sample* a nivel de features.

## Costes registrados
Cachés: spans primer→último evento 22,8 min (definitiva), 28,8 (n-original), 32,8 (provisional,
solo proxy por mtimes). Barridos: A 129,5 s + B 25,1 s + C 29,4 s + predicciones 232,6 s
(total 416,5 s), todo CPU 4 workers. O6: 34,9 s. Latencia batch-1 GPU: 17–20 ms en los tres Nano (Fase 5).

## Decisión pendiente (menú para tu autorización)

Ninguna de estas opciones está ejecutada. Requieren tu elección expresa antes de tocar `src/`,
la config del visor o el checkpoint:

- **A. Mantener BASE y parar aquí:** el definitivo se queda con la configuración actual del visor.
- **B. Adoptar una candidata en la config del visor (sin nombre decidido aún):** exige elegir una
  (C1–C4) sabiendo que la evidencia agrupada es G1-marginal/G2-negativa y que el pooled-OOF no
  es ninguna de ellas. El cambio sería solo de config experimental del visor, no de producción.
- **C. Volver a `best_old` como pesos de trabajo:** es el mejor detector en train con reglas BASE
  (TP352/FP60), a costa de renunciar al definitivo entrenado al final.
- **D. Autorizar la propuesta (1) instrumentación del candidato en el motor** (cambio de `src/`
  acotado a exponer onset/cues en las salidas, sin cambiar decisiones todavía).
- **E. Reentrenar/ajustar la receta del definitivo:** fuera de alcance en esta fase; requeriría
  su propio plan y autorización de entrenamiento.
- **F. Experimento Small opcional:** identidad/comando ya documentados en la Fase 5; no prioridad.

## Limitaciones
Train *in-sample* para ambos especializados (la validación por grupos valida la selección de
reglas, no el rendimiento del YOLO ni de campo); una sola semilla de splitter; G2 con token de
actor inferido del patrón de IDs; 18 `mixed` fuera de folds/métricas; persistencia demo de 3 s
(no el contrato de 120 s); cámara física no ejercitada; Small original diferido sin generar
(identidad/comando en el informe de Fase 5). Sin cambios en `src/`, configs activas ni defaults.
