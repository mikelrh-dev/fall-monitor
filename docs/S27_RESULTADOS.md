# S27 — Resultados: mejoras estructurales experimentales (sin commits, sin promoción)

Estado: implementación y evaluación completas sobre la caché definitiva de train
(`e66d211f…a1213`, 670 eventos, solo lectura). Referencias: BASE TP341/FP58/FN52/TN201
y C2 TP352/FP47/FN41/TN212 (mixed 18 excluidos de la confusión). Toda configuración
nueva vive tras flags **desactivados por defecto**; el visor sigue en C2 y los
defaults de producción, intactos. Commit único previo de cierre S26:
`31993beb53f8a3713c5d458b4125691545604f48`. Este cierre S27 se commitea en un
único commit autorizado por el usuario (código experimental, configuración
candidata, tests y documentación; las salidas `salidas/` se regeneran con los
scripts, siguiendo el precedente de S25/S26 de no versionarlas). El hash queda
registrado en el logbook maestro al abrir S28.

**Veredicto global:** ninguna de las 31 configuraciones evaluadas supera la puerta
S25 completa (G1 y G2: FP ≤ 60, ganancia neta ≥ 8 TP discordantes e IC95% del Δrecall
> 0). Por tanto **no hay mejora validada que recomendar para producción**. Sí hay
una candidata experimental equilibrada (c8, abajo) que mejora F1/F2 y el intercambio
TP/FP frente a C2 sin perder ningún TP, y que falla la puerta solo por la pata de
neto (5 < 8). Queda conservada como variante experimental en
`configs/candidata_s27_c8_experimental.json`, sin promover.

## F0/F1 — S-A: instrumentación de tracks ausentes

Snapshot de solo lectura (`candidate_trace_snapshot`, delega en `_candidate_trace`
sin llamar a `observe_missing`), capturado en el motor **antes** de borrar el
contexto al expirar y antes de `observe_missing` para tracks vivos ausentes;
transporte acotado por frame (`ShadowRuleUpdate.absent_candidates`, vive solo en
el update devuelto: memoria O(tracks) por frame, sin acumulación) y filas
`absent_track` en el glue. Evidencia: RED→GREEN con 5 tests nuevos; replay por
evento HEAD-vs-nuevo con **0 diffs en BASE y C2** y matrices S26 exactas; el
ancla C2 de los replays S27 reproduce 352/47/41/212 con todo el código S27 encima
(flags off), lo que fija la equivalencia también a escala de replay.

## F2 — S-C: 12 microexperimentos de activación

Rejilla 3×2×2 sobre `fall.recumbent_min_descent_ratio × min_descent_ratio ×
min_shoulder_speed_ratio_per_s`, resto en C2 (`salidas/microactivacion_s27.json`).
Ningún punto pasa G1/G2. Frontera útil: `rec0.05_min0.005_sh0.2` (TP359/FP66,
+7/−0 TP, +19 FP; el más cercano a la puerta: IC>0 en ambas, falla por FP 66>60 y
neto 7<8) y `rec0.1_min0.005_sh0.5` (TP351/FP45, mejor F1 de la rejilla .8897).
No se tocó la lógica de activación.

## F3 — S-E: solapamiento y confirmación condicionada

Medición previa (tabular, `salidas/solapamiento_s27.json`): las celdas
fuente × erguido previo × racha tienen precisión ≈0,5 en TP y FP (sin
separabilidad por exposición) y la cota optimista de FP eliminables extendiendo
la confirmación es 0: los FP confirman con racha breve pero su LYING persiste.
El flag implementado (`conditional_confirmation_*`, extra capturado en activación
desde la fuente y la presencia de erguido previo en `_samples`) lo confirma por
replay: +125 ms recorta 2 FP a costa de 3 TP (R1 = R3 en efecto); +250 ms pierde
7 TP y recorta 3 FP. **S-E solo: no aporta**; en combinaciones tampoco compensa
(c4/c5 pierden TP sin domar los FP de la geometría).

## F4 — S-B: confirmación por secuencia de transición

Acumulación causal O(1) (count/first/last) de muestras LYING raw dentro de la
ventana del candidato; la muestra de activación cuenta pero nunca confirma sola;
las ausencias no suman; los resets por tolerancia no borran la acumulación y la
expiración sí. Resultados: solo rinde la variante sin span temporal
(`sb_s2_span0`: TP353/FP48, +1/−0 TP, +1 FP). Con span ≥125 ms **pierde** TPs
(confirmación tardía fuera del evento) y queda dominada. No confirma por pérdida
de detección en ningún caso (pineado por tests).

## F5 — Geometría: diagnóstico y variantes

Diagnóstico de márgenes (74 eventos por el motor real, 0 discrepancias con S26):
los 15 A se descomponen en A1 tronco 3 (déficit mediano 2,88°), A2 aspecto 5
(−0,061), A3 ambos 2, A4 sin coincidencia 2, conflicto de lados 3 y **A5 ausencia
de features 0**. Los 6 B tienen rachas raw LYING de exactamente 1 frame sin
huecos: **histéresis refutada y no implementada**. Variantes implementadas tras
flags (mismos nombres en settings y `FallDetector`):

- Puntuación continua (`lying_score_*`, márgenes relativos compensatorios con
  suelo): f15 → TP359/FP65 (+8/−1, +18 FP); f30 → TP362/FP73 (+11/−1, +26 FP).
  Recall .9135/.9211, F2 .8993/.9018. Gana los A previstos pagando FP.
- Lado fiable como desempate (`lying_wins_side_conflict`, el lado LYING gana el
  conflicto si su margen de tronco ≥ umbral): m0 → TP356/FP52 (+4/−0, +5 FP);
  m02 dominada por m0.

## F6 — Combinaciones, Pareto y guardas

Combinaciones acotadas de mecanismos complementarios (`salidas/combinaciones_s27.json`):

| config | TP/FP/FN/TN | P | R | F1 | F2 | Δ vs C2 (+TP/−TP/+FP) | puerta |
|---|---|---|---|---|---|---|---|
| c8 conflicto+secuencia | 357/52/36/207 | .8729 | .9084 | .8903 | .9011 | +5/−0/+5 | falla solo neto (5<8) |
| c1 score30+conflicto | 364/83/29/176 | .8143 | .9262 | .8667 | .9014 | +13/−1/+36 | FP 83>60 |
| c3 score30+conflicto+sec | 366/85/27/174 | .8115 | .9313 | .8673 | .9046 | +14/−0/+38 | FP>60 |
| c6 score30+S-C rec005 | 369/95/24/164 | .7953 | .9389 | .8611 | .9062 | +18/−1/+48 | FP>60 |
| c7 score15+S-C rec01 | 357/66/36/193 | .8440 | .9084 | .8750 | .8947 | +7/−2/+21 | dominada |

Frontera de Pareto unificada (31 configs, recall/precisión): extremos de recall
c6/c3/c1/c5 (FP 81–95), zona media geo_score_f15 (FP65) y micro rec005 (FP64),
**c8 (FP52)** y sb_s2_span0 (FP48) junto a C2 (FP47), y rama de precisión
rec01 (FP45) → rec02 (FP36–40). c8 domina a geo_conflicto_m0 solo (mismo FP, +1 TP).

**Permanencia:** ancla, candidata c8 y combo extremo c1 reproducen exactamente
**194/217** alertas en el conjunto fijo y **43** falsas (maquinaria O6 reutilizada
verbatim; ajuste 7 cumplido). **Latencia/memoria:** duraciones de replay por
configuración sin cambio apreciable (medias 5,3–5,5 s por config en pool de 4;
replay completo secuencial 13,7–15,0 s); flags O(1) por frame, S-A sin
acumulación. **Causalidad:** tests específicos en S-B/S-E; ningún flag usa
muestras futuras ni inventadas.

Suite completa fresca (padre): **569 tests OK** (466 de S26 + 103 nuevos).

## Candidata experimental recomendada: c8 (sin promover)

Conflicto de lados a favor de LYING (margen 0) + confirmación por secuencia
(≥2 muestras LYING raw, span 0), todo lo demás en C2. Incremental **vs C2**:
+5 TP recuperados (`S_M_02`, `S_M_08`, `Subject_3_Fall_15`,
`Coffee_room_01_video_15`, `chute10_cam8`), 0 perdidos, +5 FP nuevos
(`B_N_119`, `B_D_0009`, `B_D_0015`, `adl-02`, `adl-38`). Vs BASE: +16 TP, −6 FP.
Por dataset vs C2: FallVision +2 TP/+3 FP, GMDCSA24 +1/0, le2i +1/0, mcfd +1/0,
urfall 0/+2 FP. Falla la puerta S25 solo por neto 5<8 (FP 52≤60 e IC95 Δrecall
>0 en G1 y G2). Para promoverla haría falta tu autorización expresa y, antes,
evidencia fuera de este train in-sample (la validación agrupada no valida el
YOLO entrenado con estos eventos).

## Limitaciones

- Todo el S27 se midió sobre la caché de un YOLO entrenado con este mismo train:
  los Δ son comparaciones de lógica de reglas in-sample, no rendimiento de campo.
- Las puertas G1/G2 aquí son el componente detector de S25 sin selección anidada;
  bootstrap con una sola semilla; la guarda de permanencia sí se ejecutó completa.
- Webcam física y cámara IP no ejercitadas con hardware real (misma factoría que
  en S26, verificado a nivel de tests con fakes).
- Los eventos A3 con déficit de tronco extremo (p. ej. −53% relativo) no son
  alcanzables ni con la puntuación continua con suelo −0,30: quedan declarados
  no recuperados por geometría en esta ronda.
- S-E queda implementado como flag pero sin utilidad demostrada: conservarlo
  apagado es la recomendación; eliminarlo del código sería una decisión separada.

## Verificación independiente

Verificador read-only (sin edición de archivos del repo): **7/7 probes
CONFIRMED** — recomputación propia de confusiones (ancla, c8, geo_score_f30,
spot-check S-C 359/66/34/193), listas incrementales c8−C2 byte-idénticas a los
payloads, permanencia 194/217 y 43 falsas internamente consistentes en las tres
corridas, defaults off y visor byte-idéntico a HEAD (sin promoción), hash del
checkpoint intacto, suite fresca propia **569 tests OK**, y auditoría de puerta:
ninguna configuración de los tres payloads tiene `pasa_ambos`; c8 falla solo la
pata de neto. Única nota abierta del verificador: la pata BASE de S5 no era
recomputable desde los payloads S27; el padre la cerró después contra el vector
BASE congelado de S25 (`predicciones_por_config_s24.json`, overlay `{}`):
BASE recomputado 341/58/52/201/18 y c8 vs BASE = +18 recuperados, −2 perdidos
(`Coffee_room_01_video_14/_8`, ya perdidos en C2), 13 FP nuevos, 19 FP retirados.
