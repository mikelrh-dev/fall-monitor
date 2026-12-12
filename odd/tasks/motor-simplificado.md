# Motor simplificado — línea experimental

Objetivo: alternativa experimental al motor acumulativo congelado
(`motor-acumulativo-v1`, commit `26c851f5…` + baseline `d4b76d0…`),
priorizando funcionamiento real, simplicidad y generalización sobre el
F1 agregado. Rama `feature/motor-simplificado` (worktree
`fall-monitor-simplificado`, desde el tag). Referencia común:
best.pt `62bb56ea…855d`, imgsz1280, conf0,10, 15 FPS. Aceptación
funcional solo en la web ordinaria con inferencia real + Playwright;
caché solo regresión secundaria. Sin push sin autorización.

## Specs

- S1: Una postura temporal gobernante por track (la que entra al
  episodio); la estabilizada no puede ser solo decorativa (C-01/C-06).
- S2: UNKNOWN/ausencia pausa el crédito; nunca confirma ni acredita
  recuperación; superado el gap único, el episodio se cierra (C-02/C-05).
- S3: LYING es estado, no evento: CONFIRMED exige transición con
  movimiento o vía recumbente, siempre con `CandidateTrace` (I3/I4).
- S4: Cambio de ID no implica nuevo episodio; sin cooldown global ni
  fusión de personas distintas (I5; dedup espacial ya presente).
- S5: Una definición de suelo para permanencia (misma observación
  corporal) y un aviso máximo por episodio con origen declarado (C-04).
- S6: Superficie solo como metadato en traza, jamás veto (C-12/I8).
- S7: ~15 parámetros operativos en el perfil simplificado; cada
  mecanismo retirado exige ablación sin daño injustificado.
- S8: Comparar estricto-original / acumulativo congelado / simplificado
  en idénticas condiciones en la web de 40 vídeos (incl. Office_23,
  chute03/06/07, ADL_01/04, Fall_07) más los 4 RED cotidianos.

## F1 — Inventario (motor congelado, contrastado con la auditoría)

Volumen: `reglas/` 17 ficheros; `motor_sombra.py` 584 líneas;
`evento_caida.py` 769; 75 campos tipados (Posture 20, Tracking 24,
Stabilization 2, Fall 25, Shadow 4). La auditoría (snapshot `48f3430`+WIP)
contaba 73: +2 de la compuerta C6 implementada después.

| Mecanismo | Estado en el acumulativo dedup | Disposición simplificado |
|---|---|---|
| Clasificador RAW bilateral + abstención | Activo (núcleo) | Conservar |
| Score márgenes / lying_wins / bent / gate / transición / condicional | OFF (código opt-in) | Fuera del perfil; retirar tras ablación S1 |
| Estabilización 125 ms | Activa pero decorativa para la caída (C-01) | S1: gobernar el detector |
| Multi-track min_hits=2 | Activo | Conservar (identidad) |
| Supresión estáticos | Activo (verificado vivo Fall_07; riesgo C-07 acotado a nacimiento+conf baja) | Mantener solo si S1 no lo degrada; ablacionar caída-inmóvil |
| Agrupación duplicadas | Activo | Mantener; umbral hardcoded → parámetro (C-10) |
| Dedup espacial/temporal | Activo (nuevo, multi+single) | Sustituir a futuro por continuidad episódica I5 |
| Activación single-cue + recumbente + descent005 | Activo (régimen permisivo C2) | Ablacionar paired vs single en F4 |
| Recuperación 2 s / rearme | Activo | Conservar (evidencia positiva sostenida) |
| Permanencia (`GeometryEvaluator`+`FloorTimer`) | Activa, semántica de suelo distinta (C-04) | S4: unificar sobre la observación gobernante |
| Zonas de superficie | Muerta (0 consumidores) | Fuera de src productivo |
| Doble verdad display (visor_comun CONFIG) | Activa solo-display (C-14) | Alinear o retirar |

Contradicciones vivas (C-01…C-14 de la auditoría): persisten C-01, C-02
(UNKNOWN latcheado), C-03 (diseño), C-04, C-05, C-06, C-08 parcial
(dedup presente pero supresión, no herencia), C-11 parcial, C-12, C-13
(runtime estricto ≠ visor permisivo), C-14. Cerradas por la campaña
previa: la pérdida de identidad ya no duplica si es misma zona/tiempo
(dedup), y la procedencia de perfil está declarada en `/estado`.

## F2 — Diseño por incrementos (cada uno medible y reversible)

- **S1 Alimentar el detector con la postura estabilizada** (single
  truth): flag opt-in `detector_use_stabilized_posture` en tracking;
  `_motion_sample` recibe la estabilizada. Ablación replay secundaria +
  vivo: Office_23 (FP flexión), Fall_07/Fall_03 (controles), chute03
  (prematura), ADL_04 (candidata persistente debería cancelarse con
  recuperación sobre muestra estabilizada erguida). Puerta: sin pérdida
  injustificada de caídas reales (ΔTP explicado por evento).
- **S2 Gap único**: perfil con un solo valor (750 ms) para tracking gap,
  estabilización gap, `max_gap_ns` y tolerancias UNKNOWN/pose.
  Settings-only sobre S1 si S1 se acepta.
- **S3 Perfil simplificado v1**: S1+S2 sobre la base acumulativa sin
  mecanismos rechazados; ~15 knobs operativos documentados.
- **S4 Permanencia unificada + árbitro**: crédito de permanencia sobre
  la misma postura gobernante; un aviso por episodio con origen.
  Diseño primero; implementación tras veredicto S1–S3.
- **S5 Continuidad episódica (I5)**: herencia de detector al renacer un
  track en la misma zona/gap; sustituye a la supresión dedup cuando
  demuestre equivalencia en chute01/03.

## Log

- L1 (goal del usuario): «Desarrollar una alternativa experimental al
  motor acumulativo. Priorizar funcionamiento real, simplicidad y
  generalización sobre F1 agregado… F0 verificar backup/commit/tag/
  pesos/perfil… F6 selector A/B y BAT reversible, auditoría final» y las
  invariantes S1–S8 anteriores (íntegras en la conversación).
- L2 (F0 verificado): remoto `feature/fall-rule-engine` y tag
  `motor-acumulativo-v1` → `d4b76d0…` = local; best.pt
  `62bb56ea…855d`; config dedup `036378db…96b403`; 15 backups previos
  presentes. Worktree `fall-monitor-simplificado` creado desde el tag
  en rama `feature/motor-simplificado`; pesos copiados al worktree
  (hash verificado) sin tocar el motor congelado.
- L3 (lectura): `docs/INFORME_AUDITORIA_COMPLEJIDAD.md` leído íntegro
  (582 líneas) y contrastado: el snapshot auditado no incluía la dedup
  multi-track ni la compuerta; el resto de hallazgos C-01…C-14 sigue
  vigente en el código congelado según el inventario F1.
- L4 (S1 implementado y RECHAZADO con evidencia): flag opt-in
  `detector_use_stabilized_posture` (el detector recibe la estabilizada;
  equivalence por defecto) + tests (38 OK en motor/settings). Nota de
  entorno: los junctions locales `cache15/`, `regresion_36b/` y
  `assets/videos/<dataset>` apuntan al repo principal SOLO para medir/
  verificar; no se commitearán. Replay secundario (evaluacion_s1.py):
  dedup+stabfeed TP361/FP38/episodios493 vs dedup 362/38/477 — peor en
  episodios, Office_23 sigue True en caché. EN VIVO (perfil
  `motor_simplificado_s1`, inferencia real, 8768 del worktree):
  Office_23 SIGUE confirmando (avisos=1; CONFIRMED:LYING 3 muestras —
  la estabilizada también llega a LYING en el pico de flexión),
  Fall_07 confirma (×1), ADL_04 sin confirmar (CANDIDATE:SITTING 4
  muestras en su bucle). Decisión: S1 no se incorpora al perfil
  simplificado (sin beneficio funcional demostrado y +16 episodios en
  replay); el flag queda opt-in y apagado, igual que flexión/compuerta.
  Suite del worktree: 794 tests, solo los 4 RED conocidos. Siguiente:
  S2 (gap único, settings-only) solo si se mide sin daño; si no, S4
  (permanencia unificada) como diseño primero.
- L5 (S2 + núcleo simple combinado: verificado en vivo, perfil ejecutable): S2
  (gap único 750 ms settings-only, TDD test_motor_simplificado_s2
  RED→GREEN, perfil motor_simplificado_s2): replay TP363/FP38/episodios479
  (dedup 362/38/477); en vivo neutral (Fall_07/ADL_04 OK, Office_23 y
  chute03 sin cambio). Por instrucción del usuario se abandona la
  ablación aislada: núcleo nuevo `src/entrega_v2/reglas/motor_simple.py`
  (SimpleRuleEngine: observación/tracking/estabilizador reutilizados;
  máquina NORMAL→CANDIDATE→CONFIRMED propia con activación por búsqueda
  en ventana sobre historial coherente, evidencia LYING acumulada con
  pausa UNKNOWN, recuperación por acuerdo raw+estabilizada sostenido,
  herencia episódica I5 integrada, sin dedup/cooldown global ni flags
  del motor anterior). Integración en visor: selector A/B en
  motor_prueba (`motor_simple_v1`, JSON 45a4391c…→b30d66c4… con
  confirmación 125 ms) + compatibilidad de diagnóstico
  (`_confidence_threshold`, `_thresholds` por settings). Iteraciones por
  evidencia: refs únicas→historial en ventana (TP224→254), evidencia
  raw-estricta→acumulada con pausa (→248), acuerdo de recuperación
  (→253), evidencia raw|estabilizada + 125 ms (→279 TP/FP12 replay
  secundario). Tests: test_motor_simple 4/4 (caída confirma ×1, descenso
  lento no, ya-tumbado no, recuperación sostenida). EN VIVO sin caché
  (8768, inferencia real): Fall_07 ×1 (silla solo CANDIDATE), ADL_01
  cero candidatas, ADL_04 cero candidatas (la persistencia desaparece),
  Office_23 cero avisos en 2 segmentos (captura
  experiments/motor_simplificado/capturas/simple_Office23_flexion.png),
  chute01 ×1 completo, chute03 ×1 (prematura queda en CANDIDATE),
  chute02 ×1, y ×1 en Fall_03/Subject_3_Fall_05/07/B_D_0001/C_N_01/
  C_N_05/S_N_02/URFall_fall-01/Coffee45/Home32; negativos B_N_115/
  C_D_0001 en silencio. Suite worktree: 802 tests, solo 4 RED.
  Decisión: el núcleo simple se acepta como alternativa experimental
  ejecutable (perfil motor_simple_v1); la sensibilidad replay (TP279)
  queda como limitación a investigar por familias en F4/F5, sin
  reintroducir la complejidad anterior. Pendiente: comparación F4
  completa en vivo (resto de los 40), permanencia unificada S4,
  selector/BAT reversible y auditoría final F6. Sin push (no
  autorizado en esta línea).
- L6 (F4 comparativa en vivo + hook S4): Perfil estricto desde defaults de
  código (`motor_estricto`: paired+cues+0,18+500 ms, single-track, kp
  0,5). Recorrido simple completado en los 40 (EDF38/39 solo segmentos
  iniciales). Avisos en vivo (estricto / acumulativo dedup / simple):
  Fall_07 0 FN / 1 / 1 (silla solo CANDIDATE); Fall_03 —/1/1; ADL_01
  —/0/0; ADL_04 0 (UNKNOWN) / 0 con CANDIDATE persistente / 0 sin
  candidatas; Office_23 0 (nunca candidata) / 1 FP / 0; B_D_0001 0 FN /
  1 / 1; C_N_01/05, S_N_02, URFall fall-01/05/12, Coffee_20/45,
  Home_32, Office_12 —/1/1; chute01 —/1/1; chute02 —/1/1; chute03 0
  (seg1) / 2 prematura+real / 1 solo real; chute04 —/1/1; chute05 —/1/0
  FN simple; chute06 —/2/1; chute07 —/2/2; chute08 —/1/0 FN simple;
  negativos (B_N_115, C_D_0001, C_N_04, S_M_01, URFall adl×3, Subject_3
  ADL×2, Home_38, Office_19): 0 en ambos. EDF37 seg1: 1 (dedup) / 1
  (simple); EDF38/39 sin aviso en seg1 (dedup), no muestreados simple.
  El estricto pierde caídas reales en vivo (Fall_07, B_D_0001, chute03):
  no es referencia viable tal cual. El simple iguala al acumulativo en
  casi todo el subconjunto en vivo y lo supera en Office_23, chute03,
  chute06 y ADL_04; pierde chute05 (recumbente-inicial) y chute08
  (familias F5). Permanencia S4 (subagente gentle-ai-explore): hook
  limpio en probar_web.py:1088-1094 mapeando cada track a
  (track_id, stabilized_posture.posture) con timers propios, sin tocar
  GeometryEvaluator hasta decidir sustituirla; crear_permanencia_multi
  no depende del tipo ShadowRuleEngine. Literatura (TinyFish): bending/
  kneeling/sentarse/acostarse son la fuente clásica de falsas alarmas.
  Suite worktree 802, solo 4 RED. Sin push.
- L14 (cierre del diagnóstico + correcciones por familias sobre 774c58e,
  sin tocar la referencia): FASE 1 cerrada en vivo con traza completa
  (trazas_cierre_diag774.jsonl): EDF 5/5 completos (jinhui_v1 6 eventos,
  jinhui_v2 7, songsong_v1 5, songsong_v2 6, zhong_v1 6; ciclos de rearme
  entre tomas: captura a 28 s de jinhui_v1 muestra a la persona tumbada en
  el colchón del suelo a mitad de ciclo — son caídas repetidas del actor,
  no duplicados del motor); chute22_cam3 completo con 2 eventos (24,6 s
  trk5 y 34,13 s trk9, rearme 0: fragmentación tardía con herencia fallida);
  Office_video_8 ×2 vueltas completas con 0 eventos (204 obs idénticas:
  FN sistemático). Matriz dev56 cerrada: fall 35/36 con evento (único FN
  Office_8), not_fallen 18/20 (FP: B_N_121 y ADL_06, ya conocidos).
  Causa exacta Office_8: candidata activada 4 veces (8,48/9,20/10,00/10,80)
  cancelada por recuperacion_observada ×3 y por pose_no_fiable a 12,48
  durante un hueco UNKNOWN (cruda LYING desde 12,20; último erguido crudo
  10,96); el acuerdo LYING raw+estabilizada sostenido desde 12,68 (77 obs)
  llega ya en NORMAL y no reactiva (ventana de movimiento 1,2 s expirada y
  recumbente sin descenso de cadera). La permanencia geométrica sí avisó a
  15,48 s en ambas vueltas: dos verdades de postura en el visor.
  Agente secundario: sus 14 episodios duplicada/fragmentada se midieron en
  18a47ec; en replay sobre 774c58e se reproducen como eventos que confirman
  (B_M_109/B_M_118/chute15 con 2 tracks), pero los track_ids de su tabla no
  se extrapolan; B_N_121 da 0 en replay y FP en vivo (divergencia de fase).
  FASE 2, correcciones adoptadas (solo worktree, sin commit ni push):
  (1) UNKNOWN pausa la candidata: eliminado el reset pose_no_fiable por gap
  en la rama UNKNOWN (caduca solo por candidate_timeout 4 s), coherente con
  el invariante documentado del motor. TDD: test nuevo RED→GREEN
  (test_candidata_sobrevive_hueco_unknown_y_confirma_al_volver_lying).
  Replay cache15: TP 356→359, FP 36→39, FN 37→34 (+3 TP: Office_8/15,
  chute10_cam8; +3 FP: urfall adl-22/23/38; 0 TP perdidos; la evidencia de
  activación de ambos grupos es indistinguible: onset 2,0–3,1 s, desc ~0,05).
  Vivo (trazas_verif_fix.jsonl): Office_8 1 evento/vuelta ×2; controles
  Office_13 TP, Office_21 TN, ADL_04 TN, Fall_07 TP, B_M_06 TP 1/vuelta;
  adl-23 confirma en vivo (2/vuelta, coste documentado del fix).
  (2) Agrupamiento de duplicadas intermedio solo en el perfil simple
  (iou_min 0,25 / kp_dist 0,20 / min_common 6; antes defaults
  0,30/0,15/8): replay vs fix1 TP igual, FP −1, episodios −7 (duplicados
  B_M_109/B_N_177/B_M_103/C_N_116 y B_N_130 pasan de 2 a 1). La variante
  loose1 (0,20/0,30/4) se descartó: perdía 2 TP (B_D_0006, B_N_194).
  Rechazadas con evidencia (replay/sondas, no adoptadas): min_hits 8 (no
  mata los prematuros de entrada chute02/06 y pierde B_D_0008);
  lying_confirmation 250/500 ms (500 ms sí mata chute02/07 prematuros pero
  pierde el TP frágil B_M_06; 250 ms también lo pierde); puerta por ángulo
  de tronco (medianas TP en confirmación 3,5–26° solapan a los FP 17–27°:
  vistas cenitales EDF/MCFD); umbral recumbente (FP 0,31–0,43 solapa TP
  0,30–0,35, búsqueda inversa por el primer ref que cruza el umbral);
  tocar desc/vel de activación (TP: desc mediana 0,05 y vel <0,35 en 17/32).
  Familias sin solución generalizable con la evidencia actual (motor
  intacto ahí, documentado): F1 acostarse/sentarse voluntario y recumbente
  en cama (ADL_06, B_N_121 persisten FP en vivo); F2 prematuros de entrada
  y flicker MCFD (chute02 entrada 0,67 s, chute06 entrada, chute07 flicker
  LYING de 0,2 s a 14,13 s: duplicados ×2 persisten); permanencia S4 sigue
  sin implementar (segundo evaluador geométrico independiente; el puente
  (track, postura estabilizada) de L6 queda diseñado, decisión LYING≠FLOOR
  pendiente). Complejidad: motor_simple.py 697 líneas (neto −2), 3 estados,
  4 temporizadores, sin parámetros nuevos consultados. Suite: 808 tests,
  solo los 4 RED conocidos de regresión_cama. Holdout (24) intacto, sin
  cargar. Verificación independiente (gentle-ai-verify): PASS en los 5
  claims (recomputó replay desde los CSV, RED/GREEN del fix con snapshot
  774c, trazas de cierre y verificación, holdout sin tocar, rama sin
  push). Matices: el FP de replay excluye las 18 filas mixed (con mixed
  como negativas FP sería 54 en mid); las vueltas finales truncadas de
  trazas_verif_fix dan 0 eventos (todas las completas coinciden).
  Test de frontera añadido tras su sonda: hueco UNKNOWN de 5,3 s caduca
  por timeout pese a la pausa (0 eventos). ADVERTENCIA de concurrencia:
  durante la verificación otro proceso (línea del filtro estático del
  segundo agente) escribió en este mismo worktree (filtro_estatico.py,
  motor_simple.py con FiltroEstaticoPistas opt-in, configuracion.py,
  probar_web.py; mtimes 23:22–23:28). Esos cambios NO son de esta
  corrección, no se integraron ni se tocaron aquí; el diff de fix1 sigue
  intacto y el módulo pasa 11/11 con el estado actual. Decidir su
  integración/validación por separado antes de cualquier commit.
- L13 (evaluación dev completa 56/56 con 774c58e + auditoría de etiquetas +
  cuantificación por familias desde trazas): Recorrido dev cerrado:
  fallvision 20/20 (worker gentle-ai-worker en 8769 + lote1 previo),
  GMDCSA 12/12, Le2i 8/8, MCFD 11/11 (segmentos de 24 s en los largos;
  chute02_cam4 y chute18_cam3/chute20_cam7 con 2 avisos en seg1),
  EDF 5/5 en segmento 1. Matriz por traza (fuente de verdad de eventos;
  los conteos agregan vueltas del bucle, los avisos por pasada son la
  métrica comparable): 36 fall → 33 con evento (FN reales: Office_8
  completo; jinhui_view2 y zhong_view1 solo segmento 1 sin aviso —
  pendientes de segmento largo, NO cerrados como FN); 20 not_fallen →
  2 FP (B_N_121 recumbente-en-cama, ADL_06 acostarse voluntario).
  Prematuros <4 s: 20 sesiones, pero la mayoría son caídas al inicio
  del clip por diseño (fallvision/EDF); prematuros de entrada reales:
  chute02_cam4 (0,67 s) y chute06_cam7 (0,4 s) en esta tanda.
  Duplicados por pasada: chute02_cam4 ×2, chute18_cam3 ×2, chute20_cam7
  ×2 (traza), chute03/06/07 de la tanda 40. Rearmes observados en 7
  sesiones (EDF/MCFD largos: recuperación+movimiento posterior).
  Fantasmas estáticos candidatos (bbox casi fijo): 0 en dev.
  Identidad: churn alto en MCFD/EDF (hasta 14 tracks/sesión) absorbido
  en su mayoría por herencia sin avisos extra; el duplicado chute02_cam4
  muestra la vía prematura+real que la herencia no fusiona (distintos
  sitio/tiempo). REPETICIONES: B_N_121 ×2 pasadas = FP estable
  (sistemático); worker: avisos estables en 5/8 repetidos, IDs cambian
  entre pasadas en B_N_116.
  Auditoría de etiquetas (subagente explore + verificación propia):
  el manifiesto train670 es seguro (event_id completos con variante
  f_raw/nf_raw; mismas stems con etiquetas opuestas son eventos
  distintos); la colisión fue solo del dict por stem de mi script de
  selección, ya corregida por variante de ruta (16 etiquetas),
  sin afectar evaluaciones históricas por event_id. Cuantificación:
  stems fallvision con ambas etiquetas existen (p. ej. B_D_0008,
  B_M_06, C_D_0026) — el conteo total de stems en colisión queda como
  limitación menor no cerrada.
  Holdout (24) intacto; solape dev/holdout nulo por evento/recording;
  por sujeto SÍ hay solape (GMDCSA/EDF), anotado. Permanencia: avisos
  separados de caída observados sin duplicar episodio en worker
  (C_D_0026, C_N_108). Sin cambios de motor en esta fase; sin push.
- L12 (evaluación dev 44/56 con código congelado 774c58e; matriz y familias):
  Método: clon limpio en 774c58e (sin los fixes de coherencia sin
  commitear en el worktree) para mi slice y el worker; el primer lote
  fallvision (L11) usó el código de 18a47ecd+recorder (sin cambios de
  decisión). Trazabilidad completa por observación en JSONL (sesiones
  marcadas; el worker verificó 49 sesiones propias sin mezcla).
  Resultados dev por etiqueta corregida (fallvision por variante de ruta
  f_raw/nf_raw: 16 etiquetas del CSV inicial estaban mal por colisión de
  stem — corregidas sin cambiar selección ni split):
  * Caídas confirmadas ×1 (21): lote1 B_D_0021/S_N_107/S_N_03/S_M_03;
    worker B_D_0008/B_N_116/B_M_06/C_N_115/C_D_0026/S_M_07; GMDCSA
    Fall17(S2)/Fall23(S2)/Fall02(S3)/Fall12(S3)/Fall17(S3)/Fall04(S4);
    Le2i Coffee26/Coffee48/Office13; MCFD chute02_cam4 (×2 avisos) y
    chute04_cam6 seg1; EDF jinhui_v1 seg1.
  * Caída omitida: Le2i Office_video_8 (fall, 0 avisos completo).
  * Falsas alarmas (2): B_N_121 cama (recumbente al rodar, lote1) y
    GMDCSA Subject_1 ADL_06 (traza: candidata al sentarse t2,42,
    confirmación t3,09 ya tumbado — acostarse voluntario con descenso).
  * Negativos correctos: 18 (B_M_12, S_M_107, B_M_01, worker nf×6,
    GMDCSA ADL×5, Le2i Home×3+Office21).
  * Permanencia: avisos de permanencia separados observados en worker
    (C_D_0026/C_N_108) sin duplicar el de caída.
  Familias: (F1) acostarse/rodar voluntario en cama con activación
  recumbente o de movimiento (B_N_121, ADL_06); (F2) prematura/duplicada
  MCFD (chute02_cam4 ×2 en esta tanda; chute03/06/07 de la tanda 40);
  (F3) caída omitida con actividad office (Office_8). Sin tocar reglas
  en esta fase. Pendiente: mcfd dev restantes (chute09/16×2/17/18/20/22)
  y edf dev 32-35 (segmentos), recheck B_N_121 con código 774c58e,
  holdout intacto (24) para comprobación final. Solape dev/holdout:
  disjuntos por evento/recording; por sujeto NO (mismos sujetos GMDCSA/
  EDF repartidos) — limitación documentada. Sin push.
- L11 (consolidación 774c58e + expansión 40→120: selección y primer lote):
  Verificado: HEAD 774c58e070e67cf9b968b8aa54e799776498bbff sobre
  18a47ecd (intacto); clon limpio desde la rama reproduce config
  b30d66c4… y 12 tests OK; best.pt 62bb56ea… en worktree. Selección de
  80 vídeos adicionales SOLO desde datos de entrenamiento existentes
  (pose-fall-monitor/data, datasets del train670; etiquetas desde
  manifiesto train670 o directorio Fall/ADL; excluidos los 40 actuales;
  EDF corregido: jianjun ya estaba en los 40): cuotas gmdcsa24 16,
  fallvision 29 (B/C/S), le2i 12, mcfd 16, edf 7; split estratificado
  semilla 20261212 → dev 56 / holdout 24 NO tocados hasta la comprobación
  final. Manifiesto: experiments/motor_simplificado/expansion120/seleccion80.csv;
  vídeos enlazados (hardlinks) en expansion120/videos/. Recorrido dev en
  vivo con traza completa (trazas_dev.jsonl), primer lote prioritario
  (fallvision cama/sofá): B_M_12 TN 0, B_D_0021 TP×1, S_M_107 TN 0,
  S_N_107 aviso×1, S_N_03 TP×1, B_M_01 TN 0 (14 candidatas), S_M_03 TP×1,
  y **B_N_121 FP×1**: track que nace ya LYING en la cama (T2),
  activación recumbente t1,13 y confirmación t1,33 al rodar (hip_y
  +11 px, descenso/torso ≈0,3). Familia candidata: recumbente-sobre-
  cama con movimiento voluntario — a cuantificar contra caídas reales
  recumbentes (B_D) antes de tocar umbrales; no se corrige en esta
  tanda. Resto del recorrido dev (48 vídeos) y holdout quedan para
  tandas siguientes. Sin push.
- L10 (auditoría de coherencia del núcleo, correcciones TDD sin parches
  geométricos): Defectos reproducidos y corregidos: (1) la acumulación
  de evidencia/recuperación acreditaba tramos UNKNOWN/ausencia (dt entre
  frames de evidencia, y los frames sin rasgos ni observados no rompían
  la racha): ahora el dt solo cuenta entre frames CONSECUTIVOS de
  evidencia/acuerdo, tope gap, y la ausencia sin observación rompe la
  racha (principio FloorTimer; tests CoherenciaTemporalTest). (2) La
  postura estabilizada recordada acreditaba evidencia con cruda UNKNOWN:
  la evidencia exige cruda LYING fresca (pausa si no). (3) Caducidad de
  candidata también en la rama UNKNOWN (timeout además de gap).
  (4) Herencia entre personas: guarda de altura comparable (ratio ≥0,5)
  + búsqueda en contextos aún no expirados no observados este frame
  (la herencia anterior solo miraba el cementerio y perdía episodios
  reanudados tras hueco con cambio de ID). Inventario completo en
  docs/MOTOR_SIMPLE_AUDITORIA.md: parámetros efectivos/ignorados/
  heredados (74 en settings; el simple lee ~18 directos + los de
  componentes), complejidad medida (decisión 699 vs 1507 líneas,
  3 estados, 4 temporizadores), permanencia verificada (ausencias
  alimentadas con UNKNOWN a tracks conocidos en cada frame;
  LYING≠FLOOR se mantiene). Replay secundario tras correcciones:
  TP356/FP36/episodios493 (la exigencia de evidencia fresca cuesta
  −7 TP frente a 363/37: coherencia por encima de F1). En vivo:
  Fall_07 ×1, chute05 ×1 (herencia T1→T2), Office_23 sin aviso en esta
  pasada (resultado sensible a fase: confirmó en pasadas previas con la
  misma configuración; familia flexión sigue abierta sin parche
  geométrico). Suite 807, solo 4 RED. Sin detecciones fantasma
  (segundo agente), sin push.
- L9 (F6 cierre: BAT reversible + auditoría final + verificación
  independiente): BAT `lanzadores/probar_web_simple.bat` con default
  `motor_simple_v1` y `%*` final (reversible con `--perfil c2` o el
  acumulativo dedup; test en test_motor_simple). Spot-checks en vivo
  F6 (8768, simple): Fall_07 ×1 completo, ADL_04 0 (3 candidatas),
  Office_23 1 aviso (flexión: limitación conocida L8), chute03 2 avisos
  (prematura+real: limitación conocida). Verificación independiente
  (subagente gentle-ai-verify): PASS en baseline preservado (default c2,
  campos nuevos OFF, regresión 57 tests del tag OK sobre código actual),
  aislamiento del simple, BAT reversible (store last-wins probado), sin
  cachés/junctions/datasets en git, y spot-check 8 tests OK. Context7:
  semántica xyconf por keypoint contrastada con la API de Ultralytics.
  Complejidad del simple frente al acumulativo: una máquina de episodio
  (3 estados) y ~10 knobs propios (resto reutiliza settings de
  observación/tracking), sin score/desempates/compuertas/flags de
  evidencia del motor anterior en su ruta. Pendiente tras F6: F5 abierto
  en flexión Office_23, prematura de borde chute03/chute07, EDF38/39
  segmentos, permanencia unificada S4 (hook mapeado), 4 RED cotidianos,
  y validación independiente/reservada (no autorizada). Trabajo
  commiteado localmente en la rama del worktree; sin push.
- L8 (F5 familias flexión/prematura: análisis, compuertas ensayadas y
  REVERTIDAS; registro completo por observación): Trazabilidad completa
  real: el wrapper de motor_prueba ahora registra CADA observación
  (sesión/reinicios, raw/estabilizada, estado, ángulos cadera/muslo/
  rodilla/tronco, hip_y/hombro_y, bbox, hits) sin alterar decisiones.
  Análisis de familias en caché (analisis_familias_flexion.py): entre
  detecciones LYING, cadera≤135° aparece en 42% de caídas y 31% de
  no-caídas; cadera+muslo≤35° en 14,2% vs 7,4%; firma completa
  (+rodilla≥150°) en 1,5% vs 2,6% — la flexión NO discrimina (es más
  frecuente en caídas reales por aterrizaje encogido). En confirmaciones
  dedup: firma completa en 4,3% de TP y 7,9% de FP. Traza viva Office_23
  (v3, completa): flexión lenta 1,3 s (tronco 4→64°, cadera 171→120°,
  muslo ~10°, velocidad de cadera ≈0) y confirmación al incorporarse con
  estabilizada aún LYING; Fall_07 real: descenso 140-294 px/s, cadera
  70° al confirmar (encogido). Ensayos revertidos: (a) pausa por
  cadera-flexionada: replay TP297/FP24 (−66 TP) y Office_23 siguió
  confirmando al incorporarse; (b) pausa cadera+muslo: TP348/FP36,
  Office_23 siguió confirmando en vivo; (c) descenso neto desde onset:
  TP357/FP34 replay pero Office_23 confirmó en vivo (ancla de activación
  inestable entre reactivaciones). Conclusión: ninguna condición
  geométrica simple separa flexión voluntaria sostenida de caída real
  encogida; se revierten las tres (código y test de flexión retirados,
  replay restaurado a 363/37/512) y la familia queda documentada como
  abierta — discriminante plausible futuro: perfil temporal completo de
  la transición (velocidad+superficie+contexto), no un umbral angular.
  Verificado tras revertir: Fall_07 ×1 en vivo. Suite 803, solo 4 RED.
  Pendiente F6: BAT reversible del simple y auditoría final con
  verificación independiente; F5 sigue abierto en flexión y prematura
  de borde (chute03), chute07 duplica, EDF38/39 parciales.
- L7 (familias FN chute05/chute08 diagnosticadas y corregidas en el núcleo
  simple; corrección de clasificador; Office_23 reabierto con honestidad):
  Diagnóstico en vivo chute05: la caída ocurre en los primeros 0,3 s en el
  borde inferior (captura simple_chute05_t19: sin tracks, SIN EVIDENCIA);
  en caché el acumulativo confirmaba recumbente a t0,27. Causas en el
  simple, corregidas sin añadir flags: (1) historiales de activación
  contaminados durante el lag del estabilizador → historiales por postura
  CRUDA; (2) la vía recumbente no se evaluaba bajo gobernanza UNKNOWN →
  activación también en UNKNOWN con evidencia cruda; (3) bug mayor: el
  clasificador no recibía los settings del perfil (tronco 65°/aspecto 1,0/
  kp 0,5 por defecto en vez de 25°/0,8/0,15 del visor) — esa «sensibilidad
  perdida» (TP279) era en gran parte ese bug, no el diseño. Tras las
  correcciones: replay simple TP363/FP37/FN30/episodios512 (dedup
  362/38/477); EN VIVO chute05 ×1 (T1 confirma y T2 hereda el
  enclavamiento, un solo aviso), chute08 ×1 completo, chute06 ×1 (herencia
  entre tracks sin segundo aviso), Fall_07 ×1, ADL_04 0. Pero con el
  clasificador correcto, Office_23 VUELVE a confirmar en vivo (1 aviso;
  CONFIRMED:LYING/LYING en la ventana de flexión) y chute03 a 2 avisos
  (prematura de borde t3,2 + real t21): el «Office_23 corregido» de L5 era
  artefacto del bug de settings, no del núcleo. La flexión sostenida y la
  prematura de borde siguen abiertas en los tres motores. Tests:
  test_motor_simple 5/5 (incl. recumbente-temprano-bajo-UNKNOWN nuevo);
  suite worktree 803, solo 4 RED. Decisión: el núcleo simple queda como
  alternativa ejecutable comparable (misma sensibilidad replay que el
  acumulativo con episodios +35 en caché pero −duplicados en vivo en
  chute01/03/06); F5 continúa por familias (flexión, prematura de borde,
  recumbente chute07) y F6 (BAT reversible + auditoría independiente)
  sigue pendiente. Sin push.
