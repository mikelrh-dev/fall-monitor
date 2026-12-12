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
