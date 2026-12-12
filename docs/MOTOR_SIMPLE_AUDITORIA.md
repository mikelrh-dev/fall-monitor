# Auditoría de coherencia del núcleo simple (sobre 18a47ecd)

Alcance: solo el motor simple del worktree. El baseline acumulativo
(`motor-acumulativo-v1`) y el commit de referencia del simple
(`18a47ecd…`) quedan intactos; las correcciones se apilan encima en la
misma rama. Sin filtros de personas fantasma (línea del segundo agente).

## 1. Acumulación temporal (corregido con TDD)

Defecto reproducido (`test_unknown_no_aporta_evidencia_de_caida`,
`test_unknown_no_aporta_recuperacion`): el dt entre frames de evidencia
incluía tramos UNKNOWN/ausencia (acreditaba hasta el gap completo), y
los frames sin rasgos ni siquiera rompían la racha.

Corrección: la acumulación (evidencia de caída y de recuperación) solo
suma el dt entre frames **consecutivos** que ya eran evidencia/acuerdo,
con dt ≤ gap único; UNKNOWN, ausencia de observación y frames sin
rasgos rompen la racha sin acreditar nada (misma semántica que
`FloorTimer`: nunca se abona tiempo no observado). La caducidad de la
candidata se comprueba también en la rama UNKNOWN (timeout + gap), no
solo en la rama conocida.

## 2. Postura recordada vs evidencia nueva (corregido con TDD)

La estabilizada puede devolver la postura anterior durante un UNKNOWN
crudo (`pose_no_fiable_transitoria`). Antes, esa postura recordada
acumulaba evidencia como si fuera nueva. Ahora la evidencia exige
cruda LYING fresca; la recordada pausa. Coste medido en replay
secundario: TP 363→356, FP 37→36 (la evidencia por gobernanza se
retiró). Test: `test_unknown_no_aporta_evidencia_de_caida` (índice
exacto de confirmación tras el hueco).

## 3. Herencia episódica entre personas (corregido con TDD)

La herencia (I5) aceptaba cualquier contexto cercano en el espacio.
Ahora exige además altura de caja comparable (ratio ≥0,5): una persona
distinta en el mismo sitio no hereda el episodio
(`test_herencia_no_transfiere_entre_tamanos_distintos`). Extensión
necesaria detectada por el test de evidencia: un ID nuevo puede nacer
*antes* de que expire el viejo en el tracker; la búsqueda incluye
contextos no observados en el frame actual (`_inherit_stale`), no solo
el cementerio de expirados.

## 4. Parámetros: efectivos, ignorados, heredados

Generado por `experiments/motor_simplificado/inventario_params.py`
(74 campos en `ShadowRuleSettings`):

- **Consultados directamente por el simple** (~18): `fall.` =
  candidate_recovery_tolerance, candidate_timeout,
  lying_confirmation, max/min_motion_window, min_descent,
  min_shoulder_speed, recumbent_min_descent, recovery (+ trio
  min_trunk/min_compression/require_posture solo para la traza);
  `tracking.` = max_gap, multi_track_min_hits, duplicate_grouping_*,
  episode_inheritance_enabled.
- **Efectivos vía componentes reutilizados** (no leídos en
  motor_simple.py pero dentro de los objetos settings pasados):
  `posture.*` (clasificador completo vía `classify_posture(settings=…)`),
  `tracking.min_iou/max_center_shift/minimum_body_keypoints/
  pose_eligibility/bootstrap_*` (MultiPersonTracker),
  `stabilization.*` (PostureStabilizer), y en `_inherit`:
  `episode_inheritance_window_ns`, `fall_dedup_max_center_dist_rel`.
- **Ignorados expresamente por el simple**: toda la maquinaria de
  `FallDetector` no reutilizada — `motion_activation_mode`,
  `recumbent_activation_enabled` (la vía recumbente es inherente),
  `max_gap_ns` de fall (gobierna tracking.max_gap), tolerancias
  UNKNOWN/pose (colapsan en el gap único), confirmación condicional,
  secuencia de transición, score/desempates/abstención de postura,
  `static_track_*` (el simple no suprime estáticos: la silla de
  Fall_07 queda en CANDIDATE sin confirmar por ausencia de transición),
  `fall_dedup_window_ns` (sustituido por herencia),
  `fall_confirm_*`, `detector_use_stabilized_posture`,
  `multi_track_min_age_ns`, `primary_selection` (el simple usa
  rango+área), `candidate_unknown_expiry_ns`.
  Deuda: el perfil simple sigue heredando la superficie de settings
  completa; recortar el JSON a lo consultado es trabajo futuro de
  consolidación, no de esta auditoría.

## 5. Complejidad medida

| Métrica | Acumulativo (sombra+detector) | Simple |
|---|---|---|
| Líneas del núcleo de decisión | motor_sombra 696 + evento_caida 811 = 1507 | motor_simple 699 |
| Estados de episodio | detector con latch/candidata/rearme + flags | NORMAL/CANDIDATE/CONFIRMED (3) |
| Temporizadores de episodio | ventana movimiento, timeout, recovery-tol, unknown-tol×2, pose-gap, confirmación ×2 relojes | timeout candidata, gap único, recuperación, confirmación (sobre la misma gobernanza) |
| Campos de contexto | _TrackContext 12 + ~30 en FallDetector | _SimpleContext 19 (incl. historiales en ventana) |
| Dependencias directas | tracking+estabilizador+detector+score… | mismos componentes de observación; decisión propia sin FallDetector |

Reducción de código de decisión ≈ −54% en líneas, con la salvedad de
que el simple reutiliza tracker/estabilizador/clasificador (no
contados aquí en ninguno de los dos).

## 6. Permanencia: coordinación sin equiparar LYING con FLOOR

Verificado en código: `PermanenciaMultiTrack.actualizar`
(permanencia_multi.py:158-179) alimenta observaciones UNKNOWN de
ausencia a los tracks conocidos no presentes en cada frame, y
`FloorTimer` nunca abona huecos > max_gap ni intervalos no
observados. El visor llama a `actualizar` con los tracks del motor en
cada frame (también con la lista vacía), así que las ausencias llegan
a permanencia incluso cuando desaparecen todos los tracks. LYING
(postura) y FLOOR (geometría de suelo) siguen siendo criterios
distintos y decisiones independientes: la unificación S4 (crédito de
permanencia desde la estabilizada) queda como diseño, no aplicada.

## 7. Limitaciones que permanecen

Flexión sostenida (Office_23 confirma en los tres motores), prematura
de borde (chute03), duplicado chute07, EDF38/39 parciales, 4 RED
cotidianos, parámetros heredados sin recortar del JSON. Ninguna
corrección de esta auditoría añade condiciones geométricas nuevas.
