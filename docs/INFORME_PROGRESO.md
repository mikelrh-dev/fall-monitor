# Progreso persistente — ejecución autónoma

Estado verificado tras S27: S26 cerrada con commit `31993be`; **S27 completada y verificada** con commit de cierre `0e5a4bde781953c88f8eba0e42eb52af4fb24c06`, **569 tests OK**. C2 activo (TP352/FP47/FN41/TN212); c8 candidata experimental no promovida (TP357/FP52/FN36/TN207); ninguna de las 31 configuraciones supera íntegramente G1+G2; permanencia 194/217 y 43 falsas sin regresiones. Este archivo es el registro vivo de ejecución.

## Checklist
- [x] F0: cierre S26 y referencias
- [x] S27 F1: instrumentación ausencias
- [x] S27 F2: activación
- [x] S27 F3: confirmación condicionada
- [x] S27 F4: secuencia raw
- [x] S27 F5: geometría
- [x] S27 F6: combinación y verificación
- [x] S28: tracking
- [x] S29: recalibración
- [x] S30: fantasmas (cerrada como no resuelta, verificada)
- [x] S31: superficies
- [x] S32: ML clásico (cerrada como negativa verificada; S33/S34 no justificadas)
- [ ] S33: ML temporal (condicional)
- [ ] S34: híbrido (condicional)
- [x] S35: rendimiento
- [x] S37: integración experimental
- [x] S39: preparación documental e informe
- S36 webcam física: RESERVADA
- S38 validación independiente: RESERVADA

## Punto de reanudación
- Fase actual: **segunda etapa S40–S52 CERRADA** (ver `docs/S52_INFORME_CONSOLIDADO.md` y `docs/PROGRESO_S40_S52.md`)
- Último checkpoint verificado: S52 — auditor independiente CONFIRMED en todo; la etapa se cierra con el único commit selectivo autorizado por el usuario (HEAD anterior `655b32d`, sin push), `src/` y visor idénticos a HEAD, suite fresca **756 OK** (padre y auditor; entorno válido `pia-gpu` 1 hilo — el `.venv` del repo no tiene dependencias), selector S51 verificado, 0 aperturas de reservados. S41 diagnóstico, S42 autopsia (S32 usó caché provisional b2c1), S43 MIL sin candidato (ranking +0,083 AUPRC, puerta fallida), S44 diagnóstico de familias, S45 medición negativa, S46 negativa (puerta jitter), S47/S48 omitidas sin justificar, S49 robustez medida, S50 consolidado, S51 selector opt-in (default C2, sin fallback).
- Rama/HEAD/commit S26: `feature/fall-rule-engine` @ `655b32da7d610d5ecac4cad6bff2e51a12038d61` == remoto; S27 en `0e5a4bd`; S26 en `31993be`; único cambio en `src/` desde S27: módulo sin cablear `zonas_superficie.py` (S31, en `7506f05`). Cambios tracked de S51 sin commitear: `scripts/motor_prueba.py`, `scripts/probar_web.py`, `experiments/s37/adaptador_runtime_s37.py`.
- Config activa/hash y caché/hash: visor C2 (trunk 25°, selector `--perfil` opt-in con default c2); caché `e66d211f…a1213` (670 eventos); `best.pt` SHA256 completo `62bb56ea…855d`; candidatas c8/c8gap/shift20/trunk20 experimentales sin promover (frontera Pareto C2→shift20→trunk20, solo in-sample)
- Procesos activos y recursos: ninguno
- Siguiente acción exacta: revisión del usuario sobre `docs/S52_INFORME_CONSOLIDADO.md`. Requieren autorización expresa: commit de la etapa (incluir `configs/candidata_s29_shift20_experimental.json` si entra el selector S51; excluir `salidas/` regenerables), destino de candidatas, S36 webcam física (Anexo A del informe) y S38 validación reservada (Anexo B, protocolo congelado allí). C2 sigue activo por defecto.

## Límites efectivos del plugin Goal (verificados localmente, sin modificar configuración)
- Fuente: binario de OpenCode v2.4.5 (`@opencode/cli/bin/opencode.exe`, solo lectura) + estado real en BD local (clave `plugin:…goal:session:<id>`, lectura `mode=ro`). No hay fichero de configuración de Goal en `~/.config/opencode` ni en el repo.
- **Rondas**: `maxRounds=50` por activación (estado: `rounds`/`maxRounds`); al llegar a 50 el Goal **pausa** («Reached the limit of 50 rounds»). `/goal resume` reinicia `rounds=1` conservando `maxRounds=50`; un `/goal` nuevo reinicia a 0. Estado actual de esta sesión: `active, rounds=0, maxRounds=50`.
- **Estancamiento**: 3 stalls seguidos (misma razón del revisor o sin progreso detectable) → pausa «Not making progress» (`B$H=3`).
- **Duración**: sin campo de deadline en `Goal.State` — no hay límite temporal global del Goal. Sí hay watchdog: si nada corre durante un intervalo (constante importada `H9`, valor no legible en texto plano del binario) mientras espera background work, pausa («Nothing ran for N minutes while the goal waited on background work»); los eventos de ejecución/step lo resetean.
- **Tokens/coste**: sin presupuesto ni campo de coste en `Goal.State` (0 hits de budget en el chunk del Goal); cada ronda consume una llamada al modelo revisor + el trabajo del modelo principal, sin tope propio del plugin.
- **Objetivo**: máximo 4000 caracteres por activación (`ZB=4000`); comandos: `/goal <objetivo> | pause | resume | clear`.
- **Compactación**: el hook de contexto reinyecta el objetivo si falta en los mensajes (posición 1) en cada construcción de contexto — el Goal sobrevive a la compactación. Si el revisor desborda el contexto, el plugin compacta automáticamente y reintenta; si desborda otra vez en la misma ronda, pausa.
- **Pausas automáticas**: rondas agotadas; reinicio del servidor con Goal activo (boot mismatch); veredicto del revisor inutilizable; veredicto distinto de continue/wait/done; overflow doble; stalls≥3; watchdog de inactividad; error de continuación («goal stopped after an error»); `/goal pause` del usuario. **Finaliza** (`complete`) solo con veredicto `done` del revisor o `/goal clear`. Con background work (subagent/shell) el Goal espera sin consumir ronda.
- Implicación nocturna: si pausa por rondas en ausencia, al volver basta `/goal resume` (o fijar un objetivo nuevo) para seguir; el checkpoint en este informe/logbook/Engram fija el punto exacto.

## Registro por fase (duplicar antes de iniciar cada fase/subfase)
### ID / fecha / estado
**PLAN PREVIO (obligatorio)**
- Objetivo, hipótesis, evidencia y dependencias:
- Herramientas/MCP y finalidad:
- Skills reales a cargar y finalidad:
- Agentes/modelos, asignaciones y entregables:
- Archivos/contratos, dueño, paralelismo:
- Presupuesto y límites de recursos/reintentos:
- Riesgos, rollback y flags:
- Tests, métricas, puerta y verificador:

**EJECUCIÓN Y CIERRE**
- Comandos y artefactos reproducibles:
- Cambios efectivos y recursos usados (desviaciones justificadas):
- Métricas BASE/C2/candidata previa/nueva, G1/G2, permanencia:
- IDs recuperados/perdidos/FP y Pareto:
- Tests, equivalencia, causalidad, latencia/memoria:
- Veredicto independiente y correcciones:
- Limitaciones y decisión (completada/exploratoria/omitida/bloqueada):
- Logbook/Engram actualizado:
- Siguiente acción exacta:

### S27 (F0–F6) / completada y verificada
**EJECUCIÓN Y CIERRE**
- Comandos y artefactos reproducibles: `experiments/s27/microactivacion_s27.py`, `solapamiento_s27.py`, `diagnostico_margenes_s27.py`, `variantes_s27.py` (+`--conjunto combinaciones`), `permanencia_candidata_s27.py`; salidas regenerables en `experiments/s27/salidas/` (no versionadas).
- Cambios efectivos: flags off por defecto (S-A ausencias, S-E condicionada, S-B secuencia, F5 continua/conflicto); histéresis refutada y no implementada.
- Métricas BASE/C2/candidata: BASE 341/58/52/201; C2 352/47/41/212; **c8 experimental 357/52/36/207** (P .8729 R .9084 F1 .8903 F2 .9011). Ninguna de 31 configs supera G1+G2; c8 falla solo neto 5<8.
- IDs/Pareto: c8 vs C2 +5/−0 TP, +5 FP (detalle en `docs/S27_RESULTADOS.md`); frontera completa en payloads.
- Tests/equivalencia/causalidad/latencia: 569 OK (x2 corridas frescas independientes); S-A 0 diffs por evento; permanencia 194/217 y 43 falsas sin regresión; latencia sin cambio apreciable.
- Veredicto independiente: 7/7 probes CONFIRMED; pata BASE cerrada por el padre contra vector S25.
- Limitaciones y decisión: **completada** como exploración; c8 conservada experimental sin promover; S-E sin utilidad (solo retrasa).
- Logbook/Engram actualizado: `odd/tasks/fall-rule-engine-s27.md` (L7) + espejo Engram `odd/fall-rule-engine-s27/tasks`.
- Siguiente acción exacta: S28 según plan previo siguiente.

### S28-F0 / plan previo (registrado antes de ejecutar, sesión nocturna)
**PLAN PREVIO (obligatorio)**
- Objetivo, hipótesis, evidencia y dependencias: diagnosticar qué fracción de los FN/FP residuales bajo **C2 y c8** es atribuible a discontinuidad temporal/tracking (fragmentación, huecos, expiraciones de tracker/detector/estabilizador, reasociaciones). Hipótesis falsable: existe un subconjunto medible de FN cuya causa próxima es la pérdida de estado por expiración/hueco dentro del mismo ID, recuperable conservando estado con expiración acotada. Evidencia previa: S26 flag F fragmentación 13/41 FN; NV7 (5 tracks perdidos + 2 candidatos abiertos); S27 B6 con rachas de 1 frame (fuera de alcance S28 salvo solape). Dependencias: instrumentación S-A ya commiteada; referencias C2/c8/BASE congeladas.
- Herramientas/MCP y finalidad: CodeGraph (mapa de contratos de tracking/continuidad en motor, tracker, estabilizador, detector); Engram (memoria/progreso); sin Playwright/Context7/Tinyfish en F0 (sin web ni APIs externas que consultar; se justificarán si aparecen).
- Skills reales a cargar y finalidad: `systematic-debugging` (diagnóstico causal antes de fixes), `computer-vision-scientist` (métricas tracking/fragmentación), `test-driven-development` (subfases con flags), `verification-before-completion` (cierres). Ya cargadas en sesión; los workers las cargan por id.
- Agentes/modelos, asignaciones y entregables: 1× `gentle-ai-explore` (mapa read-only de expiraciones/resets y contratos, ≤2k tokens con path:línea); 1× `gentle-ai-worker` (diagnóstico reproducible `experiments/s28/` bajo C2 y c8 reutilizando el glue con filas `absent_track`, tests de helpers puros). Padre: dueño de logbook/docs/git, integración y spot-checks. Modelo: el de runtime configurado por agente (sin inferir fases).
- Archivos/contratos, dueño, paralelismo: explore read-only (sin superficies); worker diagnóstico solo `experiments/s28/` + `tests/test_*_s28.py` (disjunto del mapa). Flags de subfases posteriores tocarán `src/` en secuencial por un único dueño. Presupuesto: diagnóstico completo 2 replays (670 eventos ×2 configs) en minutos CPU; nada de GPU; ≤4 workers totales, 1 hilo numérico/worker; máx. 2 intentos de corrección por fallo antes de reevaluar.
- Riesgos, rollback y flags: riesgo principal = atribuir a continuidad lo que es ausencia de detecciones YOLO (separar explícitamente; S-D cross-ID solo con evidencia + arbitraje 1-1 conservador, por defecto abstención); riesgo de fugas de memoria al retener contextos (topes explícitos en diseño de flags). Rollback: flags off por defecto ⇒ revertir = no activar; ningún default de producción se toca.
- Tests, métricas, puerta y verificador: helpers puros RED→GREEN; equivalencia flags-off por evento/frame/track exigida en subfases con flags; comparación siempre vs BASE (histórica), C2 y c8; incrementales por evento con IDs; puerta G1/G2 sin reinterpretar (FP≤60, neto≥8, IC95>0) + guarda permanencia 194/217 y ≤43; verificador independiente read-only reproduce números clave antes de cerrar la fase. Éxito F0: taxonomía reproducible con IDs; parada: si la fracción atribuible a continuidad mismo-ID es ~0 o indistinguible de ausencia de detección, se documenta y se omite la implementación (no forzar).

### S28-F0 (parcial) / mapa de contratos recibido y spot-checked; diagnóstico en curso
**EJECUCIÓN Y CIERRE (parcial)**
- Cambios efectivos: ninguno en `src/` (F0 es diagnóstico). Mapa read-only aceptado tras spot-check del padre (visor: tracker 750 ms, estabilizador 125/750 ms, detector hueco 350 ms por default omitido en visor, tolerancias visor confirmadas).
- Mecanismo dominante candidato: reset `hueco_temporal` del detector a >350 ms antes que expiración del tracker (750 ms); estabilizador no protege al detector (consume raw); permanencia sin transferencia entre IDs ni crédito en huecos.
- Decisiones: plan previo F1 registrado en logbook S28 (L4): F1a por overlays acotados si la taxonomía atribuye FN a hueco/expiración mismo-ID; F1b exención condicionada solo si F1a muestra señal con FP colateral; omisión documentada si no hay separación de ausencia de detección.
- Siguiente acción exacta: al volver el diagnóstico del worker, registrar cierre F0, ejecutar F1a y verificar; después continuar S29+ según protocolo. Sin commits (sesión nocturna).

### S28-F0/F1 / diagnóstico + overlays de hueco ejecutados; verificador en curso
**EJECUCIÓN Y CIERRE (pendiente solo veredicto independiente)**
- Comandos/artefactos: `experiments/s28/diagnostico_continuidad_s28.py` (anclas exactas C2/c8; 35 tests), `variantes_continuidad_s28.py --conjunto base|c8` (anclas exactas en ambas corridas), `permanencia_s28.py` (maquinaria O6 verbatim). Suite del padre: **607 tests OK**.
- Métricas: F1a sobre C2: palancas sueltas +1 TP c/u, combo detector+tracker +2 TP (TP354/FP47), 0 FP nuevos en todo; sobre c8: fall750 +2 TP (TP359/FP52, domina a c8, neto vs C2 7<8, IC95>0 G1/G2). Ninguna supera G1+G2.
- Taxonomía F0: EXPIRACION con candidato 13/41 (C2) y 11/36 (c8) —NV5 y fragmentados S26 caen ahí gracias a S-A—; CADUCADO/RECUPERACION 10/8; OTRO 17/16; SIN_DETECCION_FINAL 1/1. Recuperabilidad débil: candidatos expirados con 0,76–2,5 s y `lying_since` solo en 3/14.
- Permanencia: 194/217 y 43 falsas exactas en ancla, c8, gap_combo y c8_gap_fall750.
- Decisiones: c8+fall750 queda como candidata experimental S28 en `configs/candidata_s28_c8gap_experimental.json` (sin promover; visor intacto en C2); F1b exención condicionada **no implementada** (sin colateral FP que contener); transferencia cross-ID **abstenida** (identidad no demostrable en caché).
- Veredicto independiente: **PASS 7/7** (recomputación propia desde predicciones por evento × cabeceras; permanencia consistente; `src/` y visor intactos vs `0e5a4bd`; suite propia 607 OK). Decisión: **S28 completada** — c8gap queda como candidata experimental S28 sin promover (falla G1/G2 por neto 7<8); F1b y cross-ID no implementados con justificación registrada.
- Siguiente acción exacta: S29 según plan previo registrado en su logbook.

### S29-F1 / plan previo (registrado antes de ejecutar)
**PLAN PREVIO (obligatorio)**
- Objetivo, hipótesis, evidencia y dependencias: recalibrar solo parámetros afectados por S27/S28. Hipótesis falsable: algún campo OFAT mejora F1/F2 vs la base c8gap sin romper la puerta G1/G2 ni la permanencia. Evidencia: confirmación condicionada y timeout/recovery explican buckets CADUCADO (10 FN C2); huecos ya explotados en S28 (fall750 sobre c8); tronco/aspecto solo como interacción con conflicto de lados (S25 ya exploró la frontera sin c8). Dependencias: anclas C2/c8/c8gap reproducibles en la misma corrida (verificado en S28).
- Herramientas/MCP y finalidad: CodeGraph/explore read-only para valores efectivos y campo `escenario`; Engram para checkpoint. Sin Playwright/Context7/Tinyfish (sin web/API que consultar en esta fase).
- Skills reales: `systematic-debugging` (interpretación causal de negativos), `computer-vision-scientist` (métricas/estabilidad), `test-driven-development` (tests del experimento), `verification-before-completion` (cierre).
- Agentes, asignaciones y entregables: 1× worker (`experiments/s29/recalibracion_s29.py` + tests + payload; reutiliza maquinaria barrido/micro/variantes_continuidad) y 1× explore read-only (valores efectivos de los 10 campos OFAT + disponibilidad de `escenario` en cabeceras) en paralelo, superficies disjuntas. Padre: plan, spot-checks, permanencia de la resultante, verificador, git/docs.
- Archivos/contratos, dueño, paralelismo: worker solo `experiments/s29/**` + su test; explore sin escritura. Presupuesto cerrado: OFAT 18 variantes + 3 anclas; combos ≤4; ≤25 replays; pool ≤4 workers ×1 hilo; ≤2 intentos de corrección.
- Riesgos, rollback y flags: riesgo de sobreajuste in-sample al recalibrar sobre train (mitigado: puertas G1/G2 intactas, negativos registrados, sin promoción); rollback trivial (overlays sin `src/`). Excluidos por inertes para el detector: `stabilization.*` (consume raw).
- Tests, métricas, puerta y verificador: tests de generación RED→GREEN; anclas exactas o aborto sin salidas; incrementales vs C2/c8/c8gap por evento; por dataset/escenario/grupos; permanencia 194/217 ≤43 para la resultante; verificador independiente antes de cerrar. Parada: si ningún OFAT mejora F1/F2 vs c8gap sin regresión relevante, se cierra techo práctico documentado sin combos forzados.

### S29-F1/F2/F3 (parcial) / recalibración ejecutada: tres campos superan G1+G2; verificador en curso
**EJECUCIÓN Y CIERRE (pendiente solo veredicto independiente)**
- Comandos/artefactos: `experiments/s29/recalibracion_s29.py` (21 replays, anclas exactas ×3), `combinaciones_s29.py` (7 replays, anclas exactas ×3), `permanencia_s29.py` (O6 verbatim). Suite del padre: **613 tests OK**.
- Métricas: OFAT sobre c8gap — **trunk20 TP363/FP57 (neto vs C2 +11, IC lo ≈0,015 G1/G2), hits1 TP360/FP55 (neto 8), shift20 TP360/FP52 (neto 8, único sin regresión por dataset)** superan G1+G2; combos: trunk_shift 363/57 (= trunk20 solo), trunk_hits y triple 364/60 (borde FP), shift_hits 361/55. 9 campos inertes a los valores probados (confirmación LYING, tolerancias unknown/recovery1500/timeout8000/pose-gap, min_iou) registrados como negativos.
- Estabilidad: por dataset sin colapsos (trunk20: urfall FP 12→13 y le2i 13→14 sin TP nuevo; fallvision +3TP/+2FP); por escenario (join S26, 181 eventos) ganancias repartidas entre escenarios de caída, FP nuevos concentrados en `sin_etiqueta_superficie` (+1).
- Permanencia: 194/217 y 43 falsas exactas en ancla, c8gap y las tres candidatas. Decisión: candidata experimental S29 = **c8gap+trunk20** en fichero propio (verificada cargando), sin promover; el +1 TP en FP=60 no se persigue.
- Limitaciones: todo in-sample sobre train (los gate-pass no son validación independiente); hits1/shift20 quedan en neto exactamente 8 (frágiles); escenario solo disponible por join S26 sobre 181 eventos.
- Veredicto independiente: **PASS 7/7 MATCH** (bootstrap G1/G2 reimplementado; suite propia 613 OK; `src/` y visor intactos). Nota contable registrada: 25 configuraciones únicas / 28 replays con anclas repetidas. Decisión: **S29 completada** — candidata experimental c8gap+trunk20 sin promover.
- Siguiente acción exacta: S30 según plan previo registrado en su logbook.

### S30-F0 / plan previo (registrado antes de ejecutar)
**PLAN PREVIO (obligatorio)**
- Objetivo, hipótesis, evidencia y dependencias: ¿son los 3 fantasmas conocidos separables de personas reales quietas/inmóviles por calidad de pose/anatomía/persistencia/continuidad? Hipótesis falsable: alguna familia predefinida (confianza de keypoints, estabilidad anatómica) separa a los 3 fantasmas de todos los controles etiquetados con margen, dejando ambiguos en abstención. Evidencia previa: O3/S25 (sin rasgo único; combo descriptivo deja 3 secundarios sin etiquetar dentro). Dependencias: payload O3 (`o3_fantasmas_s24.json`) como definición congelada; caché definitiva solo lectura.
- Herramientas/MCP y finalidad: CodeGraph no necesario en F0 (el mapa O3 ya existe); Engram para checkpoint. Sin Playwright/Context7/Tinyfish (sin web/APIs).
- Skills reales: `systematic-debugging` (no ajustar la regla tras ver los datos: combo congelado), `computer-vision-scientist` (anatomía/calidad de pose y controles), `test-driven-development` (helpers puros), `verification-before-completion` (cierre).
- Agentes y entregables: 1× worker diagnóstico (`experiments/s30/fantasmas_s30.py` + payload + tests de helpers; streaming vía glue/trazar_evento con el visor actual C2, anotando la diferencia temporal frente a O3 que usó el visor de su época). Padre: spot-check, decisión T91, verificador si hay implementación.
- Archivos/contratos, dueño, paralelismo: worker solo `experiments/s30/**` + `tests/test_fantasmas_s30.py`; sin `src/`. Presupuesto: 1 diagnóstico reproducible (eventos fantasma + controles O3 + reglas de selección de inmóviles reales documentadas); sins capas de barrido de umbrales (los rangos nuevos se reportan descriptivos, no se optimizan).
- Riesgos, rollback y flags: riesgo principal = refitear el combo sobre n=3 y declarar separabilidad espuria (mitigado: combo congelado + familias declaradas antes de medir + controles etiquetados completos + ambiguos fuera del denominador); rollback trivial (sin cambios en `src/`).
- Tests, métricas, puerta y verificador: helpers puros RED→GREEN; rangos por grupo con solapes explícitos; decisión T91 predefinida (separación total de controles etiquetados con margen, o cierre no resuelto). Si hay implementación: replay vs C2/c8gap + permanencia + verificador independiente.

### S30-F0/F1 / diagnóstico de fantasmas ejecutado: no resuelto sin implementación
**EJECUCIÓN Y CIERRE (pendiente solo veredicto independiente)**
- Artefactos: `experiments/s30/fantasmas_s30.py` + payload (103 tracks) + 32 tests (51 en verde junto a O3/trazas). Suite del padre: **645 tests OK**.
- Combo O3 congelado reproducido con visor actual: 3/3 fantasmas (`Subject_1_Fall_07#2/#3`, `Subject_3_ADL_07#2`), 0/23 primarios caídos-quietos, 3/77 secundarios = los 3 sin etiquetar.
- Familias nuevas: `det_conf_mean`, `hits_max` y CVs de pierna izquierda disjuntos vs primarios; solape en confianza de keypoints, anatomía de torso y huecos. Control inmóvil real: embudo predefinido sobre 259 ADL → **n=1** (`Office_video_29#track=1`).
- Decisión (registrada en logbook L2): `combo∧det_conf≤0,5` supera la barra descriptiva (3/3, 0 etiquetados, 0/77 secundarios — recuento del padre corregido y coincidente) pero **no se implementa**: n=3 en 2 eventos, umbral sobre el hueco observado, control inmóvil n=1 y beneficio detector nulo (nunca confirman). Hipótesis registrada para datos etiquetados futuros; secundarios siguen ambigüos. `src/` intacto.
- Veredicto independiente: **6/6 MATCH** (recuentos recomputados, rangos disjuntos confirmados, embudo inmóvil n=1, `src/` intacto, suite propia 645 OK). Matiz registrado: el cierre se justifica por margen/cobertura (fantasma #3 en el borde exacto de dos umbrales; deriva de estabilización 0,083 > ese margen), no por ausencia de regla. Decisión: **S30 completada como no resuelta verificada**.
- Siguiente acción exacta: S31 según plan previo registrado en su logbook.

### S31-F1 / plan previo (registrado antes de ejecutar)
**PLAN PREVIO (obligatorio)**
- Objetivo, hipótesis, evidencia y dependencias: implementar el diseño de zonas por cámara del README de permanencia como evaluador envolvente experimental. Hipótesis: el contacto con polígono suelo puede exigirse sin tocar el temporizador ni el camino actual (config ausente ⇒ equivalencia exacta). Evidencia: diseño §«zonas por cámara» + arquitectura `fabrica_evaluador` por track + semántica UNKNOWN de `FloorTimer` (duda breve sin crédito). Dependencias: ninguna de datos (sin etiquetas de superficie esta noche).
- Herramientas/MCP y finalidad: CodeGraph no necesario (mapa ya hecho por el padre con lectura directa); Engram checkpoint. Sin Playwright/Context7/Tinyfish.
- Skills reales: `test-driven-development` (módulo nuevo con tests sintéticos primero), `computer-vision-scientist` (geometría de contacto/polígonos e invarianza de resolución), `verification-before-completion` (cierre).
- Agentes y entregables: 1× worker implementación acotada (módulo `src/entrega_v2/reglas/zonas_superficie.py`, ejemplo ficticio `experiments/permanencia/ejemplo_zonas_FICTICIO.json`, tests `tests/test_zonas_superficie_s31.py`). Padre: spot-checks, suite fresca, verificador independiente.
- Archivos/contratos, dueño, paralelismo: worker dueño único de sus 3 superficies; sin cableado al visor ni a `PermanenciaMultiTrack` por defecto (integración solo vía `fabrica_evaluador` en tests). Presupuesto: 1 implementación + 1 verificación; sin replays de caché como evidencia de eficacia (sin etiquetas de zona: solo equivalencia desactivado).
- Diseño fijado: polígonos normalizados [0,1]² por `camera_id` con `scene_hash`; contacto = tobillo izq/der (conf ≥0,3 si presentes) + centro inferior de bbox, normalizados por `image_size` de la config; zona suelo solo si todos los puntos caen únicamente en `suelo`; solape de zonas distintas, mezcla, fuera de todo polígono, hash de escena distinto, cámara sin config o velocidad de centro sobre umbral ⇒ `UNKNOWN` (abstención, sin crédito). Nombre de zona de crédito: `suelo`.
- Riesgos, rollback y flags: riesgo = degradar permanencia activa si el wrapper se cableara (no se cablea; rollback = borrar el módulo nuevo, ningún default cambia). Tests exigidos: passthrough equivalente sin config (batería), abstenciones, cama→suelo solo acredita suelo, no-transferencia entre tracks, invarianza 640×480 vs 1280×720, reset por sesión vía temporizador existente.
- Tests, métricas, puerta y verificador: RED→GREEN sintéticos; suite completa fresca; verificador independiente reproduce equivalencia/abstenciones. Sin métricas de eficacia (sin etiquetas): prohibido presentar conteos con polígonos ficticios como resultados.

### S31-F1/F2 (parcial) / zonas implementadas sin cablear; verificador en curso
**EJECUCIÓN Y CIERRE (pendiente solo veredicto independiente)**
- Artefactos: `src/entrega_v2/reglas/zonas_superficie.py` (config por cámara validada, contacto, evaluador envolvente con abstenciones), `experiments/permanencia/ejemplo_zonas_FICTICIO.json`, `tests/test_zonas_superficie_s31.py` (35 sintéticos). Suite del padre: **680 tests OK**; diff tracked en `src/` vacío (solo el módulo nuevo sin trackear).
- Semántica verificada por tests del worker: passthrough exacto sin config; cama/ambiguo/fuera/hash/cámara/movimiento ⇒ UNKNOWN sin crédito; transición cama→suelo acredita solo suelo; invarianza de resolución; sin transferencia entre tracks (vía `PermanenciaMultiTrack`).
- Limitaciones: ejemplo ficticio sin calibración real; eficacia no medible esta noche (sin etiquetas de superficie autorizadas); no cableado al visor ni a la permanencia activa.
- Veredicto independiente: **PASS 6/6** (passthrough 263 comparaciones 0 diffs, abstenciones y no-transferencia reproducidas, permanencia intacta, suite propia 680 OK). Advisories registradas: checks de cámara/hash opt-in, movimiento por paso (sin timestamp en la interfaz), sin chequeo de resolución del stream vs config. Decisión: **S31 completada** — mecanismo experimental sin cablear; eficacia real pendiente de calibración física (S36 reservada).
- Siguiente acción exacta: S32 según plan previo registrado en su logbook.

### S32-F0/F1 / plan previo (registrado antes de ejecutar)
**PLAN PREVIO (obligatorio)**
- Objetivo, hipótesis, evidencia y dependencias: ¿aporta ML clásico sobre ventanas causales 2/4/8 s (supervisión débil por evento) sobre el techo de reglas de S29–S31? Hipótesis falsable: algún modo (independiente/cascada/complemento) supera G1+G2 vs C2 en predicciones OOF anidadas. Evidencia: infraestructura `temporal_classifier` implementada y probada SIN entrenar (README §3–§5: diagnóstico de errores previo, cascada con techo de recall); dependencias sklearn/xgboost presentes verificadas por el padre, sin instalar nada.
- Herramientas/MCP y finalidad: reutilización por importación (sin herramientas nuevas); Engram checkpoint. Sin Playwright/Context7/Tinyfish.
- Skills reales: `computer-vision-scientist` (supervisión débil, fugas, métricas), `test-driven-development` (tests del harness), `verification-before-completion` (cierre). Sin skill de ML específica en el catálogo: se aplican las de scikit-learn/XGBoost del registro si el worker las encuentra cargables, sin inventarlas.
- Agentes y entregables: 1× worker acotado (auditoría breve de APIs + benchmark + extracción + evaluación anidada + payload; reloj total ≤25 min de entrenamiento, CPU n_jobs=1). Padre: spot-checks, verificador independiente posterior, docs.
- Archivos/contratos, dueño, paralelismo: worker solo `experiments/s32/**` + `tests/test_ml_s32.py`; `experiments/temporal_classifier/` se importa sin modificar salvo que una firma lo impida (entonces STOP y reportar). Presupuesto cerrado en logbook S32 (S4): {LR,RF,XGB} × {2,4,8 s} agregado max-ventana, outer GroupKFold(5) por grupos G1, umbral inner (3 folds) max F2/desempate precisión, puerta G1/G2 vs C2 sobre OOF.
- Riesgos, rollback y flags: fuga por grupo/actor (mitigado: splits antes de transformar, pipelines por fold, `comprobar_sin_fugas`, umbral solo inner); etiquetas débiles (declarado: MIL, `mixed` excluido y contado); coste (benchmark previo + techo de reloj con parcial documentado). Rollback: nada integrado en `src/`; abandonar el payload basta.
- Tests, métricas, puerta y verificador: tests de generación/splits sin fugas; métricas de evento OOF (P/R/spec/F1/F2/F3 + latencia ms/ventana); puerta G1/G2 intacta; verificador independiente reimplementa métricas desde scores OOF y audita la selección de umbral antes de cerrar.

### S32-F0/F1 (parcial) / ML anidado ejecutado: sin ganancia genuina; verificador en curso
**EJECUCIÓN Y CIERRE**
- Artefactos: `experiments/s32/evaluacion_ml_s32.py` + payload (scores/preds OOF por evento, umbrales inner por fold) + 17 tests sintéticos. Benchmark y corrida: extracción 60,1 s + entrenamiento 400,6 s (total 464,7 s < techo 25 min, paso 1,0 s sin desviación); 29.802 ventanas, 147 características, 652 eventos puntuados (18 mixed excluidos, 3 sin ventanas).
- Resultados OOF: independiente nunca pasa (TP≤393 pero FP≈250); complemento recall máximo con FP≈255; cascada XGB 363/56 supera la puerta solo por herencia de reglas (trunk20 ya pasaba en S29) vetando únicamente el FP sin ventanas `B_N_121` (score 0 por construcción, no aprendido); RF cascada cuesta 1 TP, LR-8s cuesta 3 TP. Sin fallbacks de clase única; solapes G2 entre folds declarados.
- Decisión registrada: **S33 y S34 no justificadas por esta vía** (el problema es la supervisión débil, no la capacidad del modelo). Suite del padre: **697 tests OK**.
- Veredicto independiente: **6/6 MATCH** (27/27 filas recomputadas desde `pred_oof`, veto único identificado, auditoría de fugas limpia salvo solapes G2, suite propia 697 OK). Precisión adoptada: 6 filas cascada pasan G1+G2 heredando el pase de reglas — negativo correcto: «sin gate-pass atribuible al ML».
- Siguiente acción exacta: S35 según plan previo registrado en su logbook.

### S35-F0/F1 / plan previo (registrado antes de ejecutar)
**PLAN PREVIO (obligatorio)**
- Objetivo, hipótesis, evidencia y dependencias: medir latencias por capas contra el presupuesto de 125 ms/frame (8 FPS, 1280) y auditar descarte/colas/reconexión en los bucles del visor, sin persistir predicciones. Hipótesis falsable: la decisión del motor cumple el presupuesto por frame en CPU con margen amplio, y el cuello/descarte observable está en captura/inferencia, no en reglas. Dependencias: caché train (decisión) y vídeos/imágenes train solo lectura o sintéticos (inferencia, si viable); S33/S34 omitidas tras S32 (ver arriba).
- Herramientas/MCP y finalidad: CodeGraph/explore read-only para bucles de captura; harness de medición propio en `experiments/s35/` (perf_counter por capa, percentiles); GPU solo timing YOLO si disponible. Sin Playwright/Context7/Tinyfish (sin web/APIs; la sesión nocturna prohíbe cámaras físicas).
- Skills reales: `computer-vision-scientist` (latencia YOLO vs total, batch-1), `test-driven-development` (helpers de percentiles/simulación), `verification-before-completion` (cierre). Skill `yolo-inference` si el worker la encuentra cargable para el timing de inferencia.
- Agentes y entregables: 1× explore read-only (auditoría de bucles/colas/reconexión con path:línea) + 1× worker de medición (`experiments/s35/medicion_latencia_s35.py` + payload con muestras o resumen suficiente para recomputar percentiles + tests de helpers), en paralelo con superficies disjuntas. Padre: spot-checks, decisión de cola (T122), verificador.
- Archivos/contratos, dueño, paralelismo: explore sin escritura; worker solo `experiments/s35/**` + `tests/test_medicion_latencia_s35.py`. Presupuesto: motor ~30 eventos estratificados ×2 configs (minutos), inferencia ≤300 frames batch-1 imgsz1280 en memoria (≤10 min; si no viable, omisión documentada con causa); CPU ≤4 workers ×1 hilo.
- Riesgos, rollback y flags: riesgo de confundir suma de capas con E2E real (declarado: se reportan capas separadas y suma etiquetada como cota estimada, no E2E medido con cámara); riesgo de persistir predicciones (prohibido: outputs en memoria). Sin cambios de comportamiento en F0/F1; rollback trivial.
- Tests, métricas, puerta y verificador: helpers de percentiles RED→GREEN; métricas p50/p95/p99 por capa/config, % sobre 125 ms, throughput sostenible simulado; sin puerta estadística G1/G2 (fase de rendimiento, no de calidad: las predicciones deben reproducir las referencias de S29 como control de que la medición no altera decisiones). Verificador independiente recomputa percentiles desde el payload.

### S35-F0/F1 / medición por capas ejecutada y reverificada
**EJECUCIÓN Y CIERRE**
- Artefactos: `experiments/s35/medicion_latencia_s35.py` + payload (muestras por frame sin detecciones persistidas) + 17 tests. Suite del padre: **714 tests OK**.
- Motor: decisión p99 0,144 ms (C2) / 0,130 ms (c8gap+trunk20), media ≈0,04 ms, 0 % >125 ms en 8.887 frames; equivalencia de subconjunto 30/30 vs S29 en ambas configs; percentiles recomputados exactos por el padre desde las muestras.
- Simulación: sin backlog a 8/16 FPS (capacidad ≈25–26k fps). Inferencia YOLO omitida con causa registrada (sin entorno torch+ultralytics; prohibido instalar; sin persistir predicciones).
- Auditoría: cámara ya latest-wins acotado con descarte contado y reapertura tras fallos; vídeo web síncrono por muestreo. Decisión: **sin cambio de cola** (sin evidencia de backlog; requisitos para S37 en logbook S35 L3).
- Veredicto independiente (1ª pasada): percentiles/equivalencia/auditoría/suite 714 MATCH; omisión YOLO **refutada en parte** (pia-gpu sí tiene torch+CUDA+ultralytics). Corrección ejecutada en el mismo turno: inferencia medida con CUDA (276 frames, p50 21,5 ms, p99 33,6 ms, 0 % >125 ms; suma de capas estimada p99 ≈33,7 ms, sin captura física). Re-verificación acotada: **5/5 CONFIRMED** (percentiles de inferencia y motor exactos desde muestras, payload íntegro sin detecciones, suma de capas confirmada como estimación etiquetada). Decisión: **S35 completada** sin cambio de cola.
- Siguiente acción exacta: S37 según plan previo registrado en su logbook.

### S37-F0/F1 / plan previo (registrado antes de ejecutar)
**PLAN PREVIO (obligatorio)**
- Objetivo, hipótesis, evidencia y dependencias: preparar el adaptador runtime opt-in sobre fuentes simuladas (multi-persona, sesiones largas, desconexiones, reinicios de sesión, timestamps no monotónicos, memoria acotada). Hipótesis falsable: motor+permanencia actuales ya acotan contextos por expiración y los resets de sesión/hueco reutilizan estado sin fugas ni crédito indebido. Evidencia: auditoría S35 (latest-wins), expiración de contextos S28 (tracker 750 ms, permanencia conserva ausencia acotada), resets pineados por tests existentes.
- Herramientas/MCP y finalidad: reutilización de motor/permanencia reales por importación; Engram checkpoint. Sin Playwright (sin web nueva que probar; el visor no se cablea), sin cámaras físicas (S36 reservada).
- Skills reales: `test-driven-development` (escenarios sintéticos primero), `systematic-debugging` (si un escenario viola cotas, causa raíz antes que parche), `verification-before-completion` (cierre).
- Agentes y entregables: 1× worker (auditoría breve de contratos incluida + adaptador en `experiments/s37/adaptador_runtime_s37.py` + payload de escenarios + tests sintéticos deterministas). Padre: spot-checks, suite, verificador independiente.
- Archivos/contratos, dueño, paralelismo: worker solo `experiments/s37/**` + `tests/test_adaptador_runtime_s37.py`; sin `src/` salvo fuga de contexto demostrada (plan previo propio). Presupuesto: escenarios sintéticos acotados (sesión larga simulada ≤60 s de frames generados sintéticamente, sin coste de inferencia: detecciones sintéticas directas al motor).
- Riesgos, rollback y flags: riesgo de declarar «memoria acotada» sin medir (mitigado: conteos de contextos expuestos en payload y asertados en tests tras expiraciones/reinicios); zonas apagadas por defecto en el adaptador (invariantes S31). Rollback: nada cableado; el adaptador es desechable sin tocar producción.
- Tests, métricas, puerta y verificador: escenarios con resultados contables (alertas esperadas/no esperadas, resets, contextos vivos tras expiración, crédito cero en huecos/desconexión, resets lesivos ante timestamp no monotónico, latencia por frame dentro de presupuesto en la medida de S35); suite fresca; verificador independiente recomputa cotas desde el payload.

### S37-F0/F1 / adaptador opt-in y escenarios ejecutados, verificados
**EJECUCIÓN Y CIERRE**
- Artefactos: `experiments/s37/adaptador_runtime_s37.py` + payload de escenarios + 25 tests sintéticos. Suite del padre: **739 tests OK**; `src/` intacto (diff tracked vacío).
- Observado: A multi-persona 3 contextos con alerta a 3 s exactos; B hueco sin crédito (suma de incrementos 0) y contextos a 0 al expirar; C 200 apariciones con máx. 2+4 contextos vivos y 0 finales (sin crecimiento); D cambio de sesión reinicia sin arrastre; E timestamp retrocedido sin crédito ni crash; F zonas opt-in: cama 0 vs suelo 0,875 s. Defaults del adaptador: perfil c2, zonas None.
- Veredicto independiente: payload, re-ejecuciones vivas A/B/C/F, defaults (c2/zonas None) y no-cableado **CONFIRMED** con igualdad exacta; cotas independientes de n=20/50/200. Único ítem abierto honesto: la suite completa no se reconfirmó en la copia scratch del verificador (fixture ausente, 738/739 verdes) — la evidencia de suite es la corrida en repo real del padre (739 OK, pia-gpu) y del worker (.venv). Decisión: **S37 completada**.
- Siguiente acción exacta: revisión del usuario sobre el informe consolidado S39.

## Informe consolidado
Escrito en `docs/S39_INFORME_CONSOLIDADO.md` (preparación documental de la sesión nocturna): estado por fase S27–S39, métricas clave, inventario y reproducibilidad, limitaciones, riesgos/rollback y procedimiento de reanudación. Resumen: S27 ✓ commit `0e5a4bd`; S28 ✓, S29 ✓ (gate-pass in-sample, candidata sin promover), S30 ✓ no resuelta, S31 ✓ mecanismo sin cablear, S32 ✓ negativa (sin ganancia ML), S33/S34 omitidas no justificadas, S35 ✓ medida y reverificada, S37 ✓ adaptador opt-in verificado, S39 ✓ esta preparación. Reservadas intactas: S36 (física) y S38 (validación). HEAD `7506f05` (cierre nocturno S28–S39, pusheado a origin/feature/fall-rule-engine); suite 739 OK.
