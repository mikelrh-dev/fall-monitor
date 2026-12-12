# Progreso persistente — S40–S52

Estado inicial (pendiente de comprobar en S40): S27–S39 cerradas; HEAD comunicado 0e5a4bd; C2 activo; 739 tests OK en repo real; S29 trunk20 y shift20 experimentales; ML S32 negativo; S36/S38 reservadas. No se ha ejecutado ninguna fase de esta nueva etapa al crear este archivo.

## Checklist
- [x] S40 auditoría, checkpoint y arnés común (completada y verificada; ver cierre abajo)
- [x] S41 diagnóstico causal residual (completada y verificada como diagnóstico; ver cierre en sección S41)
- [x] S42 autopsia ML (completada y verificada con doble auditoría; ver cierre en sección S42)
- [x] S43 MIL real y pooling (completada y verificada; sin candidato — ver cierre en sección S43)
- [x] S44 representación corporal (completada y verificada como diagnóstico; ver cierre en sección S44)
- [x] S45 transiciones causales (completada como medición negativa verificada; ver cierre S45)
- [x] S46 filtros temporales (cerrada negativa verificada: puerta no superada, sin variantes en motor; ver cierre S46)
- [x] S47 piloto GRU/TCN — OMITIDA (condición no cumplida: sin hipótesis concreta de orden perdido; motivo en logbook S47)
- [x] S48 híbrido — OMITIDA (condición no cumplida: sin señal ML útil tras S43-F2; motivo en logbook S48)
- [x] S49 robustez temporal/runtime (completada y verificada como medición; ver cierre S49)
- [x] S50 consolidación (completada: inventario + auditoría de camino activo + Pareto; ver cierre S50)
- [x] S51 selector e integración opt-in (completada y verificada; ver cierre S51)
- [x] S52 cierre independiente (completada: auditoría CONFIRMED + informe consolidado; ver cierre S52)
- S36 webcam física: RESERVADA, no ejecutar.
- S38 validación independiente: RESERVADA, no ejecutar.

Marcar completada, exploratoria, negativa verificada, omitida o bloqueada. Un checkbox cerrado no significa mejora demostrada. Las fases condicionales omitidas deben indicar motivo.

## Punto de reanudación (actualizar tras cada checkpoint y antes de compactar)
- Fase/subfase actual: **ETAPA S40–S52 CERRADA** (auditoría independiente CONFIRMED en S52; informe en `docs/S52_INFORME_CONSOLIDADO.md`).
- Último checkpoint verificado: S52 — auditoría CONFIRMED; `src/` y `visor_prueba.json` idénticos a HEAD, suite fresca **756 OK** (padre y auditor, pia-gpu 1 hilo), selector S51 verificado (default C2), 0 aperturas de reservados. La etapa se cierra con el único commit selectivo autorizado por el usuario (HEAD anterior `655b32d`, sin push; el hash del cierre es el del commit que incluye este documento).
- Rama/HEAD/commit autorizado: `feature/fall-rule-engine`; cierre de etapa = único commit selectivo autorizado (sin push).
- Hashes de modelo, cache y configuración activa: `best.pt` SHA256 `62bb56ea…855d` completo; caché `e66d211f…a1213` (670 eventos train); visor C2 (selector `--perfil` opt-in, default c2).
- Procesos activos/recursos: ninguno.
- Última evidencia y ubicación del logbook: `odd/tasks/fall-rule-engine-s52.md` (L2 cierre); informe `docs/S52_INFORME_CONSOLIDADO.md`.
- Siguiente acción exacta: revisión del usuario (informe S52). Pendientes con autorización expresa: commit de la etapa (incluir `configs/candidata_s29_shift20_experimental.json` si entra el selector; excluir `salidas/` y `__pycache__`), destino de candidatas (shift20/trunk20 experimentales sin promover), S36 webcam (Anexo A) y S38 validación (Anexo B, protocolo congelado en el informe).
- Bloqueos/permisos: S36/S38 RESERVADAS (presencia/autorización expresa); sin permisos adicionales asumidos.

### S40-F0 / plan previo (registrado antes de ejecutar, 2026-12-12)
**PLAN PREVIO** (detalle completo en logbook S40 L1)
- Objetivo, hipótesis falsable, evidencia previa, dependencias: verificar HEAD/commit ya existente (no duplicar), anclas (hash checkpoint, caché train, configs, vectores conocidos en payloads) y causa raíz del fixture S37 (hipótesis: copia scratch incompleta sin `assets/`, no bug de ruta). Si una ancla crítica no se reproduce → detener cambios dependientes.
- Investigación local y fuentes públicas verificadas: evidencia local suficiente (Git, hashes, tests S37/`test_probar_web.py:369`, Engram); sin fuentes externas (sin técnica/API nueva en auditoría). Omisión justificada.
- Alternativas, elección y motivo: commit duplicado (rechazada: PLAN_AUTONOMO), cambiar ruta del test (rechazada salvo fallo en repo real: ocultaría la causa), auditoría documental sin tocar código (elegida).
- Herramientas/MCP, finalidad y disponibilidad: shell git/hash/suite; CodeGraph (`.codegraph/` existe) para contratos si aplica; Engram para checkpoint. Context7/TinyFish/Playwright omitidos con motivo (sin APIs/UI/literatura en S40).
- Skills cargadas, finalidad: computer-vision-scientist, systematic-debugging, test-driven-development, verification-before-completion (cargadas y leídas antes de actuar).
- Agentes/modelos, asignaciones y entregables: padre inline (auditoría+docs); verificador independiente read-only en cierre (recomputa Git/hashes/suite). Sin worker de escritura.
- Archivos/contratos, dueños, paralelismo: solo docs de progreso/logbook/Engram; `src/`/configs/pesos/caché intactos (solo lectura). S41/S42 read-only en paralelo tras S40.
- Presupuesto variantes/seeds/tiempo/CPU/RAM/GPU/reintentos: 1 bloque, suite 1 hilo, 0 variantes, ≤2 reintentos.
- Riesgos, flags, rollback, privacidad: riesgo documental mitigado con recomputación+verificador; sin flags nuevos; rollback = revertir docs propias; sin datos privados a servicios externos.
- Baselines, splits, métricas, tests, puertas y verificador: suite fresca 739 esperados; anclas hash/caché/configs/payloads; puerta S40 = anclas reproducidas + fixture explicado + INFORME corregido; verificador independiente read-only.

**EJECUCIÓN (parcial, pendiente verificador)**
- Suite fresca repo real (pia-gpu, 1 hilo): **739 tests OK** (4,4 s, exit 0) — incluye `test_lista_distingue_etiqueta_real_de_diagnostico_historico` que lee `assets/web/prueba.html`.
- Anclas recomputadas por el padre: `best.pt` SHA256 = `62bb56ea4d5c3d2969bb4418ccfb99cb705412f8b87eff5b1fa260e8494e855d`; caché train presente con **670 ficheros de evento**; configs parsean (C2 trunk 25,0 / candidata S29 trunk 20,0, window 100000000); payloads S27/S29/S32 presentes. Diff tracked vacío.
- Fixture S37: causa raíz = copia scratch del verificador incompleta (no incluyó `assets/`); el repo sí trackea `assets/web/prueba.html` y el test pasa en repo real. Sin cambio de código (cambiar la ruta ocultaría la causa).
- Commit único de cierre anterior: YA existe (`7506f05` + `655b32d`, remoto == HEAD `655b32d`). No se crea ninguno (PLAN_AUTONOMO).
- INFORME_PROGRESO.md: punto de reanudación corregido (estaba en S30/S29, anterior a S39).
- Pendiente: veredicto independiente S40; tras él, cierre y lanzamiento de F0 de S41/S42 (planes ya registrados).

**EJECUCIÓN Y CIERRE — S40 completada y verificada**
- Verificador independiente read-only: Git, hash completo `62bb56ea…855d`, caché 670 `.jsonl`, configs 25/25/25/20, fixture y suite **739 OK** en repo real — todo CONFIRMED (git status idéntico antes/después de su corrida).
- Discrepancia aceptada y corregida aquí: el «diff tracked vacío» de F0 era del instante de auditoría; la corrección S40 del INFORME deja `M docs/INFORME_PROGRESO.md` (+6/−6) sin commitear (no hay autorización de nuevos commits). El commit único ya existía (`7506f05`+`655b32d` pusheados): no duplicado.
- Sin cambios en código/configs/visor/pesos/caché. Inventario sin trackear preexistente: GOAL.txt (ajeno), docs S40–S52, `experiments/*/salidas/` regenerables.
- Siguiente acción exacta: F1 S41 (replay en curso) + F1 S42 (autopsia; plan previo en logbook S42 L2, se lanza en este bloque).

### S41-F0 / plan previo (registrado antes de ejecutar)
**PLAN PREVIO** (detalle en `odd/tasks/fall-rule-engine-s41.md` L1)
- Objetivo/hipótesis: clasificar FN/FP residuales C2/shift20/trunk20/c8gap por causa observable en trazas; hipótesis falsable: ≤3 causas dominan con techo recuperable acotado; «no observable» explícito si no hay traza.
- Investigación/fuentes: local (trazas S26, payloads S27/S29); externa omitida con motivo (sin técnica nueva).
- Alternativas/elección: sin repetir grids S25–S29; replay causal con arnés existente solo si faltan perfiles.
- Herramientas/skills/agentes: CodeGraph+shell+Engram; skills computer-vision-scientist/systematic-debugging/verification-before-completion (ya cargadas); explorer F0 read-only → worker F1 `experiments/s41/**` → verify F2.
- Archivos/presupuesto/riesgos/puerta: lectura caché+configs+payloads, escritura solo s41; ≤4 perfiles, CPU 1 hilo ≤25 min; control = reproducir conteos 341/58, 352/47, 363/57, 360/52; verificador recomputa causas/techo.

**EJECUCIÓN F0 (explorer read-only, completada)**
- Hallazgo: trazas causales completas por evento solo para C2 (diagnóstico S26 reutilizado por S27/S28); shift20/trunk20/c8gap solo tienen predicciones/confusiones agregadas S29. Arnés completo: `experiments/s25_motor/trazar_cache_tracks.py` (`trazar_cache(overlay=...)`); overlays en `experiments/s29/permanencia_s29.py:47-57`.
- **PLAN PREVIO F1** (registrado en logbook S41 L2 antes de ejecutar): replay de los 4 perfiles con ese arnés generando resúmenes por evento (frames, detección presente, candidatos/confirmados, outcomes, gaps, flags/márgenes si existen); control = confusiones exactas por perfil (si no reproduce, parar); taxonomía de causas fijada después en plan F1b sobre el esquema real. Presupuesto ≤25 min CPU 1 hilo con benchmark previo de 5 eventos; escritura solo `experiments/s41/**`.

**EJECUCIÓN F1 (worker, completada)**
- Replay real: 39,4 s total CPU 1 hilo (benchmark 0,0366 s/evento). **Control exacto ×4 perfiles** (352/47/41/212; 359/52/34/207; 360/52/33/207; 363/57/30/202); `predicted`==`predicted_any_track` 670/670×4. Payload resúmenes 3,7 MiB en `experiments/s41/salidas/` (JSONL crudo regenerable, no persistido). `shift20` = c8gap+`max_center_shift=2.0` (único overlay que reproduce 360/52; documentado).
- **PLAN PREVIO F1b** (logbook S41 L3, fijado tras inspeccionar el esquema y ANTES de contar): causa primaria excluyente por precedencia para FN (`sin_deteccion` → `sin_candidato_geometria` → `pose_no_fiable_dominante` → `recuperacion_sin_confirmar` → `tracking_perdido` → `candidato_en_curso` → `activacion_sin_curso` → `confirmado_no_primario`); FP con descriptores con/sin gap de pose + sub-evidencia; controles TP, discordantes C2↔trunk20/shift20, techo = FN categorías 2–7 vs categoría 1. Perspectiva/contexto declarados no observables en resúmenes.
- **Verificación independiente F1: CONFIRMED en todo** (controles 4/4 recomputados, invariantes 2680/2680, spot-check vivo MATCH, overlays auditados; discrepancia menor de cita de líneas en L2 sin efecto). F1b en curso.

**EJECUCIÓN F1b (worker, pendiente F2)**
- FN (41/34/33/30): `candidato_en_curso` domina (14/12/12/12), `sin_candidato_geometria` 12/8/8/7, `tracking_perdido` 7/6/5/5, `pose_no_fiable` 6/5/5/3; `recuperacion_sin_confirmar`=0 y `sin_deteccion`=0 en los 4 perfiles. FP con gap de pose solo 4–6 por perfil; algún margen >0 en 43/47 (C2) y 53/57 (trunk20).
- Discordantes vs C2: trunk20 +11/−0, shift20 +8/−0. Techo: todo el FN tuvo detección; `sin_candidato` contiene el residuo perspectiva/contexto no observable.
- **Controles TP: los precursores no discriminan FN vs TP** (pose_no_fiable 59,9% TP vs 51,2% FN en C2; recuperación más frecuente en TP) → categorías descriptivas, no causas demostradas. Ambigüedad registrada: `tracking_perdido` por suma vs lectura estricta (F2 recomputa ambas).

**EJECUCIÓN Y CIERRE — S41 completada (diagnóstico verificado; F2 CONFIRMED)**
- F2 recomputó todas las tablas desde el payload de resúmenes: FN/FP/discordantes/ties/determinismo CONFIRMED, sin bloqueos. Correcciones aceptadas: lectura estricta de tracking idéntica a la suma (0 cambios; advertencia L5 corregida en logbook) y controls TP condicionados (FN con candidatos: pose 72,4% / recuperación 55,2% / gap 44,8% vs TP 59,9/55,7/26,7% en C2) — enriquecimiento débil-moderado intra-grupo, sin convertir las categorías en mecanismos.
- Prioridades entregadas: (a) `candidato_en_curso` 12–14 (hipótesis: activación tardía/persistencia restante al fin de evento; requiere análisis temporal frame-a-frame); (b) `sin_candidato_geometria` 7–12 (sin near-miss medible en resúmenes; residuo perspectiva/contexto); (c) pose/tracking 3–7. Techo descriptivo: FN 41/34/33/30 con sin_deteccion=0. FP no impulsados por gaps (4–6) y casi siempre con descent>0.
- Sin cambios de lógica; C2 intacto. Siguiente acción exacta: adjudicar S42 (F2 en curso) y registrar planes S43/S44 según evidencia.

### S42-F0 / plan previo (registrado antes de ejecutar)
**PLAN PREVIO** (detalle en `odd/tasks/fall-rule-engine-s42.md` L1)
- Objetivo/hipótesis: autopsia S32 con hipótesis discriminantes H1 etiquetas heredadas, H2 confusión por exposición (max/duración), H3 umbral F2 no transfiere con FP presupuestado, H4 leakage/solape G2; prohibido concluir causa única sin prueba.
- Investigación/fuentes: local (código+payload S32); Context7/TinyFish omitidos en F0/F1 con motivo.
- Alternativas/elección: ni «ML imposible» ni repetir entrenamiento completo sin necesidad; recomputo acotado desde payload.
- Herramientas/skills/agentes: CodeGraph+shell pia-gpu CPU 1 hilo+Engram; mismas 3 skills; explorer F0 → worker F1 `experiments/s42/**` → verify F2 doble (metodología+funcional).
- Archivos/presupuesto/riesgos/puerta: lectura S32+caché, escritura solo s42; ≤25 min, ≤6 análisis, reproducir entrenamiento solo si faltan scores (≤1 config LR); umbral/FP solo inner (30/40/47/52/60), outer descriptivo; control = 27 filas S32 + veto B_N_121.

**EJECUCIÓN F1 (worker, pendiente F2 doble)**
- Controles **27/27 exactos**; determinismo sha256 idéntico. **Ancla corregida (verificada por el padre)**: S32 usó la caché provisional `b2c1…` (así lo declara su payload), no la definitiva e66d (difiere en 459 ventanas/132 eventos); Etapa B/H2 correcta sobre b2c1; S43+ usará e66d declarando la diferencia.
- FP inner-only: independiente t47 → FP outer 138–177 (no transfiere); cascada t47 → 356–362 TP / FP 40–49; XGB cascada t52 = 360/47. Atribución del padre: el ML veta 10 FP/−3 TP sobre la base trunk20 (363/57); el +8 vs C2 hereda la base, no es ganancia aprendida. ECE 0,165–0,310 (sobreconfianza).
- H2 exposición: rho(score, ventanas) fall +0,71/+0,73, ADL +0,23/+0,52 (p<2e-4) con FP saturado → apoyo parcial confundido con H3. H4: G1 disjunto, **38/31** grupos reales, solape G2 en 5/5 folds (19–72 eventos/fold). Tiempo real ~29 s.

**EJECUCIÓN Y CIERRE — S42 completada (doble auditoría; adjudicación corregida)**
- Funcional CONFIRMED en todo (27/27, políticas FP replicadas, cachés 29.802/30.261, H2/H4 exactos). Metodológico: correcto en scopes; **corrección de atribución aceptada**: a umbral guardado cascada xgb = 363/56 (ML atribuible: −1 FP/0 TP, solo el veto sin-ventanas); 360/47 es la política t52 (−10 FP/−3 TP, otro umbral). El pase de puerta es heredado de trunk20. Caveat: escalado FP por negativos outer y degeneración de folds 0/1/3 en t47+ (la conclusión t30 se mantiene).
- Adjudicación: H1 hecho sí/magnitud no; H2 parcial confundida; H3 apoyada en independiente, no en cascada guardada; H4 parcial (G1 limpio, G2 solapa en 5/5). Implicaciones para S43 registradas en logbook S42 L4 (loss por evento, pooling anti-exposición, calibración/presupuesto pre-registrado, G1/G2 propias, features desde e66d).
- Siguiente acción exacta: ejecutar S43-F1 (benchmark de features e66d con puerta de parada + MIL anidado según plan previo en logbook S43 L1).

### S43-F0/F1 / plan previo (registrado antes de ejecutar)
**PLAN PREVIO** (detalle completo en `odd/tasks/fall-rule-engine-s43.md` L1)
- Hipótesis: pérdida por bolsa (MIL) mejora ranking/transferencia frente a supervisión por ventana; pooling top-k/LSE/attention reduce el sesgo por exposición frente a max. Falsables con outer descriptivo y selección solo inner.
- Fuentes primarias verificadas (TinyFish research_paper + fetch; web nativa HTTP 402 registrado): Ilse et al. ICML 2018 PMLR (attention MIL, Bernoulli por bolsa) https://proceedings.mlr.press/v80/ilse18a.html; Nguyen et al. CVPR 2018 (sparse temporal pooling, pérdida por vídeo) https://openaccess.thecvf.com/content_cvpr_2018/html/Nguyen_Weakly_Supervised_Action_CVPR_2018_paper.html; encuesta 2022 (top-k estándar). Aplicabilidad/límites en logbook.
- Diseño: encoder compartido 147→32→1; poolings max/mean/topk3/LSE(τ=1)/attention; BCE por evento balanceado; Adam 1e-3, ≤30 épocas, early-stop inner; 6 configs (5 MIL + LR heredado); outer G1 = folds S32, inner GroupKFold(4); imputación/escalado solo intra-train; umbrales inner F2 y FP por TASA (47/259) sin conteos outer; prefijo causal + test de invariancia; abstención sin ventanas; cascada vs trunk20 con atribución de vetados; G2 condicional si G1 <15 min.
- Herramientas/skills/agentes/presupuesto: shell pia-gpu CPU 1 hilo (sin GPU); skills CV-scientist/systematic-debugging/verification (cargadas); worker único `experiments/s43/**`, verificador F2 doble; puerta: features >10 min ⇒ parar; total ≤25 min, reintentos ≤2, 1 semilla.
- Riesgos/puerta: adaptativo-outer (selección solo inner pre-registrada), semilla única declarada; candidatura exigiría FP≤60 + neto≥8 vs C2 con Δ atribuible separado; sin promoción.

**EJECUCIÓN F1 (worker, pendiente F2)**
- Benchmark features e66d: 65,5 s, 30.261 ventanas exactas (10.087/duración), 3 abstenciones predichas por S42. G1 en 114,8 s y G2 condicional ejecutada (27,3 s; G1 <15 min).
- Ranking: AUPRC MIL 0,887–0,902 vs baseline LR 0,819 (misma partición) → H1 apoyada en ranking. Exposición ADL: attention ρ=0,147 y mean ~0 < max/topk ~0,28 < baseline 0,447.
- **Ninguna config pasa la puerta** (FP≤60 ∧ neto≥8 vs C2): mejor compromiso mil_max FP47 indep 346/42 (−6 TP/−5 FP vs C2); cascadas vetan FP con coste TP ~1:1 (mil_max FP47: 24 FP/28 TP). Baseline indep colapsa a tasa FP47 (236/37). Prefijo causal verificado tras corregir bug real de atención (RED→GREEN).
- Desviaciones a auditar en F2: política FP primaria «agota presupuesto» (réplica S42) vs literal de L1 (degenera; queda como sensibilidad); refit por mediana de épocas inner; abstención no veta (primaria) + sensibilidad S32.

**EJECUCIÓN Y CIERRE — S43 completada (doble auditoría CONFIRMED; sin candidato)**
- Funcional y metodológico CONFIRMED en los 12 ítems (umbrales inner recalculados idénticos, 12/12 combinaciones exactas, G1/G2 disjuntos, prefijo invariante, solo-inner). Desviación FP dictaminada aceptable-declarada (réplica S42; literal degenera a max-score) pero registrada como desviación real post-ejecución.
- Adjudicación: la pérdida por bolsa SÍ mejora el ranking descriptivo (+0,083 AUPRC vs baseline, 1 semilla); **ninguna config pasa la puerta** en ningún criterio/modo/nivel. S43 se cierra como negativa de candidatura con señal de ranking; S48 solo se abrirá si S44/S45 aportan señal operativa adicional.
- Siguiente acción exacta: cerrar S44 con su F2; después decidir S45/S46 según evidencia (sin forzar fases condicionales).

### S44-F0/F1 / plan previo (registrado antes de ejecutar)
**PLAN PREVIO** (detalle en `odd/tasks/fall-rule-engine-s44.md` L1)
- Inventario observado (147 nombres reales): `exposicion_obs` 0–8, `postura_frac_trans` 9–20, `angulos` (5 articulaciones ×9) 21–65, `caja` 66–74, `confianza` 75–101, `relativas` 102–137, `cinetica` 138–146.
- Hipótesis: exposición aporta señal espuria (LOFO-exposición no degrada); ángulos+relativas concentran la señal; confianza sola ≈ prevalencia (control negativo).
- Diseño: conductor mil_max de S43 (reutiliza código por import + `features_e66d.npz`, sin regenerar); referencia all-147 = scores guardados S43; LOFO×7 + family-only×7 (≤14 entrenos, 1 semilla, ≤10 min); mismas particiones/umbrales inner que S43 ejecutado; métricas AUPRC/ROC, TP/FP indep+cascada, ρ exposición ADL. Sin features nuevas en F1; sin fuentes externas (justificado: sin técnica nueva). Worker solo `experiments/s44/**`; F2 recomputa 2 configs.

**EJECUCIÓN F1 (worker, pendiente F2)**
- Control all-147 recomputado Δ=0.0 vs S43. 14 configs en 150,7 s, completo.
- LOFO: retirar relativas MEJORA (+0,0220 AUPRC), confianza +0,0072, cinética +0,0062; retirar ángulos es el peor daño (−0,0088); retirar exposición ≈neutro en ranking (−0,0006) y NO reduce ρ-exposición ADL.
- Family-only: **ángulos 0,9242** y caja 0,9140 superan al full (0,9019); confianza sola 0,7956 (refuta el control negativo ≈prevalencia); exposición sola 0,6895 con ρ=0,607 (la más ligada a exposición).
- Caveat: 1 semilla sin IC — los Δ pequeños son descriptivos, no rankings estables.

**EJECUCIÓN Y CIERRE — S44 completada (F2 CONFIRMED; diagnóstico, sin candidato)**
- F2 recomputó control (Δ=0.0) y 2 configs exactos; **350/350 umbrales re-derivados solo-inner**; columnas/folds/abstenciones idénticos a S43. Determinismo PARTIAL declarado (solo init; sin doble-entrenamiento).
- Adjudicación: señal concentrada en ángulos (only-angulos 0,9242 > full 0,9019 en scores guardados, 1 semilla descriptivo); relativas/exposición prescindibles en el full; la ρ-exposición del full no viene de las features de exposición; confianza sola sí discrimina (0,7956). Sin selección de familia para S48 sin multi-semilla.
- Siguiente acción exacta: S45 (medición frame-a-frame de transiciones + grupos residuales S41) y S46-F1 (diagnóstico de jitter con puerta), según planes previos en sus logbooks.

### S45-F1 / plan previo (registrado antes de ejecutar)
**PLAN PREVIO** (detalle en `odd/tasks/fall-rule-engine-s45.md` L1)
- Medición frame-a-frame (sin cablear): (a) FN `candidato_en_curso` trunk20/C2: t_activación, frames tras activación, déficit de persistencia con la regla exacta del motor citada; (b) FN `sin_candidato`: máximos geométricos por frame (near-miss sobre todos los frames reutilizando helpers de src/); (c) propuestas causales P1 descenso rápido (≥0,8×torso/1 s, ≥2 frames), P2 rotación a horizontal (>60°→<25° en 2 s), P3 secuencia descenso→horizontal, con bandas ×0,85/×1,15 descriptivas. Cobertura en caídas y coste en ADL; sin onset ⇒ sin precisión temporal; sin pseudoetiquetas. Subconjuntos + controles TP (≤10 min, CPU 1 hilo); escritura solo `experiments/s45/**`.

### S46-F1 / plan previo (registrado antes de ejecutar)
**PLAN PREVIO** (detalle en `odd/tasks/fall-rule-engine-s46.md` L1)
- Diagnóstico offline con puerta: jitter normalizado de cadera/hombros en FN-pose (3) vs TP-con-gap vs TP-limpios; filtros EMA α=0,3 y One Euro (Casiez CHI 2012, https://dl.acm.org/doi/abs/10.1145/2207676.2208639: cutoff adaptativo por velocidad) evaluados fuera del motor (reducción de jitter % y retardo en frames por correlación y escalón sintético; ausencias no rellenadas). Puerta pre-registrada: jitter↓≥30% con retardo ≤2 frames y jitter discriminante; sin puerta ⇒ S46 negativa sin variantes. Kalman/EMA adaptativa fuera de F1. Escritura solo `experiments/s46/**`.

**EJECUCIÓN Y CIERRE — S46 cerrada negativa (puerta FAIL, verificada por el padre)**
- F1 offline (2,1 s): EMA α=0,3 reduce jitter mediana 28,98% y One Euro 22,23% — ambos <30% exigido (FAIL C1); retardo por correlación OK (0,5/0,0 frames); discriminación G1∪G2>G3 sí (0,0807>0,0682) pero G1 solo (0,0630) no supera a G3. Extra adverso: escalón EMA = 6 frames (0,75 s). Determinismo y control de track 41/41 OK.
- Decisión pre-registrada cumplida: **sin variantes en el motor** (F1b no se planifica); Kalman/EMA adaptativa fuera por falta de evidencia. Sin cambios en src/.

**EJECUCIÓN F1 (worker, pendiente F2)**
- A) `candidato_en_curso`: déficit mediano 2 frames SOLO en la mitad con candidato vivo al final (7/14 C2, 5/12 trunk20); la otra mitad murió por resets de recuperación/expiración. TP activación→confirmación ≈0,32–0,37 s.
- B) `sin_candidato`: márgenes frescos por frame todos bajo umbral; relajado ×0,85 recupera 0; algún frame ya es LYING; 1 caso con historial obsoleto por hueco >350 ms.
- C) Propuestas: P3 cubre 10/12 en_curso pero cuesta ~31% ADL; P1@×1,15 costea 12% ADL cubriendo 6/12 en_curso y 0/7 sin_candidato; cobertura nueva sin motor ≈0–2. Sin propuesta con ganancia neta: no se cablea nada.

**EJECUCIÓN Y CIERRE — S45 completada (medición negativa verificada, F2 CONFIRMED)**
- F2 re-derivó en vivo ambos eventos tipo (diff 0), reagregó la tabla de propuestas exacta y confirmó la regla de confirmación real en src/. Correcciones aceptadas: los márgenes lying/recumbente SÍ son >0 en algún frame (lo negativo/ausente es el movimiento upright: 5/7–9/12 sin comparación fresca); el max_gap 750 ms de trunk20 viene del overlay c8gap, no del visor (impreciso en el payload, sin efecto).
- Adjudicación: ~mitad de `candidato_en_curso` murió por recuperación/expiración sin candidato vivo; ninguna propuesta rescata `sin_candidato` a coste bajo. Nada cableado.
- **S47 omitida** (condición no cumplida: sin hipótesis concreta de orden temporal perdido — el orden ya está en las features de ventana y la secuencia manual P3 no separa; ver logbook S47). **S48 omitida** (sin señal ML útil tras S43-F2; ver logbook S48).

### S49-F1 / plan previo (registrado antes de ejecutar)
**PLAN PREVIO** (detalle en `odd/tasks/fall-rule-engine-s49.md` L1)
- Perturbaciones pareadas pre-registradas sobre perfiles C2 y trunk20_c8gap (control exacto sin perturbación obligatorio): submuestreo 6/4 FPS causal, pérdida aleatoria 10% (semilla 0), ráfagas de 1 s cada ~10 s, entrega +250 ms (control de cordura), jitter ±100 ms, reinicio a mitad (alerta = sesión post-reinicio, convención declarada). Sin interpolar ni rellenar; timestamps de captura intactos salvo entrega declarada. Métricas: confusión pareada por perturbación, Δ e IDs cambiados, activación→confirmación en TP supervivientes, permanencia solo si el arnés existente la acredita sin huecos sin reescribirlo (si no, declarada no ejecutada). Runtime simulado S37 por capas etiquetado (sin cámara/inferencia nuevas). ≤15 min CPU 1 hilo; escritura solo `experiments/s49/**`; F2 recomputa 1 perturbación en vivo.

**EJECUCIÓN F1 (worker, pendiente F2)**
- Control exacto ambos perfiles; delay250 idéntico (cordura). Deltas TP: sub6 −12/−9, sub4 −31/−29, loss10 −5/−3, burst −6/−5, jitter100 +1/−1, restart_mid −75/−75 (C2/trunk20).
- Permanencia ejecutada (gestor O6 reutilizado): guarda ≥192 falla en sub4 (191), burst (163), jitter100 (189), restart (169); **0 créditos a través de huecos en las 16 ejecuciones**.
- Hipótesis: (i) sub4 frágil-en-trunk20 FALSADA; (ii) burst>loss10 APOYADA; (iii) restart consistente. Runtime simulado S37 dentro de cotas; decisión p99 ≈0,3 ms (replay, otra muestra que S35).

**EJECUCIÓN Y CIERRE — S49 completada (F2 CONFIRMED en todo; medición sin fixes)**
- Burst replicado en vivo (5/5), no-crédito en huecos probado en código y payload (16/16), guarda y Δ exactos en las 14 celdas, convención restart y runtime etiquetado correctos. Aviso menor aceptado: la puerta de control se comprueba tras ejecutar las perturbaciones (docstring impreciso, sin efecto al pasar).
- Sin cambios en src/. Siguiente acción exacta: S50 consolidación (plan en logbook S50 L1), después S51/S52.

### S50-F0/F1 / plan previo (registrado antes de ejecutar)
**PLAN PREVIO** (detalle en `odd/tasks/fall-rule-engine-s50.md` L1)
- Inventario por variante (aceptada/exploratoria/dominada/fallida/sin evidencia) contra payloads/logbooks; auditoría del camino activo (imports/configs del visor hoy) para probar que nada experimental está cableado; Pareto con perfiles únicos separados de OOF anidado (nunca mezclados); documento `docs/S50_CONSOLIDACION.md`. Sin borrados, sin commits, sin promociones. Verificación por spot-checks del padre (hashes/configs/imports); auditor independiente completo queda para S52.

**EJECUCIÓN Y CIERRE — S51 completada (TDD + spot-check del padre + Playwright)**
- Selector por allowlist {c2,c8,c8gap,shift20,trunk20} en factoría del visor, CLI `--perfil` (default c2) y adaptador S37; desconocido → ValueError sin fallback (verificado por padre); suite 756 OK (739+17); equivalencia default == visor_prueba.json; guard `src/`+visor vacío. Playwright: web cacheada carga y reproduce con `--perfil trunk20` (solo favicon 404 en consola). Ninguna candidata promovida.

### S52-F0 / plan previo (registrado antes de ejecutar)
**PLAN PREVIO** (logbook mínimo en esta sección + cierre en `odd/tasks/fall-rule-engine-s52.md`)
- Auditor independiente read-only (git/hashes/suite en repo real/perfiles vía selector/inventario), suite fresca del padre, informe consolidado final (`docs/S52_INFORME_CONSOLIDADO.md`), actualización de puntos de reanudación (PROGRESO_S40_S52 + INFORME_PROGRESO), Engram. Sin tocar código salvo documentación de cierre. C2 activo por defecto; S36/S38 reservadas. Preparación de instrucciones de webcam segura y protocolo S38 como ANEXOS documentales (sin ejecutarlas).

**EJECUCIÓN Y CIERRE — S52 completada (auditoría independiente CONFIRMED; etapa cerrada)**
- Auditor read-only: Git/HEAD/remoto, hashes (best.pt completo, 670 eventos), suite 756 OK en repo real con pia-gpu (su corrida en `.venv` sin dependencias no es válida: 8 errores de entorno), selector (default=C2, desconocido sin fallback), spot-checks S41/S43/S44/S49 exactos, 0 aperturas de reservados. Advertencias menores atendidas (redacción S47/S48 aclarada; JSON shift20 requerido si se commitea S51; `__pycache__` de higiene).
- Informe final en `docs/S52_INFORME_CONSOLIDADO.md` con Anexos A (webcam segura) y B (protocolo S38 congelado), ambos SIN ejecutar. Suite fresca del padre previa: 756 OK.
- **Etapa S40–S52 cerrada**: C2 activo, sin commits en la etapa, S36/S38 reservadas. Siguiente acción exacta: revisión del usuario; cualquier commit/promoción/S36/S38 requiere autorización expresa.

## Plantilla por fase/subfase (duplicar ANTES de ejecutar)
### ID / fecha / estado
**PLAN PREVIO**
- Objetivo, hipótesis falsable, evidencia previa, dependencias:
- Investigación local y fuentes públicas verificadas (URL/título/hallazgo/aplicabilidad o motivo de omisión):
- Alternativas, elección y motivo:
- Herramientas/MCP, finalidad y disponibilidad:
- Skills cargadas, finalidad:
- Agentes/modelos, asignaciones y entregables:
- Archivos/contratos, dueños, paralelismo:
- Presupuesto variantes/seeds/tiempo/CPU/RAM/GPU/reintentos:
- Riesgos, flags, rollback, privacidad:
- Baselines, splits, métricas, tests, puertas y verificador:

**EJECUCIÓN Y CIERRE**
- Comandos, entorno, hashes y artefactos reproducibles:
- Cambios efectivos, recursos utilizados y desviaciones justificadas:
- Comparativas BASE/C2/shift20/trunk20/candidata previa/nueva, G1/G2:
- IDs recuperados/perdidos/FP nuevos/eliminados; Pareto, incertidumbre:
- ML: splits/umbrales inner, scores outer, cobertura, ablaciones y leakage:
- Permanencia, equivalencia, causalidad, latencia, memoria:
- Tests frescos y veredicto independiente, discrepancias/correcciones:
- Limitaciones, decisión y motivo:
- Logbook ODD/Engram/INFORME_PROGRESO.md actualizados:
- Siguiente acción exacta:
