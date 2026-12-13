# Auditoría `src/fallmonitor` — limpieza sin cambio de comportamiento

Objetivo: código limpio, natural, mantenible y comprensible para un estudiante de IA y Big Data, sin alterar el comportamiento. Oleadas 1–4 aprobadas; oleada 5 (funciones largas) pendiente y fuera de este trabajo.
Rama: `feature/reestructura-src`. Checkpoint inicial: tag local `checkpoint-pre-auditoria` en `462ba46` (pusheado antes de empezar; sin push al finalizar). Entrega: un commit local por oleada, sin push. Test runner: `python -m unittest discover -s tests` (suite activa 245).

## Specs

- S1 Oleada 1 (comentarios): lenguaje natural, breve y didáctico; conservar explicaciones de geometría, temporización, decisiones y limitaciones; eliminar referencias históricas innecesarias (campañas, experimentos, motores archivados), comentarios evidentes y obsoletos; no inventar justificaciones; no eliminar evidencia experimental relevante sin trasladarla a documentación ni avisar en el handoff.
- S2 Oleada 2 (mecánica): quitar import `AbsentTrackTrace` sin uso (`motor_simple.py:37`) y argumento `governing` sin uso en `_remember_refs` (`motor_simple.py:592`, call site `:586`). Conservar `_confidence_threshold` (lo leen `scripts/probar_web.py:826,1121,1324` y `tests/test_probar_web.py:152`).
- S3 Oleada 3 (parámetros): retirar `conditional_confirmation_*` (incluido `extra_ns`, `configuracion.py:348-351` y validación `:414-426`), `primary_selection` (`:139`, validación `:231-232`; el motor siempre elige por área, `motor_simple.py:743-746`) y `multi_track_min_age_ns` (`:136`, validación `:226-230`), tras confirmar cero consumidores activos en src/scripts/tests/configs (censo previo: solo `configuracion.py` y `docs/MOTOR_SIMPLE_AUDITORIA.md:73`). Actualizar schema, validaciones y documentación afectada. Conservar `Profile.description/schema_version/source_path`.
- S4 Oleada 4 (superficie): archivar `seleccion_primaria.py` a `.archive/src/fallmonitor/reglas/` tras confirmar ausencia de uso directo y dinámico (solo alias en shim `src/entrega_v2/__init__.py:35,39-48` y consumidor archivado); quitar su alias del shim y fila en `.archive/INDEX.md`. Conservar `reset = reiniciar` en `permanencia_multi.py:91-92` solo si tiene consumidores (censo inicial: ninguno confirmado; los `.reset()` de `visor_comun.py:514-515` son de `FloorTimer`/`_geometria`). Unificar la IoU local de `seguimiento_postura.py:50-62` con la de `postura.py` únicamente si son semánticamente equivalentes incluidos casos degenerados.
- S5 No hacer: no tocar reglas, umbrales, sensibilidad, pesos, interfaz ni máquinas de estados; no fusionar módulos; no reducir líneas artificialmente; no entrenar; Jupyter fuera; `scripts/` y `tests/` solo se tocan si un cambio aprobado lo exige mecánicamente (p. ej. quitar el alias del shim), nunca para relajar expectativas.
- S6 Verificación: suite completa tras cada oleada; replay670 idéntico (352 TP / 32 FP / 41 FN / 227 TN, 479 episodios, gold 124→12) tras los cambios de código; Playwright con inferencia CUDA real en vídeos completos positivo y negativo; configuración efectiva y lanzadores; ausencia de dependencias accidentales de `.archive`; verificación independiente al finalizar. Revertir individualmente cualquier cambio que introduzca regresiones.

## Tasks

- T1 Oleada 1 comentarios/docstrings | S1 | delegated (único escritor, sesiones sucesivas) | pendiente
- T2 Oleada 2 limpieza mecánica | S2 | delegated | pendiente
- T3 Oleada 3 parámetros sin efecto | S3 | delegated | pendiente
- T4 Oleada 4 superficie/compat | S4 | delegated | pendiente
- T5 Verificación final (suite, replay, Playwright, independiente) | S6 | parent + gentle-ai-verify | pendiente

## Log

### L1 — autorización del usuario (2026-12-13)
"Apruebo ejecutar las oleadas 1, 2, 3 y 4. Deja la oleada 5 pendiente." Decisiones: retirar `conditional_confirmation_*`, `primary_selection` y `multi_track_min_age_ns` tras confirmar que no tienen consumidores activos, actualizando schema, JSON, validaciones y documentación; conservar `description`, `schema_version`, `source_path` y `_confidence_threshold`; archivar `seleccion_primaria.py` tras confirmar ausencia de uso directo y dinámico; conservar `reset` si tiene consumidores; unificar IoU únicamente si ambas implementaciones son semánticamente equivalentes incluidos casos degenerados; no fusionar módulos ni reducir líneas artificialmente. Comentarios: lenguaje natural, breve y didáctico; conservar explicaciones útiles de geometría, temporización, decisiones y limitaciones; eliminar referencias históricas innecesarias, comentarios evidentes y obsoletos; no eliminar evidencia experimental relevante sin trasladarla a documentación; no inventar justificaciones. Checkpoint inicial, un único agente escritor y commits independientes por oleada. Suite completa, replay670 idéntico y Playwright CUDA en vídeos completos positivo y negativo tras los cambios de código. No modificar reglas, umbrales, sensibilidad, pesos, interfaz ni máquinas de estados. No entrenar ni hacer push. Jupyter fuera. Commit y push antes de empezar.

### L2 — checkpoint y censo de confirmación (2026-12-13)
- Tag local `checkpoint-pre-auditoria` en `462ba46`; rama ya sincronizada (push previo: "Everything up-to-date"). Árbol limpio salvo cachés locales no versionadas en `experiments/`.
- Censo oleada 3: los tres grupos aparecen solo en `configuracion.py` (campos `:136,139,348-351`, validaciones `:226-232,414-426`) y en `docs/MOTOR_SIMPLE_AUDITORIA.md:73`. Cero hits en scripts/tests/configs JSON.
- Spot-check oleada 4: `reset = reiniciar` sin consumidor confirmado de `PermanenciaMultiTrack` (se usa `reiniciar()`); IoU local citada en `seguimiento_postura.py:50-62` — el escritor debe localizar ambas implementaciones y comparar semántica antes de unificar.
- Auditoría previa (3 exploradores + censo AST + spot-checks): hallazgos completos en la conversación; `_confidence_threshold` NO es código muerto (corrección del spot-check).

### L3 — blast-radius incorporada al plan (2026-12-13)
- A petición del usuario se incorpora la skill `blast-radius` (disco: `.agents/skills/blast-radius/SKILL.md`): para cada cambio, identificar el hecho del que depende la seguridad y probarlo ejecutando código real, declarando el nivel alcanzado (afirmado/señalado/descartado por razonamiento/ejecutado en script/reproducido en la app) o marcándolo `unproven`.
- Aplicación: oleada 2, probe de firma/imports tras la limpieza (la suite actúa como prueba principal); oleada 3, probes que cargan los JSON reales de `configs/` con el loader verdadero tras retirar los campos y demuestran que la configuración efectiva no cambia; oleada 4, probes de imports/alias tras archivar `seleccion_primaria` (el alias retirado falla, el resto del shim conserva identidad) y comparación ejecutada de ambas IoU —incluidos casos degenerados— antes de unificar. La oleada 1 (solo comentarios) no la necesita.

### L4 — Oleada 1 ejecutada (2026-12-13)
- 9 ficheros, solo comentarios/docstrings y el mensaje de error de `config.py:93-95` («El perfil solo admite los campos declarados en el contrato.»; lógica de validación intacta). `motor_simple.py` intacto (etiquetas de sección conservadas como navegación).
- Referencias históricas retiradas: S27/F5, S27/F3, S27/F4, ADL_04, Office_23, S2, fase 3, origen acumulativo y extracción en `tipos_evento`. La cifra 4,7 % de `clasificador_postura._is_bent_over` se conserva sin procedencia de campaña; los efectos medidos en ADL_04/Office_23 se conservan sin el nombre del experimento (textos retirados citados verbatim en el handoff del escritor).
- Conservadas para decisión posterior (dudosas, no retiradas en silencio): etiquetas «Corrección C2/C3/C5», «Motor simplificado S1» e «I5» en `configuracion.py`, y «(I5)» en docstring/etiqueta de `motor_simple.py:189`.
- Verificación: suite 245 OK dos veces (antes y tras el último ajuste de texto). Spot-check del padre: diff solo prosa + mensaje autorizado; sin cambios de código.

### L5 — Oleada 2 ejecutada (2026-12-13)
- `motor_simple.py`: fuera el import `AbsentTrackTrace` (solo aparecía en el import) y el parámetro `governing` de `_remember_refs`, que el cuerpo nunca leía. Siete call sites actualizados (no uno: el escritor detectó con grep propio un octavo pase multilinea en `:558` que su primer reemplazo había dejado; corrección incluida antes de verificar).
- Probe blast-radius nivel 4 ejecutada antes/después sobre código real: `hasattr(m,'AbsentTrackTrace')` True→False y firma de `_remember_refs` sin `governing`. Hecho de seguridad declarado por el escritor y confirmado por spot-check del padre (diff limpio, 7/7 call sites, suite 245 OK).

### L6 — Oleada 3 ejecutada (2026-12-13)
- Censo re-verificado por el escritor: cero consumidores de los tres grupos en src/scripts/tests/configs (solo quedaban en `configuracion.py`); los JSON nunca llevaron esas claves (los valores «antes» eran defaults del dataclass) y no se tocaron.
- Retirados de `configuracion.py`: los 4 campos `conditional_confirmation_*` con su validación, `multi_track_min_age_ns` y `primary_selection` con las suyas (37 líneas borradas, 0 añadidas). Actualizada la frase de `docs/MOTOR_SIMPLE_AUDITORIA.md` que los listaba como ignorados.
- Probe blast-radius nivel 4: snapshots `asdict` vía loaders reales (`load_shadow_rule_settings` y `config.load_profile` para s1280) antes/después — idénticos en todo lo demás; `equal after stripping removed fields: True`. Spot-check del padre: cero residuos del nombre en el fichero, campos ausentes al cargar y valores efectivos intactos (`fall.max_gap_ns=750000000`, `multi_track_min_hits=2`). Suite 245 OK.

### L7 — Oleada 4 ejecutada (2026-12-13)
- Parte A: `seleccion_primaria.py` archivado a `.archive/src/fallmonitor/reglas/` (git mv, contenido intacto); alias retirado del shim `entrega_v2` (solo quedaba la entrada en `_SUBMODULOS`); sección nueva en `.archive/INDEX.md` con restauración. Probes: ambos imports fallan con `ModuleNotFoundError`, identidad del resto del shim `True`, cero hits en src/scripts/tests.
- Parte B: alias `reset = reiniciar` de `permanencia_multi.py` retirado tras censar todos los `.reset(`: pertenecen a `FloorTimer`, `GeometryEvaluator` y `SimpleRuleEngine`; `PermanenciaMultiTrack` solo se usa con `reiniciar()`. Sin consumidores del alias.
- Parte C: IoU unificada tras comparación ejecutada de ambas implementaciones (`postura.intersection_over_union` vs local de seguimiento) en 16 casos —solape, idénticas, disjuntas, tangentes, área cero, invertidas, coordenadas negativas—: idénticas en todos. La copia local se sustituye por `import ... as _intersection_over_union`; call sites sin cambios.
- Suite 245 OK. Spot-check del padre: diff exacto (rename contenido 0, shim −1, permanencia −3, seguimiento +1/−15) y probes re-ejecutados en limpio OK.

### L8 — Verificación final T5 y cierre (2026-12-13)
- Suite completa tras la oleada 4: 245 OK. Replay limpio independiente: TP352 FP32 FN41 TN227, episodios 479, mixtos 16, ids 2315 (off/on) y gold 12/124 — idéntico al baseline de la auditoría. Helps de `probar_camara.py`/`probar_web.py` exit 0 sin abrir cámara; cero dependencias accidentales de `.archive` (solo el test que audita el archivo y un comentario).
- Playwright con inferencia CUDA real (1280, `motor_simple_v1`, vídeos completos): Fall_17 → CAÍDA DETECTADA a los 3,2 s CONFIRMED a 14,7 fps con esqueleto completo; ADL B_M_12 → SIN CAÍDA, sin candidato ni avisos (12,2 fps en el fotograma capturado). Capturas `docs/entrega_academica/capturas/v7_adl_auditoria.png` y `v7_fall_auditoria.png`.
- Verificación independiente `gentle-ai-verify` (`ses_d90ff3a09ffeTMx6yr3l9rsukA`, solo lectura, blast-radius nivel 4) sobre `462ba46..e18a97f`: sin bloqueantes; S1–S5 MET y S6 MET salvo su propia re-ejecución de Playwright (evidencia v7 del padre, no reverificada por él) y sin red para `ls-remote` (ref local de tracking = `462ba46`). Su probe diferencial IoU propio: 200.011 casos sin una diferencia. Advisories pre-existentes anotadas, no defectos: referencia al tag del acumulativo en `motor_simple.py:3-4` (estructural, conservada) y etiquetas históricas en dos tests fuera de alcance (S5).
- Probe durable del verificador incorporada: `tests/test_iou_unificada.py` fija la equivalencia exacta entre la IoU unificada y la copia local retirada (incluidos casos degenerados). Suite final: **246 tests, 0 fallos**. Scratch del verificador retirado por el padre.
- Estado: 5 commits de oleadas/logbook + este cierre, locales sobre `462ba46`; sin push tras el checkpoint. Oleada 5 (funciones largas) queda pendiente por decisión del usuario.
