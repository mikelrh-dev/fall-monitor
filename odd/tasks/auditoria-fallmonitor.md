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
