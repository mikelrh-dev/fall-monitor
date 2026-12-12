# S50 — Consolidar sin perder reproducibilidad

Objetivo: inventariar todas las variantes de la segunda etapa (aceptadas, exploratorias, dominadas, fallidas, sin evidencia), aislar el código experimental fuera del camino activo, retirar del camino activo lo inútil sin borrar históricos ni datos/modelos, y dejar una Pareto actualizada con candidatas fijas comparadas sin mezclar pooled OOF con perfil único.

## Specs
- S1 (PLAN_MAESTRO S50): «Inventariar variantes aceptadas, exploratorias, dominadas, fallidas y sin evidencia; aislar código experimental, retirar del camino activo lo inútil, documentar reproducción histórica. No borrar históricos, datos, modelos ni cambios ajenos. Eliminar código propio redundante solo con rollback verificable y tests. Conservar configuración y scripts necesarios para replay de resultados. Pareto actualizada; comparar candidatas fijas y no mezclar pooled OOF con perfil único.»

## Tasks
- T230 (F0) Inventario por variante con estado y evidencia (payload/logbook) — S1 — padre inline.
- T231 (F1) Auditoría de camino activo (qué imports/configs usa el visor hoy; confirmar que nada experimental está cableado) con CodeGraph+grep — S1 — padre inline + explorer si hace falta.
- T232 (F2) Documento de consolidación `docs/S50_CONSOLIDACION.md` (inventario, Pareto, reproducción, limpieza recomendada sin ejecutar borrados) + cierre en PROGRESO/INFORME/Engram — S1 — padre inline.

## Log
### L1 — Plan previo registrado antes de ejecutar (protocolo §2–§3)
- Hipótesis de trabajo: el camino activo es exactamente C2-en-visor + defaults de producción intactos, y todo lo demás (candidatas S27–S29, módulo zonas S31, adaptador S37, experimentos S40–S49) vive fuera de él; se falsaría si algún import/config del visor referencia una candidata o módulo experimental. La auditoría F1 lo comprueba con evidencia (grep/CodeGraph de imports del visor + diff de configs activas).
- Alcance y límites: NO se borra nada en S50 (sin autorización de borrado; «registrar inventario de limpieza» del plan de etapa). NO se commitea (sin permiso). NO se promueve ninguna candidata. La Pareto fija compara SOLO perfiles únicos deterministas evaluados por evento (BASE, C2, c8, c8gap, shift20, trunk20, y —etiquetados aparte como OOF anidado, nunca mezclados en la misma frontera— baselines/MIL de S32/S43 a sus umbrales inner), con permanencia fija 194/217+43 como guarda separada.
- Inventario esperado (a confirmar en F0 contra payloads/logbooks, no de memoria): aceptada-activa C2 (visor); exploratorias sin promover c8 (S27), c8gap (S28), shift20 y trunk20 (S29, gate-pass in-sample); mecanismo sin cablear zonas (S31) y adaptador runtime (S37); fallidas/verificadas S30 (no resuelta), S32 (ML negativo), S43 (MIL ranking+, puerta−), S45 (medición negativa), S46 (puerta jitter FAIL); omitidas S47/S48 (condicionales sin justificar); diagnósticos S41/S42/S44/S49 (sin cambio de lógica); garantías S35/S40.
- Herramientas: CodeGraph (callers/imports del visor), grep acotado, shell git (inventario de ficheros), lectura de logbooks/payloads. Sin ejecución de suites salvo la verificación final de cierre (suite fresca en S52; en S50 basta comprobar que `git diff` de tracked en src/configs sigue vacío).
- Skills: las ya cargadas en esta sesión (computer-vision-scientist para la Pareto/leakage, verification-before-completion para no afirmar sin evidencia).
- Riesgos: declarar «retirado del camino activo» sin probar imports (mitigado: evidencia path:line del grafo de imports del visor); mezclar OOF con perfiles únicos en la Pareto (mitigado: tablas separadas y etiquetadas); proponer borrados (solo inventario recomendado, sin ejecutar).
- Verificación: spot-checks del padre (hashes de configs activas vs HEAD, lista de imports) — al ser consolidación documental sin cambios de código, el verificador independiente queda para S52 (auditoría completa con suite), según el plan de etapa.
- Risk: none (documental).

### L2 — Ejecución y cierre de S50
- Auditoría del camino activo (padre): visor → `motor_prueba.py:13` → `configs/visor_prueba.json` (única ruta); 0 referencias a candidatas/zonas/adaptador en `scripts/`; en `src/` solo la definición del módulo de zonas (sin importadores); `git diff HEAD -- src configs scripts` vacío.
- Documento creado: `docs/S50_CONSOLIDACION.md` (inventario por variante con evidencia, Pareto de perfiles únicos C2→shift20→trunk20 separada de resultados OOF, comandos de reproducción por fase, inventario de limpieza recomendado SIN ejecutar borrados).
- Sin tests nuevos de código (no hay cambios de código); la suite fresca completa queda para S52 según el plan de etapa.
- Decisión: **S50 completada** (consolidación documental). Siguiente acción exacta: S51 selector opt-in con plan previo propio (logbook S51) antes de tocar scripts.
- Risk: none.
