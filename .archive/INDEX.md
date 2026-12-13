# .archive — contenido histórico fuera de la entrega activa

Este directorio guarda contenido histórico que no hace falta para ejecutar,
probar ni reproducir el motor actual. Nada se elimina: todo lo archivado
sigue en el repositorio, bajo `.archive/` espejando su ruta original, y puede
restaurarse en cualquier momento.

## Procedimiento de restauración

Parcial (un fichero):

```powershell
git mv .archive/<ruta-original> <ruta-original>
```

Completa (un lote entero): revertir el commit del lote, o mover cada fila de
su tabla de vuelta con el mismo comando. Tras restaurar, ejecutar la suite
(`python -m unittest discover -s tests`) para confirmar.

## Criterio de archivado (Fase 1)

Un bloque solo se mueve si el censo de referencias demuestra **cero
referencias de ejecución** desde fuera del bloque en todo el repo
(`.py/.bat/.json/.toml/.txt/.ps1/.html`, incluidos tests, lanzadores y
`src/`), además de cero referencias desde las superficies core
(lanzadores, scripts runtime, tests, docs raíz). Las menciones en
documentación histórica (`.md`) no bloquean, pero quedan registradas.
Los elementos dudosos se quedan en su sitio y se anotan abajo.

## Lote 1 — calibraciones provisionales por etapas (2026-12-13)

Perfiles `provisional_train_calibration*`: calibraciones intermedias del
modelo provisional por etapas (2–13). Superadas por el perfil definitivo y
por `motor_simple_v1`; ningún código, test, lanzador ni config activa los
referencia (verificado: 0 referencias de ejecución en todo el repo; única
mención narrativa en `odd/tasks/fall-rule-engine.md`). Restauración:
`git mv .archive/configs/<fichero> configs/<fichero>`.

| Original | Destino en .archive | Motivo |
|---|---|---|
| `configs/provisional_train_calibration.json` | `.archive/configs/provisional_train_calibration.json` | Etapa base provisional superada; sin referencias de ejecución |
| `configs/provisional_train_calibration_stage2.json` | `.archive/configs/provisional_train_calibration_stage2.json` | Idem, etapa 2 |
| `configs/provisional_train_calibration_stage3.json` | `.archive/configs/provisional_train_calibration_stage3.json` | Idem, etapa 3 |
| `configs/provisional_train_calibration_stage4.json` | `.archive/configs/provisional_train_calibration_stage4.json` | Idem, etapa 4 |
| `configs/provisional_train_calibration_stage5.json` | `.archive/configs/provisional_train_calibration_stage5.json` | Idem, etapa 5 |
| `configs/provisional_train_calibration_stage6.json` | `.archive/configs/provisional_train_calibration_stage6.json` | Idem, etapa 6 |
| `configs/provisional_train_calibration_stage7.json` | `.archive/configs/provisional_train_calibration_stage7.json` | Idem, etapa 7 |
| `configs/provisional_train_calibration_stage8.json` | `.archive/configs/provisional_train_calibration_stage8.json` | Idem, etapa 8 |
| `configs/provisional_train_calibration_stage9.json` | `.archive/configs/provisional_train_calibration_stage9.json` | Idem, etapa 9 |
| `configs/provisional_train_calibration_stage10.json` | `.archive/configs/provisional_train_calibration_stage10.json` | Idem, etapa 10 |
| `configs/provisional_train_calibration_stage11.json` | `.archive/configs/provisional_train_calibration_stage11.json` | Idem, etapa 11 |
| `configs/provisional_train_calibration_stage12.json` | `.archive/configs/provisional_train_calibration_stage12.json` | Idem, etapa 12 |
| `configs/provisional_train_calibration_stage13_frontier.json` | `.archive/configs/provisional_train_calibration_stage13_frontier.json` | Idem, etapa 13 frontier |
| `configs/provisional_train_calibration_stage13_timing.json` | `.archive/configs/provisional_train_calibration_stage13_timing.json` | Idem, etapa 13 timing |
| `configs/provisional_train_calibration_stage13b_frontier.json` | `.archive/configs/provisional_train_calibration_stage13b_frontier.json` | Idem, etapa 13b frontier |

## Lote 2 — documentación histórica y scripts de diagnóstico (2026-12-13)

Verificado con `git grep` en todo el repo: cero referencias de ejecución
(`.py/.bat/.json`) a estos ficheros desde fuera del lote. Cuatro docs con
sí referencias de ejecución quedan en su sitio (ver dudosos). Restauración:
`git mv .archive/<ruta> <ruta>` por fichero o revert del commit del lote.

| Original | Destino en .archive | Motivo |
|---|---|---|
| `docs/AUDITORIA_ESTADO_PROYECTO.md`, `docs/AUDITORIA_OLEADA0.md`, `docs/AUDITORIA_OLEADAS_1_7.md`, `docs/FASE4_MODELO_DEFINITIVO.md`, `docs/FASE5_COMPARATIVA_NANOS.md`, `docs/FASE6_DIAGNOSTICO_RECALIBRACION.md`, `docs/EXPERIMENTACION_TEMPORAL.md`, `docs/OPTIMIZACION_S25.md`, `docs/PLAN_AUDITORIA.md`, `docs/PLAN_AUTONOMO_S40_S52.md`, `docs/PLAN_INTEGRACION_RUNTIME.md`, `docs/PLAN_MAESTRO.md`, `docs/PLAN_MAESTRO_S40_S52.md`, `docs/PLAN_NOCTURNO.md`, `docs/PROTOCOLO_EJECUCION.md`, `docs/PROTOCOLO_S40_S52.md`, `docs/PROGRESO_S40_S52.md`, `docs/S27_RESULTADOS.md`, `docs/S39_INFORME_CONSOLIDADO.md`, `docs/S50_CONSOLIDACION.md`, `docs/S52_INFORME_CONSOLIDADO.md` (21) | `.archive/docs/` (mismo nombre) | Auditorías/planes superados de oleadas anteriores; sin referencias de ejecución; la verdad vigente vive en README/MOTOR_BASELINE/logbooks |
| `scripts/diagnosticar_cache_train.py` + `data/manifests/diagnostico_eventos_train.csv` | `.archive/scripts/` + `.archive/data/manifests/` | Pareja histórica de diagnóstico de la caché clásica 8 FPS (`b2c1b714`); el script escribe ese CSV; sin uso en tests ni rutas habituales |
| `scripts/seleccionar_eventos_diagnostico.py` | `.archive/scripts/seleccionar_eventos_diagnostico.py` | Selección provisional de eventos para diagnóstico visual (caché antigua); sin referencias entrantes |
| `configs/provisional_train_multitrack_real_2026-12-11.json` | `.archive/configs/provisional_train_multitrack_real_2026-12-11.json` | Perfil provisional multitrack superado; solo menciones narrativas en docs/odd |

## Lote 3 — diagnóstico de caché, spec superado, reproductor legacy y logbooks antiguos (2026-12-13, v2 T9)

Censo v2 propio (`censo_v2`, superficies core actuales + verificación
whole-repo de ejecución): cero referencias de ejecución desde fuera del
lote para cada bloque. Restauración: `git mv .archive/<ruta> <ruta>`.

| Original | Destino en .archive | Motivo |
|---|---|---|
| `docs/DIAGNOSTICO_CACHE_TRAIN.md` | `.archive/docs/DIAGNOSTICO_CACHE_TRAIN.md` | Diagnóstico de la caché clásica cuyo script se archivó en el lote 2; sin referencias |
| `docs/superpowers/specs/2026-12-10-web-rule-tracking-experiment-design.md` | `.archive/docs/superpowers/specs/2026-12-10-web-rule-tracking-experiment-design.md` | Spec de experimento superado; sin referencias |
| `scripts/probar_videos.py` | `.archive/scripts/probar_videos.py` | Reproductor legacy anterior a probar_web (rutas y pesos obsoletos en su cabecera); cero referencias en tests, lanzadores ni docs vigentes |
| `odd/tasks/fall-rule-engine-s27.md`, `s28`, `s30`, `s31`, `s35`, `s37`, `s39`, `s40`, `s41`, `s42`, `s47`, `s48`, `s49`, `s50`, `s51`, `s52` (16) | `.archive/odd/tasks/` (mismo nombre) | Logbooks históricos sin referencias entrantes. Se quedan en su sitio los que citan scripts de experimentos vivos (s29, s32, s43–s46) y los logbooks corrientes |

## Oleada 1 — módulos muertos en src (2026-12-13, v2)

Cero importadores en la superficie viva (`src/`+`scripts/`+`tests/`),
verificado por censo AST y CodeGraph antes del movimiento. Se retiran
también los dos tests experimentales que dependían de `zonas_superficie`
vía `experiments/s37` (`test_adaptador_runtime_s37`,
`test_selector_perfiles_s51`), que quedaban en error de import.
Restauración: `git mv .archive/<ruta> <ruta>` y reponer las 4 entradas
en el shim `src/entrega_v2/__init__.py`.

| Original | Destino en .archive | Motivo |
|---|---|---|
| `src/fallmonitor/reglas/evaluation_rules.py` | `.archive/src/fallmonitor/reglas/evaluation_rules.py` | Solo lo usa su test; sin importadores en src/scripts |
| `src/fallmonitor/reglas/geometria_compartida.py` | `.archive/src/fallmonitor/reglas/geometria_compartida.py` | Solo 1 experimento; la geometría viva está en `postura.py`/`visor_comun` |
| `src/fallmonitor/reglas/zonas_superficie.py` | `.archive/src/fallmonitor/reglas/zonas_superficie.py` | Solo su test s31 y 1 experimento |
| `src/fallmonitor/reglas/sincronia_operativa.py` | `.archive/src/fallmonitor/reglas/sincronia_operativa.py` | Solo 2 experimentos |
| `tests/test_evaluation_reglas.py`, `tests/test_zonas_superficie_s31.py` | `.archive/tests/` (mismo nombre) | Tests de los módulos anteriores |
| `tests/test_adaptador_runtime_s37.py`, `tests/test_selector_perfiles_s51.py` | `.archive/tests/` (mismo nombre) | Dependían de `zonas_superficie` vía `experiments/s37`; se mueven con la oleada para dejar la suite en verde |

## Oleada 2 — tooling offline de caché (2026-12-13, v2)

Generación/evaluación offline de cachés: no lo usan los lanzadores
habituales. Se quedan en su sitio `scripts/evaluar_reglas_cacheadas.py`
(lo importa `probar_web` en modos cacheados) y
`experimentacion/predicciones.py` (rejilla de muestreo equivalente).
Verificado con grep en la superficie viva antes de mover; la suite baja
de 754 a 730 tests por los 5 tests archivados, mismos 4 fallos conocidos.

| Original | Destino en .archive | Motivo |
|---|---|---|
| `scripts/cache_video_predictions.py`, `scripts/preparar_dataset_temporal.py` | `.archive/scripts/` (mismo nombre) | Tooling de generación de cachés offline |
| `src/fallmonitor/experimentacion/dataset_temporal.py`, `fuentes_video.py`, `prediction_cache.py` | `.archive/src/fallmonitor/experimentacion/` (mismo nombre) | Librería solo usada por el tooling anterior |
| `tests/test_temporal_dataset.py`, `test_temporal_dataset_cli.py`, `test_temporal_prediction_input.py`, `test_video_sources.py`, `test_prediction_cache.py` | `.archive/tests/` (mismo nombre) | Tests de los módulos/scripts anteriores |

## Oleada 3 — CLI y motor acumulativo (2026-12-13, v2)

Retirada de la superficie vigente tras extraer los tipos compartidos a
`reglas/tipos_evento.py` (oleada 2.5, comportamiento idéntico: suite y
replay sin cambios). La factoría `scripts/motor_prueba.py` queda solo con
`motor_simple_v1` (default incluido) y `diagnostico_sombra` /
`evaluar_reglas_cacheadas` ya no dependen del motor sombra. Al archivarse
`test_regresion_cama_36b117d` con el `FallDetector` que ejercitaba, la
suite activa deja de mostrar los 4 fallos conocidos: es la consecuencia
declarada de retirar el acumulativo, no un verde cosmético.

| Original | Destino en .archive | Motivo |
|---|---|---|
| `src/fallmonitor/cli.py`, `app.py`, `source.py`, `telemetry.py`, `evaluation.py`, `__main__.py`, `reglas/motor_sombra.py`, `reglas/evento_caida.py`, `reglas/resolucion_perfiles.py` (9) | `.archive/src/fallmonitor/` (mismo nombre) | Superficie CLI y acumulativo opt-in retirados; los tipos que usa el motor simple viven en `reglas/tipos_evento.py` |
| `src/entrega_v2/__main__.py` | `.archive/src/entrega_v2/__main__.py` | Delegaba en el CLI retirado |
| `configs/candidata_*.json` (14), `visor_prueba.json`, `visor_base_definitivo.json`, `motor_estricto_original_experimental.json`, `motor_simplificado_s1/s2_experimental.json` (19) | `.archive/configs/` (mismo nombre) | Perfiles acumulativos/candidatas fuera de la allowlist vigente |
| `tests/test_cli.py`, `test_app.py`, `test_source.py`, `test_telemetry.py`, `test_evaluation.py`, `test_motor_sombra.py`, `test_evento_caida.py`, `test_regresion_cama_36b117d.py`, `test_confirmacion_condicionada_s27.py`, `test_tracks_ausentes_s27.py`, `test_secuencia_transicion_s27.py`, `test_visor_config_c2_s26.py`, `test_trazas_cache_tracks.py`, `test_agrupacion_duplicadas_s55.py`, `test_agrupacion_duplicadas_probes_s55.py` (15) | `.archive/tests/` (mismo nombre) | Tests exclusivos del CLI/acumulativo o que dependían de él vía `experiments/s25` |

## Oleada 4 — árbol `experiments/` completo (2026-12-13, v2)

Los 267 ficheros versionados de `experiments/` pasan a
`.archive/experiments/` espejando rutas, porque solo valen como
información documental. Excepción: `manifest_train670.csv` se reubica en
`data/manifests/` (lo lee el modo cacheado15 del visor, actualizado en
`scripts/probar_web.py`). Los 21 tests experimentales que importaban
módulos de `experiments/` se mueven con ellos a `.archive/tests/`
(`test_pose.py` se queda: solo mencionaba la palabra en un nombre de
método). Los directorios **no versionados** dentro de `experiments/`
(`cache15/`, `expansion120/videos/`, `regresion_36b/`) no se mueven: son
datos locales, no código versionado.

Restauración con dependencias cruzadas: ejecutar un experimento que
importaba el acumulativo exige restaurar también la oleada 3
(`git mv .archive/src/fallmonitor/... src/fallmonitor/...` y reponer sus
entradas en el shim `src/entrega_v2/__init__.py`).

## Auditoría `src/fallmonitor` (2026-12-13) — oleada 4: superficie/compat

`seleccion_primaria` queda sin consumidores activos en la superficie viva
(`src/`+`scripts/`+`tests/`): el censo con rg solo encuentra el registro del
shim `src/entrega_v2/__init__.py:35` y un consumidor ya archivado. Se retira
su alias del shim.
Restauración: `git mv .archive/src/fallmonitor/reglas/seleccion_primaria.py src/fallmonitor/reglas/seleccion_primaria.py`
y reponer `"reglas.seleccion_primaria"` en `_SUBMODULOS` del shim.

| Original | Destino en .archive | Motivo |
|---|---|---|
| `src/fallmonitor/reglas/seleccion_primaria.py` | `.archive/src/fallmonitor/reglas/seleccion_primaria.py` | Sin consumidores activos en src/scripts/tests; solo alias del shim y consumidor archivado |

## Explícitamente NO archivado (dudoso, actualizado en v2)

- `experiments/motor_simplificado/` y la cadena `experiments/s41…s49`:
  archivados en la oleada 4 (arriba), con la restauración y sus
  dependencias cruzadas documentadas allí. Esta nota queda como histórico
  de por qué se mantuvieron en su sitio hasta la v2.
- Docs enlazados solo en comentarios/docstrings (verificado por
  `git grep` en T12): **ninguno se carga en tiempo de ejecución ni en
  tests**; se quedan como documentación conceptual vigente, no por
  dependencia de código. `docs/DIAGNOSTICO_VISOR_WEB.md` (mención en el
  docstring de `scripts/visor_comun.py`), `docs/EVALUACION.md` (docstring
  de `src/entrega_v2/evaluation.py`), `docs/INFORME_PROGRESO.md`
  (comentarios en `tests/test_recalibracion_s29.py` y scripts s29/s32),
  `docs/PROPUESTAS_ESTRUCTURALES_S26.md` (comentarios en scripts de s27).
- `docs/entrega_academica/ESTADO_FASE0.md` y el logbook vigente en
  `odd/tasks/`: son documentación actual de la entrega (el censo los marcó
  por falta de referencias entrantes, que no es criterio de archivado).
- `configs/provisional_train_multitrack_real_2026-12-11.json`: se movió en
  el lote 2 (está en `.archive/configs/`); esta nota era del lote 1.
- Decisiones finales de la v2 (T9, censo v2 + lectura de rutas):
  la cadena `experiments/s41…s49` se queda entera en su sitio —cada script
  fija `ROOT` con `parents[2]` y lee salidas de grupos anteriores, así que
  moverla por piezas la rompe, y s41 tiene entrante desde H6—;
  `experiments/motor_simplificado/` se queda (generadores de perfiles y
  trazas de expansion120 con referencias internas y desde el core);
  `scripts/procedencia/` se queda (copias de procedencia declaradas para
  comprobar el origen de los keypoints sin salir del paquete);
  la documentación de producto (`SPEC`, `FUENTES`, `GUION_DEFENSA`,
  `CUMPLIMIENTO_RETO`, `PLAN_CUMPLIMIENTO_RETO`, `MODELOS`,
  `DEFINICION_CAIDA`, `EVALUACION`, `MOTOR_SIMPLE_AUDITORIA`,
  `POSTURAS_Y_EVENTOS_REGLAS`) se queda como parte de la entrega;
  `configs/demo_synthetic.json`, `experimental_rules.json` y
  `visor_base_definitivo.json` se quedan por referencias vigentes;
  `scripts/evaluar_reglas_cacheadas.py`, `cache_video_predictions.py` y
  `preparar_dataset_temporal.py` se quedan como tooling con referencias.
