# Reestructuración `entrega_v2` → `fallmonitor` (dentro de `src/`)

Objetivo: sustituir el nombre heredado `entrega_v2` por `fallmonitor` manteniendo el layout `src/` y el subpaquete `reglas/`, sin tocar los experimentos históricos (shim de compatibilidad).
Rama: `feature/reestructura-src` desde `1726679` (pusheado a origin como red de seguridad antes de empezar). Tag `checkpoint-pre-reestructura`.
Plan completo: `docs/entrega_academica/PLAN_REESTRUCTURACION_SRC.md` (decisión cerrada en `2fb1497`).

## Specs

- S1 Renombre: paquete `src/entrega_v2` → `src/fallmonitor`; imports de la superficie de entrega (`src/`, `scripts/`, `tests/`) actualizados; `pyproject` nombre `fallmonitor` con entry points `fallmonitor` y alias `entrega-v2`.
- S2 Compatibilidad: shim `src/entrega_v2` con alias de módulos (`sys.modules`) para que `experiments/` y `.archive/` sigan importando sin tocar su código, con identidad de objetos preservada.
- S3 Validación: suite completa sin regresiones (mismos 4 fallos conocidos), replay670 idéntico (352/32, gold 124→12), CLI `--help` por ambos nombres, roundtrip grabar/replay, Playwright web ordinaria y censo cero fuera del shim.
- S4 Fuera de alcance: aplanar `src/`, mover `Procesador` desde `scripts/`, cambiar `PERFIL_POR_DEFECTO`, reescribir documentación histórica.

## Tasks

- T1 Renombre mecánico + pyproject + shim | S1,S2 | inline | completada (82 ficheros de superficie actualizados + shim + tests de compatibilidad)
- T2 Validación F2 (suite, replay, CLI, Playwright, censo, reindex) | S3 | inline | completada (837/4, replay idéntico, ambos CLI exit 0, Playwright ADL+caída, CodeGraph resuelve fallmonitor)
- T3 Docs: README/árbol actualizado y cierre en este logbook | S3 | inline | completada

## Log

### L1 — petición del usuario (2026-12-13)
"Ok procede haz commit push antes por si acaso" (sobre el plan de renombre presentado: renombrar dentro de `src/` mejor que aplanar; shim permanente recomendado).

### L2 — seguridad previa
- Commit `1726679` (`.gitignore`: ignora `/_recuperado-original/`, cambio del usuario) y push de `feature/entrega-academica` a origin antes de empezar: origin quedó en `1726679`.
- Rama nueva `feature/reestructura-src` + tag local `checkpoint-pre-reestructura` en ese HEAD. Rollback de la feature: borrar la rama local (nada pusheado de ella hasta validar F2).

### L3 — Ejecución F1+F2 en verde (2026-12-13)
- F1: `git mv src/entrega_v2 src/fallmonitor`; reemplazo mecánico `entrega_v2`→`fallmonitor` solo en `src/fallmonitor`, `scripts/` y `tests/` (82 ficheros); `pyproject.toml` nombre `fallmonitor` con entry points `fallmonitor` y alias `entrega-v2` al mismo `fallmonitor.cli:main`; shim nuevo `src/entrega_v2/` (__init__ con alias `sys.modules` de los 33 submódulos + __main__ delegando) para que experiments/.archive sigan importando el nombre viejo con identidad de módulos.
- F2 gates: tests focalizados 69 OK; suite completa **837 tests, mismos 4 fallos conocidos**; replay670 idéntico a la baseline (TP352 FP32 FN41, episodios 479, gold 124→12, tids 2315); `python -m fallmonitor --help` y `python -m entrega_v2 --help` exit 0; censo de texto: `entrega_v2` solo permanece en el shim y en su test de compatibilidad; CodeGraph re-sincronizado y resuelve `fallmonitor.reglas.motor_simple` (17 llamadores en superficie).
- Playwright post-renombre (web ordinaria CUDA 1280, vídeos completos): ADL fallvision SIN CAÍDA a 14,4 fps; GMDCSA24 Fall 17 CAÍDA DETECTADA (registro 3,2 s) a 14,9 fps con esqueleto completo y sin chip falso. Capturas en `docs/entrega_academica/capturas/v5_*_renombre.png`.

### L4 — Oleadas de archivo 1-4 ejecutadas y verificadas (2026-12-13)
- Oleada 1 (d9796fe): muertos en src + sus tests y dos tests dependientes vía s37. Suite 754 mismos 4.
- Oleada 2 (c257b66): tooling offline de caché + experimentacion tooling + 5 tests (incl. test_prediction_cache y test_video_sources detectados en la verificación). Suite 730 mismos 4.
- Oleada 2.5 (e1e97ef): tipos compartidos extraídos a reglas/tipos_evento.py sin cambio de comportamiento (suite 730, replay idéntico 352/32 gold 124→12).
- Oleada 3 (5f9f8f1): CLI + acumulativo archivados tras desacoplar factoría (solo motor_simple_v1, PERFIL_POR_DEFECTO=motor_simple_v1), diagnostico_sombra (muestra inline) y evaluar_reglas_cacheadas (SimpleRuleEngine). Tests s55/trazas/visor_c2 archivados con lo que ejercitaban; test_diagnostico_sombra adaptado a SimpleRuleEngine sin relajar expectativas salvo el literal de motivo del primer frame. La suite deja de mostrar los 4 fallos conocidos porque test_regresion_cama se archiva CON el FallDetector que ejercitaba (consecuencia declarada, no verde cosmético).
- Oleada 4: experiments/ versionado entero (267 ficheros) a .archive/experiments/, manifest_train670.csv reubicado en data/manifests/ (probar_web actualizado), 21 tests experimentales a .archive/tests/ (test_pose se queda: solo nombraba experiments en un método). Los no versionados (cache15, vídeos expansion120, regresion_36b junction al repo principal) no se mueven ni se tocan.
- Verificación post-archivo: suite activa 244 tests 0 fallos; replay limpio independiente del harness junctionado (stdlib+fallmonitor) TP352 FP32 FN41 TN227 episodios 479 mixtos 16 ids 2315 y gold 12/124; Playwright inferencia real en vídeos completos (ADL SIN CAÍDA 14,4 fps, Fall17 CAÍDA 3,2 s 14,9 fps, Fall_05 CAÍDA 4,0 s 14,9 fps sin fantasma ni chip falso); cacheado15 responde /lista con 670 eventos desde la ruta nueva del manifiesto; helps de probar_camara/probar_web exit 0 sin abrir cámara. Sin push en esta feature.
- Fuera de alcance respetado: sin tocar experiments/.archive, sin mover Procesador, sin cambiar PERFIL_POR_DEFECTO, sin aplanar `reglas/`. Esas deudas quedan como F3 opcional separada.

### L5 — Verificación independiente del rango (2026-12-13)
- `gentle-ai-verify` (`ses_d91271b56ffeMaOcDGMONI70d7`, solo lectura) sobre `1726679..b6f2705`: sin bloqueantes; rename/shim, oleadas 1–4, extraction 2.5 y no-push MET. Reverificó suite (244 OK en scratch), replay limpio y gold por su cuenta, diff del motor desde la extracción vacío, y que no queda ningún import vivo de módulos archivados. Corrección factual a L2/L3: el renombre (`983cc22`) está dentro del rango, no en la base `1726679`; sin efecto funcional.
- Probe durable del verificador incorporada como `test_allowlist_solo_motor_simple` en `tests/test_motor_prueba.py` (allowlist solo `motor_simple_v1`, default y `ValueError`). Suite activa tras la probe: **245 tests, 0 fallos** (re-ejecutada en limpio). README actualizado a 245 y matiza en tiempo pasado los 4 rojos cama (línea de limitaciones); nota de sucesor en `INFORME_V2.md` para que sus «831 tests» se lean como foto de v2.
- No reverificado por el verificador (evidencia del padre en capturas v5/v6): Playwright en vivo y cámara física. Sin push: rama 8 commits por delante, tip remoto sigue en `c32df9e`.
