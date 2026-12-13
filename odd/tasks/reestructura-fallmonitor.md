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
- Fuera de alcance respetado: sin tocar experiments/.archive, sin mover Procesador, sin cambiar PERFIL_POR_DEFECTO, sin aplanar `reglas/`. Esas deudas quedan como F3 opcional separada.
