# Informe final de entrega — `feature/entrega-academica`

Preparación académica de `fall-monitor-simplificado` y coherencia
cámara/vídeo, preservando las prestaciones del motor. Logbook completo:
`odd/tasks/entrega-academica-coherencia-camara-video.md`.

## 1. Commits de la rama (locales, sin push)

Base `f9fd183` (motor simple consolidado, ya publicado en
`origin/feature/motor-simplificado` antes de este objetivo):

| Commit | Contenido |
|---|---|
| `88eebad` | Fase 0: checkpoint, tags y registro inicial |
| `94717ac` | Fase 1 lote 1: 15 calibraciones provisionales a `.archive/` |
| `aabd138` | Fase 1 lote 2: 21 docs históricos + scripts de diagnóstico a `.archive/` |
| `f9dcc6c` | Fase 3: rejilla temporal unificada en cámara-web (`--camara`) |
| `a6c2f38` | Fase 2: diagnóstico cámara vs vídeo (trazado + simulación) |
| `f3dc271` | T9/T10: comparativa excepción SENTADO y mixtos del replay |
| `f5c343a` | Fix `--help` en consola Windows cp1252 |
| `853844f` | T4: README de entrega y comentarios de lanzadores |
| `01cdf6d` | T11: verificación Playwright CUDA y lanzadores |
| (este informe + tests probe) | T12: cierre con verificación independiente y probes durables como tests |

Sin cambios en esta rama a: lógica del motor
(`src/entrega_v2/reglas/motor_simple.py`), configuración de reglas
(`configuracion.py`, `filtro_estatico.py`), perfil habitual
(`configs/motor_simple_v1_experimental.json`) ni pesos. Verificable con
`git diff --name-only f9fd183..HEAD`.

## 2. Seguridad y checkpoint (Fase 0)

- Tag histórico `historico/99ba025` (referencia `99ba025`, no ancestro de
  HEAD: variante det0.65 hermana de `bdd6547`), tag
  `checkpoint-entrega-fase0` en `f9fd183`.
- Bundle verificado (`is okay`): `C:\Users\mikel\AppData\Local\Temp\opencode\entrega-academica-checkpoint\fall-monitor-simplificado-checkpoint-f9fd183.bundle`.
- No versionados preservados en su sitio (sin duplicar pesados), con
  manifiesto y hashes de la carpeta pequeña en
  `…\entrega-academica-checkpoint\MANIFIESTO_UNTRACKED_FASE0.txt`:
  `cache15/` (670 fich., 201,7 MB), `expansion120/videos/` (80 fich., 547,8 MB),
  `regresion_36b/` (14 fich., 3,8 MB).

## 3. Inventario de archivado (Fase 1)

`.archive/INDEX.md` es el inventario operativo (original, destino, motivo y
restauración por lote). Resumen: lote 1 = 15 configs
`provisional_train_calibration*.json`; lote 2 = 21 docs históricos, la pareja
`diagnosticar_cache_train.py` + su CSV, `seleccionar_eventos_diagnostico.py`
y la config multitrack provisional. 40 ficheros en total, cero referencias de
ejecución verificadas antes de mover, regresión idéntica tras cada lote.

Se quedan en su sitio como dudosos (documentados en el INDEX): la cadena
`experiments/s41…s49` (referencias cruzadas y desde H6),
`experiments/motor_simplificado/` (refs internas y generadores de perfiles),
y cuatro docs solo enlazados en comentarios/docstrings
(`DIAGNOSTICO_VISOR_WEB`, `EVALUACION`, `INFORME_PROGRESO`,
`PROPUESTAS_ESTRUCTURALES_S26`; no se cargan en ejecución ni tests, se
quedan como documentación conceptual vigente —precisión corregida tras la
verificación independiente T12, ver §6).

## 4. Métricas antes/después

Replay sobre caché 15 FPS `f2d423dc…` (670 eventos = 652 binarios + 18 mixtos):

| Medición | Antes (base) | Después (esta rama) |
|---|---|---|
| Suite `99ba025` (histórico) | 819 tests, 4 fallos (familia cama) | — |
| Suite final HEAD | — | 824 tests (+2 rejilla de cámara, +3 probes T12), **mismos 4 fallos**, cero nuevos |
| Replay binario (perfil v1) | Fase 0 @`f9fd183`: TP352 FP32 FN41 TN227 | Idéntico esperado (motor intacto); reconfirmado por el verificador en §6 |
| Replay sin excepción SENTADO (histórico) | TP359 FP38 FN34 | Decisión T9: mantener la excepción (ver Fase 2 §7) |
| Mixtos (18 `urfall__fall-*`) | 16/18 con predicción | Idéntico en ambas variantes |
| Cadencia (simulación, FASE2) | regular 352/32 | stride2 344/29; burst 1 s 269/28 (sensibilidad demostrada) |
| Playwright CUDA 1280 (T11) | — | Caída confirmada en vídeo fall (19,2 fps proceso); ADL sin caída (13,9 fps); consola 0 errores |

La suite completa final se reproduce desde el repo solo; el replay exige los
artefactos locales no versionados del §2 (limitación en §7).

## 5. Causas, soluciones y limitaciones

Detalle completo en `FASE2_DIAGNOSTICO.md`. Causas demostradas:
**C1** la cadencia de entrega degrada el resultado con detecciones idénticas;
**C2** un hueco >0,75–1 s mata la candidata; **C3** la ruta web-cámara no
aplicaba rejilla temporal (corregido en `f9dcc6c`, TDD RED→GREEN, mismo
`_MuestreadorVideo` que el vídeo). Solución menor adicional: `--help` ya no
rompe en cp1252 (`f5c343a`).

Limitaciones abiertas, declaradas: familia «acostarse/moverse en cama»
(4 tests rojos preexistentes, sin corrección generalizable medida);
caídas frontales desde sentado con poco descenso de cadera en imagen pueden
no activar por la excepción pareada (7 TP en replay, decisión T9 de mantener);
efecto de `imgsz` 640 (cámara) vs 1280 (vídeo) sin medir (H1); frecuencia
real de stalls en cámara sin medir —exige sesión física no autorizada— (H3);
sin recall de aceptación ni métricas de campo (todo lo anterior es replay
sobre train cacheado y verificación en vídeo).

## 6. Verificación independiente (T12)

Veredicto del verificador independiente `gentle-ai-verify`
(sesión `ses_d931850f2ffeJUs4G4Axd5FRZO`) sobre `f9fd183..01cdf6d`, con probes
ejecutadas por él (suite 821→recontada con los probes nuevos en §4, replay
TP352/FP32 gold 124→12, suite del worktree `99ba025` 819/4 con los mismos
4 nombres, `--help` exit 1 en `f9fd183` y exit 0 en HEAD):

- **S1–S4 PASS; S5 PASS; S6 PASS con cláusulas no reverificadas**
  (la corrida Playwright en vivo queda documentada con capturas, no
  re-ejecutada por el verificador; rutas de cámara sin ejecutar por S7);
  **S7 PASS** (sin push, sin cambios a pesos/dependencias/motor);
  **S8 PASS**; **S9 PENDING** (animaciones HyperFrames = T13, último).
- **Bloqueantes: ninguno.** Avisos: el total de episodios difiere entre
  herramientas con idénticos TP/FP/FN/TN (461 binarios + 16 mixtos = 477 en
  el replay; son definiciones de conteo distintas, ya separadas en Fase 2 §8)
  y ediciones concurrentes del padre durante la verificación (este informe
  y el INDEX, integrados aquí).
- Sus dos probes durables quedan como tests de regresión en este commit:
  `AyudaConsolaWindowsTest` (cp1252) y `tests/test_archivo_entrega.py`.
- Precisión corregida tras la verificación: los 4 docs dudosos del INDEX se
  enlazan solo en comentarios/docstrings; no son dependencias de ejecución
  (§3). El scratch temporal del verificador se retiró; el worktree del
  baseline `99ba025` también (el commit y su tag permanecen en el repo).
- Nota de método: `_shared/verify-method.md` no está instalado en este
  runtime (buscado en las rutas de skills); el verificador usó la lista de
  probes del logbook como método, declarado en su retorno.

## 7. Hashes y rutas de ejecución

- Pesos: `models/best.pt` SHA256
  `62BB56EA4D5C3D2969BB4418CCFB99CB705412F8B87EFF5B1FA260E8494E855D`
  (7.922.734 bytes; local, ignorado por `*.pt`).
- Vídeo habitual: `lanzadores\probar_web_simple.bat` (doble clic) o
  `python scripts\probar_web.py --pesos models\best.pt --dispositivo cuda --perfil motor_simple_v1 --conf 0.10 --fps-objetivo 15 --tolerar-huecos --puerto 8765 --abrir`
  (añade `--imgsz 1280 --carpeta <videos>` para explicitar; ver T11).
- Cámara local: `lanzadores\probar_camara.bat`. Móvil: `probar_web_camara.bat` + `config_camara.txt`.
- Tests: `python -m unittest discover -s tests` (4 fallos conocidos, §4).
- Documentación de entrega: `docs/entrega_academica/` (este informe,
  `ESTADO_FASE0.md`, `FASE2_DIAGNOSTICO.md`, `VERIFICACION_T11.md`, `capturas/`).
- Animación de entrega (T13): `docs/entrega_academica/animacion/detector-caidas.mp4`
  (26 s, HyperFrames; fuente `animacion/index.html` + componente `chart-story`
  del registro, capturas T11 en `animacion/assets/`).
- Rama publicada: esta rama es **local** (sin push, por restricción del
  objetivo); la base `feature/motor-simplificado` sí está en GitHub.
