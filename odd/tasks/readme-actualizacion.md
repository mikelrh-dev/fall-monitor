# Actualización del README: contenido alineado con la app actual

Objetivo: corregir el README contra el código verificado y sustituir capturas/GIF de la app por contenido nuevo generado con el visor real y HyperFrames. Rama: `feature/reestructura-src`. Entrega: cambios locales sin commit (AGENTS.md del proyecto: no commits sin petición expresa). Runner de tests: `python -m unittest discover -s tests` con `PYTHONPATH=src;scripts` usando `C:\Users\mikel\anaconda3\envs\pia-gpu\python.exe` (el intérprete que los lanzadores ya contemplan; no se instala nada).

**Goal:** README consistente con lo implementado; imágenes y GIF de portada generados de nuevo desde la aplicación actual.
**Architecture:** verificación → instalación de entorno → capturas del visor vía snapshots MCP → regeneración del GIF en el proyecto HyperFrames existente → corrección del README → verificación de cierre. Todo secuencial e inline (sin trigger de writer: las tareas dependen unas de otras).
**Tech Stack:** Python 3.12 + `requirements.txt` (torch cu132, ultralytics, opencv), visor `scripts/probar_web.py`, HyperFrames 0.10.40 en `docs/entrega_academica/animacion/`.
**Spec:** este documento (aprobado por el usuario: «Autorizar todo (Recommended)»).

## Global Constraints

- `frozen/` es solo lectura; no se toca.
- Salidas de entrenamiento intocables: `runs/pose_split_v4/n1280_split_v4_lr001_final/results.png`, `docs/readme-assets/entrenamiento_results.png`, `docs/readme-assets/entreno_metricas_recorte.png` y demás evidencia de experimentos.
- Sin extracción de frames con ffmpeg (AGENTS.md §4). Autorizado solo: snapshots MCP del visor en marcha y conversión mp4→gif del render HyperFrames.
- Solo se sustituyen: `docs/entrega_academica/capturas/t11_caida_gmdcsa17_1280.png`, `docs/entrega_academica/capturas/t11_adl_1280.png`, `docs/entrega_academica/animacion/detector-caidas.gif` (+su mp4), y `docs/readme-assets/vivo_*.png` solo si la comparación muestra UI vieja.
- El visor web no es el runtime evaluado (`scripts/probar_web.py:1839-1840`); `LYING` no evidencia caída confirmada. El README no debe atribuir al visor lo archivado en `.archive/`.
- Árbol ya sucio antes de empezar (baseline): `configs/motor_simple_v1_experimental.json`, `scripts/evaluar_reglas_cacheadas.py`, `src/fallmonitor/reglas/{configuracion,motor_simple}.py`, `tests/test_motor_simple.py` modificados y `experiments/`, `prueba/`, `logs/`, `docs/reproducibilidad/` sin trackear. Nada de eso se toca ni se revierte.
- Sin commits salvo petición expresa del usuario.

## Review Focus

- Clip de caída equivocado o estado no confirmado en la captura: la captura debe mostrar CONFIRMED, no solo tumbado.
- Clip ADL en el que la permanencia sí confirme caída: debe mostrar permanencia contando sin confirmar.
- Entorno CPU por defecto: cualquier captura debe salir del régimen CUDA documentado (1280, conf 0,10, 15 FPS objetivo).
- Cifra de tests copiada del README viejo sin ejecutar: solo se escribe lo observado en `.venv`.
- GIF regenerado desde assets viejos `t11-*.png` sin actualizar: las copias en `animacion/assets/` se actualizan con las capturas nuevas.

## Specs

- S1: «El readme no es consistente con el estado actual de la aplicacion.»
- S2: «genera nuevo contenido tanto de imagenes como de gif y sustituye»
- S3: «(las salidas de entrenamiento y eos no...dejalo» — las salidas de entrenamiento no se sustituyen.
- S4: «crea imagen con hyperframes» — el GIF se genera con el proyecto HyperFrames existente en `docs/entrega_academica/animacion/`.
- S5: «pideme autorizacion para coger imagenes de la aplicacion actual o para hacer gif con ellas puedes usar snapshots con el mcp» — autorización concedida («Autorizar todo (Recommended)»): visor local + snapshots MCP + GIF HyperFrames con conversión a .gif, sin tocar entrenamiento ni `frozen/`.

Hechos verificados que condicionan las tareas:

- Todas las rutas de imagen/GIF del README existen (comprobación puntual en la sesión de exploración).
- `lanzadores/probar_web_camara_local.bat` existe y falta en la tabla del README (README.md:68–76).
- `pyproject.toml` declara `dependencies = []` y `requires-python >=3.12`; el entorno del visor vive solo en `requirements.txt` (torch 2.14.1+cu132, ultralytics 8.4.218, opencv 5.1.0.95).
- Suite con Python de sistema sin dependencias: `Ran 215 tests`, `FAILED (errors=6)` por `ModuleNotFoundError: No module named 'cv2'`. La afirmación «246 tests y 0 fallos» (README.md:90) queda en entredicho hasta ejecutarla en `.venv`.
- Argumentos comunes confirmados en `scripts/visor_comun.py`: `--pesos`, `--imgsz` (def. 1280), `--conf` (def. 0.25), `--dispositivo` (def. cuda), `--tolerar-huecos` (:157).
- Clips fuente: caída `experiments/motor_simplificado/expansion120/videos/GMDCSA24__Subject_2__Fall__17.mp4`; ADL `experiments/motor_simplificado/expansion120/videos/fallvision__raw__nf_raw_b_3__nf_raw_b_3__B_M_12.mp4` (docs/entrega_academica/VERIFICACION_T11.md:17–18,28).
- HyperFrames existente: `index.html`, `compositions/components/chart-story.html`, `assets/t11-adl.png`, `assets/t11-caida.png`, `package.json` con `hyperframes@0.10.40`.

## Tasks

- T1 (S1) Verificar entorno y suite: usar `pia-gpu` sin instalar nada (verificado: torch 2.14.1+cu132, `cuda True`, ultralytics 8.4.218, cv2 4.14.0); ejecutar la suite una vez y anotar el resultado observado; leer `lanzadores/probar_web_camara_local.bat` para su fila en la tabla. Ruta: inline. Estado: completada — suite con `pia-gpu`: `Ran 271 tests … OK`; con el Python de sistema sin dependencias: 215 tests, 6 errores de importación (`cv2`). Lanzador `probar_web_camara_local.bat` leído: webcam local índice 0, puerto 8090, `motor_simple_v1`, 1280, conf 0,10.
- T2 (S2, S5) Capturas reales: lanzar el visor en `127.0.0.1:8765` con los dos clips (CUDA, 1280, conf 0,10, 15 FPS, perfil `motor_simple_v1`, permanencia demo 3 s), snapshots MCP en estado CONFIRMED y en permanencia-sin-confirmar, guardar sobre las rutas autorizadas y anotar fps/estado leídos de `/estado`. Ruta: inline. Depende de T1. Estado: completada — visor CUDA en `:8765`; snapshot MCP capturó CONFIRMED a los 3,552 s (historial 3,5 s, proceso 14,9 fps) y la ADL con 2,2/3 s acreditados y 15,1 fps, sin candidato. La UI actual difiere de la capturada antes (esqueleto rojo, «Historial de avisos», «Permanencia en suelo»): verificado visualmente.
- T3 (S4, S2) HyperFrames: actualizar `assets/t11-*.png` con las capturas de T2, `hyperframes check --json`, revisión por snapshot, render y conversión a `detector-caidas.gif`. Ruta: inline. Depende de T2. Estado: completada — `hyperframes check`: 0 errores, 1 warning (film mudo, correcto para GIF); snapshots a 21 s y 24,5 s revisados; render 26,0 s; `detector-caidas.gif` 854×480, 312 frames, 1,8 MB; frame decodificado a los 22 s revisado.
- T4 (S1) Corregir el README: fila del lanzador de cámara local, instalación según `pyproject.toml` vs `requirements.txt`, cifra de tests observada en T1, pies/alts de capturas según lo observado en T2, y verificaciones de las secciones de estructura. Ruta: inline. Depende de T1–T3. Estado: completada — pies de captura con valores observados (3,5 s; 15,1 fps; 2,2 s), fila del lanzador de webcam local, clarificación `pyproject.toml` sin dependencias y cifra de tests observada (271 OK con entorno; la ejecución solo-stdlib falla por imports).
- T5 (S1–S5) Cierre: comprobar que toda imagen/enlace relativo del README existe, `git status` sin cambios en entrenamiento ni `frozen/` más allá del baseline, y resumen de lo ejecutado/observado. Ruta: inline. Estado: completada — 0 enlaces/imágenes relativos rotos de 12 comprobados; `git status` solo en las rutas previstas, sin cambios en `runs/`, `docs/readme-assets/` ni `frozen/`. Sin commit (AGENTS.md).

## Log

- L1 (2026-12-13, petición original verbatim): «El readme no es consistente con el estado actual de la aplicacion. Puedes lanzsar una exploracion multiagentica y actualizarlo? Ademas genera nuevo contenido tanto de imagenes como de gif y sustituye (las salidas de entrenamiento y eos no...dejalo y crea imagen con hyperframes. Primero analiza que vas a hacer y pideme autorizacion para coger imagenes de la aplicacion actual o para hacer gif con ellas puedes usar snapshots con el mcp. Planifica»
- Exploración multiagente (3× `gentle-ai-explore`, solo lectura): auditoría del README, mapa de la app (el visor no es el runtime evaluado; `LYING` ≠ caída) e inventario de medios (proyecto HyperFrames existente; salidas de entrenamiento a preservar). Comprobación puntual posterior: todas las rutas de medios citadas existen; la inconsistencia es de contenido (lanzador ausente, dependencias, cifra de tests) y de frescura de capturas, no de enlaces rotos.
- Autorización del usuario: «Autorizar todo (Recommended)» (visor local + snapshots MCP + GIF HyperFrames regenerado + README corregido; entrenamiento y `frozen/` intactos).
- Corrección de entorno (petición del usuario): «usa pia-gpu no instales nada». La instalación de `.venv` iniciada por el orquestador se abortó y la carpeta se borró; no queda instalado nada nuevo. Intérprete de trabajo: `anaconda3\envs\pia-gpu\python.exe`.
- Evidencia de cierre: T1 suite `Ran 271 tests … OK` en `pia-gpu`; T2 snapshots MCP del visor CUDA (CONFIRMED 3,5 s/14,9 fps; ADL 2,2/3 s/15,1 fps sin candidato); T3 `hyperframes check` 0 errores y GIF 854×480/312 frames/1,8 MB/26,0 s; T4 correcciones aplicadas al README; T5 0 enlaces rotos y zonas intocables sin cambios en git. Queda en el árbol local, sin commitear (petición expresa necesaria).
- Recaptura del manifiesto (elección del usuario: «Recapturar del manifiesto»): visor abierto por defecto con la lista de 40 del manifiesto y snapshots Playwright navegando esa lista en tiempo real — caída `gmdcsa24__Subject_3_Fall_05` CONFIRMED, historial 4,0 s, proceso 15,0 fps; ADL `gmdcsa24__Subject_1_ADL_01`, permanencia 1,5/3 s, 14,9 fps, sin candidato. Archivos nuevos: `manifest_caida_gmdcsa3_fall05_1280.png` y `manifest_adl_gmdcsa1_adl01_1280.png`; las `t11_*` permanecen como evidencia histórica de VERIFICACION_T11. GIF y assets HyperFrames regenerados con los rótulos 4,0 s/15,0 fps y 1,5/3 s/14,9 fps (`check` 0 errores, snapshot a los 21 s revisado, render 26,0 s, GIF 854×480/312 frames).
- Corrección de cifras del grupo total (elección del usuario: «Titular ahora»): tabla, intro y referencias directas actualizadas a TP330 FP20 FN63 TN239, precisión 0,943 y recall 0,840, desde lo medido en el commit `46db8f5`. La simulación de cadencia, la comparativa SENTADO y la de MIL quedan etiquetadas como medidas antes del grupo total y pendientes de remedición. Barras y cierre del GIF regenerados a 330/20 (`check` 0 errores, snapshot a los 8,5 s revisado). El veto de sentado sin commitear queda fuera, pendiente de su propia medición.
- Capa híbrida A+B (elección del usuario, con revisión humanizer): propuesta de valor bajo el título, franja de prueba 670/652/330/20/0,943, tres rutas de lectura con anclas, alcance como alerta NOTE, tabla de decisión junto al Mermaid en «Cómo decide», transición capturas→670 eventos, cadencia como alerta WARNING, bookend de sesión física en límites, titulares de caso («La silla que se creía persona») y pull-quote de la revisión. Sin cambiar estructura ni cifras; enlaces verificados 0 rotos.
- Reestructuración narrativa (opción A aprobada, comparativa A 8,1 vs B 6,2): nuevo arco apertura+GIF → alcance en 4 líneas → pruebalo en 30 s (teaser con ancla) → cómo decide (con mini-diagrama Mermaid de la cadena de decisión y el par de capturas del manifiesto arriba) → evidencia (titular 330 + cadencia etiquetada) → qué se le escapa (límites y casos agrupados) → procedencia e historia condensadas → pruébalo completo → referencia con enlaces reales. Sin cambios de cifras: verificado 0 enlaces rotos (23) y todo `352` restante etiquetado como anterior/histórico.
- Casos que lo enseñan recapturados del manifiesto (elección del usuario): Office_23 hoy candidata evaluando sentada sin confirmar ni aviso en el instante (14,8 fps; FP confirmado era del acumulativo, no corregido del todo); Fall_07 inicio sin esqueleto sobre la silla ni candidata (15,4 fps; corregido por el filtro anti-fantasmas, queda un track sin dibujar); ADL_04 reclinada sin candidata, permanencia 1,5/3 (15,6 fps; antes confirmaba a los 1,5 s, hoy no en esta pasada con la activación pareada). Cada pie del README dice antes/hoy/corregido. Las imágenes históricas quedan en el árbol sin referenciar.
- Puntos 1-3 ejecutados tras recuperar la caché (estaba archivada en el repo original; los junctions se habían quedado colgando). Evaluador restaurado en `scripts/evaluar_replay_cache15.py` con tests (TDD: rojo por módulo ausente, verde con descarte random20 exacto). Control positivo: con veto desactivado reproduce 330/20/63/239. Con veto: regular idéntico (0/670 eventos cambian), stride2 318, random20 322 (semilla 12345), stride3 309, burst1s 241 (−89 TP). Cadencia del README y chart del GIF actualizados; suite 280 tests OK. Cuaderno actualizado (fuentes y asserts; salidas por re-ejecutar, sin nbconvert en pia-gpu).
