# Entrega académica y coherencia cámara/vídeo — fall-monitor-simplificado

Objetivo: preparar `fall-monitor-simplificado` para su entrega académica y mejorar la coherencia funcional entre cámara y vídeo, preservando las prestaciones actuales.
Rama: `feature/entrega-academica` (local, desde `f9fd183`; sin push por restricción del objetivo). Estrategia de entrega: commits locales reversibles por fase; publicación solo si el usuario la pide.
Test runner: `python -m unittest discover -s tests` (entorno `pia-gpu`, Python 3.12.14); replay 670 `@15 FPS` sobre `experiments/h6_alta_frecuencia/cache15/f2d423dc…/train` con `configs/motor_simple_v1_experimental.json`.

## Specs

- S1 Seguridad: "Crear checkpoint local recuperable del estado actual, preservando también archivos necesarios no versionados." / "Mantener 99ba025 como referencia histórica." / "Registrar métricas, tests, dependencias, lanzadores y estructura inicial." / "Un único agente escribe; los demás investigan en solo lectura."
- S2 Reestructuración segura: "Crear .archive para contenido histórico que no forme parte de la entrega ni sea necesario para ejecutar, probar o reproducir el motor actual." / "No asumir que un archivo antiguo es innecesario." / "No eliminar archivos permanentemente." / "Mantener en su ubicación los elementos dudosos o necesarios." / "Preservar pesos, datasets, cachés relevantes, evidencias y baselines. No duplicar archivos pesados."
- S3 Inventario de archivado: "Crear .archive/INDEX.md con ubicación original, destino, motivo y procedimiento de restauración." / "Ejecutar regresiones después de cada lote de movimientos. Revertir el lote si rompe algo."
- S4 Diagnóstico cámara vs vídeo: "El motor funciona bastante bien en vídeos web, pero presenta más errores en cámara real." / "Comparar el mismo motor, pesos y configuración mediante reproducción de idénticos frames/detecciones con cadencia regular e irregular. Simular pérdidas de frames y latencias realistas sin falsear timestamps." / "Localizar causas, no limitarse a describir síntomas."
- S5 Soluciones: "Implementar correcciones generalizables respaldadas por evidencia, TDD y comparativas antes/después." / "Evitar perfiles separados para cámara/vídeo, parches por caso y complejidad innecesaria." / "Conservar las mejoras del filtro de fantasmas. Revisar la modificación experimental de ambas señales desde SENTADO sin asumir que es definitiva."
- S6 Verificación final: "Suite completa y comparación con baseline." / "Replay de los 670 eventos, separando los mixtos." / "Playwright con inferencia real CUDA, best.pt, 1280, conf=0.10 y objetivo 15 FPS." / "Verificar todos los lanzadores habituales." / "Verificación independiente." / "Commits locales reversibles por fase."
- S7 Restricciones: "No entrenar, modificar pesos, instalar dependencias, hacer push ni ajustar usando holdout. No activar cámara física sin autorización. No borrar archivos ni modificar repositorios externos."
- S8 Entrega: "Proyecto ordenado y funcional, inventario de archivado, métricas antes/después, causas demostradas, soluciones implementadas, limitaciones, hashes y rutas de ejecución."
- S9 Cierre con animaciones (ampliación del usuario, al final): "cuando acabes preparame un readme chulo hay para generar animaciones con hyperframes para el mismo" / "Tu veras si con metricas del modelo yolo o predicciones no se lo que se te ocurra pero eso dejalo para el final."

## Tasks

- T1 Fase 0 — auditoría Git/AGENTS/config efectiva, checkpoint local, registro inicial de métricas/tests/dependencias/lanzadores/estructura | S1,S7 | inline (padre, único escritor) | completada (registro en docs/entrega_academica/ESTADO_FASE0.md; commit Fase 0)
- T2 Fase 1 — inventario y clasificación con análisis de dependencias directas/transitivas/dinámicas, imports, configuraciones, rutas relativas y BAT | S2,S7 | delegado read-only (gentle-ai-explore ses_d93296530ffeAP0ZKrznLRPf2Z) + spot-check padre + censo de referencias del padre | completada (censo 139 unidades + verificacion whole-repo; dudosos documentados en .archive/INDEX.md)
- T3 Fase 1 — lotes de archivado a `.archive/` con regresión tras cada lote e INDEX.md | S2,S3 | inline | en curso (lote 1 = 94717ac, lote 2 = aabd138; quedan s41-s49 y experiments/motor_simplificado como dudosos documentados)
- T4 Fase 1 — actualizar README, estructura y lanzadores para la entrega | S8 | inline | completada (README reescrito + comentarios BAT corregidos, commit 853844f; fix --help cp1252 f5c343a)
- T5 Fase 2 — diferencias efectivas cámara vs vídeo (config, captura, timestamps, FPS, descartes, encuadre, tracking, estados) | S4 | inline + explorador | completada (trazado en docs/entrega_academica/FASE2_DIAGNOSTICO.md §1)
- T6 Fase 2 — simulación de cadencia regular/irregular, pérdidas y latencia sobre idénticas detecciones (`sin falsear timestamps`) | S4 | inline | completada (regular 352/32; stride2 344/29 −14; random20 346/30; burst1s 269/28 −96)
- T7 Fase 2 — informe de causas demostradas vs hipótesis | S4,S8 | inline | completada (FASE2_DIAGNOSTICO.md §3-§5; H1 imgsz/H2 cama/H3 stalls reales quedan no medidas)
- T8 Fase 3 — correcciones generalizables TDD con antes/después, solo si T6/T7 las justifican | S5 | inline | completada (fix rejilla camara-web f9dcc6c; sin tocar motor ni perfiles)
- T9 Fase 3 — revisión con evidencia de la excepción pareada desde SENTADO (mantener/revertir) | S5 | inline | completada (mantener f9fd183; comparativa en FASE2_DIAGNOSTICO.md §7, sin cambio de codigo)
- T10 Fase 4 — suite completa vs baseline y replay 670 separando mixtos | S6 | inline | completada en replay+mixtos (652 binarios TP352/FP32; 18 mixtos 16/18 predichos, detalle FASE2 §8); comparativa de suite contra el codigo de 99ba025 queda para la verificacion final T12
- T11 Fase 4 — Playwright inferencia real CUDA best.pt 1280 conf=0.10 15 FPS y lanzadores habituales | S6,S7 | inline (sin cámara física) | completada (en vivo web CUDA 1280 en 2 videos + estatica de los 7 BAT; camaras NO ejecutadas por restriccion; detalle VERIFICACION_T11.md)
- T12 Fase 4/final — verificación independiente, informe de entrega con hashes/rutas/limitaciones | S6,S8 | delegado read-only (gentle-ai-verify) al cierre | completada (veredicto sin bloqueantes en INFORME_FINAL.md §6; probes durables como tests; suite 824 mismos 4 rojos)
- T13 Final — README de entrega y animaciones HyperFrames con métricas/predicciones YOLO | S9 | inline | completada (animacion/detector-caidas.mp4 26s renderizada y enlazada en README/informe; check ok=True, snapshot revisado)

## Log

### L1 — petición original del usuario (verbatim)
preparar fall-monitor-simplificado para su entrega académica y mejorar la coherencia funcional entre cámara y vídeo, preservando las prestaciones actuales.

Ruta: C:\Users\mikel\Documents\fall-monitor-simplificado

FASE 0 — SEGURIDAD
- Auditar Git, AGENTS.md, cambios pendientes y configuración efectiva.
- Crear checkpoint local recuperable del estado actual, preservando también archivos necesarios no versionados.
- Mantener 99ba025 como referencia histórica.
- Registrar métricas, tests, dependencias, lanzadores y estructura inicial.
- Un único agente escribe; los demás investigan en solo lectura.
FASE 1 — REESTRUCTURACIÓN SEGURA
Crear .archive para contenido histórico que no forme parte de la entrega ni sea necesario para ejecutar, probar o reproducir el motor actual.
- Inventariar archivos y clasificarlos: producción, tests, documentación, reproducibilidad, histórico y dudoso.
- Analizar dependencias directas, transitivas, dinámicas, imports, configuraciones, rutas relativas y BAT mediante CodeGraph y búsqueda de referencias.
- Archivar experimentos obsoletos, motores descartados, scripts auxiliares antiguos, resultados redundantes y documentación superada cuando sea seguro.
- No asumir que un archivo antiguo es innecesario.
- No eliminar archivos permanentemente.
- Mantener en su ubicación los elementos dudosos o necesarios.
- Preservar pesos, datasets, cachés relevantes, evidencias y baselines. No duplicar archivos pesados.
- Crear .archive/INDEX.md con ubicación original, destino, motivo y procedimiento de restauración.
- Ejecutar regresiones después de cada lote de movimientos. Revertir el lote si rompe algo.
- Actualizar README, estructura y lanzadores para facilitar la entrega.
FASE 2 — DIAGNÓSTICO CÁMARA VS VÍDEO
El motor funciona bastante bien en vídeos web, pero presenta más errores en cámara real.
Investigar:
- Configuración efectiva y diferencias entre rutas.
- Captura, timestamps, FPS efectivos, descartes, latencia y huecos.
- Encuadre, perspectiva, resolución y keypoints incompletos.
- Tracking, estabilización de postura y filtro de fantasmas.
- Activación, confirmación, recuperación, rearme y permanencia.
- Falsas caídas al acostarse o moverse en cama.
Comparar el mismo motor, pesos y configuración mediante reproducción de idénticos frames/detecciones con cadencia regular e irregular. Simular pérdidas de frames y latencias realistas sin falsear timestamps.
Localizar causas, no limitarse a describir síntomas.
FASE 3 — SOLUCIONES
Implementar correcciones generalizables respaldadas por evidencia, TDD y comparativas antes/después.
Priorizar coherencia temporal, backend compartido y gestión de estados. Evitar perfiles separados para cámara/vídeo, parches por caso y complejidad innecesaria.
Conservar las mejoras del filtro de fantasmas. Revisar la modificación experimental de ambas señales desde SENTADO sin asumir que es definitiva.
FASE 4 —
- Suite completa y comparación con baseline.
- Replay de los 670 eventos, separando los mixtos.
- Playwright con inferencia real CUDA, best.pt, 1280, conf=0.10 y objetivo 15 FPS.
- Verificar todos los lanzadores habituales.
- Verificación independiente.
- Commits locales reversibles por fase.
RESTRICCIONES
No entrenar, modificar pesos, instalar dependencias, hacer push ni ajustar usando holdout. No activar cámara física sin autorización. No borrar archivos ni modificar repositorios externos.
HERRAMIENTAS
Usar Gentle-AI-Worker, Explore, Verify, Computer-Vision-Scientist, YOLO-Inference, CodeGraph, Context7, Playwright, Agent Desktop, TinyFish y Engram cuando aporten valor.
ENTREGA
Proyecto ordenado y funcional, inventario de archivado, métricas antes/después, causas demostradas, soluciones implementadas, limitaciones, hashes y rutas de ejecución.
Trabajar autónomamente. No detenerse en el análisis ni solicitar aprobación entre fases. Si una investigación requiere intervención física, documentarla y continuar con las demás tareas.

### L2 — ampliación del usuario (verbatim, 2026-12-13)
"Ademas tambien cuando acabes preparame un readme chulo hay para generar animaciones con hyperframes para el mismo. Tu veras si con metricas del modelo yolo o predicciones no se lo que se te ocurra pero eso dejalo para el final. Sigue con el goal"
→ Registrado como T13/S9, último. No interrumpe las fases 0-4.

### L3 — evidencia Fase 0 (2026-12-13, padre único escritor)
- Git: raíz `C:/Users/mikel/Documents/fall-monitor-simplificado`; rama de partida `feature/motor-simplificado` @ `f9fd183`, sincronizada con `origin/feature/motor-simplificado` tras el push autorizado justo antes de este goal. Sin cambios trackeados pendientes al inicio; solo 3 untracked deliberados.
- `99ba025` (2026-12-13, "filtro estatico por altura, det0.65 y perfil sin duplicados") NO es ancestro de HEAD ni está en rama alguna; comparte padre `b97c711`. Preservado con tag local `historico/99ba025` (sin push).
- Checkpoint: rama local nueva `feature/entrega-academica` @ `f9fd183`; tag `checkpoint-entrega-fase0` @ `f9fd183`; bundle verificado `C:\Users\mikel\AppData\Local\Temp\opencode\entrega-academica-checkpoint\fall-monitor-simplificado-checkpoint-f9fd183.bundle` (verificación: "is okay") con la rama y ambos tags. Manifiesto de untracked en la misma carpeta (`MANIFIESTO_UNTRACKED_FASE0.txt`): `cache15/` 670 ficheros/201,7 MB, `expansion120/videos/` 80 ficheros/547,8 MB, `regresion_36b/` 14 ficheros/3,8 MB con hashes SHA256 de esta última. Los pesados quedan en su sitio, sin duplicar.
- Estructura inicial (tracked, 511): experiments 267, tests 68, configs 40, src 36, docs 36, odd 25, scripts 14, lanzadores 9, data 5, assets 2. Extensiones: .py 279, .json 106, .md 81, .csv 12, .jsonl 11, .bat 7.
- Tests baseline: focalizados (test_filtro_estatico+test_motor_simple+test_config+test_motor_prueba) 38/38 OK. Suite completa: 819 tests, FAILED (failures=4), los 4 preexistentes de `test_regresion_cama_36b117d` (flexión confundida con tumbado, sentarse/tumbarse en cama, tumbado voluntario en sofá, ya tumbado rodando). Log: `…\entrega-academica-checkpoint\suite_fase0.log`.
- Métricas baseline motor actual @HEAD (con excepción pareada SENTADO, `f9fd183`), replay cache15 670 eventos perfil v1: OFF TP352/FP32/FN41/TN227 episodios478; ON TP352/FP32/FN41/TN227 episodios477; gold admitidos 124→12; lost[] gained[]. Referencia previa sin la excepción (medida antes de este goal): TP359/FP38/34/494 episodios.
- Dependencias: `requirements.txt` fija ultralytics==8.4.218, torch==2.14.1+cu132, torchvision==0.29.2+cu132, opencv-python==5.1.0.95, numpy==2.5.2, PyYAML==6.0.3, pillow==12.3.0 (índice cu132). Entorno medido: Python 3.12.14, ultralytics 8.4.218, torch 2.14.1+cu132 (CUDA True), cv2 4.14.0, numpy 2.5.2. `pyproject.toml`: paquete `entrega-v2` 0.1.0, requires-python >=3.12, dependencies=[] (solo stdlib; CLI `entrega-v2 = entrega_v2.cli:main`).
- Lanzadores habituales (9 ficheros en `lanzadores/`): probar_camara.bat, probar_web.bat, probar_web_simple.bat, probar_web_cacheado.bat, probar_web_cacheado15.bat, probar_web_camara.bat, probar_web_red.bat + config_camara.txt, config_red.txt. Configs: 40 JSON, la habitual es `configs/motor_simple_v1_experimental.json`.
- CodeGraph: NO hay `.codegraph/` en este worktree (verificado). Ruling: no se ejecuta `codegraph init` (decisión del usuario); se usa grep/read y se registra la ausencia. Coste si fuera incorrecto: menor velocidad de mapeo en Fase 1/2.
- Ruling: este logbook ODD hace de ledger de executing-plans (el goal no es un fichero de plan `docs/superpowers/plans/…`); una sola rama local `feature/entrega-academica` con commits por fase, sin push (S7). Coste si fuera incorrecto: rehacer el ledger en otro formato.
- Exploración delegada T2 lanzada solo-lectura (gentle-ai-explore, ses_d93296530ffeAP0ZKrznLRPf2Z): inventario Fase 1 + mapa de configuración efectiva/lanzadores Fase 2. El padre no re-lee ese mapa completo; spot-check puntual.
- Próximo paso: recibir T2 → Fase 0 cierra con registry en `docs/entrega_academica/ESTADO_FASE0.md` + commit local de Fase 0 → lotes Fase 1 con regresión por lote.

### L4 — explorador T2 + spot-check del padre (2026-12-13)
- T2 delegado completado: `skill_resolution: paths-injected`; CodeGraph sin índice en este worktree (declarado por el explorador, coincide con L3). Veredicto de inventario preliminar: **ningún candidato archive-safe confirmado** — sin evidencia positiva de ausencia de referencias no se mueve nada. Keep seguros: `src/entrega_v2/`, scripts runtime (`probar_camara.py`, `probar_web.py`, `visor_comun.py`, `motor_prueba.py`), `configs/motor_simple_v1_experimental.json`, `tests/`, `lanzadores/`. Dudoso todo lo demás (`experiments/*`, resto de `configs/*experimental*` —muchas están en la allowlist de perfiles de `motor_prueba.py:22-43,41`—, `docs/`, `odd/`, `assets/`, `data/`).
- Spot-check del padre (los 7 BAT + `probar_web.py`/`visor_comun.py` por líneas clave + perfil v1 completo): cierra el mapa de lanzadores que el explorador dejó parcial. Diferencias efectivas cámara vs vídeo habitual: **imgsz 640 en cámara y cámara-móvil frente a 1280 por defecto en vídeo** (ningún BAT de vídeo pasa `--imgsz`; `visor_comun.py:83`); relojes distintos (captura/monotonic vs `CAP_PROP_POS_MSEC` `probar_web.py:258-262`); persistencia demo 3,0 s común (`visor_comun.py:121-126`); `probar_web.bat`/`probar_web_red.bat` usan el acumulativo H6, no el simple. Detalle con líneas en `docs/entrega_academica/ESTADO_FASE0.md`.
- Pesos verificados de nuevo: `models/best.pt` SHA256 `62BB56EA…855D`, 7.922.734 bytes, ignorado por `*.pt` (local, no trackeado).
- T1 cerrada. Siguiente: censo de referencias ejecutable (script en Temp) para encontrar candidatos archive-safe de verdad por subgrupo; solo con evidencia positiva se crea `.archive/` y se mueve el primer lote con regresión.

### L5 — censo de referencias y lote 1 de archivado (2026-12-13)
- Censo ejecutable del padre (script en Temp `entrega-academica-checkpoint/censo_referencias.py`, salida `censo.json`): 139 unidades candidatas; 77 SAFE_CANDIDATE preliminares, 58 KEEP, 4 SCRIPT_ONLY_REVIEW. Falso positivo detectado a mano: los docs recién creados de este goal (ESTADO_FASE0/logbook) salen "seguros" por no tener referencias entrantes — excluidos por criterio.
- Verificación whole-repo del lote propuesto (`verificar_lote1.py`): las 15 `configs/provisional_train_calibration*.json` tienen 0 referencias de ejecución en todo el repo (solo narración en `odd/tasks/fall-rule-engine.md`). `experiments/motor_simplificado` queda fuera: referencias cruzadas internas y generadores de perfiles (`make_perfil_simple_v1.py`) que sostienen reproducibilidad. Cadena s41–s49 fuera: s41 referenciado desde `experiments/h6_alta_frecuencia/permanencia_h6.py` y referencias cruzadas s42→s43→s44→s45→s49.
- Lote 1 ejecutado con `git mv` a `.archive/configs/` (15 renames) + `.archive/INDEX.md` (original/destino/motivo/restauración + lista de dudosos no movidos). Regresión tras el lote: suite completa 819 con los mismos 4 fallos preexistentes (`test_regresion_cama_36b117d`); replay 670 idéntico OFF/ON TP352/FP32 gold 124→12, `lost[] gained[]`. Sin roturas: lote aceptado, commit local del lote.
- Scratch sin trackear `experiments/regresion_36b/` (imports verificados) no depende de `experiments/motor_simplificado` ni de las configs movidas.

### L6 — lote 2 de archivado + Fase 2 trazado/simulación (2026-12-13)
- Lote 2 (commit `aabd138`): 21 docs históricos + pareja `diagnosticar_cache_train.py` y su CSV + `seleccionar_eventos_diagnostico.py` + config multitrack provisional a `.archive/` (25 renames). Verificación previa por `git grep` whole-repo: 4 docs con referencias de ejecución se quedan (`DIAGNOSTICO_VISOR_WEB`, `EVALUACION`, `INFORME_PROGRESO`, `PROPUESTAS_ESTRUCTURALES_S26`); cabeceras de s44/s46/s49 leídas (importan cadena s41/s43/s29): no se mueven sueltos. Regresión: suite 819 mismos 4 rojos, replay 670 idéntico.
- Fase 2 trazado: vídeo selecciona en rejilla al leer y procesa exactamente una vez (`probar_web.py:986-1048,991-992`); cámara web (`--camara`) usaba lector sin buffer sin rejilla (:622-625,:996-997,:1213-1248 pre-fix), cadencia = coste de procesar; cámara local sí tenía rejilla. Detalle en `FASE2_DIAGNOSTICO.md`.
- Fase 2 simulación (detecciones idénticas, `event_ns` original siempre): regular TP352/FP32; stride2 (~7,5 FPS) 344/29 (perdidos 14, ganados 2); stride3 331/28 (−31); random20 346/30 (−9); burst1s (hueco de 1 s al 40 %) 269/28 (−96). Causas demostradas C1 cadencia, C2 hueco >750 ms letal, C3 falta de rejilla en web-cámara. Hipótesis no medidas H1 imgsz 640 vs 1280, H2 acostarse en cama (familia de los 4 rojos), H3 frecuencia real de stalls (exige sesión física no autorizada).

### L7 — Fase 3 corrección rejilla cámara-web (2026-12-13, commit `f9dcc6c`)
- TDD: `CamaraRejillaTest` RED (`AttributeError: _seleccionar_frame_camara`) → GREEN. Hallazgo en el ciclo: sellos sintéticos a exactamente 30,000000 FPS caían a <1 ns del borde racional de la rejilla y el patrón degeneraba; con 29,97 FPS (tasa real) selecciona alternando en rejilla de 15. Segundo fallo real cazado por la suite: objetos `Reproductor` construidos sin `__init__` en tests → acceso con `getattr`.
- Implementación: `_seleccionar_frame_camara(event_ns)` en `Reproductor` reutiliza `_MuestreadorVideo` con `fps_objetivo` sobre el sello de captura; `frame_jpeg` salta el procesado (sirve el último JPEG) si el frame no cruza la rejilla. A ritmo lento no descarta frames nuevos; backend compartido con el vídeo, sin perfil nuevo ni cambio de motor/perfiles.
- Antes/después: tests probar_web+probar_camara 37/37; suite 821 mismos 4 fallos preexistentes; replay 670 idéntico TP352/FP32 (la ruta `--camara` no se ejercita en replay). Limitación: la rejilla no crea frames durante un stall (C2 sigue abierto hasta medir huecos reales, H3).
- T9 (excepción pareada SENTADO) no revisada aún: evidencia disponible Fase 0 (352/32 con ella frente a 359/38 sin ella, medida antes del goal). Pendiente de comparativa propia en Fase 4.

### L8 — T9 excepción SENTADO + T10 mixtos (2026-12-13)
- Comparativa en Temp (`comparativa_sentado_mixtos.py/.json`), sin tocar el repo: subclase pareada reproduce exacto al motor directo (sanity True) y la stock reproduce el historico 359/38. Con excepcion: TP352/FP32/FN41/TN227 (461 episodios binarios); sin excepcion: 359/38/34/221 (477). Perdidos por la excepcion (7): gmdcsa24 Subject_3_Fall_13, fallvision B_D_0008/C_N_100/C_N_101/C_N_111/S_N_102, mcfd chute11_cam7. FP salvados (6, todos ADL/nf): gmdcsa ADL_06/ADL_16/Subject_3_ADL_08, fallvision nf B_N_120/C_D_0025, urfall adl-19. Flips inversos: ninguno.
- Decision T9: mantener f9fd183 sin cambio de codigo. Motivo registrado en FASE2 §7 (coste acotado a caidas frontales con poco descenso de cadera en imagen frente a FP de acostarse voluntario, con verificacion webcam previa del usuario). Limitacion documentada, no oculta.
- T10 mixtos: 18 urfall__fall-* label mixed fuera de las metricas binarias (652). Con prediccion 16/18 (1 episodio c/u), sin prediccion fall-03 y fall-19, identico en ambas variantes. Por dataset con excepcion: fallvision TP138/FN24/FP4, GMDCSA24 TP33/FN4/FP4, le2i TP58/FN10/FP14, mcfd TP117/FN3, edf TP6, urfall binario FP10/TN13.

### L9 — T4 README/lanzadores + T11 Playwright CUDA (2026-12-13)
- Hallazgo previo: README heredado describia otro proyecto (yolo26s-pose, rutas pose-fall-monitor, metricas aggr2). Reescrito con estado real medido (replay con/sin excepcion §7 FASE2, mixtos, suite 821 con 4 rojos conocidos familia cama, estructura con .archive, limitaciones H1-H3/C2). Comentarios obsoletos corregidos solo en texto: probar_camara.bat (decia "C2 sigue siendo el default") y probar_web_cacheado15.bat (decia default equilibrado/c2). Sin tocar argumentos: tests de BAT (LanzadoresInferenciaBATest, BatReversibleSimpleTest) verdes dentro de los 46 focalizados OK.
- Fix previo f5c343a: `probar_web.py --help` exit 1 por UnicodeEncodeError (≤ en cp1252); sustituido por <=, exit 0 verificado y test_probar_web 32 OK.
- T11 en vivo (Playwright Chromium, servidor en :8791 parado al acabar, consola error = 0): ruta equivalente a probar_web_simple + --imgsz 1280 explicito + carpeta temporal de 2 hardlinks (edf fall dev y fallvision nf B_M_12 not_fallen, etiquetas seleccion80.csv). Video fall: CAIDA DETECTADA (registro 23,2 s CONFIRMED motor + 26,1 s permanencia), ID2 LYING CONFIRMED con esqueleto, proceso 19,7→19,2 fps. Video ADL: SIN CAIDA, persona acostada con esqueleto completo, permanencia contando 2,1 s y avisos de caida 0, proceso 13,9 fps, sin caja sobre muebles. Capturas en docs/entrega_academica/capturas/. Log del servidor: pesos best.pt cuda confirmado, err vacio.
- Estatica de lanzadores: 19/19 perfiles del allowlist resuelven a configs existentes; --help de probar_web y probar_camara exit 0; rutas de scripts/pesos/configs/interprete pia-gpu existen. Rutas de camara NO ejecutadas (restriccion S7): quedan estaticas; cacheados estaticos en esta tanda. Detalle por lanzador en VERIFICACION_T11.md.
- Suite tras T4/T11: 821 tests, mismos 4 fallos preexistentes.

### L10 — T12 verificación independiente + informe final (2026-12-13)
- Comparativa de suite contra el codigo de 99ba025 (worktree temporal en Temp, ya retirado; el commit y el tag historico/99ba025 permanecen): baseline 819 tests / failures=4, HEAD verificada 821 / mismos 4 nombres (test_regresion_cama_36b117d). Tras anadir los probes del verificador: suite final 824 / mismos 4. Cero fallos nuevos en toda la rama.
- Verificador independiente gentle-ai-verify (sesion ses_d931850f2ffeJUs4G4Axd5FRZO, solo lectura, skill_resolution paths-injected; _shared/verify-method.md NO instalado en este runtime, uso la lista de probes del handoff como metodo): S1-S4 PASS, S5 PASS, S6 PASS con clausulas no reverificadas (Playwright en vivo documentado no re-ejecutado; rutas de camara sin ejecutar por S7), S7 PASS (sin push upstream, diff sin src/config habitual/pesos/dependencias), S8 PASS, S9 PENDING (T13). Bloqueantes: ninguno. Probes propias re-ejecutadas: suite, focalizados 48 OK, replay 352/32 gold 124->12, bundle is okay, --help cp1252 exit1 en f9fd183 vs exit0 en HEAD. Avisos: episodios 461 binarios + 16 mixtos = 477 (definiciones de conteo distintas, ya separadas en FASE2 §8); ediciones concurrentes del padre durante la verificacion (INDEX/INFORME, integradas en el commit de cierre).
- Probes durables del verificador anadidas como tests en este commit: AyudaConsolaWindowsTest (cp1252) en tests/test_probar_web.py y tests/test_archivo_entrega.py (nuevo). Focalizados nuevos 5/5 OK.
- Precision corregida en INDEX e INFORME §3: los 4 docs dudosos (DIAGNOSTICO_VISOR_WEB, EVALUACION, INFORME_PROGRESO, PROPUESTAS_S26) se enlazan solo en comentarios/docstrings; no son dependencias de ejecucion (la caracterizacion de L6 queda precisada por esta entrada).
- Informe final de entrega en docs/entrega_academica/INFORME_FINAL.md (commits, checkpoint, inventario archivado, metricas antes/despues, causas C1-C3, limitaciones, hashes y rutas). Scratch temporal del verificador retirado (139 ficheros en Temp).
- Pendiente unico: T13 (README/HyperFrames final pedido por el usuario, S9).

### L11 — T13 HyperFrames + README narrativo (2026-12-13)
- Animacion HyperFrames en docs/entrega_academica/animacion/: fuente index.html (26 s, 1920x1080) con 4 escenas (titulo/pipeline, barras manuales del replay 352/32/41/227, chart-story del registro para cadencia regular352/stride2 344/random20 346/stride3 331/burst1s 269, y capturas T11 lado a lado). `npx hyperframes check --json` ok=True, 0 errores; avisos restantes pesados y aceptados: estructura en un solo fichero (4 warnings lint) y film_silent/audio_none (animacion muda deliberada para README). Snapshot --review en 5 instantes revisado visualmente; corregido el frame final (la imagen de caida expiraba a los 25,7 s) alargando su clip a 26,0 s.
- Preview de Studio abierta en background (http://127.0.0.1:3002/#project/animacion) durante la revision y parada tras el render (preview --stop verificado). Render MP4 2,9 MB / 26,0 s / 780 frames renombrado a detector-caidas.mp4. GIF para el README generado con ffmpeg (854x480, 12 fps, paleta, 1,92 MB) a peticion del usuario.
- Captura de caida sustituida a peticion del usuario: la EDF de T11 recortaba a la persona en el borde inferior y parecia un falso positivo. Nueva captura GMDCSA24 Subject_2 Fall_17 (cuerpo entero en la esterilla, LYING CONFIRMED, registro 3,2 s, proceso 14,9 fps) como asset de la animacion y en capturas/t11_caida_gmdcsa17_1280.png; la captura EDF original se conserva como evidencia T11 en VERIFICACION_T11.md.
- README reescrito como presentacion narrativa (historial del problema, como funciona, replay con la comparativa SENTADO contada, experimento de cadencia, dos capturas con valor, arranque rapido y limite honesto), aplicado humanizer (sin guiones largos, sin esloganes, frases activas) y copywriting (titular concreto, una idea por seccion, numeros especificos). GIF arriba del todo como hero; enlaces a la animacion desde README e INFORME_FINAL.md §7. Sin cambios de codigo ni de cifras.
- S9 cerrada. Pendiente solo lo ya declarado fuera de alcance: camara fisica (H3), comparativa imgsz (H1), familia cama (4 rojos conocidos) y push (no autorizado en esta feature).

Risk: ninguno nuevo (T12 verificado sin bloqueantes; T13 solo medios y documentacion, sin tocar motor, perfiles, pesos ni rutas). Riesgos residuales = limitaciones preexistentes documentadas: familia cama, caidas frontales desde sentado con la excepcion pareada (T9), H1 imgsz 640 vs 1280 sin medir, H3 stalls sin medir.


