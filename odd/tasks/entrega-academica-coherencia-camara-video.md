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
- T2 Fase 1 — inventario y clasificación con análisis de dependencias directas/transitivas/dinámicas, imports, configuraciones, rutas relativas y BAT | S2,S7 | delegado read-only (gentle-ai-explore ses_d93296530ffeAP0ZKrznLRPf2Z) + spot-check padre + censo de referencias del padre | en curso (mapa preliminar recibido; censo completo pendiente)
- T3 Fase 1 — lotes de archivado a `.archive/` con regresión tras cada lote e INDEX.md | S2,S3 | inline | en curso (lote 1 commiteado; quedan lotes de docs/scripts/experiments dudosos)
- T4 Fase 1 — actualizar README, estructura y lanzadores para la entrega | S8 | inline | pendiente
- T5 Fase 2 — diferencias efectivas cámara vs vídeo (config, captura, timestamps, FPS, descartes, encuadre, tracking, estados) | S4 | inline + explorador | pendiente
- T6 Fase 2 — simulación de cadencia regular/irregular, pérdidas y latencia sobre idénticas detecciones (`sin falsear timestamps`) | S4 | inline | pendiente
- T7 Fase 2 — informe de causas demostradas vs hipótesis | S4,S8 | inline | pendiente
- T8 Fase 3 — correcciones generalizables TDD con antes/después, solo si T6/T7 las justifican | S5 | inline | pendiente
- T9 Fase 3 — revisión con evidencia de la excepción pareada desde SENTADO (mantener/revertir) | S5 | inline | pendiente
- T10 Fase 4 — suite completa vs baseline y replay 670 separando mixtos | S6 | inline | pendiente
- T11 Fase 4 — Playwright inferencia real CUDA best.pt 1280 conf=0.10 15 FPS y lanzadores habituales | S6,S7 | inline (sin cámara física) | pendiente
- T12 Fase 4/final — verificación independiente, informe de entrega con hashes/rutas/limitaciones | S6,S8 | delegado read-only (gentle-ai-verify) al cierre | pendiente
- T13 Final — README de entrega y animaciones HyperFrames con métricas/predicciones YOLO | S9 | inline | pendiente (último, tras T12)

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

Risk: pendiente de cerrar por tarea (ítems high-risk se nombran en cada commit de fase).
