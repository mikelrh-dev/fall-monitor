# Coherencia cámara/vídeo a 1280, robustez del motor simple y entrega (v2)

Objetivo: mejorar coherencia cámara/vídeo, robustez del motor simple y preparación de entrega académica sobre `feature/entrega-academica` (HEAD de partida `fde9c2b`, sincronizada con origin; en esta feature NO se hace push).
Entrega: commits locales reversibles por fase, sin push. Test runner: `python -m unittest discover -s tests`; replay 670 separando mixtos; validación funcional por Playwright CUDA real sin caché.
Baseline a preservar: 352 TP/32 FP/41 FN/227 TN, 477 episodios incluyendo mixtos, gold 124→12, 824 tests con 4 fallos conocidos (familia cama `test_regresion_cama_36b117d`).

## Specs

- S1 Resolución y rendimiento: "Unificar cámara y vídeo a imgsz=1280, best.pt, CUDA, conf=0.10 y objetivo 15 FPS." / "Medir FPS efectivos, latencia, huecos y coste de captura, inferencia, renderizado y JPEG." / "Mantener 1280 si funciona estable. Comparar 960/768 únicamente si existen problemas de rendimiento. Priorizar optimizaciones del backend."
- S2 Coherencia temporal: "Profundizar en C1/C2/C3 del diagnóstico anterior. Preservar la rejilla corregida." / "Simular cámaras con vídeos y detecciones idénticas, cadencias irregulares, pérdidas de frames, stalls y distintas fases de muestreo." / "Investigar timestamps, latencia, candidaturas, tracking, identidad y recuperación." / "Implementar soluciones demostradas. No inventar observaciones ni contabilizar huecos como permanencia confirmada." / "Preparar grabación/replay sincronizado de futuras sesiones reales. Automatizar las pruebas sin mi presencia."
- S3 Motor generalista: "Investigar movimientos voluntarios, cama/sofá, permanencia en suelo, duplicados, fragmentación, prematuras, omitidas y recuperación." / "Revisar excepción SENTADO (pierde 7 TP y evita 6 FP)." / "Preservar UNKNOWN, grouping y filtro de fantasmas con retención visual. Comprobar supresión de humanos inmóviles." / "NO ajustar vídeo por vídeo ni añadir una regla por cada error. Agrupar fallos por causa común y buscar soluciones generalizables entre escenas, personas, perspectivas y datasets." / "Priorizar simplicidad y coherencia arquitectónica. No equiparar LYING con FLOOR ni repetir experimentos descartados sin nueva evidencia."
- S4 Validación obligatoria: "Todo cambio funcional debe contrastarse antes/después mediante Playwright en la web ordinaria, con inferencia real CUDA, sin caché." / "Verificar configuración efectiva y que la modificación está realmente activa. Revisar vídeos completos representativos, positivos, negativos y controles de regresión de distintos datasets." / "No aceptar mejoras únicamente por métricas cacheadas o tests unitarios." / "Ejecutar replay670 separando mixtos, TDD, suite completa y verificación independiente. Revisar casos perdidos/ganados, identidad, permanencia y duplicados. Revertir regresiones injustificadas."
- S5 Unificación: "Todos los lanzadores habituales y defaults deben ejecutar motor_simple_v1 actualizado. Acumulativo solo como referencia histórica explícita." / "Evitar perfiles diferentes para cámara/vídeo y lanzadores redundantes."
- S6 Limpieza y entrega: "Continuar archivando en .archive. Auditar dependencias directas, transitivas, dinámicas, imports, configs, BAT y rutas." / "Mover por lotes seguros con regresiones. Mantener elementos dudosos y reproducibilidad. Actualizar INDEX.md con origen, destino, motivo y restauración." / "Preparar manifiesto de entrega, README e instrucciones portables."
- S7 Restricciones: "No entrenar, modificar pesos, añadir modelos, instalar dependencias, hacer push, ajustar con holdout, borrar archivos ni activar cámara física. Preservar checkpoints y expectativas de tests."
- S8 Entrega: "motor mejorado, proyecto limpio, comparativas, evidencias visuales, commits reversibles, limitaciones y protocolo webcam." / "NO es solo análisis. Investigar, implementar, probar, corregir y consolidar autónomamente. Si algo requiere mi presencia, prepararlo y continuar." / "Apoyate en subagentes para hacer mas eficiente el proceso"

## Tasks

- T1 Fase 0 v2 — auditoría (git/AGENTS/Engram/lanzadores), checkpoint recuperable, colecta de contexto previo | S7 | inline (unico escritor) + explorer read-only | en curso
- T2 §1 Resolución — unificar imgsz=1280 en camara/video, medir costes por etapa y FPS/latencia/huecos; 960/768 solo si 1280 no es estable | S1,S4 | inline | pendiente
- T3 §2 Coherencia temporal — simulaciones de cadencia irregular/perdidas/stalls/fases de muestreo sobre detecciones y video identicos; causas a nivel de candidaturas/tracking/identidad/recuperacion | S2 | inline | pendiente
- T4 §2 Grabacion/replay sincronizado de sesiones (detecciones+timestamps+config) reutilizando formatos existentes, automatizado sin presencia | S2 | inline | pendiente
- T5 §3 Motor generalista — agrupar fallos por causa comun (voluntarios cama/sofa, duplicados, fragmentacion, prematuras, omitidas, recuperacion) y soluciones generalizables TDD solo con evidencia | S3,S4 | inline | pendiente
- T6 §3 Revision nueva de la excepcion SENTADO solo con evidencia nueva (p. ej. detecciones a 1280); preservar UNKNOWN/grouping/filtro con retencion visual y comprobar supresion de humanos inmoviles | S3 | inline | pendiente
- T7 §4 Validacion por cambio — Playwright web ordinaria CUDA real sin cache (config efectiva activa), videos completos pos/neg/controles multi-dataset, replay670 con mixtos, suite y casos perdidos/ganados | S4 | inline | transversal (obligatorio por cambio)
- T8 §5 Unificacion — todos los lanzadores habituales/defaults en motor_simple_v1; acumulativo solo opt-in historico explicito | S5 | inline | pendiente
- T9 §6 Limpieza — lotes .archive seguros con regresion e INDEX actualizado; mantener dudosos/reproducibilidad | S6 | inline | pendiente
- T10 Cierre — manifiesto de entrega actualizado, README/instrucciones portables, protocolo webcam, verificacion independiente y informe final v2 | S4,S6,S8 | inline + verificador delegado al cierre | pendiente

## Log

### L1 — peticion original del usuario (extractos verbatim; texto completo en la conversacion del goal 2026-12-13)
"GOAL: mejorar coherencia cámara/vídeo, robustez del motor simple y preparación de entrega académica."
"Trabajar en fall-monitor-simplificado, rama feature/entrega-academica. Leer AGENTS.md, Engram e informes previos. Crear checkpoint recuperable. Un único agente escribe; los demás investigan y verifican."
Secciones 1 Resolucion y rendimiento, 2 Coherencia temporal, 3 Motor generalista, 4 Validacion obligatoria, 5 Unificacion, 6 Limpieza y entrega, con el texto citado en S1-S8.
"Baseline: 352 TP/32 FP/41 FN/227 TN, 477 episodios incluyendo mixtos, gold 124→12, 824 tests con 4 fallos conocidos."
Restricciones y entrega: ver S7/S8.

### L2 — evidencia de arranque (2026-12-13, padre unico escritor)
- Contexto previo recuperado de Engram (mem #3771 logbook v1 + #3772 push) y de la conversacion: diagnostico FASE2 (C1 cadencia, C2 hueco >750 ms, C3 rejilla web-camara corregida en f9dcc6c), comparativa T9 (con excepcion 352/32, sin ella 359/38), T11 Playwright CUDA 1280 y T12 verificacion independiente sin bloqueantes.
- Git: raiz verificada C:/Users/mikel/Documents/fall-monitor-simplificado; rama feature/entrega-academica sincronizada con origin en fde9c2b; sin cambios trackeados pendientes; solo los 3 untracked deliberados (cache15 670f/201,7 MB, expansion120/videos 80f/547,8 MB, regresion_36b 14f/3,8 MB).
- Checkpoint v2: tag local checkpoint-coherencia-v2 @ fde9c2b + bundle verificado (is okay) en C:\Users\mikel\AppData\Local\Temp\opencode\entrega-v2-checkpoint\fall-monitor-simplificado-checkpoint-fde9c2b.bundle (rama + tags historico/99ba025, checkpoint-entrega-fase0, checkpoint-coherencia-v2) + MANIFIESTO_UNTRACKED_V2.txt. Sin push en esta feature (S7).
- Auditoria padre de lanzadores (grep): imgsz 640 solo en probar_camara.bat:18 y probar_web_camara.bat:67; perfil acumulativo por defecto en probar_web.bat:21 y probar_web_red.bat:38 (h6_equilibrado_estatico_sentado_d005_agrupado_dedup); el resto ya usa motor_simple_v1. probar_web_simple.bat no pasa --imgsz (default visor 1280).
- Explorador delegado solo-lectura (gentle-ai-explore ses_d919c1b00ffe7anBeUpcgMQrw1) para: mapa de instrumentacion de costes por etapa, auditoria completa de lanzadores con constraints de tests, candidatos .archive restantes con evidencia, e inventario grabacion/replay existente. El padre no re-lee ese mapa completo; spot-check puntual.
- Skills cargadas por el padre: computer-vision-scientist, yolo-inference (ademas de git-workflow-and-versioning y test-driven-development de la sesion). CodeGraph: sin .codegraph/ en este worktree (declarado en v1; no se crea indice sin decision del usuario).
- Proximo paso: con el mapa del explorador, T2 (medicion de costes 1280 vs 640 offline sobre video + unificacion BAT) y diseno de simulaciones T3.

Risk: pendiente de cerrar por tarea; se nombra item en cada commit funcional.
