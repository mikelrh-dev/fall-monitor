# Protocolo obligatorio — investigar, planificar, ejecutar y verificar CADA fase

Complementa PROTOCOLO_EJECUCION.md; no lo sustituye. El objetivo es una mejora demostrable y reproducible, no maximizar número de cambios. El orquestador no debe limitarse a redactar planes ni delegar sin comprobar resultados.

## 1. Recuperar contexto antes de cada fase/subfase
Leer AGENTS.md, instrucciones locales, plan de esta etapa y progreso, logbook ODD, Engram y resultados previos pertinentes. Verificar rama, HEAD, diff, hashes, dependencias, recursos y disponibilidad real de herramientas. Tras compactación repetir recuperación desde último checkpoint. No repetir trabajo completado sin razón documentada.

## 2. Investigación técnica previa obligatoria
Antes de diseñar una solución, inspeccionar código, contratos, tests, métricas y trazas reales; localizar causas y reproducir un ejemplo mínimo. Formular hipótesis falsable y alternativas, incluida no modificar nada. Cuando una técnica sea novedosa o dependa de una API, consultar fuentes primarias públicas (paper, documentación oficial, código de referencia autorizado), comprobar versión y aplicabilidad; registrar título, URL, hallazgo concreto, limitaciones y cómo se probará. No asumir que una técnica publicada funcionará con pose 2D, 8 FPS, pocas identidades y etiquetas débiles. No enviar datos privados ni código a servicios externos. Si no hace falta investigación externa, justificar por qué evidencia local basta. No inventar fuentes ni capacidades.

## 3. Plan previo escrito obligatorio
Antes de iniciar CADA fase y CADA subfase que modifique lógica, registrar en logbook ODD y enlazar en PROGRESO_S40_S52.md:
- ID, objetivo, evidencia, hipótesis, alternativas investigadas y elección razonada.
- Herramientas, MCP y skills concretos realmente disponibles; para qué se usará cada uno; fuentes consultadas; recursos omitidos y motivo.
- Agentes/modelos disponibles, asignación, entregables, límites, dueño de cada archivo y tareas independientes paralelizables.
- Archivos/contratos afectados, flags, riesgo, rollback, protección de datos, causalidad.
- Presupuesto de variantes, seeds, tiempo, CPU/RAM/GPU, reintentos; criterio de éxito y parada.
- Tests RED→GREEN, baseline, métricas, particiones, controles, protocolo de comparación y verificador independiente.
No pedir aprobación intermedia si autorizado; ejecutar inmediatamente. No implementar antes de planificar. Si aparece evidencia nueva, registrar ajuste previo a ejecutar variante adicional; no cambiar criterios tras ver resultados.

## 4. Selección de recursos deliberada
- Gentle-Orchestrator: propietario de plan, integración, Git, logbook, permisos, límites y resolución de discrepancias; agrupa bloques coherentes en cada ronda Goal.
- gentle-ai-explore: diagnóstico read-only, mapa de contratos, alternativas y evidencia; contrastar código real.
- gentle-ai-worker: implementación y pruebas delimitadas; entregables reproducibles, sin commits; no editar fuera de asignación.
- gentle-ai-verify: reproducción independiente read-only; revisar evidencia de datos y comportamiento. Para ML o cambios de lógica críticos, separar auditor de metodología/datos y auditor funcional, si disponibles. No limitarse a leer informe del worker.
- CodeGraph: dependencias, callers, puntos de integración; validar contra código real. Engram: decisiones, checkpoint y recuperación; logbook ODD como rastro auditable. Playwright: pruebas UI/API, perfiles, playback, estados y errores; agent-desktop solo interfaz autorizada sin cámaras físicas. Context7: docs de versiones/APIs; Tinyfish u otra búsqueda pública disponible para literatura, si aporta valor. No activar plugins deshabilitados (MLflow, n8n, etc.).
- Skills: inventariar catálogo real antes de elegir. Buscar systematic-debugging, computer-vision-scientist, test-driven-development, verification-before-completion, revisión, estadística/ML, experimentación y ODD/Gentle si existen; leer instrucciones y registrar finalidad. No fingir que una skill se cargó si no está instalada.
- Si herramienta falla, registrar error y alternativa local; no simular resultado. Usar recursos para reducir incertidumbre, no para cumplir una cuota de llamadas. Paralelizar solo con superficies disjuntas y snapshots estables; máximo total de workers autorizado.

## 5. Método experimental y causalidad
Reutilizar caché y arnés existentes. Mantener identificadores de evento/actor/grupo, timestamps originales, hashes, máscaras, detecciones vacías. Baselines congelados. Para instrumentación o flags off, equivalencia por evento/frame/track de estados, transiciones y alertas (ignorar campos diagnósticos nuevos); igualdad de confusiones no basta. Toda modificación funcional con tests de fronteras, huecos, cambios de sesión, múltiples personas, no futuro/no observaciones inventadas. Guardas de permanencia independientes. Reportar IDs discordantes, por dataset y grupos; escenario solo donde disponible, no extrapolar. Mixed separado. Preservar precisión, recall, especificidad, F1/F2, Pareto, abstenciones/cobertura, latencia y memoria. No confundir alerta por evento con falsa alarma por hora ni tiempo hasta alerta con tiempo desde caída real sin onset.

## 6. ML: evitar repetir S32
- Inspeccionar primero implementación y scores. Baselines triviales, reglas y métricas bajo presupuesto de FP. No asumir causa del fracaso ni interpretar F2 como único criterio.
- Separar outer G1 (39 grupos reportados) y outer G2 (32 clusters actor inferido reportados); verificar mapeos reales, disjunción y cobertura por clase. Si agrupación es incierta, declararlo. No aplicar solo bootstrap G2 a scores entrenados con G1 como sustituto de evaluación G2. Si nested no viable, declarar exploratorio y no reclamar generalización.
- Dentro de cada outer train: inner CV agrupada para imputación, escalado, selección, muestreo, hard negatives, feature learning, pseudoetiquetas dependientes de ajuste, arquitectura, early stopping, pooling, calibración, umbral y fusión. Outer exclusivamente evaluación. No seleccionar con curvas outer ni reoptimizar en ellas; si el diseño cambia tras observarlas, marcar exploración adaptativa. Registrar fold IDs, seeds, hashes, scores/preds, parámetros y artefactos. Presupuesto FP inner predefinido y escalado por número de negativos; informar FP obtenido outer, no forzar cupo eligiendo umbral con etiquetas outer.
- MIL real: loss por evento/bolsa, no declarar cada ventana positiva por pertenecer a vídeo positivo. Máscaras y eventos sin ventana explícitos; comparar misma cobertura y no contar veto por ausencia como mejora aprendida. No convertir heurísticas en verdad terreno. Ponderación por evento y controles frente a duración/número de ventanas. Minería de negativos solo train interno.
- Causal online: cada score usa únicamente observaciones hasta timestamp actual; si training pooling usa vídeo completo, no desplegar como decisión retrospectiva. No usar duración final, posición relativa al final, ID de dataset/actor ni etiquetas como feature. Evaluar onset proxy solo cuando disponible, claramente identificado. Test de invariancia de prefijo: misma salida hasta t para secuencias con prefijo idéntico y futuros distintos.
- Comparar contra mejor regla con mismos eventos, support y protocolo; cuantificar ganancia atribuible al ML, no puerta heredada. Clasificador cascada no puede recuperar candidatos que nunca recibe. Mantener ML experimental hasta demostrar utilidad. Reportar incertidumbre y limitación de YOLO entrenado en mismo train; ninguna evaluación de esta etapa es validación independiente final.

## 7. Verificación y cierre obligatorio
Al cerrar fase: suite fresca y comandos/entorno, replay o pruebas apropiadas, verificador independiente con recomputación propia (scores, confusiones, deltas, hashes, equivalencia, causalidad, recursos); resolver diferencias o declarar bloqueo. Para ML auditar splits, transformaciones, thresholds y leakage, no solo métricas. Para UI ejecutar Playwright y validar selector, defaults, reset y errores. Para runtime medir memoria real y límites, no solo contar objetos. Si falla una hipótesis, preservar evidencia, aislar/revertir cambios propios con rollback seguro; continuar tareas independientes. Nunca hacer git clean/reset destructivo.

Actualizar PROGRESO_S40_S52.md, INFORME_PROGRESO.md, logbook y Engram con plan, evidencia, recursos usados, desviaciones, resultados, tests, veredicto, estado y siguiente acción exacta. Después de cada cierre iniciar planificación de siguiente fase autorizada sin esperar mensaje. Si Goal pausa, registrar punto de reanudación; no intentar evadir 50 rondas. Si termina todo, detenerse. La calidad y la trazabilidad priman sobre la velocidad.
