# Protocolo obligatorio de ejecución por fases

## Regla principal
Antes de CADA fase (y de cada subfase que modifique lógica), Gentle-Orchestrator debe planificar explícitamente cómo la afrontará, registrar el plan y después ejecutarlo. No basta un plan global ni una lista de herramientas. No pedir aprobación intermedia si el alcance ya está autorizado; detenerse si excede permisos. No declarar completada una fase solo por tener un plan.

## 1. Recuperar contexto y planificar
Leer AGENTS.md y reglas locales, PLAN_MAESTRO.md, PLAN_NOCTURNO.md, este protocolo, INFORME_PROGRESO.md, logbook ODD y Engram. Verificar rama, HEAD, diff, recursos, dependencias y artefactos reales. Tras compactación repetir lectura y reanudar desde el último checkpoint verificado; no repetir trabajos terminados sin motivo.

Registrar antes de ejecutar:
- ID, objetivo, evidencia previa, hipótesis falsable, dependencias y criterios de éxito/parada.
- Archivos y contratos afectados, riesgos, flags, rollback sin destruir trabajo previo.
- Herramientas/MCP concretos, para qué se usarán y cómo verificar disponibilidad; skills reales que se cargarán (nombre y finalidad); agentes elegidos, modelo disponible, tareas y entregables. Si alguno no aporta valor, justificar su omisión. No inventar capacidades.
- Orden, tareas paralelizables con superficies disjuntas, propietario de cada archivo, presupuesto de variantes/tiempo/CPU/RAM/GPU y límites de reintento.
- Tests RED→GREEN, comparación BASE/C2 y candidata previa, métricas, verificador independiente y evidencia esperada.

## 2. Seleccionar recursos deliberadamente
Inventariar recursos instalados, no activar plugins ni instalar dependencias. Usar skills pertinentes de Gentle/ODD, TDD, revisión, experimentación o ML según catálogo real; leer sus instrucciones antes de utilizarlas.
- gentle-ai-explore: inspección read-only, contratos, diagnóstico causal y alternativas.
- gentle-ai-worker: implementación delimitada, tests, experimentos aislados; no commits ni edición fuera de asignación.
- gentle-ai-verify: revisión independiente read-only, replay propio y comprobación de resultados, no limitarse a repetir afirmaciones del worker. Para cambios sensibles, separar juez de datos y juez funcional.
- Gentle-Orchestrator: propietario del plan, logbook, integración, permisos, resolución de conflictos y Git.
- CodeGraph: dependencias y puntos de integración; contrastar con código real.
- Engram: decisiones, referencias, progreso y reanudación; no guardar secretos ni imágenes privadas.
- Playwright: pruebas funcionales web, API y estados; agent-desktop solo interfaces autorizadas, nunca cámaras físicas durante ausencia.
- Context7: documentación de APIs cuando haga falta; Tinyfish solo si una consulta pública es necesaria y autorizada. No enviar datos privados ni código a servicios externos.
- MLflow/n8n/otros deshabilitados: no activar. Usar JSON/CSV/hashes existentes.
Si un recurso falla, registrar alternativa local; no simular su resultado. Evitar llamadas decorativas a herramientas.

## 3. Ejecutar y verificar
Cambios mínimos, flags off, una hipótesis por variante, tests primero. Reutilizar infraestructura. No editar concurrentemente los mismos módulos. Mantener límites de memoria y procesos; limpiar solo scratch propio identificado. No matar procesos ajenos. Registrar comandos, versiones, hashes, tiempos y artefactos.

Replay completo de 670 eventos; métricas binarias sobre 652, mixtos aparte. Comparar IDs recuperados/perdidos, FP nuevos/eliminados, por dataset/escenario/grupo; recall, precisión, especificidad, F1/F2 y Pareto. En instrumentación/flags off exigir equivalencia por evento, frame y track (estados, transiciones y alertas; excluir campos diagnósticos añadidos). Causalidad: no futuro, no muestras inventadas, no crédito de huecos. Suite fresca tras cada subfase que toque src y al cierre. Verificador independiente reproduce resultados; corregir discrepancias antes de cerrar.

## 4. Puertas estadísticas
Reproducir protocolo S25 real desde código e informes, sin reinterpretar G1/G2: G1 39 grupos de cabecera, G2 agrupación más estricta por actor inferido (32 clusters reportados). Registrar incertidumbre de agrupación. Referencia histórica: ganancia neta ≥8, IC95% bootstrap por grupos de delta recall >0, FP≤60, pérdida de permanencia ≤2; verificar definición exacta y referencia en S25. Reportar además mejora incremental contra C2 (352/47) y guarda nocturna estricta de permanencia 194/217 fija y ≤43 alertas ADL. Si cambia un criterio, declararlo antes de evaluar y no sustituir el histórico.

Separar exploración de recomendación: conservar variantes no dominadas con regresiones explícitas; combinaciones acotadas justificadas incluso si una variante no pasa sola. G1+G2 necesarios para recomendar mejora respaldada; si falla, solo exploratoria. No atribuir pooled OOF de múltiples configuraciones a una configuración única. Selección adaptativa sobre train y YOLO entrenado en train implican optimismo; no llamar a esto validación independiente. Para ML usar selección anidada y no optimizar con folds externos. No abrir reservados.

## 5. Cerrar y avanzar
Registrar en INFORME_PROGRESO.md y logbook: plan, cambios, métricas, pruebas, veredicto, limitaciones, variante y siguiente paso. Marcar completada, exploratoria, omitida o bloqueada con evidencia. Actualizar Engram. Solo avanzar cuando la fase esté verificada o su falta de utilidad esté documentada. Si hay bloqueo aislado, continuar tareas independientes; si afecta integridad o equivalencia, detener cambios dependientes. No forzar objetivos numéricos.

Presupuesto: antes de cada fase fijar límites concretos; por defecto hasta dos intentos de corrección por fallo repetido antes de reevaluar o cerrar bloqueo. No bucles ilimitados. No prometer ejecución continua si el host/Goal no la soporta.
