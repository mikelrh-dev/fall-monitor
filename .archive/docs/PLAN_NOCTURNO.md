# Plan nocturno — alcance de ejecución autónoma

Leer primero PLAN_MAESTRO.md, PROTOCOLO_EJECUCION.md e INFORME_PROGRESO.md, además de AGENTS.md y logbook. El usuario autoriza este alcance al activar el Goal. Planificar CADA fase antes de ejecutarla, especificando herramientas, skills, agentes, tareas, riesgos, pruebas y presupuesto; registrar y ejecutar sin esperar aprobación intermedia dentro del alcance. No confundir planificación con implementación.

## F0 — Cierre S26 y referencia
Comprobar rama feature/fall-rule-engine, HEAD real (el plan previo citaba 9986753, no asumir), diff y estado de tests. Si el cierre S26 aún no está commiteado, se autoriza un único commit inicial selectivo de instrumentación, C2, snapshot BASE, tests y docs pertinentes. Revisar staging; excluir pesos, cachés, datasets, scratch, archivos ajenos y secretos. Si ya existe, no duplicarlo. Registrar hash. Ningún commit posterior. No reset/clean destructivo. Reproducir BASE 341/58/52/201 y C2 352/47/41/212, 14 recuperados/3 perdidos BASE→C2. Congelar predicciones individuales y comparador reutilizable. Crear/actualizar logbook S27 antes de editar src. Si referencias no coinciden, detener.

## S27 — F1 a F6 (prioridad máxima)
- F1 S-A: snapshot read-only pre-borrado de tracks expirados y transporte de ausencias relevantes; no llamar observe_missing para observar ni duplicar mutaciones. Memoria acotada. Equivalencia por frame/track y evento con flag on/off.
- F2 S-C: 12 combinaciones exactas recumbent_min_descent_ratio .05/.1/.2 × min_descent_ratio .005/.02 × min_shoulder_speed_ratio_per_s .2/.5; resto C2. Solo overlays, sin src. Comparar G1/G2. Puede ir paralelo con F1 si no lee código en edición: usar snapshot estable.
- F3 S-E: medir solapamiento TP/FP de fuente, erguido previo y racha; distinguir proxy estabilizado de campo causal raw. Flag experimental de confirmación condicionada (recumbent, sin erguido, ambos), registrar evidencia previa al onset. No filtrar retrospectivamente como si fuera detector causal. Medir pérdidas de TP.
- F4 S-B: acumular evidencia LYING raw observada dentro del candidato, semántica explícita UNKNOWN/recovery/expiración, no confirmar sin muestra LYING posterior ni por ausencia. Techo direccional identificado 5 FN, no garantía. No cambiar entrada a postura estabilizada. No descartar automáticamente pequeño aumento FP si Pareto justifica conservar variante exploratoria.
- F5 geometría: analizar A15/B6 y controles, márgenes tronco/aspecto, asimetría, keypoints ausentes, oscilaciones y huecos. Hasta tres flags independientes justificados: puntuación continua, lado fiable, histéresis. No forzar si falta detección; verificar que histéresis del estabilizador no se atribuye al detector que consume raw.
- F6: máximo ~8 combinaciones justificadas, evaluar contra BASE/C2, G1/G2, permanencia fija 194/217 y ≤43 alertas ADL, latencia, memoria, causalidad. Suite y jueces independientes. Guardar candidata en config experimental propia, no promover.

## Fases posteriores autorizadas, en orden
S28 continuidad/tracking → S29 recalibración → S30 fantasmas → S31 superficies → S32 ML clásico → S33 ML temporal condicionado → S34 híbrido condicionado → S35 rendimiento → S37 integración experimental → preparación documental S39. Aplicar detalle de PLAN_MAESTRO y protocolo a cada una. S36 y S38 están reservadas; no ejecutarlas. Si una fase no tiene evidencia suficiente, documentar y omitir; no bloquear las independientes. No es obligatorio terminar todo esta noche.

## Restricciones duras
- Solo caché train definitiva existente para calibración/ML. No acceder a val/test/holdout/test_real ni sus predicciones; no nuevos datasets, etiquetas manuales ni cachés de predicciones. Se permiten resultados derivados, trazas y modelos ML experimentales separados. Pruebas de rendimiento con vídeos train autorizados o fuentes sintéticas, sin persistir predicciones nuevas.
- No reentrenar ni modificar YOLO; no tocar datos, modelos o cachés históricos. No cambiar defaults producción, C2 activo ni promover candidatos. Flags off por defecto.
- No instalar dependencias, activar plugins, realizar operaciones externas irreversibles, subir datos, usar cámaras físicas ni grabar al usuario. No commits salvo cierre S26 inicial autorizado. No borrar archivos ajenos.
- CPU acotada: comenzar con máximo 4 workers totales y un hilo numérico por worker; ajustar hacia abajo si presión RAM/temperatura, prioridad baja cuando sea posible. No ejecutar trabajos GPU concurrentes; GPU solo para pruebas de rendimiento autorizadas, no entrenamiento. No cambiar configuración global del equipo. No desactivar permisos.
- Sin bucles de optimización ilimitados. Fijar presupuesto por fase antes de ejecutar; registrar resultados negativos. Si faltan recursos, omitir o detener según dependencia.

## Parada y entrega
Detener ante integridad dudosa, referencias irreproducibles, regresiones inexplicables con flags off, necesidad de permisos adicionales, límites de recursos o final del alcance. No continuar solo por llenar horas. Si se agota contexto, persistir checkpoint y reanudar consultando documentos. Si Goal no puede continuar, dejar estado exacto y comando/paso siguiente.

Entregar informe consolidado: fases completadas/omitidas/bloqueadas, planes y recursos realmente usados, diffs, métricas individuales/combinadas, Pareto, IDs discordantes, G1/G2, limitaciones, tests y verificadores, latencia/memoria, candidata experimental o ausencia justificada, pasos de rollback, procedimiento de webcam supervisada y validación reservada. Mantener proyecto funcional y C2 activo. Esperar revisión al finalizar.
