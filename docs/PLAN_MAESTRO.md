# Plan maestro — Fall Monitor

Estado tras S27 (verificado): **S27 completada y verificada** — commit de cierre `0e5a4bde781953c88f8eba0e42eb52af4fb24c06` sobre `31993be` (cierre S26), **569 tests OK** (parent + verificador independiente, 7/7 probes CONFIRMED), C2 activo en los cuatro visores mediante factoría común, producción intacta, checkpoint sin cambios. Ninguna de las 31 configuraciones evaluadas en S27 supera íntegramente G1+G2; c8 queda como **candidata experimental no promovida**, no como mejora validada. Permanencia sin regresiones: 194/217 y 43 falsas. Este documento define la hoja de ruta, no concede permisos por sí mismo: manda PLAN_NOCTURNO.md y las instrucciones superiores del proyecto. La numeración posterior a S27 es organizativa.

## Referencias congeladas
- Nano definitivo `models/best.pt` (SHA prefijo 62bb56ea; verificar hash completo); provisional `old_model/best_old.pt` (98aebe2a…); no cambiar pesos.
- Dataset temporal `d748a393d7a907b5baac66ce393dddb67e4e89211a539bbacff237bc647a69f4`: 804 eventos, 89.394 imágenes; usar exclusivamente la caché train existente.
- Caché definitiva `e66d211ffbc21b3d574c2a3822b96aefa39889968385ca29baff23b27e9a1213`: 670 eventos, 68.492 muestras, 8 FPS objetivo, 1280, conf .25, IoU .7, max_det 300, CUDA batch 2. 393 caídas, 259 ADL, 18 mixtos separados.
- BASE: TP341 FP58 FN52 TN201. C2: TP352 FP47 FN41 TN212. C2 recall 89,57%, precisión 88,22%. Nano original BASE: 305/78/88/181. Provisional BASE: 352/60/41/199. No confundir checkpoints.
- C2: trunk 25°, aspecto .8, ventana mínima 100 ms; BASE experimental 35°/.4/200 ms; defaults producción 65°/1/200 ms. Snapshot `configs/visor_base_definitivo.json`; activo `configs/visor_prueba.json`.
- Permanencia experimental: 194/217 sobre denominador fijo, 43 alertas en ADL/259; proxy de postura horizontal, no verdad terreno de contacto con suelo. No acreditar huecos.
- C8 experimental (S27, NO activa ni promovida): TP357 FP52 FN36 TN207, P .8729 R .9084 F1 .8903 F2 .9011; conflicto de lados a favor de LYING + secuencia ≥2 muestras span 0 sobre C2; falla G1/G2 solo por neto +5<8. Configuración en `configs/candidata_s27_c8_experimental.json`; no cableada al visor. Usar como referencia comparativa junto a C2 en S28; BASE sigue como referencia histórica.
- Consultar `docs/PROPUESTAS_ESTRUCTURALES_S26.md`, informes S25/S26, configuraciones y logbook existentes; verificar nombres reales.

## Hoja de ruta

### S27 — Activación, confirmación y geometría
Ejecutar F0–F6 detalladas en PLAN_NOCTURNO. Cerrar instrumentación de ausentes, microrejilla, confirmación condicionada, secuencia raw, geometría e histéresis. Comparar individual y conjuntamente. Entregar candidata experimental o conclusión negativa.
**Estado real: completada y verificada.** S-A neutra probada (0 diffs por evento); S-C sin puerta (12/12); S-E solo pierde elasticidad (sin utilidad); S-B solo rinde sin span (+1 TP); geometría continua gana recall con coste FP (f30 TP362/FP73); histéresis refutada (rachas B de 1 frame) y no implementada. Ninguna configuración supera G1+G2. C8 candidata experimental (arriba). Detalle: `docs/S27_RESULTADOS.md`; payloads reproducibles con los scripts de `experiments/s27/` (salidas no versionadas, precedente S25/S26).

### S28 — Continuidad temporal y tracking
Partir de errores residuales de S27. Medir fragmentación, ausencias, expiraciones y reasociaciones. Priorizar conservar estado dentro del mismo ID durante huecos breves, con expiración acotada y evidencia observada. S-D requiere diseño real: snapshot diagnóstico no restaura estado, tracker no tiene velocidad ni re-ID fiable. Solo explorar transferencia cross-ID si hay evidencia suficiente y arbitraje conservador uno-a-uno; abstenerse ante ambigüedad. Tests de dos personas, cruces, desaparición, reentrada, recuperación y cambios de sesión. Nunca transferir permanencia ni confirmar por ausencia.

### S29 — Recalibración conjunta
Recalibrar solo parámetros afectados, con presupuesto predefinido y frontera Pareto. Evaluar G1/G2 y estabilidad por dataset, escenario y grupos; registrar resultados negativos. Cerrar techo práctico cuando las mejoras marginales no sean robustas o aumenten riesgo; no perseguir una cifra objetivo.

### S30 — Fantasmas
Tres fantasmas conocidos no constituyen conjunto etiquetado suficiente. Examinar calidad de pose, anatomía, persistencia y continuidad con controles de personas reales inmóviles. No etiquetar ambiguos ni filtrar por inmovilidad. Solo implementar variantes conservadoras justificadas; si no hay evidencia, cerrar como no resuelto.

### S31 — Superficies y permanencia
Implementar experimentalmente configuración por cámara: polígonos suelo/cama/sofá/otras/desconocido, contacto estimado y abstención ante ambigüedad, movimiento o falta de calibración. Validar coordenadas, solapes, cambios de resolución y reset. No inventar zonas de datasets ni etiquetas de superficie. Tests sintéticos y configuración de ejemplo claramente ficticia. Mantener separación entre horizontalidad y contacto con suelo; no acreditar tiempo no observado ni transferirlo entre IDs o superficies. La instalación física y eficacia real quedan pendientes.

### S32 — ML clásico con supervisión débil
Solo tras techo práctico de reglas. Reutilizar `experiments/temporal_classifier/`. Regresión logística, Random Forest, XGBoost si disponible, MIL con etiquetas de evento. Ventanas causales 2/4/8 s, características geométricas, cinemáticas y temporales; no inventar etiquetas por frame. No entrenar solo con errores. Comparar independiente, cascada y complemento. Separar grupos/actores/eventos antes de transformar datos; escalado, selección, hiperparámetros y umbrales dentro de folds internos. Evaluación externa agrupada anidada G1/G2; si no es viable por pocos grupos, declarar limitación. No confundir miles de frames con ejemplos independientes. CPU acotada, sin instalar dependencias.

### S33 — ML temporal avanzado
Solo si S32 justifica coste adicional: TCN/GRU pequeños, regularizados, causalidad, presupuesto de entrenamiento y comparación justa. Mismas particiones y etiquetas débiles. Omitir si faltan dependencias o evidencia.
**Estado real: no ejecutada (condición no cumplida).** S32 demostró que el cuello es la supervisión débil (independiente FP≈254; cascada sin veto aprendido), no la capacidad del modelo; una red temporal hereda el mismo problema con más coste.

### S34 — Motor híbrido
Solo con evidencia de utilidad de ML: verificador de reglas, detector complementario y referencia independiente. Medir techo de recall de cascada, latencia, abstención y errores nuevos. Evaluar sistema completo con selección interna y folds externos; flags off, sin promoción.
**Estado real: no ejecutada (condición no cumplida).** La cascada S32 solo vetó el FP sin ventanas por construcción (score 0), sin discriminación aprendida; no hay utilidad ML que hibridar.

### S35 — Rendimiento y transmisión
Auditar captura, inferencia, decisiones, descarte, latencia extremo a extremo p50/p95/p99, jitter, colas, CPU/GPU/RAM, reconexión. Offline sin perder observaciones; directo cola acotada y priorizar actualidad. Referencia 1280/8 decisiones/s; medir antes de modificar. Vídeos autorizados y fuentes simuladas, sin cámaras físicas durante ausencia. No confundir latencia YOLO con latencia total. No persistir nuevas cachés de predicción.

### S36 — Calibración física supervisada (reservada)
Con usuario presente: webcam/IP, movimientos cotidianos seguros, observación por Playwright/agent-desktop si disponibles y telemetría causal. No pedir caídas reales. Medir continuidad, transmisión y posturas; correcciones contrastadas con caché, sin sobreajustar a una persona/habitación. Consentimiento para cualquier grabación; por defecto no grabar.

### S37 — Integración experimental runtime
Preparar adaptador/perfil opt-in, contratos compartidos, múltiples personas, sesiones largas, desconexiones, reinicios, memoria acotada. Mantener producción y C2 activos intactos. Probar con fuentes simuladas. Promoción requiere autorización.

### S38 — Validación independiente (reservada)
Congelar candidata, protocolo, umbrales y criterios antes de abrir conjuntos reservados. Solicitar autorización expresa. Evaluar val/test/holdout/test_real según su función y procedencia, sin reutilizar test para ajuste. Medir por grupo, escenario, latencia, falsas alarmas por tiempo si datos lo permiten. Validación de campo en residencias, privacidad y supervisión humana antes de cualquier uso asistencial real.

### S39 — Auditoría y documentación
Reproducibilidad, inventario de cambios, dependencias/licencias, limitaciones, instrucciones de instalación y pruebas, riesgos y rollback. Auditoría final tras S38; durante la noche solo preparación documental y auditoría del alcance ejecutado.
