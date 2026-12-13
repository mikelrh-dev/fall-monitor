# Plan de auditoría técnica en oleadas (solo análisis)

> Estado: **planificado, no ejecutado**. Ninguna oleada autoriza cambios de código:
> cada hallazgo se reporta con severidad y propuesta, y su corrección requiere
> autorización expresa separada. Sin commits, sin inferencias nuevas, sin entrenar,
> solo caché `train` en CPU con recursos limitados, nunca val/test/holdout/test_real.
> Métricas del detector congeladas a verificar en cada oleada que toque replay:
> TP 352 / FP 60 / FN 41 / TN 199.

## Cómo se ha construido este plan (fuentes)

- **CodeGraph**: mapa de entrypoints y blast radius ya explorado (`Pipeline`,
  `Procesador`, `ShadowRuleEngine`, `PermanenciaMultiTrack`, `GeometryEvaluator`,
  `FloorTimer`); se reutiliza en cada oleada para acotar qué símbolos auditar.
- **TinyFish** (búsquedas de planificación): fallos típicos en detección de caídas con
  pose (oclusión, keypoints falsos, problemas por dataset/perspectiva) — títulos
  IEEE/JELS obtenidos; la búsqueda específica de *leakage* dio timeout dos veces y
  queda reprogramada en la Oleada 3.
- **Context7** (scikit-learn): `GroupKFold` y pipelines ajustados por fold como
  referencia oficial para la parte de validez de datos (Oleada 3). Ultrlytics/OpenCV
  solo se consultarán en la Oleada 5 si hace falta documentar parámetros de inferencia.

## Reglas de ejecución de todas las oleadas

- Severidad: **Alta** (afirma algo falso al usuario, pierde caídas o bloquea el sistema),
  **Media** (degrada decisiones, duplica alertas o diverge entre modos), **Baja** (deuda,
  cosmética o portabilidad). Todo hallazgo lleva: evidencia (archivo:línea, sonda o captura),
  impacto, propuesta y riesgo si no se arregla vs. riesgo de arreglarlo.
- Sondas desechables en `%TEMP%` (no en el repo); si una sonda merece quedarse, va a
  `experiments/auditoria/` con su `salidas/` ignorada. Nada en `src/` ni en visores.
- Verificación de no-regresión por oleada: suite completa en verde y, si se toca replay,
  TP352/FP60/FN41/TN199 exactos. Si algo cambia, se detiene y se presenta la causa.
- Paralelismo: máximo 3 subagentes en vuelo (con el modelo autorizado
  `opencode/muse-ember-1.1-free`); la Oleada 7 incluye doble juez independiente
  reejecutando las afirmaciones críticas (confirmado/refutado/no verificable).

---

## Oleada 0 — Baseline congelada y mapa del sistema (fundación)

**Objetivo:** foto fija verificable del estado actual antes de juzgar nada.

- [ ] Inventario de entrypoints y flujos (CodeGraph): `Pipeline`/`cli` (producción),
  `probar_web` (cacheado/inferencia/IP), `probar_camara`, `probar_videos`, scripts de
  evaluación/experimentos; diagrama de datos `fuente → pose → tracker → sombra →
  permanencia → UI`.
- [ ] Matriz de configuración efectiva por modo: qué JSON/valores manda en cada uno
  (visor de prueba, permanencia experimental, defaults de producción, args de BAT),
  con hashes de los JSON relevantes.
- [ ] Replay de referencia de métricas del detector (debe dar TP352/FP60/FN41/TN199)
  y ritmo cacheado (~8 fps) como línea base numérica.
- [ ] Inventario de BAT/rutas/dependencias (intérprete, pesos por defecto, puertos).

**Criterio de aceptación:** mapa y matriz reproducibles desde código (sin afirmaciones
de memoria); baseline numérica archivada. **Checkpoint:** revisión humana del mapa antes
de seguir. Tamaño: M. Dependencias: ninguna.

## Oleada 1 — Correctitud funcional y coherencia entre modos

**Objetivo:** ¿hacen lo mismo los cuatro modos donde deben, y se reinicia todo donde debe?

- [ ] Paridad cacheado/inferencia/webcam/IP: mismo factory, mismos tracks, misma
  permanencia; divergencias restantes (respaldo single-track del `Procesador`,
  `probar_videos` legacy, runtime fuera de alcance declarado).
- [ ] Reinicios: cambio de vídeo, vuelta de bucle, cambio de sesión, desconexión/
  reconexión del stream, pausa/paso — sondas deterministas por modo.
- [ ] Alertas: unicidad por episodio en sombra y permanencia, rearme tras recuperación,
  semántica `BLOCKED` post-alerta y re-alerta con ID nuevo (sondas tipo L58/L62).
- [ ] Timestamps: cacheado (deltas reales), inferencia de vídeo (`CAP_PROP_FPS`),
  cámaras (reloj de pared/monótono), huecos y marcas no monótonas.

**Aceptación:** tabla modo×propiedad con evidencia por celda. Tamaño: L (dividir en
1a paridad/reinicios y 1b alertas/timestamps si crece). Dependencias: Oleada 0.

**Estado:** ejecutada (2026-12-11) — ver `docs/AUDITORIA_OLEADA0.md`.
Baseline: TP 352/FP 60/FN 41/TN 199 exactos, cacheado 8,16–8,19 fps, suite 318 OK
(30,8 s bajo contención del entrenamiento). El modelo definitivo aún no está
designado (`best/last` mutando): la baseline numérica deberá re-ejecutarse al cambiar los pesos.

### Checkpoint tras Oleadas 0–1
Baseline + mapa revisados; cero hallazgos Alta sin clasificar; decisión humana sobre
qué severidades bloquean el resto del plan.

## Oleada 2 — Robustez, concurrencia y recursos

**Objetivo:** fallos silenciosos, hilos, memoria y crecimiento en sesiones largas.

- [ ] Servidor/threads: puerto exclusivo (ya corregido; verificar ausencia de regresión),
  clientes lentos, handler bloqueado en escritura, excepciones fuera de los `try`.
- [ ] Lector de cámara: hilo en `VideoCapture.read` bloqueado al cerrar, descartes,
  reconexión tras caída de la fuente IP.
- [ ] Memoria: crecimiento de contextos (poda), listas de alertas (tope), imágenes en
  memoria del modo cacheado, caché de imágenes del navegador; sesiones largas sintéticas.
- [ ] Entradas límite: detecciones vacías/malformadas cacheadas, fps 0/metadatos raros,
  timestamps repetidos/no monótonos, sesiones que cambian a mitad.

**Aceptación:** cada escenario con resultado observado (no inferido). Tamaño: M.
Dependencias: Oleada 1 (paralelizable con la 3 tras el checkpoint).

## Oleada 3 — Datos, splits y validez de las métricas

**Objetivo:** que ningún número presentado signifique más de lo que debe.

- [ ] Integridad de caché: identidad por hash, cobertura de eventos, finuras de lectura
  (cabecera/cierre ya validados por el lector común) y procedencia temporal.
- [ ] Etiquetas: evento vs. postura vs. superficie; `mixed` fuera de la binaria;
  reintentar búsqueda TinyFish de leakage y contrastarla con Context7 (GroupKFold).
- [ ] Validez de calibraciones: in-sample de umbrales de permanencia y del detector;
  diseño de validación por grupos (sujeto/linaje) dentro de train para la siguiente fase.
- [ ] Cobertura por dataset/escenario/perspectiva: dónde hay evidencia y dónde solo hay
  eventos (denominadores pequeños, p. ej. FallVision evaluable).

**Aceptación:** dictamen por afirmación numérica del proyecto (robusta / in-sample / no verificable).
Tamaño: M. Dependencias: Oleada 0; paralelizable con la 2.

## Oleada 4 — Visión y dominio (perspectiva, fantasmas, superficies)

**Objetivo:** dónde falla la geometría/los modelos, con revisión visual muestral.

- [ ] Fantasmas: auditoría visual de los 21 track-candidatos (L57) más muestreo aleatorio
  ciego de tracks cortos; prevalencia real separada de personas inmóviles.
- [ ] Perspectiva: sensibilidad de ángulos/umbrales por altura/azimut de cámara usando
  los escenarios disponibles (colchoneta elevada, cama, silla, de pie) sin inventar
  etiquetas de superficie donde la caché no las trae.
- [ ] Semántica suelo/horizontal: estado de la limitación en UI y docs; requisitos del
  sistema de zonas (diseño ya escrito, aquí solo se audita su viabilidad/datos necesarios).
- [ ] Privacidad en el hogar: qué se graba o no por modo, exposición en red local, mensajes.

**Aceptación:** prevalencia con denominador y método; escenarios revisados con capturas.
Tamaño: L (1a fantasmas, 1b perspectiva/superficies). Dependencias: Oleadas 1 y 3.

## Oleada 5 — Rendimiento y tiempo real

**Objetivo:** presupuesto de latencia por modo y dónde se pierde el tiempo real.

- [ ] Perfiles por etapa ya iniciados (inferencia CPU domina): extender a cacheado
  tras cambios, cámara local e IP, con y sin entrenamiento en curso como factor.
- [ ] Cadencia garantizable por modo (procesar todo vs. muestrear a 8 fps vs. último
  fotograma), memoria por fotograma y coste del dibujo/encode en resoluciones extremas.
- [ ] Contención CPU/GPU y comportamiento con el entrenamiento activo; parámetros de
  inferencia documentados vía Context7 solo si se necesita citarlos.

**Aceptación:** tabla modo×resolución×dispositivo con ms/fotograma y fps sostenible.
Tamaño: M. Dependencias: Oleada 1. No ejecutar GPU mientras entrene el modelo definitivo.

## Oleada 6 — Mantenibilidad, deuda y coherencia documental

**Objetivo:** que el próximo cambio no nazca duplicado ni contradicho.

- [ ] Duplicidades: tres caminos de geometría (legacy `Procesador`, sombra por lado,
  permanencia por track) y qué une el plan de integración sin romper paridad.
- [ ] Configuración dispersa (JSONs vs. constantes vs. args de BAT) y su inventario
  de fuerzas (qué gana si hay conflicto, por modo).
- [ ] Cobertura de tests por riesgo (blast radius de CodeGraph cruzado con la suite):
  zonas sin red (servidor, stream, rearme largo, cámaras sin señal).
- [ ] Deriva documental: README/docs/logbook frente a comportamiento verificado;
  código muerto y referencias a rutas históricas.

**Aceptación:** lista de deuda con coste de oportunidad y orden sugerido. Tamaño: M.
Dependencias: Oleadas 0–1; paralelizable con 3–5.

### Checkpoint tras Oleadas 2–6
Revisión humana del registro consolidado de hallazgos antes de la consolidación:
se confirman severidades y qué merece propuesta de corrección inmediata.

## Oleada 7 — Consolidación, contradicción y roadmap

**Objetivo:** un único informe decisionable, no seis informes sueltos.

- [ ] Registro único de hallazgos (severidad, evidencia, propuesta, riesgo si no se arregla
  vs. riesgo de arreglarlo) y mapa de dependencias entre propuestas.
- [ ] Doble juez independiente sobre las afirmaciones Alta/Media principales
  (confirmado / refutado / no verificable, sin leer el trabajo del otro juez).
- [ ] Roadmap de remediación por oleadas de corrección (cada una con verificación y rollback),
  separando lo que bloquea la evaluación del YOLO definitivo de lo que puede esperar.
- [ ] Actualización de logbook y Engram; presentación con problemas resueltos/pendientes
  simulada como borrador para tu aprobación antes de cualquier implementación.

**Aceptación:** informe final revisado por los jueces; ninguna afirmación Alta sin evidencia
reproducible; decisiones pendientes enumeradas para el usuario. Dependencias: todas.

## Ejecución realizada (2026-12-11)

- **Oleada 0**: ejecutada — `docs/AUDITORIA_OLEADA0.md` (mapa, matriz de configuración, baseline).
- **Oleadas 1–6**: ejecutadas en modo solo lectura (sondas en el temporal del sistema,
  revisión visual muestral y perfiles existentes); resultados consolidados en
  `docs/AUDITORIA_OLEADAS_1_7.md` junto con el registro de hallazgos abiertos.
- **Oleada 7**: ejecutada — doble juez `gentle-ai-verify` (Juez A funcional: 5/5
  confirmadas ejecutando tests puntuales en scratch; Juez B datos/diseño: 5/5 confirmadas,
  solo lectura). El plan queda cerrado; las correcciones derivadas requieren autorización
  expresa por lote y no se han implementado en esta auditoría.

## Riesgos del propio plan

| Riesgo | Impacto | Mitigación |
|---|---|---|
| Contención con el entrenamiento definitivo (CPU) | Mediciones de rendimiento no reproducibles | Prioridad baja, 1 hilo en sondas, anotar carga concurrente |
| Caché/temporal como única evidencia visual | Sesgo a los escenarios presentes en train | Declarar denominadores y escenarios sin etiqueta; no extrapolar |
| Deriva entre visores y runtime durante la auditoría | Comparar sistemas distintos | Oleada 0 congela el mapa; todo cambio posterior se registra |
| Volumen (670 eventos × sondas) | Oleadas eternas | Muestreo estratificado declarado en la Oleada 4; automatizar contadores |

## Preguntas abiertas para el usuario (al ejecutar)

- ¿La semántica de permanencia a auditar es «horizontal persistente» o se exige suelo
  literal (zonas) como criterio de corrección?
- ¿Se acepta que la Oleada 4 revise visualmente fotogramas de train (incluidas personas
  tumbadas intencionadamente) como parte de la evidencia?
- ¿Qué severidad bloquea seguir a la evaluación del YOLO definitivo: solo Altas, o también Medias?
