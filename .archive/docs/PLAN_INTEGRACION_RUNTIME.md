# Plan de integración futura en el runtime (solo diseño, sin implementar)

Objetivo: que exista **un único motor configurable** para detección de caídas,
seguimiento y permanencia, usado por el runtime de producción (`app.Pipeline`/`cli`)
y por todos los visores, sin duplicar lógica ni configuraciones divergentes.
Hoy los visores usan `crear_motor_prueba()` + `crear_permanencia_multi(bilateral)`,
mientras que `Pipeline` usa defaults single-track propios: esta divergencia es
intencionada hasta completar la integración.

## Diseño propuesto

1. **Una configuración versionada por entorno** (un solo JSON por despliegue, con hash
   registrado en telemetría):
   - detector de caídas: el actual `ShadowRuleSettings` (`configs/visor_prueba.json` es
     hoy la selección experimental; producción elegiría la suya por perfil).
   - seguimiento: el mismo `TrackingRuleSettings` para tracker y para el gestor de
     permanencia (los IDs nunca se recalculan por separado).
   - permanencia: modo `single` (legado) o `multi` (por track), criterios geométricos
     y, si se adopta, la variante bilateral desde su JSON experimental — nunca constantes
     dispersas entre scripts.
   - zonas (cuando existan): polígonos por `camera_id` (§6 de `DIAGNOSTICO_VISOR_WEB.md`).
2. **Una fachada de motor** (`MotorVigilancia` o extensión de `Pipeline.step`):
   adaptador de pose → un único tracker → por track: estabilizador + detector +
   evaluador geométrico + temporizador. Los modos solo cambian la fuente de
   detecciones (caché, vídeo, cámara) y la cadencia, documentadas como política
   explícita por fuente: en vídeo/caché rige el tiempo de la fuente (nunca el reloj
   de pared); en cámara, el reloj real con descartes acotados por `max_gap`.
3. **Alertas tipadas únicas**: `caida` y `permanencia` con `track_id`, deduplicadas
   por episodio y con rearme tras recuperación válida (semántica actual del gestor
   multi-track). La UI nunca afirma suelo literal sin zonas calibradas.
4. **Validación por capas antes de activar**: replay de métricas del detector sobre la
   caché (debe reproducir la referencia vigente, hoy TP 352/FP 60/FN 41/TN 199 en train),
   tests de permanencia por track y de rearme, y prueba de latencia de extremo a extremo
   en el hardware objetivo (no solo fps de proceso).

## Migración por fases (cada una con su autorización)

1. Extraer la fachada tras un flag apagado por defecto, manteniendo el camino actual:
   paridad de decisiones en replay (mismas alertas, mismos tiempos) como condición de paso.
2. Migrar los visores a la fachada (ya comparten factory; `Procesador` pasaría a ser
   un adaptador fino de fuente sin geometría/temporizador propios duplicados).
3. Activar multi-track en `Pipeline` mediante el perfil de configuración, con rollback
   por flag a single-track.
4. Adoptar la variante bilateral (o la que decida la validación por grupos pendiente)
   solo dentro de la configuración de permanencia, nunca como constante en scripts.
5. Integrar zonas cuando el diseño tenga casos etiquetados por superficie y validación;
   mientras tanto la UI dice «horizontal persistente».
6. Retirar los caminos duplicados legacy de los visores cuando la paridad esté demostrada.

## Riesgos a vigilar en la integración

- Deriva entre IDs si algún camino vuelve a trackear por su cuenta (prohibido: un solo tracker).
- Doble acreditación si conviven el temporizador legacy del `Procesador` y el multi-track
  (hoy el legacy solo actúa como respaldo sin tracks; en la fachada debe desaparecer).
- Cambios de semántica de huecos/rearme: fijarlos una vez en `FloorTimer`/gestor y
  testearlos, no por script.
- Rendimiento en CPU objetivo con N tracks: presupuesto de ms/track/fotograma y poda de
  contextos ya existentes deben revalidarse al integrar.
