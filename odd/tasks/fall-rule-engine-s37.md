# S37 — Integración experimental runtime: adaptador opt-in y fuentes simuladas (sin commits, sin cablear producción)

Objetivo: preparar un adaptador/perfil **opt-in y experimental** que ejercite el runtime completo (motor sombra multi-track + permanencia por track, zonas desactivadas por defecto) sobre fuentes simuladas: múltiples personas, sesiones largas, desconexiones/huecos, cambios de sesión, timestamps no monotónicos y memoria acotada verificable. Producción y C2 activos intactos; ninguna promoción sin autorización separada. Rama @ `0e5a4bd`; sin commits en esta sesión.

## Specs
- S1 (PLAN_MAESTRO S37): «Preparar adaptador/perfil opt-in, contratos compartidos, múltiples personas, sesiones largas, desconexiones, reinicios, memoria acotada. Mantener producción y C2 activos intactos. Probar con fuentes simuladas. Promoción requiere autorización.»
- S2 (fronteras): el adaptador vive en `experiments/s37/` (no se toca la factoría `motor_prueba` ni defaults); las zonas S31 solo entran como opción explícita apagada por defecto en el adaptador; la permanencia sigue sin transferir entre IDs/superficies ni acreditar huecos (invariantes S31/S4).
- S3 (evidencia exigible): escenarios sintéticos deterministas con resultados contables (alertas, resets, contextos vivos ≤ cota declarada tras expiraciones, comportamiento causal ante timestamps malos, latencia por frame dentro de presupuesto en la medida de S35), tests RED→GREEN y verificador independiente sobre el payload de escenarios.

## Tasks
- T130 (F0) Auditoría breve de contratos de sesión/memoria en el runtime actual (creación/borrado de contextos en tracker+motor+permanencia, límites de retención existentes, qué crece con sesiones largas y cambio de sesión) como parte del entregable del worker — S2 — complete (contratos con path:línea en payload: expiración tracker 750 ms, poda de muestras 1,2 s, horizonte permanencia 3 s, resets por sesión/timestamp; sin crecimiento no acotado demostrado).
- T131 (F1) Adaptador opt-in `experiments/s37/` + generador de fuentes simuladas (multi-persona, huecos/desconexión-reconexión, sesión larga acotada por diseño, cambio de sesión, timestamps no monotónicos) ejecutando motor+permanencia reales por perfil (C2 por defecto; candidata S29 solo como perfil explícito) con aserciones de cotas y causalidad; payload de escenarios — S1,S2,S3 — worker implementación — complete (25 tests sintéticos OK ×2 entornos; escenarios A–F observados: A 3 contextos/alerta permanencia a 3 s exactos; B hueco con crédito 0; C máx 2+4 contextos con 200 tracks y 0 finales; D reset por sesión sin arrastre; E sin crédito en frame retrocedido; F opt-in cama 0 vs suelo 0,875 s).
- T132 (F2) Verificador independiente (relee contratos, recomputa cotas desde el payload, suite) y cierre — S3 — in progress (suite del padre 739 OK; verificador 6 probes CONFIRMED en payload/re-ejecuciones/defaults/no-cableado/cotas; único ítem abierto: suite completa no reconfirmada en copia scratch incompleta del verificador —738/739 verdes, 1 error de fixture ajeno— frente a corridas en repo real del padre y worker).

## Log
### L1 — Apertura S37 tras cierre verificado de S35
S35 cerrada con medición reverificada 5/5 (suite 714 OK): decisión ≪125 ms y cámara ya latest-wins. Se abre S37 con plan previo en INFORME: adaptador experimental en `experiments/` (sin cablear visores ni producción), escenarios sintéticos deterministas y cotas de memoria observables. La integración real en visores y cualquier promoción quedan fuera de esta fase.
- Risk: item 4 (sesiones/orden temporal en escenarios de estrés sintéticos) acotado a aserciones causales explícitas; sin cambios en `src/` en esta fase salvo que la auditoría F0 demuestre una fuga de contexto no acotada (entonces plan previo propio antes de tocarla).

### L3 — S37 cerrada con verificación independiente
- Verificador read-only: payload y re-ejecuciones vivas A/B/C/F exactas, defaults auditados (c2/zonas None, candidata 20.0), no-cableado confirmado (solo el adaptador S37 usa el wrapper, opt-in), cotas independientes del total de apariciones (n=20/50/200 → máx 2/4/6, final 0). Ítem abierto honesto: su suite en copia scratch no reconfirmó el verde completo por fixture ausente (assets/web) — la evidencia de suite es la corrida en repo real del padre y del worker (739 OK en dos entornos).
- Estado final S37: adaptador experimental sin cablear; producción/C2 intactos. Siguiente y última de la sesión nocturna: preparación documental S39 (informe consolidado siguiente).
- S37 complete.

### L2 — Adaptador y escenarios ejecutados: cotas respetadas, cero crecimiento demostrado
- Entregable: `experiments/s37/adaptador_runtime_s37.py` (perfiles c2 por defecto / candidata_s29 explícito vía ficheros de configuración existentes; zonas None por defecto) + payload + 25 tests. Sin `src/` tocado.
- Observado: multi-persona con contextos ==3 y alerta de permanencia a los 3 s exactos; desconexión sin crédito en hueco y contextos a 0 al expirar; sesión larga 200 apariciones con máx. 2 (motor) + 4 (permanencia) contextos vivos y 0 finales; cambio de sesión reinicia acreditado; timestamp retrocedido sin crédito ni crash (semántica existente de FloorTimer); zonas opt-in abstienen en cama (0) y acreditan en suelo (0,875 s).
- Spot-check del padre: tests 25 OK con pia-gpu; payload con `perfil_por_defecto=c2`, `zonas_por_defecto=None` y máximas de C confirmadas; suite completa fresca **739 tests OK**.
- Pendiente solo el veredicto independiente (re-ejecución de escenarios y recomputación de cotas): esta fase se cierra al volver, y se abre S39 (preparación documental/auditoría del alcance) con plan previo propio.
- Risk: none en el adaptador (experimental, sin cablear; lectura de contextos privada y de solo lectura documentada).
