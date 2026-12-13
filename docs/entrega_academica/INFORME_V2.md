# Informe final v2 — coherencia 1280, robustez temporal y entrega

Rama `feature/entrega-academica`, desde `fde9c2b` (v1 entregada y publicada).
Logbook: `odd/tasks/coherencia-1280-robustez-v2.md`. Sin push en esta feature.

> Sucesor: la reestructuración `feature/reestructura-src` (renombre a
> `fallmonitor` y oleadas de archivo 1–4, logbook
> `odd/tasks/reestructura-fallmonitor.md`) archivó el CLI y el motor
> acumulativo. Los conteos de suite de este informe (831 tests) son la
> foto de v2; la suite activa posterior es de 245 tests sin fallos.

## Qué cambió

1. **Resolución unificada a 1280** en todas las rutas de inferencia (cámara
   incluida) y defaults de lanzadores a `motor_simple_v1`; el acumulativo
   queda como opt-in histórico explícito. Sin cambios de código del motor.
2. **Tolerancias de hueco mínimas**: solo `tracking.max_gap_ns` y
   `stabilization.max_gap_ns` del perfil v1 pasan de 750 a 1000 ms. La
   ablación demostró que el resto de tolerancias no recupera nada y una
   cuesta +1 FP.
3. **Chip de recuperación de la interfaz** corregido: ya no salta con
   `recuperacion_no_observada`.
4. **Grabación/replay sincronizado** de sesiones (`scripts/grabar_replay.py`,
   `scripts/reproducir_replay.py`) con tests automatizados.
5. **Lote 3 de archivo** (19 ficheros) y decisiones finales documentadas
   sobre los dudosos.

## Commits (locales)

| Commit | Contenido |
|---|---|
| `4ffdedc` | Logbook v2 y checkpoint |
| `1845659` | Unificación 1280 + defaults `motor_simple_v1` (T2/T8) |
| `574e3c7` | README narrativo (historia, entrenamiento, Office23) — del usuario |
| `6b5abf8` | Tolerancias de hueco 1000 ms solo tracking/estabilización (T3) |
| `238eff0` | Chip «Se recuperó» solo con recuperación observada |
| `91e8034` | Diagnóstico temporal v2 (simulaciones, ablación, identidad) |
| `88c1da6` | Grabación/replay sincronizado + tests (T4) |
| `40cd143` | Formato y validación de la grabación |
| `954df28` | Fallos agrupados, SENTADO×stall e inmóviles (T5/T6) |
| `08c1e5e` | Lote 3 de `.archive` (T9) |
| (este informe) | Cierre T10 con verificación independiente |

## Métricas antes/después

| Medición | Antes | Después |
|---|---|---|
| Suite (baseline `99ba025` → HEAD) | 819 tests, 4 fallos | 831 tests (+1 probe T10), mismos 4 fallos |
| Replay binario (652) | TP352 FP32 FN41 TN227, 477 eps con mixtos | TP352 FP32 FN41 TN227, 479 eps, gold 124→12, ids 2479→2315 |
| Stall 0,75 s @40 % (simulación) | TP302, ids 3397, 0 identidades comunes | TP328, ids 2354, 330/330 por proximidad |
| Stall 1,0 s+ | TP269/235 | Sin recuperación (ventana de movimiento) |
| Coste web secuencial @1280 | — | 33 ms media (detect ≈29,5), proceso en vivo 13,9–19,7 fps |
| Holdout | Excluido de toda selección en v2 | Igual (declarado en cada informe) |

Replay: solo train cacheado, nunca campo. Los cambios funcionales se
contrastaron además en vivo (Playwright CUDA sin caché): unificación de
perfil sobre el mismo vídeo (acumulativo 15,4 fps → simple 14,8 fps, mismo
evento) y tolerancias+chip sobre vídeos completos de caída y ADL.

## Inventario de archivo

Lotes 1–3 en `.archive/INDEX.md` (origen, destino, motivo, restauración):
15 configs provisionales + 21 docs y scripts de diagnóstico + multitrack
(lote 2) y 19 ficheros del lote 3 (diagnóstico de caché, spec superado,
`probar_videos.py` legacy y 16 logbooks antiguos). Se quedan en su sitio,
con decisión documentada: cadena s41–s49 (rutas `parents[2]` y entrante
desde H6), `experiments/motor_simplificado/` (generadores de perfiles),
`scripts/procedencia/` (copias de procedencia), documentación de producto
y configs/scripts con referencias vigentes.

## Limitaciones (sin maquillar)

- Familia «acostarse/moverse en cama o sofá» (FP ADL): sin regla generalizable
  nueva; los 4 rojos de la suite pertenecen al `FallDetector` acumulativo con
  config de visor, no al motor simple.
- FN dominantes: asistencia de postura pobre (UNKNOWN alto en fallvision/le2i)
  y caídas de poca altura proyectada con señales bajo umbral.
- Caídas frontales desde sentado con poco descenso de cadera en imagen pueden
  no activar por la excepción pareada (coste ya medido: −7 TP / −6 FP; bajo
  stall el intercambio es similar: −6/−5).
- Stalls ≥1 s no se recuperan (ventana de movimiento); el de 0,5 s sigue
  perdiendo 11 caídas por envejecimiento de evidencia.
- Humano inmóvil sentado/de pie con confianza <0,72 y caja estrecha: el
  filtro de fantasmas lo suprime hasta que se mueve o sube la confianza. La
  liberación por keypoints se descartó midiendo que los fantasmas gold son
  indistinguibles en esas estadísticas.
- `imgsz` ya no separa cámara de vídeo; el efecto del encuadre en igualdad
  de escenas y la frecuencia real de stalls siguen sin medir (protocolo
  webcam abajo).
- Sin recall de aceptación ni métricas de campo.

## Verificación independiente (T10)

Veredicto de `gentle-ai-verify` (sesión `ses_d918024b3ffe45jYrGrA59JxOV`,
solo lectura; `_shared/verify-method.md` no está instalado en este runtime
y usó como método la lista de probes del handoff):

- S1 PASS (FPS en vivo no reverificado por él), S2 PASS, S3 PASS (análisis;
  mediciones documentadas no re-ejecutadas), S5 PASS.
- S4 con cláusula no verificada: suite (830 en su corrida, mismos 4),
  focalizados, replay (352/32, episodios 479, gold 124→12, ids 2315) y TDD
  sí reverificados por él; la corrida Playwright en vivo no la re-ejecutó
  (evidencia en capturas v2/v3 de esta carpeta).
- S7 resuelto: el reflog de `origin/feature/entrega-academica` muestra los
  pushes del usuario en `1d05b93` y `574e3c7` (solo README, commits suyos),
  que arrastraron al pushear la rama el `1845659` de esta feature. Ningún
  commit posterior del agente en v2 se ha pusheado desde aquí (ahead 8 tras
  este commit de cierre).
- S6/S8 se cierran con este informe y `PROTOCOLO_WEBCAM_V2.md`.
- Sin bloqueantes de contenido. Advisory corregido en este commit: el
  README decía «824 tests» (ahora 831 con la probe añadida). Las probes
  durables propuestas por el verificador quedan como tests:
  `LanzadoresInferencia1280Test` y el pin `fall.max_gap_ns=750` en
  `HuecoToleranciaTest`. Su scratch temporal se retiró tras la verificación.

## Hashes y rutas

- Pesos: `models/best.pt` SHA256
  `62BB56EA4D5C3D2969BB4418CCFB99CB705412F8B87EFF5B1FA260E8494E855D`.
- Checkpoint v2: tag `checkpoint-coherencia-v2` y bundle verificado en
  `C:\Users\mikel\AppData\Local\Temp\opencode\entrega-v2-checkpoint\fall-monitor-simplificado-checkpoint-fde9c2b.bundle`;
  tags históricos `historico/99ba025` y `checkpoint-entrega-fase0` incluidos.
- Sesiones grabadas de validación: hashes en `GRABACION_V2.md`.
- Arranque habitual: `lanzadores\probar_web_simple.bat`; cámara:
  `probar_camara.bat` / `probar_web_camara.bat` (ya a 1280).
- Tests: `python -m unittest discover -s tests` (4 fallos conocidos, familia cama).
- Protocolo de sesión real: `PROTOCOLO_WEBCAM_V2.md`.
