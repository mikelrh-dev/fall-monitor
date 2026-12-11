# Auditoría por oleadas 1–7 — resultados consolidados (solo análisis)

> Alcance: ejecución de las Oleadas 1–7 del `docs/PLAN_AUDITORIA.md` tras la Oleada 0.
> Solo lectura: sin cambios de código funcional, sin commits, sin inferencias nuevas,
> CPU limitada y solo caché `train`. Detector congelado reverificado por replay:
> **TP 352 / FP 60 / FN 41 / TN 199**; suite completa **318 tests OK**.
> Nota de estado: varios hallazgos de la auditoría inicial (L61) ya se corrigieron
> en S21 (UI horizontal, puerto exclusivo, huecos sin abono, alertas separadas,
> desbloqueo tras recuperación, config bilateral en JSON); este informe distingue
> lo corregido de lo que queda abierto. Los jueces de la Oleada 7 verifican por
> separado las afirmaciones críticas (ver §7).

## O1. Correctitud y coherencia entre modos

- **Confirmado**: los cuatro modos de visor comparten factory y configuración de
  sombra/permanencia multi-track; los reinicios al abrir vídeo y por vuelta recrean
  motores, temporalizadores, suavizador y ritmo.
- **Divergencia cuantificada producción↔visor**: sobre los 41 fotogramas cacheados de
  `Fall_07`, el motor con defaults de producción (single-track) produce **0 eventos de
  caída (41 NORMAL)** frente a **1 evento confirmado** del motor de visor. No es un bug:
  es la divergencia declarada (producción no integra aún el modo experimental), pero
  impide transferir métricas de visor a producción sin el plan de integración.
- **Triple camino geométrico en inferencia** (media): el `Procesador` legacy ejecuta
  siempre su geometría/temporizador; cuando hay tracks manda la multi-track y sin
  tracks elegibles manda el legacy, en silencio. Coste despreciable (<1 ms), riesgo semántico real.
- Timestamps: cacheado por deltas reales (8 fps verificados en Oleada 0); inferencia de
  vídeo por tiempo sintético del contenedor (si `CAP_PROP_FPS` miente, deriva); cámaras
  por reloj de pared/monótono con origen explícito ya corregido en los textos.

## O2. Robustez, concurrencia y recursos

- **Corregidos en S21**: puerto exclusivo, excepciones del gestor dentro del `try`,
  reintentos del stream.
- **Residuos**: (baja) una caché truncada sin línea `complete` se acepta en silencio en el
  reproductor web si trae fotogramas parciales (el lector de evaluación sí valida el cierre;
  el del visor no) — sonda: cabecera sola devuelve sin error y solo falla después por
  «sin fotogramas». (Media, semántica) el bloqueo post-alerta sigue siendo terminal en el
  camino single-track por diseño; en multi-track se libera solo tras erguido válido del
  mismo ID, y un ID nuevo puede re-alertar a la misma persona tras reacumular: sin linking
  de identidad no se puede distinguir de una segunda persona, y no se transfiere crédito.
- Memoria: poda de contextos multi-track probada (30 tracks efímeros → 1 vivo); contextos
  de sombra acotados por `active_ids` (máx. 2 en la sonda de 300 fotogramas cambiantes).

## O3. Datos, splits y validez

- Inventario de cabeceras train: **670 eventos** (393 `fall`, 259 `not_fallen`, 18 `mixed`,
  todos `mixed` en URFall), 6 datasets, **39 grupos/sujetos distintos** (media 17,2 eventos
  por grupo, máximo 44): cualquier partición por evento filtraría casi seguro; la validación
  futura debe ser por grupos (Context7: `GroupKFold` sin solape de grupos).
- Etiquetas: solo se usan para agregar métricas offline; ninguna ruta de decisión las recibe
  (verificado por el Juez B, §7). `mixed` sigue excluido de la binaria.
- Calibraciones in-sample: los umbrales de permanencia (y los del detector) se eligieron y
  midieron sobre los mismos eventos train; el denominador «evaluable» es un proxy de la
  propia sombra (`LYING` ≥3 s), no una etiqueta de superficie. Las tasas son optimistas
  hasta validar con particiones por grupos no vistas en la elección.

## O4. Visión y dominio

- **Fantasmas confirmados visualmente (2)**: la silla de `Fall_07` (ID 2, 37 fotogramas) y la
  ropa colgando de la izquierda en `gmdcsa24__Subject_3_ADL_07` (track 2 estático 27 hits,
  `STANDING`+`CANDIDATE` 14 fotogramas). Ambos son detecciones YOLO repetidas con keypoints
  sobre el objeto; el tracker y el visor actúan fielmente.
- **Candidato ambiguo (1)**: `mcfd__chute01_cam2` track 2 (caja minúscula estática,
  `LYING`+`CONFIRMED` en 247 fotogramas) — en el fotograma revisado es un objeto/detección
  parcial en la esquina, no una persona completa tumbada; queda sin clasificar sin más revisión.
- La lista heurística de 21 candidatos/15 eventos **no** es prevalencia de fantasmas:
  incluye personas reales inmóviles tras una caída. Prevalencia real: desconocida (muestra 3: 2 sí, 1 dudoso).
- Perspectiva: el cuello de botella del tronco >60° bajo cámaras elevadas/diagonales está
  cuantificado desde la calibración (mediana 38,9° en `chute08`); la cama intencionada en
  diagonal pasa los criterios con holgura mientras la caída desde cama hacia la cámara
  no: la postura no identifica la superficie (verificado visualmente en ambos casos).

## O5. Rendimiento y tiempo real

- Cacheado: procesar un fotograma cuesta ~31 ms en 1280×720 (Fall_07, 2 tracks) y ~8 ms en
  320×240 (Office), muy por debajo de la cadencia de 125 ms: tiempo real con margen.
- Inferencia: >99 % del tiempo es YOLO en CPU (L63); sombra/permanencia/dibujo <1 ms/fotograma.
  La contención con el entrenamiento en curso infla todas las medidas de esta fase.

## O6. Mantenibilidad y deuda

- Módulos grandes: `evaluation.py` (763 líneas), `cli.py` (607), `seguimiento_postura.py` (585),
  `evento_caida.py` (457), `app.py` (410). Cobertura: 28 archivos de test para los módulos
  nucleares; zonas sin red directa: servidor/stream de extremo a extremo, sesiones de cámara
  sin señal prolongadas (hw), crecimiento de memoria en sesiones de horas (solo sondas cortas).
- Deuda principal: tres caminos de geometría que se solapan (legacy del `Procesador`,
  por-lado de la sombra, por-track de permanencia), configuración en cuatro capas
  (perfiles runtime, `visor_prueba.json`, `permanencia_experimental.json`, args/BAT),
  `probar_videos.py` legacy sin multitrack, y directorios de referencia sin trackear
  (`agent/`, `archive/`) que pueden confundir sobre qué es el sistema.
- Dependencias: `requirements.txt` fija el entorno medido; `pyproject.toml` solo declara
  stdlib (runtime base), lo que hay que tener en cuenta al instalar los visores desde cero.

## O7. Verificación independiente (jueces)

- **Juez B (datos/diseño)**: 5/5 afirmaciones CONFIRMADAS (etiquetas fuera de inferencia;
  670 eventos/39 grupos; calibración in-sample con proxy; aislamiento bilateral;
  cadencia cacheada por inspección). Matiz registrado: las cifras vigentes en el JSON de
  calibración son 193/217 y 44 falsas tras la corrección de huecos (S21), no las 197/45 originales.
- **Juez A (funcional)**: **5/5 CONFIRMADAS** — guardia de puerto (sonda sin reuse +
  `allow_reuse_address=False`, test ocupada/libre), alertas separadas/deduplicadas/limpias
  al reabrir, `BLOCKED` que solo se libera tras erguido válido del mismo ID (temporizador
  nuevo a cero), huecos tolerados sin abono (alerta a los 1200 ms en el test), y umbral de
  confianza cacheado = el del motor (0,15). Su ejecución de tests puntuales en copia
  scratch dio 6 OK (descartados dos intentos con entorno artefactado; scratch eliminado
  por el padre tras el veredicto). Los intentos con el subagente genérico fueron denegados
  por permisos del runtime; ambos jueces corrieron como `gentle-ai-verify`.

## Registro de hallazgos abiertos (tras S21)

| Sev. | Hallazgo | Estado |
|---|---|---|
| Media | Semántica post-alerta: `BLOCKED` terminal en single-track; re-alerta posible con ID nuevo en multi-track sin linking | Decisión de diseño pendiente (no implementar sin autorización) |
| Media | Caché truncada sin `complete` aceptada en silencio por el reproductor si trae fotogramas parciales | Propuesta: validar cierre también en `_iter_cache_frames` |
| Media | Triple camino geométrico y fallback silencioso a legacy sin tracks | Propuesta: plan de integración (un motor configurable) |
| Media | Calibración in-sample y denominador proxy; solo 39 grupos independientes | Propuesta: validación por grupos antes de producción |
| Media | Runtime de producción diverge de los visores (sin multitrack/bilateral) | Solo plan, sin integrar |
| Baja | Prevalencia real de fantasmas sin cuantificar (muestra 3: 2 confirmados, 1 ambiguo) | Esperar al modelo definitivo + muestreo visual mayor |
| Baja | Segundos de reloj y umbral mostrado ya corregidos; quedan la deriva documental menor y la ruta `pia-gpu` como respaldo tras `.venv` | Aceptable |

Sin cambios de código en esta auditoría; sin commits.
