# Fase 2 — Diagnóstico cámara vs vídeo (2026-12-13)

Método: trazado de código de las rutas habituales + simulación de cadencia
sobre **detecciones idénticas** (misma caché 15 FPS, mismo motor y perfil
`motor_simple_v1`). Sin cámara física (restricción del objetivo): nada aquí
mide todavía la distribución real de huecos de un dispositivo concreto.

## 1. Configuración efectiva por ruta (resumen)

Detalle completo y baseline en `ESTADO_FASE0.md`. Lo que afecta a la
coherencia temporal:

- **Vídeo web** (`probar_web.py`): selección en `_leer_siguiente`
  (:986-1048) con `_MuestreadorVideo` (:250-318), rejilla racional exacta
  por `fps_objetivo` (15 en los BAT). El seleccionado «se procesa exactamente
  una vez en el siguiente turno: que el procesado vaya lento nunca salta una
  observación elegida» (:991-992). Timestamp: `CAP_PROP_POS_MSEC` antes de
  leer (:235-247) o respaldo índice/fps. Inferencia a `imgsz` 1280 por
  defecto (ningún BAT de vídeo pasa `--imgsz`; `visor_comun.py:83`).
- **Cámara web** (`probar_web.py --camara`, `probar_web_camara.bat`): lector
  en hilo propio sin buffer que descarta fotogramas viejos (:622-625);
  `fps` fijo 25,0 (:631); `_leer_siguiente` devuelve `None` en cámara
  (:996-997) y `frame_jpeg` procesaba **cada** fotograma nuevo del lector
  con el sello de captura rebasado (:321-334, :1213-1248 en el código
  previo a la Fase 3), con polling de stream cada 10 ms (:871-872).
  **No había rejilla temporal**: la cadencia procesada era la del coste de
  procesar, irregular según la escena.
- **Cámara local** (`probar_camara.py`, `probar_camara.bat`): sí selecciona
  por rejilla de timestamps (objetivo 15 FPS) desde la corrección anterior.
  Es decir, las dos rutas de cámara diferían entre sí y la web difería del
  vídeo en selección temporal.
- Común: persistencia demo 3,0 s en todos los visores (sin override en
  ningún BAT; `visor_comun.py:121-126`); `RitmoReproduccion` descarta deuda
  de visualización (:227-229), no afecta al motor. `imgsz` 640 en ambas
  rutas de cámara frente a 1280 en vídeo.

## 2. Simulación de cadencia (idénticas detecciones)

Protocolo: 670 eventos de `manifest_train670.csv`, detecciones de la caché
15 FPS `f2d423dc…`, perfil `motor_simple_v1` (filtro activo), motor fresco
por evento. Solo cambia la secuencia entregada al motor; `event_ns` es
siempre el timestamp **original** de cada frame retenido (sin falsear
tiempos: descartar frames ensancha los huecos reales, como hace un lector
sin buffer cuando el procesado no da abasto).

| Variante | Definición | TP | FP | FN | Episodios | vs regular |
|---|---|---:|---:|---:|---:|---|
| regular | todos los frames (~15 FPS) | 352 | 32 | 41 | 477 | — |
| stride2 | 1 de cada 2 (~7,5 FPS) | 344 | 29 | 49 | 461 | −14 TP perdidos, +2 ganados |
| stride3 | 1 de cada 3 (~5 FPS) | 331 | 28 | 62 | 433 | −31 perdidos, +2 |
| random20 | descarte Bernoulli 20 % (semilla por evento, primero conservado) | 346 | 30 | 47 | 468 | −9 perdidos |
| burst1s | ventana de 1,0 s descartada al 40 % del evento | 269 | 28 | 124 | 375 | −96 perdidos |

Script y JSON completos (con IDs perdidos/ganados) quedan fuera del repo en
`…\entrega-academica-checkpoint\simulacion_cadencia.py/.json`; dependen de
la caché y el scratch sin trackear preservados en Fase 0 (limitación de
reproducibilidad declarada en §5).

## 3. Causas demostradas

- **C1 — Sensibilidad a la cadencia de entrega.** Con detecciones idénticas,
  bajar la cadencia degrada el resultado de forma gradual y monótona
  (stride2/stride3/random20). Mecanismo: los huecos crecen y las evidencias
  temporales (confirmación 125 ms, tolerancias y huecos máximos 750 ms del
  perfil) se cumplen peor o expiran. No es un artefacto del clasificador:
  solo cambió *qué* frames llegan.
- **C2 — Un hueco de ~1 s destruye la activación.** `burst1s` pierde 96
  caídas: un hueco superior a las tolerancias de 750 ms deja morir la
  candidata y las referencias de movimiento. En cámara real, un hueco así
  equivale a un stall de captura/inferencia/red (MJPEG) por encima de
  ¾ de segundo, no a «ir un poco lento».
- **C3 — La ruta web-cámara no aplicaba rejilla temporal.** Demostrado por
  trazado (§1): selección distinta a vídeo y a cámara-local a igualdad de
  motor/perfil. Corregido en Fase 3 (commit `f9dcc6c`): mismo
  `_MuestreadorVideo` sobre el sello de captura. A ritmo lento no se
  descarta ningún frame nuevo; a ritmo rápido se recorta el exceso sobre
  `fps_objetivo`, igual que en vídeo. La rejilla **no** crea frames en un
  stall C2: solo homogeneiza la selección cuando hay frames de sobra.

## 4. Hipótesis no demostradas (no se han medido)

- **H1 — `imgsz` 640 en cámara frente a 1280 en vídeo.** Cambia keypoints y
  ángulos; su contribución al error real es desconocida. Medirla exige
  inferencia comparada a ambas resoluciones sobre los mismos frames
  (offline, sin cámara) o aceptar el coste en FPS de procesar a 1280.
  No se ha tocado en esta fase.
- **H2 — Encuadre/perspectiva y acostarse/moverse en cama.** La familia de
  falsos positivos al acostarse sigue abierta (los 4 tests rojos
  preexistentes de `test_regresion_cama_36b117d` son exactamente ese caso).
  La rejilla no cambia la semántica de postura; la excepción pareada desde
  SENTADO (`f9fd183`) no se ha revisado en esta fase (T9).
- **H3 — Frecuencia real de stalls >750 ms en cámara.** El visor ya registra
  `hueco_ms` por frame en modo cámara (`probar_web.py` diagnóstico), pero
  medir su distribución exige una sesión física, no autorizada aquí.

## 5. Limitaciones

- La simulación descarta frames de una caché ya muestreada a 15 FPS con
  detecciones a 1280: no modela el ruido de keypoints nuevo que produciría
  una cámara real a 640 ni una fuente a 30 FPS.
- `burst1s` coloca el hueco al 40 % del evento: severo por construcción;
  sirve para localizar el mecanismo C2, no como estimación de campo.
- Sin cámara física: C3 está corregido por construcción y tests, pero la
  validación de campo (webcam/móvil) queda para una sesión autorizada.

## 6. Evidencia de la corrección (Fase 3)

- TDD: `CamaraRejillaTest` RED (`AttributeError`) → GREEN; sellos a 29,97 FPS
  seleccionan alternando en rejilla de 15 y a ritmo lento (200 ms) no se
  descarta ningún frame nuevo. Detalle del borde exacto a 30,000000 FPS en
  el propio test.
- `tests/test_probar_web.py` + `tests/test_probar_camara.py`: 37 OK.
- Suite completa: 821 tests, mismos 4 fallos preexistentes.
- Replay 670: idéntico (TP352/FP32, `lost[] gained[]`) — esperado: la
  corrección solo toca la rama `--camara` web, que el replay no ejercita.

## 7. T9 — Revisión de la excepción pareada desde SENTADO (2026-12-13)

Comparativa sobre idénticas detecciones cacheadas (perfil v1, filtro activo),
sin tocar el repo: la variante «pareada» replica la lógica actual y reproduce
exacto al motor directo (`pareada == directo`); la variante «stock» replica
la lógica previa a `f9fd183` (señal única también desde SENTADO) y reproduce
el histórico medido antes de ese commit. Scripts/JSON fuera del repo:
`…\entrega-academica-checkpoint\comparativa_sentado_mixtos.py/.json`.

| Variante (652 binarios) | TP | FP | FN | TN | Episodios bin. |
|---|---:|---:|---:|---:|---:|
| Sin excepción (stock) | 359 | 38 | 34 | 221 | 477 |
| Con excepción (actual) | 352 | 32 | 41 | 227 | 461 |

- Caídas perdidas por la excepción (7): `gmdcsa24__Subject_3_Fall_13`,
  `fallvision__f_raw_b_1__B_D_0008_resized`,
  `fallvision__f_raw_c_2__C_N_100_resized`,
  `fallvision__f_raw_c_2__C_N_101_resized`,
  `fallvision__f_raw_c_2__C_N_111_resized`,
  `fallvision__f_raw_s_3__S_N_102_resized`, `mcfd__chute11_cam7`.
- FP salvados (6, todos ADL/no-caída): `gmdcsa24__Subject_1_ADL_06`,
  `gmdcsa24__Subject_1_ADL_16`, `gmdcsa24__Subject_3_ADL_08`,
  `fallvision__nf_raw_b_1__B_N_120_resized`,
  `fallvision__nf_raw_c_1__C_D_0025`, `urfall__adl-19`.
- Flips inversos: ninguno (la excepción nunca gana una caída ni crea un FP).
- Por dataset (con → sin excepción): fallvision TP 138→143, FP 4→6;
  GMDCSA24 TP 33→34, FP 4→7; mcfd TP 117→118; le2i y edf idénticos;
  urfall (solo no-caídas binarias) FP 10→11.

**Decisión T9: mantener `f9fd183` tal cual, sin cambio de código.** El coste
es real y está acotado (7 caídas, mayormente frontales en fallvision donde la
cadera apenas baja en imagen), pero los 6 FP evitados son exactamente la
familia «sentarse/acostarse voluntario» que en cámara real disparaba la
confirmación y que el usuario verificó corregida en webcam en la sesión
previa (tumbarse suave: solo permanencia, sin «CAÍDA»). Revertir devolvería
359/38 en replay a costa de reintroducir ese comportamiento. Limitación que
queda documentada: una caída frontal desde sentado con escaso descenso de
cadera proyectado puede no activar por esta vía; la red de permanencia sigue
avisando si la persona queda tumbada e inmóvil.

## 8. T10 — Replay de los 670 separando mixtos

El manifiesto tiene 393 `fall` + 259 `not_fallen` + **18 `mixed`** (todos
`urfall__fall-*`). Las métricas binarias de todo el documento son sobre los
652. Los 18 mixtos, aparte, con el motor actual (y sin excepción, idéntico):

- Con predicción de caída: **16/18** (1 episodio cada uno).
- Sin predicción: `urfall__fall-03`, `urfall__fall-19`.
- Episodios en mixtos: 16 (1 por evento predicho), en ambas variantes.

Los mixtos no se puntúan como TP/FP (su etiqueta no es binaria); quedan
registrados para que ningún total los esconda ni los cuente dos veces.
