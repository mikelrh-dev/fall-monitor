# Prototipo de posturas y eventos con reglas geométricas

El motor nuevo funciona en paralelo al detector de permanencia existente. Produce una postura estática, una postura estabilizada y un evento probable de caída como salidas distintas; no convierte `LYING` en contacto probado con el suelo ni modifica `FloorTimer`.

## Uso desde Python

`Pipeline` mantiene su comportamiento original por defecto. Para recibir las salidas nuevas en modo sombra, créalo con `enable_shadow_rules=True` y consulta `PipelineUpdate.shadow_rules`:

```python
actualizacion = pipeline.step()
salida = actualizacion.shadow_rules
if salida is not None:
    postura = salida.stabilized_posture.posture
    evento = salida.fall.event
```

La CLI permite activarlo explícitamente con `camera --shadow-rules`; sin esa opción, el motor permanece desactivado. La cámara sigue mostrando y persistiendo únicamente los avisos existentes de permanencia. No se almacenan imágenes ni nuevas trazas, y los eventos de caída no se incorporan al JSON existente.

## Qué hace

| Componente | Evidencia y decisión | Límites actuales |
|---|---|---|
| `rasgos_pose.py` | Ángulos de tronco, cadera, rodilla y muslo por cadena COCO-17; puntos de baja confianza y segmentos degenerados se omiten. | Geometría 2D; orientación respecto al eje vertical de imagen, no gravedad calibrada. |
| `clasificador_postura.py` | Reglas para `STANDING`, `SITTING`, `LYING`; evalúa cada lado sin mezclar articulaciones, usa el lado clasificable si el otro es ambiguo y se abstiene si dos lados clasificables discrepan. | Umbrales iniciales no calibrados. La vista frontal, la perspectiva y ciertas oclusiones pueden ser irresolubles. |
| `seguimiento_postura.py` | El modo single-person conserva la asociación original. El modo opt-in multi-track asocia cada detección con un ID mediante IoU y desplazamiento del centro, conserva tracks durante huecos breves y separa historias/detectores por persona. | No hay reidentificación por apariencia: cruces, oclusiones largas o cajas ambiguas pueden romper continuidad o intercambiar identidades. `multi_track_enabled=False` conserva el camino original. |
| `evento_caida.py` | Descenso de cadera y velocidad de hombros normalizados por altura, más rotación o compresión; luego exige postura tumbada persistente. Mantiene muestras geométricas realmente observadas ante `UNKNOWN` transitorio, sin añadir muestras sintéticas, y rearma tras recuperación observada. | Por defecto, `UNKNOWN` y una recuperación `STANDING`/`SITTING` cancelan inmediatamente el candidato no confirmado. Hay tolerancias optativas configurables, ambas a `0` por defecto; no cambian la continuidad del tracker ni inventan evidencia. El inicio es aproximado y el evento se fecha cuando se confirma. Caídas lentas o hacia cámara pueden no activar el candidato. |
| `evaluation_rules.py` | Matriz y F1 por clase, macro-F1, cobertura/abstención y métricas de eventos emparejados una-a-una por sesión. | Solo son válidos con referencias anotadas, tolerancia y exposición negativa documentadas. |

### Parámetros iniciales

Son semillas de prototipo, no valores validados:

- Umbral de confianza de keypoint: `0.5`.
- Asociación: IoU mínimo `0.1`, desplazamiento máximo `0.75` alturas de persona y hueco máximo `350 ms`.
- Confirmación de postura: `300 ms`; una pose no fiable raw puede mostrarse como la última postura confirmada durante un máximo de `350 ms`. `raw_posture` continúa siendo `UNKNOWN`.
- Evento: ventana de movimiento `200–1200 ms`, hueco máximo `350 ms`, persistencia tumbada `500 ms`, timeout de candidato `2 s` y recuperación `300 ms`.
- Señales de candidato: descenso relativo `0.18`, velocidad de hombro `0.35 alturas/s`, rotación `30°` o compresión `0.30`.
- Tolerancia optativa durante candidato: `candidate_unknown_tolerance_ns=0` y `candidate_recovery_tolerance_ns=0`; el modo provisional de calibración evalúa `250 ms` para UNKNOWN y barridos independientes para una postura de recuperación transitoria. Ninguna tolerancia es un default de producción.
- Activación: `motion_activation_mode="paired_vertical"` conserva la condición original de descenso Y velocidad de hombro; `"single_vertical_cue"` es una variante optativa que acepta cualquiera de esas dos señales. Ambos modos siguen exigiendo rotación O compresión. El modo original permanece por defecto.
- Arranque del seguimiento con varias detecciones: `bootstrap_selection_mode="abstain"` conserva la abstención original (`multiples_detecciones`). `"dominant"` elige el candidato claramente mayor cuando su área supera `bootstrap_dominance_ratio` veces la del siguiente; candidatos comparables siguen absteniéndose. El modo original permanece por defecto.
- Activación recumbente: `recumbent_activation_enabled=False` por defecto. Cuando se activa, una caída que empieza ya en el suelo (por ejemplo desde una cama) puede generar candidato cuando dos muestras `LYING` dentro de la ventana de movimiento muestran un descenso de cadera normalizado por la longitud del torso `>= recumbent_min_descent_ratio` (`0.6` por defecto; la calibración provisional evalúa `0.4`). La confirmación sigue exigiendo persistencia de `LYING`. No sustituye a la activación vertical desde `STANDING`/`SITTING`.
- Tolerancia a pérdidas breves de pose durante un candidato: `pose_gap_tolerance_ns=0` por defecto (cualquier frame sin muestra de movimiento reinicia el detector, como antes). Cuando se activa, un frame sin detección, con pose no elegible o sin rasgos de movimiento mantiene el candidato ya iniciado (y su onset) mientras la pérdida consecutiva no supere la tolerancia; no inventa geometría ni cuenta como tiempo tumbado. Un cambio de sesión o un hueco temporal largo siguen reiniciando.
- Evidencia de activación alternativa: `require_posture_cue=True` por defecto exige rotación de tronco O compresión además del movimiento vertical. Con `False`, el movimiento vertical basta para iniciar candidato; la confirmación por persistencia `LYING` no cambia.
- El modo multi-track solo se activa en el motor de prueba seleccionado: `multi_track_enabled=True`, `multi_track_min_hits=2`. Los valores generales siguen desactivados por defecto. Un track joven no evalúa caídas hasta alcanzar el mínimo de detecciones; el contador no es una garantía biométrica de identidad.

El visor web crea `ShadowRuleEngine` automáticamente al abrir cada fuente; no requiere una opción adicional. El `Pipeline` procesa movimiento con la postura raw y publica por separado la postura estabilizada. Así, la histéresis visual no alimenta el detector de caídas con etiquetas retenidas. Un fallo de captura, frame caducado, pérdida/ambigüedad de detección, hueco largo o reinicio de generación descarta el historial en sombra; una incertidumbre geométrica breve con tracking continuo no lo reinicia. El temporizador de permanencia sigue su propia política sin cambios.

## Evidencia sintética observada

Las pruebas unitarias de esta sección no ejecutan YOLO, cámara ni vídeos. Usan keypoints y secuencias construidas, por lo que solo verifican geometría, causalidad, abstención y contratos. El pase exploratorio por vídeos se documenta por separado más abajo:

- Una mini-matriz determinista de cuatro poses construidas produjo macro-F1 `8/9` y cobertura `0.75`: tres predicciones clasificadas y una abstención frontal ambigua. **No es una estimación de rendimiento real ni una validación estadística.**
- Las pruebas del detector verifican un evento sintético desde pie y sentado, que `LYING` estático aislado no genera evento, que una transición rápida a sentado no se confirma y que el rearme requiere recuperación.
- La evaluación de eventos se comprueba con referencias y predicciones fijadas en el test. Ese caso valida matching, FP/FN, demora y falsas alarmas/hora; no mide el detector.
- Microbenchmark local del 10-12-2026, Python 3.12 en el entorno actual, 1.000 iteraciones de calentamiento y 10.000 medidas sobre una detección sintética: `classify_posture` mediana `11.5 µs`, p95 `16.9 µs`; `ShadowRuleEngine.update` mediana `21.1 µs`, p95 `23.7 µs`. Es coste de reglas solamente, no incluye captura, YOLO, renderizado ni persistencia, y no demuestra tiempo real end-to-end.
- Alternativas elegidas para el baseline: cadena articular por lado en vez de mezclar valores laterales; asociación conjunta IoU + centro normalizado en vez de IoU aislado; confirmación por permanencia temporal en vez de suavizado EMA/mediana; `UNKNOWN` inmediato en vez de retener indefinidamente una postura obsoleta. La batería sintética cubre sus límites básicos, pero no permite afirmar que sean óptimas.

## Pase exploratorio por los clips locales

Tras autorización del usuario se procesaron los ocho vídeos de `assets/videos/` con el peso local `models/pesos/yolo26s-pose.pt`, cuyo SHA-256 coincide con `configs/s1280.json`. Se usaron `conf=0.25`, `imgsz=1280`, `device=cuda` y una decisión aproximadamente cada 125–135 ms. Se decodificaron 1.908 fotogramas y se ejecutaron 505 decisiones de pose; no se guardaron imágenes ni se modificaron los vídeos.

| Clip | Etiqueta del manifiesto | Decisiones | Posturas raw observadas | Evento probable |
|---|---:|---:|---|---|
| `gmdsca24_s1_fall_03.mp4` | caída | 44 | 23 `LYING`, 21 `UNKNOWN` | Ninguno |
| `gmdsca24_s1_fall_07.mp4` | caída | 39 | 6 `STANDING`, 12 `LYING`, 21 `UNKNOWN` | Ninguno |
| `gmdsca24_s3_fall_05.mp4` | caída | 75 | 24 `STANDING`, 1 `SITTING`, 41 `LYING`, 9 `UNKNOWN` | Ninguno |
| `gmdsca24_s3_fall_07.mp4` | caída | 68 | 8 `STANDING`, 53 `LYING`, 7 `UNKNOWN` | Ninguno |
| `gmdsca24_s1_adl_04.mp4` | actividad | 43 | 2 `SITTING`, 39 `UNKNOWN` | Ninguno |
| `gmdsca24_s2_adl_06.mp4` | actividad | 81 | 53 `STANDING`, 27 `UNKNOWN` | Ninguno |
| `gmdsca24_s3_adl_19.mp4` | actividad | 49 | 13 `STANDING`, 2 `LYING`, 8 `UNKNOWN`, 26 sin persona | Ninguno |
| `gmdsca24_s4_adl_18.mp4` | actividad | 106 | 106 `UNKNOWN` | Ninguno |

Resultado funcional negativo: el detector no produjo ningún estado `CANDIDATE` ni evento confirmado en los cuatro clips etiquetados como caída. Un pase diagnóstico adicional comprobó que, en los cuatro, el historial que recibe la regla de movimiento no contenía un par elegible de postura previa `STANDING`/`SITTING` y postura actual `LYING` dentro de su ventana; los tramos `UNKNOWN`, la falta de una postura previa reconocida y las discontinuidades impiden formar la evidencia exigida. Esto explica por qué ver `LYING` estático no basta para activar un evento con estas reglas.

Este conjunto local se seleccionó previamente para probar el detector de permanencia y su manifiesto indica que no es aceptación ni evaluación independiente. Solo ofrece etiquetas por clip, sin instantes anotados de caída. Por ello, estos conteos no son precisión/recall, no permiten evaluar demora y no deben usarse para ajustar umbrales. Sí muestran que el detector de eventos actual no quedó funcionalmente validado con estos ejemplos y que su regla de candidato necesita una partición de calibración apropiada antes de cualquier cambio de criterio. La postura `UNKNOWN` en 106/106 decisiones de un clip ADL también evidencia una cobertura muy conservadora, no un acierto de clasificación.

## Comparación emparejada de cambios del motor

Se repitió el diagnóstico en los mismos ocho clips, sin usar sus resultados para ajustar umbrales. El baseline es `ce78b5d`; el actualizado es el árbol de trabajo con la clasificación bilateral, la retención temporal de postura y la conservación limitada del historial raw. Se decodificaron 1.908 fotogramas y se muestrearon 540 decisiones (objetivo 8 Hz). YOLO se ejecutó una sola vez por muestra; ambos motores recibieron exactamente las mismas detecciones y keypoints.

| Condición | Baseline | Actualizado |
|---|---:|---:|
| Peso local | `yolo26s-pose.pt`, SHA-256 `a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646` | El mismo |
| Inferencia | `conf=0.25`, `imgsz=1280`, CUDA | La misma |
| Confianza mínima de keypoint | `0.5` | La misma |
| Raw `UNKNOWN` | 251/505 poses asociadas (49,7 %) | 79/505 (15,6 %) |
| Postura estabilizada `UNKNOWN` | 347/540 decisiones (64,3 %) | 180/540 (33,3 %) |
| Clips de caída con evento confirmado | 0/4 | 3/4 |
| Eventos en clips ADL | 0 | 0 |

El número de poses raw `UNKNOWN` bajó en 172 muestras (68,5 % respecto al baseline). Los eventos confirmados nuevos aparecieron en `gmdsca24_s1_fall_03.mp4` (3,768 s), `gmdsca24_s1_fall_07.mp4` (2,156 s) y `gmdsca24_s3_fall_07.mp4` (2,382 s). `gmdsca24_s3_fall_05.mp4` siguió sin evento. No hubo eventos confirmados en los cuatro clips ADL; esto solo indica ausencia de falsas alarmas de evento en esta pequeña muestra, no una garantía de precisión.

La cobertura y la continuidad de salida mejoran en estos clips, pero no hay anotaciones por fotograma que permitan decidir si cada postura adicional es correcta o si cada transición observada es real. Por eso no se interpreta la reducción de `UNKNOWN` como una medida de exactitud ni los tres eventos como recall. No se modificaron umbrales, pesos, vídeos ni datos; no se guardaron fotogramas. Los keypoints intermedios se guardaron temporalmente fuera del repositorio para comparar ambos motores sobre la misma inferencia y se eliminarán al cerrar el diagnóstico.

## Validación con vídeos reales

Aunque se pudo ejecutar un pase exploratorio por clips autorizados, no se dispone aquí de una partición anotada independiente con instantes de evento; por tanto, siguen pendientes precisión, recall, demora y fiabilidad de campo. Cuando exista material apropiado:

1. Registrar procedencia, consentimiento/condiciones de uso, cámara, resolución, cadencia y versión/hash del modelo de pose ya aprobado. No copiar material fuera de su almacenamiento autorizado.
2. Anotar por separado postura por frame y eventos por persona/sesión, incluidos intervalos sin caída y pérdidas/oclusiones. Definir la tolerancia de emparejamiento temporal antes de medir.
3. Dividir por persona o sesión, nunca aleatoriamente por frame. Usar development para elegir señales/umbrales; congelar código, umbrales, anotaciones y manifiesto antes del test final, que no se usa para ajustar.
4. Reportar postura: matriz de confusión, precisión/recall/F1 por clase, macro-F1 y cobertura `UNKNOWN`. Reportar caídas: TP/FP/FN, precisión, recall, falsas alarmas por hora de exposición negativa y demora. Desglosar por vista, oclusión, caída desde sentado, caída lenta y recuperación rápida.
5. Medir latencia de extremo a extremo a lote 1 en el dispositivo objetivo (captura, YOLO, reglas y publicación), con resolución/cadencia/modelo identificados. No inferirla del microbenchmark de reglas.
6. Publicar fallos y resultados reales separados de los sintéticos. Hasta completar este protocolo, el sistema es un prototipo y no debe usarse como dispositivo de seguridad o asistencial.

## Configuración de prueba multi-track y visores existentes

Los visores web y de cámara cargan la misma configuración `configs/visor_prueba.json` mediante `scripts/motor_prueba.py`. Esta selección es solo para inspección: no cambia `FloorTimer`, `configs/s1280.json`, el camino single-track por defecto ni los pesos. El reproductor mantiene sus 40 vídeos de diagnóstico, el modo cacheado sin YOLO y la inferencia real con `--pesos`.

| Opción | Lanzador | Uso |
|---|---|---|
| Reproductor web cacheado, CPU y sin YOLO | `lanzadores/probar_web_cacheado.bat` | Validar predicciones train cacheadas, con vídeo anotado y diagnóstico por persona. |
| Reproductor web con inferencia real, CPU por defecto | `lanzadores/probar_web.bat` | Pasar un peso distinto con `--pesos "ruta\al\modelo.pt"` después del nombre del BAT. |
| Visor de cámara local, CPU por defecto | `lanzadores/probar_camara.bat` | Usa índice 0; argumentos adicionales pueden cambiar a `--url` o seleccionar otros `--pesos`. |
| Web con cámara IP | `lanzadores/probar_web_camara.bat` | Conserva la configuración existente de IP Webcam. |

Las cajas y esqueletos se mantienen; cada track observado muestra ID, postura, `NORMAL`/`CANDIDATE`/`CONFIRMED` y el motivo disponible. El panel web también expone persistencia y continuidad por track. Las detecciones que no superan elegibilidad se muestran sin ID de seguimiento.

La visualización se temporiza con los timestamps de la fuente (`RitmoReproduccion` en `scripts/probar_web.py`): tras procesar cada fotograma solo se espera lo que falta para su instante objetivo, y el tiempo ya consumido por el procesado se descuenta. Nunca se descarta una observación para alcanzar el ritmo; si el procesado es más lento que la fuente, no se añade espera y la reproducción va tan rápida como permita el hardware. Así, en la caché de 8 FPS se muestran ocho observaciones por segundo real de vídeo, sin acumular retraso entre fotogramas.

En los visores, la permanencia es independiente por track (`PermanenciaMultiTrack` en `src/entrega_v2/reglas/permanencia_multi.py`): cada identificador del multi-track reutiliza en exclusiva un `GeometryEvaluator` + `FloorTimer` con sus garantías actuales (solo acredita con sus observaciones `FLOOR`, sin abonar intervalos no observados en modo estricto, sin transferir tiempo entre personas), y el camino single-track se conserva como referencia. Es independiente del detector de caídas: no se convierte `LYING`/`CONFIRMED` en `FLOOR` y puede acumular sin caída previa observada. Cada visor muestra estado y segundos acreditados por persona. Los visores de prueba usan además la variante experimental bilateral (cualquier lado con tronco ≥35° y aspecto ≥0,4), elegida por sensibilidad en la calibración offline; no es el default de producción. Limitación expresa: con ella, «permanencia» es horizontal persistente y una persona tumbada en cama o sofá también acumula —estar tumbado no equivale a estar en el suelo— hasta que exista el sistema de zonas por cámara diseñado sin implementar en `docs/DIAGNOSTICO_VISOR_WEB.md` §6. El panel de estado y las etiquetas se escalan con la resolución del fotograma. Diagnóstico completo de estos problemas en `docs/DIAGNOSTICO_VISOR_WEB.md`.

### Selección provisional medida en la caché train

Se evaluaron 12 variantes sobre la caché `b2c1b714c9664fb466d63c0454589ae4d30a14e0470eca5e36310f883724eb96`, solo split `train` (670 eventos, 68.492 fotogramas), con predicciones cacheadas y CPU. La métrica excluye 18 eventos `mixed`, por lo que 652 eventos son puntuados. La variante elegida es `aggr2` con multi-track activado y `multi_track_min_hits=2`, preservada como `configs/visor_prueba.json`. El replay final encontró TP 352, FP 60, FN 41, TN 199: precisión 0,854, recall 0,896, F1 0,875 y F2 0,887. El informe y las 12 configuraciones ensayadas están en `artifacts/rule_experiments/provisional-train-multitrack-real-2026-12-11.json` y `configs/provisional_train_multitrack_real_2026-12-11.json`.

El single-track `aggr2` en la misma caché produjo TP 324, FP 52, FN 69, TN 207 (precisión 0,862, recall 0,824, F1 0,843, F2 0,832). El multi-track real suma 28 TP y 8 FP frente al single-track, con 28 FN menos. La simulación previa estimó TP 346/FP 76 y recall 0,880: no es una cota que el algoritmo real tuviera que reproducir; en esta medición real hubo 6 TP más y 16 FP menos que en esa simulación.

El F2 da más peso al recall; entre las variantes medidas, `min_hits=2` ofreció el mayor recall y F2. Frente a `min_hits=3`, recuperó 3 TP adicionales por 3 FP adicionales. Persisten 60 falsas alarmas de evento sobre 259 eventos negativos puntuados; 11 se concentran en URFall, por lo que la selección es provisional y no equivale a un nivel aceptable de falsas alarmas en campo. La asociación greedy IoU no usa apariencia, no resuelve cruces/oclusiones largas con reidentificación y puede crear IDs nuevos al rechazar una asociación ambigua. Las métricas describen solo esta caché train y no prueban rendimiento en personas, habitaciones o cámaras independientes.
