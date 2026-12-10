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

La opción no está expuesta en la CLI ni persiste resultados. No se almacenan imágenes ni nuevas trazas. Los eventos de caída no se incorporan al JSON existente de avisos de permanencia.

## Qué hace

| Componente | Evidencia y decisión | Límites actuales |
|---|---|---|
| `rasgos_pose.py` | Ángulos de tronco, cadera, rodilla y muslo por cadena COCO-17; puntos de baja confianza y segmentos degenerados se omiten. | Geometría 2D; orientación respecto al eje vertical de imagen, no gravedad calibrada. |
| `clasificador_postura.py` | Reglas para `STANDING`, `SITTING`, `LYING`; exige acuerdo de lados fiables y devuelve `UNKNOWN` si hay conflicto o ambigüedad. | Umbrales iniciales no calibrados. La vista frontal, la perspectiva y ciertas oclusiones pueden ser irresolubles. |
| `seguimiento_postura.py` | Asociación de una persona exige simultáneamente IoU suficiente y desplazamiento del centro limitado por la altura de caja. La etiqueta se confirma tras persistir; `UNKNOWN`, pérdida, hueco o sesión nueva rompen la historia. | No certifica identidad. No hay reidentificación a través de oclusiones ni multiobjetivo. |
| `evento_caida.py` | Descenso de cadera y velocidad de hombros normalizados por altura, más rotación o compresión; luego exige postura tumbada persistente. Emite una vez y rearma tras recuperación observada. | El inicio es aproximado y el evento se fecha cuando se confirma. Caídas lentas o hacia cámara pueden no activar el candidato. |
| `evaluation_rules.py` | Matriz y F1 por clase, macro-F1, cobertura/abstención y métricas de eventos emparejados una-a-una por sesión. | Solo son válidos con referencias anotadas, tolerancia y exposición negativa documentadas. |

### Parámetros iniciales

Son semillas de prototipo, no valores validados:

- Umbral de confianza de keypoint: `0.5`.
- Asociación: IoU mínimo `0.1`, desplazamiento máximo `0.75` alturas de persona y hueco máximo `350 ms`.
- Confirmación de postura: `300 ms`; una pose no fiable se publica como `UNKNOWN` sin retener la etiqueta anterior.
- Evento: ventana de movimiento `200–1200 ms`, hueco máximo `350 ms`, persistencia tumbada `500 ms`, timeout de candidato `2 s` y recuperación `300 ms`.
- Señales de candidato: descenso relativo `0.18`, velocidad de hombro `0.35 alturas/s`, rotación `30°` o compresión `0.30`.

El `Pipeline` procesa movimiento con la postura raw y publica por separado la postura estabilizada. Así, la demora de confirmación visual no elimina la evidencia geométrica de una transición. Un fallo de captura, frame caducado o reinicio de generación descarta el historial del motor en sombra; el temporizador original sigue su propia política sin cambios.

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

## Validación con vídeos reales

Aunque se pudo ejecutar un pase exploratorio por clips autorizados, no se dispone aquí de una partición anotada independiente con instantes de evento; por tanto, siguen pendientes precisión, recall, demora y fiabilidad de campo. Cuando exista material apropiado:

1. Registrar procedencia, consentimiento/condiciones de uso, cámara, resolución, cadencia y versión/hash del modelo de pose ya aprobado. No copiar material fuera de su almacenamiento autorizado.
2. Anotar por separado postura por frame y eventos por persona/sesión, incluidos intervalos sin caída y pérdidas/oclusiones. Definir la tolerancia de emparejamiento temporal antes de medir.
3. Dividir por persona o sesión, nunca aleatoriamente por frame. Usar development para elegir señales/umbrales; congelar código, umbrales, anotaciones y manifiesto antes del test final, que no se usa para ajustar.
4. Reportar postura: matriz de confusión, precisión/recall/F1 por clase, macro-F1 y cobertura `UNKNOWN`. Reportar caídas: TP/FP/FN, precisión, recall, falsas alarmas por hora de exposición negativa y demora. Desglosar por vista, oclusión, caída desde sentado, caída lenta y recuperación rápida.
5. Medir latencia de extremo a extremo a lote 1 en el dispositivo objetivo (captura, YOLO, reglas y publicación), con resolución/cadencia/modelo identificados. No inferirla del microbenchmark de reglas.
6. Publicar fallos y resultados reales separados de los sintéticos. Hasta completar este protocolo, el sistema es un prototipo y no debe usarse como dispositivo de seguridad o asistencial.
