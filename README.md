# Detector de caídas

Mira cómo llega el cuerpo al suelo, no un fotograma suelto: pose a 1280 y reglas temporales a 15 FPS. En el replay de 670 eventos caza 330 caídas con 20 falsas alarmas, sin una sola métrica de campo inventada.

Una caída no cabe en un fotograma. Una persona tumbada en el suelo puede haberse caído, dormir, estirarse o estar en una cama, y los cuatro casos se parecen en una sola imagen. Entrené un modelo de pose y lo uní a un motor de reglas temporales que mira cuánto dura cada postura y cómo se ha llegado a ella. Este documento cuenta cómo funciona, qué medí, qué casos de cama y sofá distingue ya y cuáles se le siguen escapando.

![Animación del detector de caídas: pose YOLO y reglas temporales, replay de 652 eventos binarios con grupo total (330 TP y 20 FP), sensibilidad a huecos de frames e inferencia real en el visor](docs/entrega_academica/animacion/detector-caidas.gif)

670 eventos · 652 binarios · TP 330 / FP 20 · precisión 0,943 · recall de campo: todavía no

Si vienes a correrlo, empieza por [Pruébalo en 30 segundos](#pruébalo-en-30-segundos). Si quieres entender la decisión, sigue [Cómo decide](#cómo-decide). Y si quieres auditar cada cifra, el detalle está en [Procedencia e historia](#procedencia-e-historia).

> [!NOTE]
> **Alcance, en cuatro líneas.**
>
> - El **visor web no es el runtime evaluado**: enseña pose, estado y avisos en directo; las cifras de abajo salen del replay sobre caché, no de esas pantallas.
> - Una postura **tumbada no es una caída confirmada**. Confirmar exige llegar a ella desde vertical en una ventana corta; la permanencia en horizontal es un aviso distinto y también salta durmiendo en una cama.
> - Todo lo medido es **replay sobre train cacheado y verificación en vídeo**. No hay recall de aceptación ni métricas de campo.
> - Las cifras solo se reproducen con el **`models/best.pt` exacto** (SHA-256 `62bb56ea…e855d`), local y no versionado, más la caché y los vídeos fuera de git que se listan en [Pruébalo](#pruébalo).

## Índice

- [Pruébalo en 30 segundos](#pruébalo-en-30-segundos)
- [Cómo decide](#cómo-decide)
- [Qué muestra la evidencia](#qué-muestra-la-evidencia)
  - [Y si faltan frames](#y-si-faltan-frames)
- [Qué se le escapa todavía](#qué-se-le-escapa-todavía)
  - [Casos que lo enseñan](#casos-que-lo-enseñan)
- [Procedencia e historia](#procedencia-e-historia)
  - [De dónde vienen los datos](#de-dónde-vienen-los-datos)
  - [El peso y las etiquetas](#el-peso-y-las-etiquetas)
    - [De dónde salen las etiquetas (y qué no fue destilación)](#de-dónde-salen-las-etiquetas-y-qué-no-fue-destilación)
  - [Cómo llegué hasta aquí](#cómo-llegué-hasta-aquí)
- [Pruébalo](#pruébalo)
- [Referencia](#referencia)
  - [Estructura del repo](#estructura-del-repo)
  - [Documentación](#documentación)
  - [Fuentes de los datos e imágenes](#fuentes-de-los-datos-e-imágenes)

## Pruébalo en 30 segundos

La ruta habitual es un doble clic: `lanzadores\probar_web_simple.bat` abre el visor en el navegador con el motor simple, CUDA y el peso especializado, en el puerto 8765. Necesitas el entorno de `requirements.txt` y el peso local `models/best.pt`. La instalación completa, la tabla de lanzadores y el comando manual están en [Pruébalo](#pruébalo), al final.

## Cómo decide

Primero, YOLO Pose estima una caja y 17 keypoints por persona. Después, una capa de postura convierte esos puntos en estados simples —de pie, sentado, tumbado o desconocido; también sabe abstenerse cuando la pose no da para más— y antes de decidir hay un filtro sencillo para detecciones fantasma: descarta cajas que nacen quietas sobre muebles, con confianza media baja y aspecto de objeto, y las libera si la confianza sube, si aparece movimiento o si el aspecto cambia a cuerpo. En el replay recupera casi todos los fantasmas dorados sin tocar los resultados por evento.

La decisión llega al final y es temporal. Una caída se confirma solo si la persona pasa de una postura vertical a estar tumbada dentro de una ventana temporal corta, con descenso de cadera o velocidad de hombro suficientes. Si la persona se queda tumbada e inmóvil, una segunda capa avisa por permanencia en horizontal. Son avisos distintos y conviene no mezclarlos: la permanencia también salta cuando alguien duerme en una cama, porque para el sistema todo el fotograma es suelo.

| Postura observada | Qué puede pasar |
|---|---|
| De pie o sentado | Se sigue el track. La caída solo se confirma si desde ahí el cuerpo llega a tumbado en una ventana corta, con descenso o velocidad de hombro suficientes |
| Tumbado tras ese recorrido | Caída confirmada |
| Tumbado sin ese recorrido | Aviso de permanencia en horizontal. En el visor la demo acredita 3 s antes de avisar |
| Desconocido | Se abstiene. Los huecos breves no reinician la candidatura (tolerancias de 750 a 1000 ms) |

```mermaid
flowchart TD
    A["Pose YOLO<br/>caja + 17 keypoints"] --> B["Postura por observación<br/>de pie · sentado · tumbado · desconocido"]
    B --> C{"¿Pasa de vertical a tumbado<br/>en una ventana corta?"}
    C -->|"Sí, con descenso o velocidad de hombro suficientes"| D["Caída confirmada"]
    C -->|"No"| E["Permanencia en horizontal<br/>aviso distinto, no es una caída"]
    E --> F["También salta durmiendo en una cama"]
```

![Visor real reproduciendo Fall_03: la persona pasa de pie a tumbada en el suelo y el aviso de caída confirmada aparece al completarse el recorrido](docs/entrega_academica/capturas/visor_caida_fall03.gif)

El mismo momento en movimiento, recortado del visor real con el modelo cargado (4,9 s): el aviso salta al llegar al suelo y quedar tumbado, no ante un fotograma suelto.

Estas dos capturas son del visor real, con inferencia CUDA a 1280, confianza 0,10 y objetivo de 15 FPS, abierto con la lista por defecto del manifiesto de diagnóstico. La cadencia de proceso que muestra la interfaz varía con la escena.

![Persona tumbada en una esterilla en el suelo con el esqueleto dibujado y el aviso de caída confirmada](docs/entrega_academica/capturas/manifest_caida_gmdcsa3_fall05_1280.png)

Caída de GMDCSA24 (sujeto 3, Fall 05), de esa lista del manifiesto. El cuerpo queda tendido en la esterilla a cuadros, la postura es LYING CONFIRMED y el historial guarda la caída a los 4,0 s. El proceso iba a 15,0 fps.

![Persona acostada sobre una cama con el esqueleto dibujado y el estado sin caída mientras la permanencia cuenta](docs/entrega_academica/capturas/manifest_adl_gmdcsa1_adl01_1280.png)

Una actividad cotidiana de GMDCSA24 (sujeto 1, ADL 01), también de esa lista, con la persona acostada sobre la cama. El motor la marca tumbada y cuenta permanencia (1,5 s acreditados en la captura), sin confirmar caída. El proceso iba a 14,9 fps. Este contraste es el problema abierto del proyecto. La misma postura de tumbado sirve para dormir en una cama y para quedar tendido tras una caída. Hoy el sistema separa muchos casos por cómo se llega a esa postura, pero no todos.

## Qué muestra la evidencia

Las capturas enseñan el contraste en dos clips. La pregunta es si aguanta en 670 eventos. Las cifras vienen de la caché de predicciones a 15 FPS `f2d423dc`, con el peso `models/best.pt` (SHA256 `62BB56EA…855D`) y el perfil habitual `motor_simple_v1`. El manifiesto tiene 670 eventos: 652 binarios (393 caídas y 259 no caídas) y 18 mixtos de urfall que se cuentan aparte.

| Configuración (652 binarios) | TP | FP | FN | TN | Precisión | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Grupo total en el perfil activo (actual) | 330 | 20 | 63 | 239 | 0,943 | 0,840 |
| Sin excepción (histórico `bdd6547`) | 359 | 38 | 34 | 221 | 0,904 | 0,913 |

Los 18 mixtos (`urfall__fall-*`) quedan fuera de esa tabla. Hay predicción de caída en 16 de los 18, con un episodio por evento predicho. `fall-03` y `fall-19` quedan sin predicción en ambas variantes. Contarlos dentro de TP o FP inventaría una etiqueta que no tienen.

La comparación que introdujo la excepción SENTADO —medida antes del grupo total— merece un párrafo propio. Desde sentado exigimos descenso de cadera y velocidad de hombro a la vez. Reclinarse en una cama mueve el hombro sin bajar la cadera, y esa diferencia es justo la que separa tumbarse de rodar al suelo. Con la excepción se perdían 7 caídas del replay, cinco de ellas frontales de fallvision donde la cadera apenas baja en la imagen. A cambio desaparecían 6 falsas alarmas, todas en actividades cotidianas de sentarse o acostarse. Mantuvimos la excepción porque en webcam el comportamiento cambió de forma visible: tumbarse despacio en una cama dejó de confirmar caída y quedó solo el aviso de permanencia. Ese precio quedó en la comparativa anterior; el grupo total movió el resultado a la tabla de arriba.

### Y si faltan frames

La otra sorpresa llegó al simular la cámara. Cogimos las mismas detecciones del replay y entregamos menos frames al motor, conservando los timestamps originales de cada frame retenido. Nada más cambió.

> [!NOTE]
> Simulación remedida con el motor actual (grupo total, veto de sentado activo) con el evaluador de replay en `scripts/evaluar_replay_cache15.py` —reproducibilidad paso a paso en `docs/REPRODUCIR_REPLAY.md`: `random20` usa semilla 12345 y `burst1s` quita la ventana central de 1 s de cada evento, conservando los timestamps del resto.

- Regular, toda la caché: TP 330 y FP 20.
- Retener uno de cada dos frames (stride2): TP 318.
- Descartar el 20 por ciento al azar (random20): TP 322.
- Retener uno de cada tres frames (stride3): TP 309.
- Quitar una ventana de un segundo en mitad del evento (burst1s): TP 241. Son 89 TP menos frente al regular.

Un hueco de un segundo supera las tolerancias de hueco de tracking y estabilización, que hoy son de 1000 ms (las de candidata siguen en 750 ms). Por eso el daño no es proporcional al número de frames quitados. Importa dónde cae el hueco y cuánto dura. Esto explica una parte de la diferencia entre vídeo y cámara. Encontramos además que la ruta de cámara web ni siquiera aplicaba la rejilla temporal que el vídeo usa al leer: procesaba cada frame nuevo del lector sin buffer, a la cadencia que marcara el coste de procesar. Ahora la cámara web selecciona con la misma rejilla `_MuestreadorVideo` sobre el sello de captura. Si el procesado va lento no se descarta ningún frame nuevo. Si va rápido, el exceso sobre el objetivo de 15 FPS se recorta igual que en vídeo. La rejilla no crea frames durante un apagón del sensor. Solo ordena la selección cuando hay frames de sobra.

## Qué se le escapa todavía

- Distingue la mayoría de las tumbadas voluntarias de las caídas (239 de 259 no-caídas sin confirmar en el replay; la excepción SENTADO eliminó 6 FP de acostarse en la comparativa que la introdujo), pero una minoría de tumbadas en cama o sofá aún confirma, y la capa de permanencia no distingue superficie por diseño. Con el grupo total, el recall de las caídas desde cama queda en 36/59 en la caché.
- Puede perder una caída frontal desde sentado si la cadera no baja lo suficiente en la imagen. La permanencia avisa después si la persona queda tumbada e inmóvil.
- No hay recall de aceptación ni métricas de campo. Todo lo medido es replay sobre train cacheado y verificación en vídeo.
- Un apagón de captura de más de un segundo puede matar una candidatura antes de confirmarla. Medir cuántos huecos así produce una cámara real exige una sesión física que no se ha hecho.
- La resolución ya no separa cámara de vídeo (ambas a 1280). Cuánto aporta el encuadre sigue sin medir en igualdad de escenas.
- El seguimiento tras cruces u oclusiones largas es greedy y puede cambiar la identidad de una persona.

Falta la sesión física para saber cuánto separa el sistema dormir de haberse caído en una habitación real. Hasta entonces, esa respuesta sigue siendo parcial.

### Casos que lo enseñan

Antes de esta entrega dediqué una auditoría a mirar 93 eventos de train a ojo —30 FN, 20 FP, 15 TP, 15 TN, 11 recuperados y 2 fantasmas, elegidos de forma estratificada—. La muestra es in-sample y no poblacional, así que ninguna tasa sale de ahí; lo que sí salió fue la lista ordenada de palancas por evidencia, y la advertencia de que leer conteos del replay como si fueran instantes visuales es un error. Los patrones que confirmó siguen mandando en esta página: el FP dominante es tumbarse voluntariamente en cama o sofá, el segundo es flexión y agachamiento, y aparecen esqueletos fantasma sobre muebles e identidades que se fragmentan justo al caer al suelo. Las tres capturas siguientes están recapturadas hoy desde el manifiesto; cada pie dice qué pasaba antes, qué pasa hoy y si está corregido.

![Visor con una persona flexionada sentada en una silla en le2i_Office_video_23: el banner marca EVALUANDO MOVIMIENTO en candidata, con la postura estabilizada en sentada y sin confirmación](docs/entrega_academica/capturas/manifest_caso_office23_flexion_1280.png)

Esta captura es el caso que me enseñó a desconfiar de una sola etiqueta. En `Office_video_23` la persona está flexionada sobre una silla, sin haberse caído. Antes: con el motor acumulativo archivado este mismo clip llegó a ser un falso positivo confirmado en vivo, y con el motor simplificado anterior quedó en candidata sin confirmar y aun así dejó un aviso de permanencia en el historial. Hoy, recapturada desde el manifiesto, entra en candidata evaluando movimiento en postura sentada (14,8 fps en la captura) y en este instante no confirma ni ha avisado permanencia. No está corregido del todo, porque sigue disparando la candidata al flexionarse; aquel falso positivo confirmado ya no ocurre en esta pasada. La misma imagen, dos motores, dos respuestas: por eso las cifras de cada régimen se cuentan por separado en este documento.

![Visor con una persona de pie en gmdcsa24_Subject_1_Fall_07 y una silla a la izquierda sin esqueleto dibujado, sin candidata](docs/entrega_academica/capturas/manifest_caso_fall07_inicio_1280.png)

La silla que se creía persona (Fall_07), recapturada hoy desde el manifiesto. Antes el esqueleto de la izquierda no era una persona: era la silla, nacida como track con confianza suficiente y dibujada como si alguien estuviera sentado. Hoy, con el filtro anti-fantasmas, la silla queda sin caja ni esqueleto y la persona de pie queda sin candidata (15,4 fps en la captura); el diagnóstico aún lista un segundo track recién nacido, pero sin dibujar sobre la silla. Corregido en el dibujo y en la decisión de este instante.

![Visor con una persona reclinada en una cama en gmdcsa24_Subject_1_ADL_04, sin candidata mientras la permanencia cuenta](docs/entrega_academica/capturas/manifest_caso_adl04_sentado_1280.png)

Sentarse bien no debería parecer una caída (ADL_04), recapturado hoy desde el manifiesto. Antes, en la auditoría original, quedaba candidata a caída y con una confirmación guardada en el historial a los 1,5 s. Hoy la persona se reclina en la cama sin candidata: la permanencia cuenta 1,5/3 s y no confirma (15,6 fps en la captura). Con la activación pareada desde sentado, tumbarse despacio en la cama dejó de confirmar en esta pasada. El desempate de sentado y la excepción SENTADO que comparé en el replay nacen de casos como este.

## Procedencia e historia

Lo de aquí cuenta de dónde salen los datos, el peso y las decisiones. Es historia y contexto, no el régimen operativo de arriba: cada cifra lleva su fecha.

### De dónde vienen los datos

Las métricas no salen de vídeos inventados: salen de una caché de predicciones sobre 670 eventos de train (`data/manifests/splits_v4.csv`), con detecciones de `best.pt` a 1280. Por fuente, los 652 binarios presentes en la caché de train se reparten así (mismo universo que la tabla de Fase 4; el manifiesto completo tiene 2.463 filas con splits no usados aquí, como holdout y test_real):

| Fuente | Eventos binarios | Qué es |
|---|---:|---|
| FallVision | 321 | Caídas y actividades cotidianas en vídeo |
| MCFD | 120 | Cámaras múltiples en sala (todas las cámaras de un chute van al mismo split) |
| Le2i | 107 | Caídas escenificadas en cuatro escenarios (hogar, cafetería, oficina, aula); [página oficial UBFC/ImViA](https://search-data.ubfc.fr/imvia/FR-13002091000019-2024-04-09_Fall-Detection-Dataset.html) |
| GMDCSA24 | 75 | Caídas y ADL de sujetos grabados en sala |
| URFall | 23 (+18 mixtos) | Secuencias de la Universidad de Rzeszów; [página oficial](https://fenix.ur.edu.pl/mkepski/ds/uf.html) |
| EDF | 6 | Escenas de caída del conjunto EDF |

El reparto es por evento completo, nunca por fotograma: si las cámaras de un mismo chute cayeran en splits distintos, el modelo vería en train casi el mismo vídeo que en val. Los 18 mixtos de URFall quedan fuera de las métricas binarias porque su etiqueta no es defendible como caída o no-caída sin inventarla. Cuatro eventos Le2i de train no tienen predicción en esta caché y quedan fuera de los 652.

Dos fuentes del manifiesto no entran en este universo: OmniSyn (554 filas sintéticas en train) quedó fuera del entrenamiento lr001 aunque el fine-tune n640 anterior sí lo usó, y OOPS solo aparece en `test_real` (818 eventos), reservado y no usado para ajustar nada aquí. Su partición prospectiva `sala_v2` (calibration/acceptance/shadow) no tiene sesiones todavía, y por eso no hay recall de aceptación que citar.

### El peso y las etiquetas

Entrenar un modelo propio fue una de las primeras ideas del proyecto, y también la primera que tuve que aparcar. Y son tres piezas distintas que al principio yo mismo mezclaba:

| Pieza | Qué fue | ¿Entró en esta entrega? |
|---|---|---|
| `yolo26n_pose_ft_n640.pt` | Fine-tune de `yolo26n-pose` entrenado el 2026-12-03: 40 epochs, 283 imágenes de train y 59 de validación en 421 s; generó `keypoints_ft_train_v3` | No. Su train contiene un 45,6 % de sintético `omnisyn` y etiquetas pseudo, y no se ha medido bajo el contrato de esta entrega |
| Clasificadores de evento GRU y logísticos (`v6b_*`) | Entrenados sobre 224 eventos de `train` con validación OOF, en otro experimento | No |
| `models/best.pt` | Checkpoint definitivo de la corrida `n1280_split_v4_lr001_final` de YOLO26n-pose a 1280 (mejor época 27, parada anticipada en la 35), con el SHA `62bb56ea…e855d` | Sí: es el peso del replay y de los lanzadores (el runtime solo comprueba que el fichero exista). En la Fase 4 (S24) no batió al provisional en el detector con el motor congelado (comparativa justo debajo); es resultado en train, no generalización. Procedencia de la corrida en `models/procedencia/results_n1280_split_v4_lr001_final.csv` |

En validación del propio reparto (época 27 de 35), la pose llega a precisión 0,932, recall 0,905 y mAP50 0,939 (mAP50-95: 0,776). Son métricas del modelo de pose, no del detector de caídas: miden si encuentra los puntos del cuerpo; aguas abajo decide el motor. No existe una comparación medida contra el `yolo26n-pose` preentrenado original en este mismo protocolo, así que no afirmo una mejora frente a ese modelo.

La comparativa medida entre ambos especializados (Fase 4, S24) se hizo a 8 FPS, con conf 0,25 y el motor de sombra congelado: el definitivo obtuvo 341 TP/58 FP frente a 352/60 del provisional, con la pérdida concentrada en FallVision. En permanencia bilateral empató a ruido (194 frente a 193 alertas sobre el conjunto fijo anterior, una falsa menos). La única mejora localizable fue de seguimiento: los frames con fantasma en Fall_07 bajaron de 37/41 a 24/41. Es una comparación histórica entre dos modelos especializados, no el régimen actual a 15 FPS.

![Métricas del run n1280_split_v4_lr001_final: precisión, recall y mAP de caja y de pose estabilizándose hacia la época 35](docs/readme-assets/entreno_metricas_recorte.png)

Recorte de métricas del run (precisión, recall y mAP50/mAP50-95 de caja y de pose; el `results.png` completo queda en el run local). La validación de pose cierra con mAP50 ≈ 0,94. Que el modelo entrene bien no garantiza que detecte mejor en el motor: la comparativa de arriba lo demuestra en sentido contrario. La lección que me quedó es de método, no de modelo: un peso sin procedencia medida es una anécdota, no un resultado.

#### De dónde salen las etiquetas (y qué no fue destilación)

El nano no se destiló con la pérdida oficial de Ultralytics. En los tres cuadernos de entrenamiento `distill_model` quedó apagada (`None`; el `args.yaml` del run canónico también dice `null`), y el propio cuaderno deja escrita la decisión: sin verificarla en precisión, no se activaba. Lo que sí transfirió conocimiento del profesor fueron las etiquetas: el `yolo26l-pose` grande generó los keypoints de entrenamiento (`data/keypoints_l1280_split_v4/`, con el script de extracción archivado) y el nano a 1280 se ajustó contra ellas en el reparto `split_v4`.

```mermaid
graph LR
    A["yolo26l-pose<br/>profesor"] --> B["keypoints_l1280<br/>etiquetas de entrenamiento"]
    B --> C["yolo26n-pose @1280<br/>alumno (best.pt)"]
```

Dicho en corto: destilación por etiquetas del profesor, no por pérdida de destilación. La mejora afirmable es especialización en el dominio y en la partición, no una ganancia atribuible a `distill_model`, que nunca se activó.

### Cómo llegué hasta aquí

Este repositorio guarda tres capas recientes que conviene no mezclar. La primera es el motor acumulativo: la campaña H6 llevó el replay a 15 FPS y dejó una baseline congelada (tag `motor-acumulativo-v1`). La segunda es el motor simplificado (`motor_simple_v1`, rama `feature/motor-simplificado`): la misma observación y el mismo tracking, pero un núcleo de reglas mucho más pequeño que discutir y mantener. La tercera es la entrega académica de coherencia cámara-vídeo: una única rejilla temporal para cámara y vídeo, la verificación en vivo T11 con Playwright y CUDA, y la animación de portada de esta misma página.

Antes de esas tres capas hubo una etapa larga de laboratorio (S27–S67) en la que probé mecanismos y la mayoría no pasó su puerta. Todo se midió a 8 FPS sobre las cachés de la época; el régimen actual a 15 FPS está en la caja de evidencia:

- **Duplicados (S53–S55):** agrupación de detecciones cableada pero apagada por defecto. Solapamientos −33 %, 0 TP perdidos en C2.
- **Flexión (S54):** negativa. El mejor punto perdía 7 TP por eliminar 3 FP.
- **Superficies (S58):** mecanismo completado sin calibrar. Faltaba la sesión física para validarlo.
- **ML y secuenciales (S59–S63):** ranking MIL estable; GRU, TCN y fusión negativos para utilidad conjunta en ambas particiones.
- **Robustez (S64):** sin adopción. La degradación sub-4/burst seguía perdiendo observaciones.

El cierre de esa etapa dejó dos cosas claras. La primera es de alcance: todo se midió sobre la caché de train con el YOLO entrenado en ese mismo reparto, sin validación independiente, y las dos pruebas que faltaban —webcam física y validación reservada— quedaron expresamente sin ejecutar. La segunda es de método: ninguno de esos mecanismos entró en el motor simplificado sin pasar antes una puerta medida en ambas particiones.

Antes de simplificar el motor me obligué a revisar si los cuellos de botella eran del motor o de mi experimento. La revisión, sobre la etapa histórica a 8 FPS, estimó que un 40 % del aparente plateau era pérdida de información en la representación (resumir cada ventana en estadísticos agregados, sin coordenadas articulares) y un 60 % era experimento y evidencia (pilotos secuenciales sin normalizar por fold, pocas épocas, métricas que contaban episodios duplicados: 577 episodios totales con 163 redundantes). También dejaba una propuesta honesta y barata —una auditoría de exposición con permutación y bootstrap sobre scores ya guardados, sin entrenar nada— que quedó **propuesta, no ejecutada** en esta entrega. Por eso el motor que queda aquí es más pequeño que el acumulativo.

> La revisión me enseñó a sospechar primero de mi tabla de resultados y después del detector.

Lo cerré también a la cadencia actual, como experimento nuevo y separado de los veredictos a 8 FPS: re-ejecuté MIL y la GRU a 15 FPS con el motor de entonces, y la mejor mediana MIL se quedó en 332 TP con 32 FP frente a los 352 del motor de entonces (el actual, con el grupo total, marca 330), y la GRU ordenó 115 TP en G1 y 68 en G2 en el mismo presupuesto. Ni con el umbral optimista superan al motor. Comparé también un clasificador GRU como puerta previa al motor, en la campaña H6: no superó a su referencia en la comparación reportada y el piloto se cerró sin ampliarlo. Y subir la cadencia de 8 a 15 FPS ganó detecciones, sí, pero también falsas alarmas, hasta el punto de no promover ningún perfil nuevo solo por subir la frecuencia. Aprender a no incorporar lo que no pasa su puerta me ahorró más trabajo del que parece.

![Comparativa MIL pareada: círculos = medianas publicadas a 8 FPS, puntos = extensión a 15 FPS, por familia y partición; casi todos los deltas son negativos](docs/readme-assets/mil15_puntos.png)

*Extensión a 15 FPS frente a lo publicado a 8 FPS, por familia y partición.*

## Pruébalo

Necesitas **Python 3.12** (o superior; el entorno medido es 3.12.14, ver `pyproject.toml`) en **Windows** (los lanzadores `.bat` y las rutas de esta guía son de Windows; en Linux/macOS usa el comando manual equivalente con rutas adaptadas) y el entorno con las dependencias de `requirements.txt` (índice cu132 incluido en ese fichero: ultralytics 8.4.218, torch 2.14.1+cu132, torchvision, opencv, numpy, PyYAML y pillow) y el peso local `models/best.pt`. El peso no está en git porque `*.pt` está ignorado: descárgalo desde la [Release v0.1.0](https://github.com/mikelrh-dev/fall-monitor/releases/download/v0.1.0/best.pt), colócalo en `models/best.pt` y verifica su SHA-256 (`Get-FileHash models\best.pt -Algorithm SHA256` debe dar un hash que empieza por `62BB56EA`). Sin ese fichero exacto, con ese hash, las cifras de arriba no se reproducen. `pyproject.toml` declara el núcleo sin dependencias y los extras `runtime`/`dev` con las mismas versiones base; el entorno CUDA medido es el de `requirements.txt` y lo necesitan el visor y la inferencia.

```bat
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
rem Alternativa sin builds CUDA (torch de PyPI, CPU): pip install -e ".[runtime]"
```

La suite de tests se ejecuta desde la raíz con `python -m pytest` tras instalar el extra de desarrollo (`pip install -e ".[dev]"`); `pyproject.toml` ya pone `src/` en la ruta de importación, sin variables de entorno. Instala primero `requirements.txt` (torch CUDA) y el extra `dev` después, o usa `uv`, para no pisar el torch CUDA con el de PyPI.

La ruta habitual es un doble clic: `lanzadores\probar_web_simple.bat` abre el vídeo en el navegador con el motor simple, CUDA y el peso especializado. Solo quedan dos lanzadores: el de vídeo local y el de webcam local; el resto de variantes se archivó.

| Lanzador | Qué abre | Perfil | imgsz |
|---|---|---|---:|
| `probar_web_simple.bat` | Vídeo web local en el puerto 8765 | `motor_simple_v1` | 1280 |
| `probar_web_camara_local.bat` | Webcam local (índice 0) en el puerto 8090 | `motor_simple_v1` | 1280 |

Todas las rutas de inferencia usan ahora 1280, también las de cámara. Medimos los costes por etapa en cinco vídeos y el resultado en vivo antes de cambiarlo: a 1280 el proceso se mantiene entre 14 y 20 fps según la escena, sin cuello de botella demostrado, y el motor recibe la misma distribución de detecciones con la que se midió el replay. 960 y 768 quedan descartados hasta que exista un cuello de botella real. Lo que sigue sin medir en igualdad de escenas es el efecto del encuadre.

También puedes lanzar el visor a mano:

```bat
python scripts\probar_web.py --carpeta <carpeta-con-mp4> --pesos models\best.pt ^
  --dispositivo cuda --perfil motor_simple_v1 --conf 0.10 --imgsz 1280 ^
  --fps-objetivo 15 --tolerar-huecos --puerto 8765 --abrir
```

La webcam se puede lanzar forzando DirectShow por entorno —sin cambiar código— cuando el backend por defecto abre la cámara pero no entrega frames. Desde la raíz del repo, con el `.venv` creado, en CMD:

```bat
set OPENCV_VIDEOIO_PRIORITY_DSHOW=9999
.venv\Scripts\python.exe scripts\probar_web.py --pesos models\best.pt --dispositivo cuda --perfil motor_simple_v1 --conf 0.10 --fps-objetivo 15 --imgsz 1280 --camara-indice 0 --tolerar-huecos --abrir --puerto 8090
```

Y el equivalente en PowerShell (la variable solo vive en esa sesión):

```powershell
$env:OPENCV_VIDEOIO_PRIORITY_DSHOW = "9999"
& .\.venv\Scripts\python.exe scripts\probar_web.py --pesos models\best.pt --dispositivo cuda --perfil motor_simple_v1 --conf 0.10 --fps-objetivo 15 --imgsz 1280 --camara-indice 0 --tolerar-huecos --abrir --puerto 8090
```

El índice es el 0 de ese equipo; cámbialo si en el tuyo la webcam enumera en otro índice, y cierra antes cualquier otra aplicación que la esté usando.

`assets/videos` no trae clips en un clon limpio (los `.mp4` están fuera de git a propósito): **copia tus vídeos en esa carpeta** —en la raíz o en subcarpetas— y el visor los encuentra solo al lanzarlo. Alternativamente, apunta `--carpeta` a la carpeta donde los tengas. Los visores usan una permanencia demo de 3 segundos para que los clips cortos lleguen a avisar. El camino operativo hoy es el visor con `motor_simple_v1`; la plantilla de perfil s1280 (120 segundos y 8 decisiones/s) quedó archivada y no la consume ninguna CLI activa. La interfaz lo indica en pantalla.


El replay de los 670 no se reproduce desde un clon limpio. Necesita la caché local de 201,7 MB, los vídeos de expansion120 (547,8 MB) y el scratch de regresión, todos fuera de git y preservados en el worktree.

## Referencia

### Estructura del repo

```
src/fallmonitor/        runtime: contratos y reglas (antes entrega_v2; CLI archivada)
  reglas/               motor_simple, motor_sombra, filtro_estatico,
                        postura y permanencia
scripts/                visor web (probar_web, comunes y factoría del motor)
  replay/               grabación y reproducción de sesiones
lanzadores/             BAT de doble clic
configs/                motor_simple_v1_experimental.json (único perfil activo)
docs/entrega_academica/ capturas y animación de entrega
docs/readme-assets/     capturas del repositorio original que ilustran
                        los casos límite de este README
data/manifests/         manifiestos de eventos y splits
models/                 peso versionado y procedencia del entrenamiento
assets/web/             página del visor
pyproject.toml          núcleo sin dependencias; extras runtime/dev
                        alineados con requirements.txt
```

### Documentación

- `notebooks/entrenar_pose_split_v4.ipynb` (nuclear) documenta el entrenamiento del peso de pose en el reparto split_v4.
- `notebooks/reproducir_replay.ipynb` (nuclear) reproduce las métricas actuales llamando al evaluador de replay en `scripts/evaluar_replay_cache15.py` (330/20/63/239 asertados en el cuaderno; sin la caché local no es ejecutable desde un clon limpio, ver `docs/REPRODUCIR_REPLAY.md`).
- `notebooks/laboratorio/experimentos_fallidos.ipynb` (laboratorio, histórico) documenta los experimentos ML/RNN descartados sin reentrenar nada, con las comparativas dibujadas desde sus salidas registradas. No es ejecutable desde un clon limpio: sus salidas registradas no viajan en GitHub.
- `notebooks/laboratorio/experimentos_15fps.ipynb` (laboratorio, histórico) es la extensión ejecutada de MIL y GRU a 15 FPS con el motor anterior al grupo total, incluida la comparativa operativa contra los 352 TP del motor de entonces. No es ejecutable desde un clon limpio.

### Fuentes de los datos e imágenes

El proyecto se midió sobre eventos de estos datasets (detalle y reparto en [Procedencia e historia](#procedencia-e-historia)):

- **GMDCSA-24** — Alam et al. (2024), «GMDCSA-24: A dataset for human fall detection in videos», *Data in Brief*. DOI: [10.1016/j.dib.2024.110892](https://doi.org/10.1016/j.dib.2024.110892). De aquí salen el GIF del visor y varias capturas de esta página (caídas y ADL de los sujetos 1 y 3).
- **FallVision** — Rahman et al. (2025), «FallVision: A benchmark video dataset for fall detection». [PMC11950752](https://pmc.ncbi.nlm.nih.gov/articles/PMC11950752/).
- **MCFD** — Auvinet et al. (2011), *Multiple Cameras Fall Dataset*: 24 escenarios grabados con 8 cámaras.
- **Le2i** — dataset de detección de caídas de la Université de Bourgogne Franche-Comté ([página oficial](https://search-data.ubfc.fr/imvia/FR-13002091000019-2024-04-09_Fall-Detection-Dataset.html)). La captura de la oficina flexionada procede de sus escenarios.
- **URFall** — Universidad de Rzeszów ([página del dataset](https://fenix.ur.edu.pl/mkepski/ds/uf.html)), con licencia académica no comercial: no se redistribuye.
- **EDF** — escenas de caída del conjunto EDF presentes en el manifiesto (6 eventos del replay binario).

Las capturas y el GIF del visor son frames de clips de GMDCSA24 y Le2i ya incluidos en el diagnóstico, reproducidos aquí como ilustración del prototipo. Los datasets completos no se redistribuyen en este repositorio (los vídeos quedan fuera de git) y su uso sigue sujeto a las condiciones de cada publicación; OmniSyn, el sintético del manifiesto, quedó fuera del entrenamiento final y del replay.
