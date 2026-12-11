# Prototipo de posturas y eventos de caída con reglas
Objetivo: adaptar el motor de referencia a `entrega_v2` sin modificar permanencia ni incorporar modelos distintos de YOLO Pose.
Rama: `feature/fall-rule-engine` · Entrega: commits locales autorizados, sin push · Runner: Python 3.12 + `unittest`.

## Specs

### S1 — Plan actualizado
- Incorporar las seis correcciones aceptadas: confirmar disponibilidad y permisos antes de evaluar datos; separar postura, caída y permanencia; definir identidad y discontinuidades; mantener umbrales como hipótesis; proteger permanencia con regresiones; priorizar precisión y cadencia tras la calidad de pose.
- Cita del usuario: «Actualiza la planificación incorporando los seis cambios identificados».
- Criterio: `agent/guia_agente_reglas/guia_agente_reglas/07_PLAN_EJECUCION.md` explica fases, puertas de salida, riesgos, dependencias, evidencia sintética/real y restricciones.
- Comprobación: lectura estructural del documento actualizado.

### S2 — Motor exclusivamente geométrico, cinemático y temporal
- Cita del usuario: «utilizando exclusivamente YOLO Pose y un motor de reglas geométricas, cinemáticas y temporales.»
- Citas del usuario: «No descargues ni entrenes modelos adicionales. No introduzcas otros modelos de IA.»
- Criterio: el motor nuevo consume las detecciones COCO-17 ya producidas por `PoseAdapter`; no agrega dependencias de inferencia ni aprendizaje.
- Comprobación: tests deterministas, importaciones sin Ultralytics y diff de dependencias.

### S3 — Posturas y evento distintos de permanencia
- Citas del usuario: «El objetivo principal es conseguir la máxima fiabilidad posible en la detección de personas de pie, sentadas, tumbadas y de eventos de caída»
- Cita de la guía aprobada: «No confundir tumbado con caída ni con contacto demostrado con el suelo.»
- Criterio: resultados de postura, sospecha/evento de caída y `FloorTimer` conservan contratos separados; la incertidumbre produce `UNKNOWN`.
- Comprobación: pruebas de geometría, secuencias temporales, integración y regresión de permanencia.

### S4 — Alternativas, casos sintéticos y límites verificables
- Citas del usuario: «Investiga diferentes combinaciones de características geométricas y corporales.»; «Experimenta con distintos métodos de normalización, suavizado, histéresis y asociación.»; «Compara alternativas de implementación y analiza sus limitaciones.»
- Cita del usuario: «Diseña pruebas sintéticas variadas, incluyendo casos límite, movimientos ambiguos, diferentes perspectivas, oclusiones y pérdidas de detección.»
- Cita del usuario: «Evita el sobreajuste de las reglas a casos concretos.»
- Criterio: comparar alternativas mediante pruebas/ablaciones reproducibles y registrar dónde abstienen o fallan; los valores iniciales no se declaran calibrados.
- Comprobación: matriz sintética con resultados por clase/evento, cobertura y latencia; no es evidencia de campo.

### S5 — Datos, archivos y estado Git preservados
- Citas del usuario: «Preserva los contratos de permanencia existentes y verifica que no se introduzcan regresiones.»; «No realices commits ni elimines archivos existentes sin autorización.»
- Cita del usuario: «La ausencia de vídeos reales anotados no debe paralizar el desarrollo.»
- Criterio: no abrir ni modificar pesos, vídeos o datos para experimentos sin autorización específica; trabajar con pruebas sintéticas; los elementos preexistentes sin seguimiento se preservan.
- Comprobación: estado Git y suite de regresión; documentar cualquier entorno que impida ejecutarla.

### S6 — Realismo de afirmaciones y validación reproducible
- Cita del usuario: «Distingue claramente entre viabilidad técnica, resultados sintéticos y resultados obtenidos con vídeos reales.»
- Cita del usuario: «Al finalizar, entrega un informe detallado de los cambios, alternativas exploradas, resultados verificables, limitaciones pendientes y procedimiento para validar el sistema con vídeos reales.»
- Criterio: distinguir pruebas sintéticas, diagnóstico en clips y evaluación independiente; no presentar los dos primeros como rendimiento real. Los clips existentes pueden usarse para diagnóstico con la autorización del usuario, no para ajustar umbrales ni para afirmar generalización. Detallar protocolo de anotación, partición por participante/sesión, congelación de test y métricas de postura/evento.
- Comprobación: informe y comandos reproducibles; cuantificación real de falsos positivos y generalización queda pendiente de anotaciones y grupos independientes.

### S7 — Robustez del clasificador y tolerancia temporal
- Citas del usuario: «Revisa los umbrales geométricos de clasificación.»; «Evita que un lado corporal ambiguo invalide innecesariamente otro lado con evidencia fiable.»; «Implementa histéresis y tolerancia temporal ante pequeñas fluctuaciones.»; «Revisa el tratamiento de posturas intermedias, como agacharse, inclinarse o incorporarse.»; «Evita reiniciar innecesariamente el historial del detector de caídas.»; «Analiza si conviene suavizar los rasgos geométricos o los keypoints.»
- Citas del usuario: «Mantén intacta la funcionalidad de permanencia y no modifiques los pesos de YOLO. No utilices posturas retenidas como evidencia nueva para confirmar caídas.»
- Criterio: mejorar el motor compartido de reglas, no ocultar `UNKNOWN`; conservar umbrales geométricos mientras no haya referencias de postura adecuadas; cualquier tolerancia mantiene observaciones raw y no fabrica muestras. La permanencia y los pesos permanecen intactos.
- Comprobación: pruebas sintéticas antes/después, decisiones del detector y coste de reglas; los clips disponibles sirven solo para diagnóstico. Falsos positivos reales y generalización independiente quedan pendientes por falta de anotaciones de postura/grupo de cámara independiente.

### S8 — Motor utilizable desde el comando de cámara sin cambiar el default
- Cita del usuario: «Quiero que los cambios sean reutilizables tanto en el visor web como en la ejecución con cámaras.»
- Criterio: exponer el motor compartido mediante `camera --shadow-rules`, desactivado por defecto; no alterar la ruta de permanencia.
- Comprobación: tests de parser/integración de cámara, ayuda/documentación actualizadas y regresión de permanencia.

### S9 — Robustez del motor en el visor web y evaluación emparejada
- Citas del usuario: «Clasificación independiente de ambos lados corporales.»; «Tolerancia temporal a UNKNOWN transitorios.»; «Estabilización de posturas mediante histéresis.»; «Conservación del historial de movimiento durante las caídas.»; «Prevención de reinicios innecesarios del detector.»
- Citas del usuario: «Ejecuta los vídeos autorizados para diagnóstico y compara los resultados antes y después, utilizando los mismos pesos de YOLO y las mismas condiciones.»; «Quiero comprobar si disminuyen los UNKNOWN, si las posturas son más consistentes y si mejora la detección de caídas sin introducir falsos positivos en los clips analizados.»
- Citas del usuario: «Asegúrate de que el visor web utiliza automáticamente el motor actualizado, sin necesidad de activar parámetros adicionales.»; «Mantén intacta la funcionalidad de permanencia, no modifiques los pesos de YOLO ni utilices los conjuntos reservados para ajustar las reglas.»
- Criterio: los lados con evidencia clasificable se evalúan sin mezclar articulaciones; UNKNOWN de corta duración no causa parpadeos ni fabrica evidencia temporal. Movimiento observado se conserva solo a través de incertidumbre breve dentro de continuidad válida; interrupciones, huecos largos y cambios de sesión reinician el historial. El visor usa automáticamente el motor compartido y el motor de reglas no modifica `FloorTimer`.
- Comprobación: pruebas deterministas de asimetría/UNKNOWN/histéresis e historial; corrida emparejada baseline vs. cambio en los mismos clips, pesos y parámetros, sin guardar fotogramas ni ajustar con splits reservados. Informar por separado UNKNOWN, cambios de postura, eventos y falsas alarmas observadas; clips exploratorios no prueban rendimiento poblacional.

### S10 — Asociación robusta y calibración experimental en train/val
- Citas del usuario: «Que el visor web está utilizando realmente la última implementación del motor de reglas.»; «Por qué una persona de pie con el tronco inclinado y keypoints de alta confianza sigue clasificándose como UNKNOWN.»; «Si la segunda detección de baja confianza que aparece a la izquierda está interfiriendo en la clasificación o el seguimiento.»; «Si los criterios geométricos actuales son demasiado restrictivos para las posturas cotidianas.»; «Si la tolerancia temporal y la histéresis están funcionando correctamente durante la reproducción.»
- Citas del usuario: «Reproduce el vídeo gmdsca24_s3_adl_19.mp4 y diagnostica el problema utilizando las evidencias reales de cada fotograma.»; «continúa con la optimización experimental sobre un conjunto representativo de vídeos autorizados de entrenamiento y validación. No quiero que ajustes las reglas exclusivamente para solucionar este vídeo.»
- Citas del usuario: «El objetivo es conseguir un motor robusto que reconozca correctamente las posturas cotidianas y las caídas, sin generar falsas alarmas innecesarias.»; «Mantén intactos los pesos de YOLO y el sistema de permanencia.»
- Decisión aprobada: asociación temporal y calidad de pose antes que relajar umbrales globalmente; seleccionar un único candidato solo cuando su asociación/calidad sea suficiente y abstenerse si hay varios objetivos plausibles. Calibrar candidatos con train y reservar val como comparación final. Las etiquetas disponibles son por evento, no por fotograma; la exactitud de posturas no se presentará como métrica supervisada sin etiquetas humanas.
- Citas de ampliación: «Comprueba la frecuencia temporal real de las imágenes preparadas. Si están extraídas a 2 FPS, el intervalo de 500 ms supera el hueco máximo actual de 350 ms y podría invalidar la evaluación temporal. No inventes observaciones intermedias ni alteres artificialmente los timestamps.»; «Estoy entrenando un YOLO26n-pose especializado a 1280 que previsiblemente sustituirá al YOLO26s actual.»; «Diseña los scripts de inferencia, caché, calibración y evaluación para que permitan cambiar los pesos fácilmente y repetir los experimentos con el modelo definitivo.»; «Centraliza los parámetros configurables y evita introducir valores específicos de YOLO26s directamente en la lógica del motor.»; «Corrige la frase «No cambiar una dimensión por vez»: quiero ablaciones controladas que permitan identificar qué aporta cada modificación.»; «Investiga las posturas inclinadas como una fase posterior, sin forzar su clasificación ni comprometer la detección de caídas.»; «Conserva las predicciones intermedias mientras sean necesarias para los experimentos.»
- Criterio adicional: primero medir frecuencia/intervalos a partir de metadatos de origen para train/val. Mantener timestamps verdaderos; el hueco máximo del experimento es configurable y su relación con el muestreo se informa. Inferencia, caché, calibración y evaluación aceptan peso/configuración por parámetro, guardan hash y reproducen exactamente cada predicción. Ningún nombre o supuesto de YOLO26s se integra al motor. Ablaciones controlan cada factor contra un baseline y comprueban también la combinación. La inclinación queda fuera de esta fase.
- Criterio: el visor y el BAT del repositorio cargan código de la raíz actual; una detección secundaria no clasificable no debe borrar por sí sola el seguimiento de una pose principal bien asociada. Se mantienen UNKNOWN en ambigüedad real, la separación raw/estabilizada y la permanencia intacta.
- Comprobación: reproducción en memoria del clip indicado; pruebas deterministas para una detección secundaria débil, dos objetivos plausibles, asociación temporal, pérdida/hueco y continuidad de histéresis. Inferencia con el mismo peso/configuración en las imágenes ya preparadas de train/val; ajuste solo en train, selección final en val. No leer ni usar test, holdout o test_real, no modificar los pesos ni escribir imágenes. Informar resultados de evento por clip y limitaciones de etiquetas posturales.
- Alcance vigente tras L38: no realizar optimización empírica de seguimiento, transiciones ni detección de caídas hasta disponer de nuevas predicciones del Nano especializado. No compensar limitaciones de la extracción antigua ni calibrar umbrales. T14 e infraestructura se priorizan; las pruebas sintéticas temporales comprueban manejo fiel de observaciones a cadencia objetivo 8 FPS, pérdidas puntuales y timestamps irregulares, sin fabricar muestras ni ajustar comportamiento.

### S12 — Verificación prioritaria de T14 a cadencia objetivo
- Citas del usuario: «En lugar de extraer las predicciones del Nano original, quiero utilizar el best.pt actual del Nano especializado, aprovechando que el entrenamiento ya está bastante avanzado.»; «Usa el last mejor se asemejara mas al que sacaremos despues (no lo saques de la carpeta si lo vas a usar copias y pegas en otro sitio), te lp hje puesot en models es copia del otro»; «No inicies la inferencia hasta que te confirme que he detenido el entrenamiento y liberado los recursos.»; «venga dale prueba ahora pero usa best en vez de last que tiene mas sentido te lo he copiado y pegado ya».
- Citas del usuario: «Utiliza la RTX 4060, resolución 1280 y batching si es compatible con la infraestructura T14.»; «Realiza un benchmark inicial breve para estimar el tiempo total. Si el funcionamiento es correcto y no existen problemas de recursos, continúa con la extracción completa de train.»; «Conserva todas las detecciones, bounding boxes, confianzas, los 17 keypoints y los fotogramas sin detección. No interpoles ni inventes observaciones.»
- Citas del usuario: «No modificar los checkpoints originales ni el entrenamiento.»; «No modificar el dataset temporal ni los manifiestos.»; «No acceder a val, test, holdout ni test_real durante el desarrollo y la calibración.»; «No modificar la lógica de permanencia.»; «No mezclar predicciones de checkpoints diferentes en una misma caché.»; «No realizar commits.»; «Documentar los avances en el logbook y Engram.»
- Criterio vigente: utilizar la copia exacta `models/best.pt` correspondiente a epoch 22 (nunca mover ni sobrescribir los checkpoints de la corrida), SHA-256 `98aebe2a92b3c349013693ae48b4525cd828baaa259216c7351fa741fcd6a605`; la caché identifica pesos, dataset y parámetros, y contiene únicamente predicciones de ese checkpoint sobre el dataset temporal, split `train`. La extracción usa `extracted-images`, preserva los índices y timestamps del manifiesto, todas las detecciones serializadas y listas vacías en frames sin detección. Batching es opcional, solo si T14 lo soporta con asociación estable y el benchmark/paridad no muestra pérdida de integridad; ante discrepancia o presión de recursos, batch 1 o pausa, según evidencia. No lanzar inferencia antes de confirmar parada y recursos liberados; el usuario ya confirmó la parada y el preflight actual no encuentra procesos Python/Jupyter de entrenamiento, informa 3,35 GiB RAM libre y 7.956 MiB VRAM libre.
- Comprobación: pruebas sintéticas de asociación ordenada batch→frames, incluyendo cero detecciones y múltiples detecciones/COCO-17; benchmark GPU inicial en un subconjunto train representativo, comparar batch candidato con batch 1 y medir imágenes/s, RAM y VRAM; solo si correcto continuar automáticamente con train completo. Verificar identidad/hash de checkpoint y dataset, cobertura evento/frame de train, correspondencia exacta de imagen/index/timestamp, orden estricto, ausencia de duplicados, registros vacíos de detecciones y ausencia de ledgers parciales. Replay/calibración posterior solo en train/CPU; val permanece reservado a comparación, y se excluyen test, holdout y test_real. La calibración queda provisional hasta generar otra caché con el checkpoint final y comparar con las mismas reglas. Permanencia intacta; no reanudar entrenamiento ni hacer commits.
- Estado al 2026-12-11: la copia `models/best.pt` coincide byte a byte con `runs/pose_split_v4/n1280_split_v4_lr001_final/weights/best.pt` (epoch 22, SHA-256 `98aebe2a92b3c349013693ae48b4525cd828baaa259216c7351fa741fcd6a605`); `results.csv` registra 23 épocas completas. Dataset temporal ID `d748a393d7a907b5baac66ce393dddb67e4e89211a539bbacff237bc647a69f4`, 670 eventos train. El recuento verificado de fotogramas de esos manifiestos es 68.492; L44 corrige el recuento preliminar anterior.

### S11 — Timestamps, exclusiones y extracción del dataset temporal
- Citas del usuario: «Investiga si es posible recuperar los 20 timestamps originales que faltan en urfall__adl-37, sin inventar ni interpolar datos.»; «Si no es posible recuperarlos de forma fiable, permite excluir explícitamente esa secuencia del dataset temporal, dejando constancia de la exclusión y manteniendo intactos los manifiestos originales.»
- Citas del usuario: «Termina las pruebas de regresión y realiza una extracción piloto limitada en CPU para medir el rendimiento real y verificar la integridad de las imágenes y timestamps.»; «Si las pruebas son satisfactorias, hay espacio suficiente y no se perjudica significativamente el entrenamiento activo, autorizo la extracción completa a 8 FPS, JPG calidad 95 y resolución original.»
- Citas de ampliación: «Antes de reanudar la extracción masiva, confirma que las discrepancias entre los fotogramas declarados y los decodificados se deben a metadatos imprecisos y no a segmentos temporales delimitados.»; «Audita conjuntamente los 808 eventos autorizados para identificar todas las discrepancias y evitar nuevas interrupciones individuales.»; «Si está justificado utilizar todos los fotogramas decodificados, registra las discrepancias en el informe de extracción, no únicamente como warnings en consola.»; «Mantén las comprobaciones estrictas de timestamps, continuidad, integridad, identidad del evento y límites temporales. No aceptes silenciosamente vídeos truncados o dañados.»; «Si todo es correcto, continúa automáticamente con la extracción, manteniendo las restricciones de CPU y sin utilizar la GPU. sigue»
- Citas de autorización posterior: «Autorizo la exclusión explícita de los cuatro eventos LE2I problemáticos, además de urfall__adl-37, únicamente del nuevo dataset temporal.»; «Documenta los motivos y la distribución final por dataset, split y clase. Conserva los 22 eventos GMDCSA24 con sus timestamps originales y registra las irregularidades detectadas.»; «Continúa automáticamente con la extracción completa de los 804 eventos restantes a 8 FPS, JPG calidad 95 y resolución original.»; «Reutiliza los archivos parciales cuando puedas verificar su identidad e integridad, teniendo en cuenta que las nuevas exclusiones pueden cambiar el identificador del dataset.»; «Mantén las restricciones de CPU, no utilices GPU y no modifiques el dataset de entrenamiento, los manifiestos originales ni los pesos.»; «No ejecutes inferencia ni calibración hasta disponer del best.pt especializado. Al finalizar, verifica la integridad y cobertura del dataset temporal. sigue»
- Restricciones: «Limita el consumo de CPU y no utilices la GPU. No ejecutes todavía inferencia masiva, calibración definitiva ni commits.»; «Esperaremos al best.pt del Nano especializado.»
- Criterio: buscar fuentes temporales secundarias del mismo evento; usar marcas solo si son originales, por fotograma y verificables. En otro caso, exclusiones explícitas en metadatos del nuevo dataset sin modificar manifests. Piloto acotado y reproducible en CPU, con verificación de JPG/hash/dimensiones y timestamp/índice. Auditar los 808 eventos tras excluir URFall, y extraer los 804 restantes tras la exclusión LE2I autorizada; conservar PTS GMDCSA24 originales, documentar todas las anomalías y distribución dataset/split/clase, verificar identidad/integridad de parciales y rechazar fuentes con truncamiento o daño no descartado.
- Comprobación: test de filtros/exclusiones con motivos individuales, piloto, auditoría train/val completa, informe por evento, suite de regresión, cobertura y hashes/decode/dimensiones finales, lectura de manifests originales sin cambios. No GPU, inferencia, calibración ni commit.

### S13 — Calibración provisional del motor con la caché train
- Citas del usuario: «Damos por cerrada la auditoría de integridad. No dediques más tiempo a revisar la infraestructura, las rutas históricas ni el bloqueo de Gentle AI.»; «Continúa directamente con la mejora y calibración provisional del motor de reglas utilizando la caché actual de los 670 eventos train.»; «Prioriza reducir los falsos negativos, mejorar la clasificación de postura tumbada, la continuidad temporal y la confirmación de caídas, manteniendo controlados los falsos positivos.»; «Realiza experimentos iterativos, compara cada mejora con el baseline y conserva únicamente los cambios que aporten resultados justificados.»; «No esperes al checkpoint definitivo para mejorar el motor.»
- Citas de ampliación: «Apruebo el diseño. Empieza directamente con los experimentos y trabaja de forma autónoma, sin solicitar aprobación para cada ajuste.»; «No impongas cero falsos positivos como requisito absoluto. Evalúa también configuraciones que recuperen muchas caídas a cambio de un pequeño incremento de falsas alarmas.»; «Prioriza: Mejorar la clasificación de LYING. Reducir los UNKNOWN innecesarios. Mejorar la continuidad temporal y el seguimiento. Evitar cancelaciones prematuras de posibles caídas. Mejorar la confirmación de eventos.»; «Evalúa cada modificación por separado y posteriormente combina las mejoras compatibles. Compara recall, precision, F1, falsos positivos, abstenciones y resultados por dataset sobre los 670 eventos train.»; «Busca el mejor equilibrio entre sensibilidad y falsas alarmas, sin sobreajustar a vídeos o datasets concretos.»; «No vuelvas a dedicar tiempo a la auditoría ni a la infraestructura. Mantén todas las restricciones anteriores y registra los experimentos en el logbook y Engram.»
- Citas de ampliación posterior: «Continúa con la tolerancia de 250 ms como candidato provisional, manteniendo el comportamiento original configurable.»; «Sin embargo, no des por finalizada la calibración. El recall del 39,44 % sigue siendo insuficiente.»; «Experimenta también con la velocidad mínima de descenso del hombro, la compresión corporal y las condiciones internas de activación y cancelación de candidatos de caída.»; «Si los ajustes de umbrales presentan rendimientos decrecientes, analiza mejoras estructurales de la lógica temporal basadas en los falsos negativos restantes.»; «Mantén las restricciones anteriores, realiza comparaciones controladas y trabaja de forma autónoma sin solicitar aprobación para cada experimento.»
- Citas de ampliación de prioridad (recall-first): «En nuestro caso de uso, detectar una caída es considerablemente más importante que evitar una falsa alarma ocasional.»; «Prioriza aumentar el recall, aunque ello implique incrementar moderadamente los falsos positivos. No utilices mantener una precisión cercana al 100 % como criterio de selección.»; «Experimenta con configuraciones más flexibles en la fiabilidad de pose, clasificación geométrica, seguimiento, activación, confirmación y cancelación de candidatos.»; «Explora también combinaciones de evidencias alternativas en lugar de exigir tantas condiciones simultáneas.»; «Genera una frontera de Pareto entre recall y falsos positivos. Reporta las mejores configuraciones para distintos presupuestos de falsos positivos: 5, 10, 15, 20, 25 y 30.»; «Utiliza también F2 y F3 como métricas complementarias, dando mayor importancia al recall que a la precisión.»; «El objetivo aspiracional es superar el 85-90 % de recall manteniendo una cantidad razonable de falsas alarmas. No fuerces ese resultado ni introduzcas excepciones específicas por vídeo o dataset.»
- Criterio: fijar y reportar el baseline de la caché `b2c1b714c9664fb466d63c0454589ae4d30a14e0470eca5e36310f883724eb96`, split `train`, 670 eventos; medir cada cambio de forma independiente y después las combinaciones compatibles; informar TP/FP/TN/FN, recall, precision, F1, F2, F3, UNKNOWN/abstenciones y desglose por dataset. Evaluar LYING/UNKNOWN solo como señales descriptivas de frames mientras no existan etiquetas posturales humanas; no atribuirles exactitud supervisada. Comparar equilibrio sensibilidad/falsas alarmas y variación entre datasets, documentando alternativas descartadas para limitar sobreajuste. Continuar la calibración después de seleccionar la tolerancia UNKNOWN provisional de 250 ms (opt-in, valor por defecto 0); probar por separado velocidad de descenso del hombro, compresión corporal y activación/cancelación; si las ablaciones de umbral se estancan, analizar los FN por etapas para proponer y comparar cambios estructurales temporales basados en sus causas observadas. La ampliación solicitada añade: desglosar FallVision por tipo de caída con nomenclatura verificada; inspeccionar visualmente muestras representativas contrastando originales, keypoints cacheados y decisiones del motor; clasificar cada FN entre sin detección, keypoints erróneos, pérdida de seguimiento, error geométrico y fallo de activación/confirmación; comprobar si existen caídas que empiezan ya tumbado y si la lógica actual puede detectarlas; analizar la dependencia de perspectiva de tronco, relación de aspecto y demás compuertas; y proponer mejoras generalizables de clasificador/seguimiento solo cuando la evidencia las justifique, sin excepciones por dataset ni clasificaciones forzadas. La ampliación de prioridad añade: maximizar recall por encima de la precisión, construir la frontera de Pareto por presupuesto de FP y reportar la mejor configuración para 5, 10, 15, 20, 25 y 30 FP con F2/F3; explorar relajaciones de pose, geometría, seguimiento, activación, confirmación y cancelación, incluidas combinaciones de evidencias alternativas; aspirar a 85–90 % de recall sin forzar el resultado; detener la calibración y explicar las limitaciones si los rendimientos son decrecientes.
- Restricciones: ninguna auditoría adicional de infraestructura/rutas/bloqueos; no acceder a val, test, holdout ni test_real; no inferencia, entrenamiento, cambio de pesos, datos/manifiestos originales o permanencia; no commits. Los resultados son calibración provisional sobre train y no rendimiento de campo. Recalibrar al disponer del checkpoint definitivo.
- Comprobación: replay reproducible de la caché existente en CPU, baseline y ablaciones con configuración/identidad guardadas; pruebas unitarias/regresión para los cambios de comportamiento; comparación de métricas agregadas y por dataset.

### S14 — Seguimiento multi-track real y validación visual
- Citas del usuario: «Autorizo explícitamente la implementación del seguimiento independiente por persona en el motor real.»; «Reutiliza el motor existente, evitando duplicar lógica. Cada persona debe tener su propio identificador, historial temporal, estado postural y detector de caídas.»
- Citas del usuario: «Comprueba su rendimiento real sobre la caché train existente y compáralo con los resultados de la simulación multi-track. No des por hecho que se reproducirá el 88 % de recall.»; «Selecciona la mejor configuración obtenida hasta ahora, considerando todos los experimentos realizados y los resultados de la implementación multi-track real. Prioriza un recall elevado, aceptando cierto incremento de falsos positivos, pero buscando un equilibrio razonable.»
- Citas del usuario: «Adapta el reproductor web de vídeos y el visor de cámara web que ya tenemos para utilizar la configuración seleccionada por defecto.»; «Asegúrate de que ambos visores utilizan exactamente el mismo motor y configuración, sin duplicar la lógica.»; «Mantén el modo cacheado del reproductor, los 40 vídeos de diagnóstico existentes y la posibilidad de realizar inferencia real seleccionando los pesos YOLO.»
- Citas del usuario: «No modificar el motor de permanencia.»; «No utilizar val, test, holdout ni test_real.»; «No ejecutar inferencias GPU mientras continúa el entrenamiento de YOLO.»; «Realizar las comprobaciones mediante CPU y predicciones cacheadas.»; «No realizar commits.»
- Criterio: asociación real por persona con contexto temporal/detector independientes y puerta por persistencia; una fábrica/configuración compartida alimenta el visor web y la cámara; cajas/esqueletos, IDs, postura, estados y razones quedan visibles. El default de producción single-track y el motor de permanencia permanecen intactos.
- Comprobación: tests deterministas de identidad, pérdidas breves, elegibilidad, persistencia, estado aislado y serialización por track; replay CPU de la caché train idéntica frente a single-track y simulación; prueba de visor cacheado sin YOLO; suite completa y lectura estructural de ambos lanzadores. No afirmar validez de campo.

### S15 — Reproducción a velocidad real en el visor web
- Citas del usuario: «Comprueba la causa real de la ralentización antes de modificar el código.»; «Garantiza una reproducción a velocidad original (1x) en modo cacheado y, cuando el hardware lo permita, en inferencia real.»; «Los 8 FPS de la caché deben representar ocho observaciones por segundo real de vídeo.»; «Evita acumular esperas artificiales entre fotogramas.»; «Separa, si es necesario, la cadencia de visualización de la cadencia de procesamiento.»
- Citas del usuario: «Comprueba que el tiempo de reproducción coincide con la duración original del vídeo.»; «Verifica visualmente el funcionamiento del reproductor en un navegador real si tienes acceso.»; «Mantén todos los elementos de diagnóstico, esqueletos, cajas, IDs y estados individuales del multi-track.»
- Citas del usuario: «No modifiques las reglas, los umbrales, el seguimiento, la permanencia ni los timestamps utilizados por el motor. No descartes observaciones necesarias para la detección de caídas.»; «Realiza las comprobaciones en CPU y modo cacheado, sin interferir con el entrenamiento de YOLO.»; «No modifiques pesos, datasets, cachés ni manifiestos. No realices commits.»
- Criterio: el ritmo de visualización se calcula con los timestamps de la fuente y descuenta el tiempo ya consumido por el procesado; toda observación se procesa (no se descarta ningún fotograma); si el hardware no llega, se reproduce tan rápido como permita el procesado sin añadir esperas. El motor, sus timestamps, umbrales y la permanencia quedan intactos.
- Comprobación: medición antes/después del fps efectivo con la caché train en CPU; comparación con la cobertura temporal y la duración del vídeo original; tests deterministas del ritmo con reloj falso; suite completa; verificación visual en navegador real cuando sea posible.

## Tasks
- T0 — S1,S4,S5,S6 — Inline — done — commit: ce78b5d
- T1 — Geometría COCO-17 por lado — S2,S4 — Inline — done — commit: ce78b5d
- T2 — Clasificación estática de postura — S2,S3,S4 — Inline — done — commit: ce78b5d
- T3 — Asociación y estabilización causal — S2,S3,S4,S5 — Inline — done — commit: ce78b5d
- T4 — Máquina temporal de caída — S3,S4,S5 — Inline — done — commit: ce78b5d
- T5 — Integración shadow y discontinuidades — S2,S3,S5 — Inline — done — commit: ce78b5d
- T6 — Evaluación y ablaciones sintéticas — S4,S5,S6 — Inline — done — commit: ce78b5d
- T7 — Rendimiento y protocolo real — S1,S4,S5,S6 — Inline — done — commit: ce78b5d
- T8 — Robustez bilateral y tolerancia temporal raw-only — S7,S9 — Inline — done — commit: uncommitted
- T9 — Activación optativa del motor en `camera` — S8 — Inline — done — commit: uncommitted
- T10 — Comparación sintética antes/después y diagnóstico en clips — S6,S7,S9 — Inline — done — commit: uncommitted
- T11 — Robustez en el visor y comparación emparejada — S9 — Inline — done — commit: uncommitted
- T12 — Asociación temporal ante detecciones secundarias no clasificables — S10 — Inline — done — commit: uncommitted
- T13 — Tracker configurable y pruebas de asociación/histéresis — S10 — Inline — done — commit: uncommitted
- T14 — Infraestructura reutilizable de inferencia, caché y ablaciones — S10,S12 — Inline — partial (caché y ablaciones provisionales train verificadas; pendiente futura comparación con el checkpoint definitivo) — commit: not authorized
- T15 — Disponibilidad/cobertura de originales y previsión de recursos train/val — S10 — Inline — done (read-only access authorized in L30) — commit: pending
- T16 — Dataset temporal extraído reproducible y reanudable a 8 FPS — S10,S11 — Inline — complete; 804-event dataset `d748a393d7a907b5baac66ce393dddb67e4e89211a539bbacff237bc647a69f4`; no commit per user instruction — commit: not authorized
- T17 — Recuperación de timestamps, exclusión documentada y piloto de extracción — S11 — Inline — complete; source audit, exclusions and integrity report verified; no commit per user instruction — commit: not authorized
- T18 — Ablaciones de calibración provisional del motor en train — S13 — Inline — in progress (etapas 1–13 ejecutadas; frontera de Pareto: FP≤5 R 0,567; FP≤30 R 0,707; FP≤60 R 0,824 con `aggr2`; simulación multi-track R 0,880 al mismo ajuste; sin cambio en defaults ni en permanencia) — commit: not authorized
- T19 — Implementar, medir e integrar el multi-track en los visores existentes — S14 — Inline — complete (CPU train replay final; 281 tests OK; CLI help and inline JS syntax OK; `git diff --check` OK) — commit: not authorized
- T20 — Reproducción 1x del visor web sin esperas acumuladas — S15 — Inline — complete (causa medida: sleep fijo + procesado; ritmo por timestamps; 285 tests OK; verificación en navegador real: +48 fotogramas en 6 s) — commit: not authorized

## Log

### L1 — Solicitud original
Sí, apruebo el diseño incremental y los seis puntos propuestos.

Actualiza la planificación y comienza la implementación. Tienes autorización para avanzar de forma autónoma por todas las fases, siempre que se cumplan los criterios de salida y las pruebas de regresión correspondientes.

El objetivo principal es conseguir la máxima fiabilidad posible en la detección de personas de pie, sentadas, tumbadas y de eventos de caída, utilizando exclusivamente YOLO Pose y un motor de reglas geométricas, cinemáticas y temporales.

Quiero que explores exhaustivamente las posibilidades del motor de reglas:

- Investiga diferentes combinaciones de características geométricas y corporales.
- Experimenta con distintos métodos de normalización, suavizado, histéresis y asociación.
- Compara alternativas de implementación y analiza sus limitaciones.
- Diseña pruebas sintéticas variadas, incluyendo casos límite, movimientos ambiguos, diferentes perspectivas, oclusiones y pérdidas de detección.
- Analiza los falsos positivos y negativos e itera sobre las soluciones.
- Evita el sobreajuste de las reglas a casos concretos.
- Mantén la capacidad de procesamiento en tiempo real.

No te limites a implementar literalmente los ejemplos de la guía. Son material de apoyo y puedes sustituirlos por soluciones mejores si encuentras alternativas justificadas.

La ausencia de vídeos reales anotados no debe paralizar el desarrollo. Implementa y verifica todo lo que sea posible mediante pruebas sintéticas, dejando claramente identificadas las funcionalidades pendientes de validación experimental real.

Preserva los contratos de permanencia existentes y verifica que no se introduzcan regresiones.

No descargues ni entrenes modelos adicionales. No introduzcas otros modelos de IA. No realices commits ni elimines archivos existentes sin autorización.

No necesitas solicitar mi aprobación al finalizar cada fase. Continúa de manera autónoma mientras no exista un bloqueo real o una decisión que implique cambiar el alcance acordado.

Al finalizar, entrega un informe detallado de los cambios, alternativas exploradas, resultados verificables, limitaciones pendientes y procedimiento para validar el sistema con vídeos reales.

### L2 — Nueva evidencia y orientación del usuario
Espera en la carpeta agent te he incluido un ejemplo_motor que seguramente te sirva de apoyo. Con toda esa informacion trata de adaptarlo a nuestro proyecto hasta que este ya funcional. Continua con el plan pero antes explora lo que te he dicho

### L3 — Línea base observada
- Repo: `fall-monitor`; raíz verificada y rama creada `feature/fall-rule-engine`.
- Suite base pertinente: con `.venv` y `PYTHONPATH=src`, 139 tests de `test_postura`, `test_permanencia`, `test_app`, `test_evaluation`, `test_config`, `test_pose`, `test_cli`, `test_source`, `test_telemetry`: OK.
- Suite completa prescrita en README: 140 tests; falla al importar `tests/test_probar_web.py` por falta de `cv2`. No instalar dependencias ni ocultar este fallo ambiental.
- Primera ejecución sin `PYTHONPATH` también falló al importar `entrega_v2`; no usar ese comando como runner.
- El ejemplo está en `agent/ejemplo_motor_reglas/ejemplo_motor`; se inspeccionó con CodeGraph y README. Sus cinco pruebas guardadas no demuestran validación real.

### L4 — Análisis del ejemplo y actualización del plan
- El usuario añadió `agent/ejemplo_motor_reglas` y `agent/guia_agente_reglas`; se exploraron primero el motor, sus tests, README y resultados. El README advierte que son reglas provisionales y que faltan pruebas reales.
- Los cinco tests del ejemplo pasan con `.venv` y `python -B -m unittest discover -s tests -v`. Un intento inicial usó una ruta relativa inválida para el intérprete; se corrigió tras verificar el path y no produjo cambios.
- Hallazgos incorporados a la planificación: posible mezcla de articulaciones de distintos lados al combinar `any(...)`; vertical de imagen no equivale a gravedad; asociación de un único objetivo; detector sin aceleración y con onset aproximado; evaluador sin identidad de persona; estabilizador reinicia ante `UNKNOWN`.
- `07_PLAN_EJECUCION.md` se encuentra ahora bajo `agent/guia_agente_reglas/guia_agente_reglas/`; se actualizó allí y se verificó por lectura. No se modificó ni eliminó el ejemplo original.

### L5 — T1: extracción geométrica por lado
- RED observado: `PYTHONPATH=src` + `python -B -m unittest discover -s tests -p test_rasgos_pose.py -v` falló al importar el módulo aún inexistente.
- GREEN observado: el mismo comando pasó 4 pruebas tras implementar `src/entrega_v2/reglas/rasgos_pose.py`.
- Suite de regresión pertinente: 143 tests en `test_app`, `test_cli`, `test_config`, `test_evaluation`, `test_permanencia`, `test_pose`, `test_postura`, `test_source`, `test_telemetry`, `test_rasgos_pose`: OK.
- La primera invocación de esa suite calculó `PYTHONPATH` desde el directorio incorrecto y no importó el paquete; tras corregirlo, los 143 tests pasaron.
- La extracción mantiene cadenas izquierda/derecha independientes, devuelve ausencia para articulaciones bajo umbral y segmentos degenerados, y los ángulos superaron una prueba de traslación/escala uniforme.
- Risk: none. Solo se añadió un módulo nuevo y sus tests; no cambió ningún contrato o helper compartido existente.

### L6 — T2: clasificación estática
- La guía existente propone reglas geométricas por lado, abstención ante ambigüedad y umbrales iniciales no calibrados (`agent/guia_agente_reglas/guia_agente_reglas/02_POSTURAS.md:3-6,27-52`).
- RED observado: `PYTHONPATH=src` + `python -B -m unittest discover -s tests -p test_posture_classifier.py -v` falló al importar el módulo todavía inexistente.
- GREEN observado: el mismo comando pasó 6 pruebas para poses claras de pie/sentado/tumbado, oclusión de un lado, conflicto bilateral y pose frontal ambigua.
- Suite de regresión pertinente: 149 tests en `test_app`, `test_cli`, `test_config`, `test_evaluation`, `test_permanencia`, `test_pose`, `test_postura`, `test_source`, `test_telemetry`, `test_rasgos_pose`, `test_posture_classifier`: OK.
- La salida nueva `Posture`/`PostureResult` es independiente de `State`/`FloorTimer`; `LYING` no afirma caída ni contacto con el suelo. Umbrales de partida documentados como hipótesis, no calibrados.
- Risk: none. El cambio añade un clasificador nuevo y no altera código compartido preexistente.

### L7 — T3: asociación y estabilización causal
- La guía requiere historial por sesión/persona, timestamps `event_ns`, descartar historia al perder identidad y no interpolar futuro (`agent/guia_agente_reglas/guia_agente_reglas/03_CAIDAS_Y_TRACKING.md:3-5,58`).
- RED observado: `PYTHONPATH=src` + `python -B -m unittest discover -s tests -p test_posture_temporal.py -v` no pudo importar el módulo nuevo.
- GREEN observado: 8 pruebas cubren asociación por IoU y desplazamiento normalizado simultáneamente, pérdida/multiplicidad, huecos, cambios de sesión, timestamps no monótonos y confirmación de postura causal.
- Una primera expectativa de salto de caja falló porque la caja desplazada cumplía ambos límites configurados (IoU ≥ 0.1 y centro ≤ 0.5 alturas); la prueba se ajustó a un desplazamiento que viola ambos. No requirió cambio de implementación.
- Suite core: 157 tests pasaron; la suite completa ejecutó 158 y solo falló al importar `test_probar_web.py` por falta ambiental de `cv2`, misma limitación de baseline.
- La asociación es conservadora: exige simultáneamente solape y centro limitado; ante pérdida o ambigüedad rompe continuidad. El estabilizador confirma tras 300 ms por defecto y devuelve `UNKNOWN` inmediatamente ante pose no fiable, huecos largos o cambio de sesión. Son parámetros de prototipo, sin validación real.
- Risk: none. Se añadieron clases independientes, sin tocar las rutas compartidas de permanencia o CLI.

### L8 — T4: máquina temporal de evento probable
- La guía separa evento de postura, propone candidato por movimiento y confirmación por postura final persistente, con latch y rearme observados (`agent/guia_agente_reglas/guia_agente_reglas/03_CAIDAS_Y_TRACKING.md:3-8,58`).
- RED observado: `PYTHONPATH=src` + `python -B -m unittest discover -s tests -p test_evento_caida.py -v` no pudo importar el módulo nuevo.
- GREEN observado: 7 pruebas cubren caída sintética desde pie y sentado, lying estático sin evento, transición rápida a sentado sin confirmación, latch/rearme, sesión, desconocido, hueco y reloj no monótono.
- Suite core después del cambio: 164 tests pasaron.
- La primera secuencia sintética tenía muestras separadas por 500 ms, lo que excedía el `max_gap_ns=350 ms`; el test se ajustó con una muestra intermedia dentro del límite. El detector cancela candidatos ante huecos mayores, deliberadamente.
- El detector requiere movimiento relativo normalizado por altura, cambio de tronco o compresión y postura LYING sostenida 500 ms; emite al confirmar y conserva onset aproximado de la muestra previa. No está calibrado, y los movimientos lentos/caídas hacia cámara pueden quedar sin candidato.
- Risk: none. Se añadió detector independiente en sombra; no se conectó al temporizador ni se alteraron contratos existentes.

### L9 — T5: integración optativa en sombra
- El `Pipeline` actual compone captura, YOLO Pose, geometría, `FloorTimer` y telemetría; los errores/caducidad producen `UNKNOWN` (`src/entrega_v2/app.py:112-135,186-233`). `FrameSource.generation` aumenta en `restart()` (`src/entrega_v2/source.py:123-129,192-196`).
- RED observado: al retirar temporalmente la composición nueva, `test_app.py` falló con `TypeError` por el parámetro optativo `enable_shadow_rules` ausente; se restauró la implementación que satisface esos tests.
- GREEN observado: 4 pruebas unitarias de `ShadowRuleEngine` y 17 de `test_app.py` pasan. Verifican `LYING` sin evento aislado, pérdida/multiplicidad, interrupción por fallo, opt-in, igualdad exacta del resultado de permanencia al estar activado y reinicio por `generation`.
- La suite core completa aún pendiente de repetirse tras el cambio: el set anterior dio 164 tests; la revisión amplia permanece bloqueada solo por importación `cv2` en `test_probar_web.py`.
- El motor usa movimiento y postura raw para el evento, mientras la salida mostrada de postura requiere estabilización causal. Solo está expuesto desde API Python mediante `Pipeline(enable_shadow_rules=True)`; no altera CLI ni salida persistida.
- Risk: none. Las adiciones son optativas; la ruta existente mantiene los resultados bajo prueba. No se modificaron contratos de persistencia ni consumers CLI.

### L10 — T6: métricas separadas de postura y evento
- El ejemplo incluye evaluadores independientes, pero el de postura resume macro-F1/cobertura en pocas líneas y el de eventos requiere reforzar controles de correspondencia/denominador (`agent/ejemplo_motor_reglas/ejemplo_motor/entrega_v2/evaluation_posturas.py:1-15`; `evaluation_caidas.py:1-10`).
- RED observado: `PYTHONPATH=src` + `python -B -m unittest discover -s tests -p test_evaluation_reglas.py -v` falló inicialmente al importar el módulo de evaluación nuevo.
- GREEN observado: 6 pruebas validan matriz completa incluyendo UNKNOWN, F1 macro, abstención, evaluación de posturas sintéticas construidas, matching de eventos por sesión una-a-una, FP/FN/precisión/recall/demora, falsas alarmas/hora e inputs inválidos.
- Dos primeras expectativas de test eran incorrectas: macro-F1 de una matriz calculada a mano es 5/9 (no 0.5) y demoras devueltas conservan orden cronológico global (0.0, 0.5). Se corrigieron expectativas tras calcular las cantidades observables; el código no necesitó parche.
- No se ha medido rendimiento en campo ni evaluado vídeos. Las métricas sintéticas prueban cálculos/abstención, no generalización.
- Risk: none. Módulo de evaluación nuevo y aislado; no cambia el evaluator de permanencia existente.

### L11 — T7: coste de reglas y protocolo de validación real
- Se añadió `docs/POSTURAS_Y_EVENTOS_REGLAS.md`, se leyó de vuelta y describe API optativa, límites, parámetros semilla, evidencia sintética y protocolo de validación independiente.
- Microbenchmark ejecutado con `.venv` Python 3.12: 1.000 iteraciones de calentamiento + 10.000 medidas. `classify_posture`: mediana 11,500 ns, p95 16,900 ns. `ShadowRuleEngine.update`: mediana 21,100 ns, p95 23,700 ns. Medición sintética local del coste de reglas, no incluye captura ni YOLO y no prueba tiempo real end-to-end.
- No había vídeos reales anotados autorizados disponibles para esta ejecución; métricas de campo y validación real permanecen pendientes. El documento especifica cómo medirlas sin ajustar en test.
- Verificación final del runtime: 177 tests core pasaron. La suite total descubrió 178; falló únicamente al importar `test_probar_web.py` por `ModuleNotFoundError: cv2`, ya presente en la línea base.
- `git diff --check` terminó sin errores después de comprobar que la raíz Git normalizada coincide con la del proyecto. Los directorios `agent/`, `docs/` y `odd/` aparecen sin seguimiento junto con otros datos preexistentes; no se añadieron ni borraron archivos mediante Git.
- Risk: none. Cambios del motor optativos y documentación técnica; ningún cambio de dependencia o modelo.

### L12 — Pase exploratorio autorizado sobre vídeos locales
- Usuario: «Si por favor pruebalo».
- Se procesaron los ocho clips del manifiesto `assets/videos/README.md` con `models/pesos/yolo26s-pose.pt`; SHA-256 observado coincide con `configs/s1280.json`. Entorno: Python 3.12.14, Ultralytics 8.4.218, OpenCV 5.1.0, CUDA disponible; `conf=0.25`, `imgsz=1280`, `device=cuda`, muestreo cercano a 8 decisiones/s.
- Resultado: 1.908 frames decodificados y 505 inferencias de pose. En los cuatro clips etiquetados como caída hubo cero `CANDIDATE` y cero eventos confirmados; tampoco eventos en las cuatro actividades. Las cuatro caídas sí contenían frames `LYING`, pero un pase diagnóstico observó cero pares previos elegibles `STANDING`/`SITTING` → `LYING` en el historial temporal del detector; `UNKNOWN`, pérdida/discontinuidad o ausencia de postura previa impiden formar la señal de movimiento requerida.
- Los clips fueron seleccionados previamente para el detector de permanencia, no son aceptación independiente y no tienen instantes de evento anotados. No se calcularon precisión, recall o demora ni se ajustaron umbrales. El hallazgo es un resultado funcional negativo en una muestra exploratoria, no una estimación de rendimiento poblacional.
- Se actualizó `docs/POSTURAS_Y_EVENTOS_REGLAS.md` con el protocolo y resultados observados. No se guardaron fotogramas, no se editaron vídeos/datos/pesos y no se cambió código ni umbrales.
- Risk: none. Solo documentación de evidencia para el motor optativo; no se usó la muestra sesgada para retocar lógica.

### L13 — Nueva solicitud de robustez y alcance de evaluación
He observado que el motor reconoce las posturas, pero cambia demasiado frecuentemente a UNKNOWN, incluso cuando YOLO detecta correctamente los keypoints y el seguimiento es continuo.

Quiero que revises y optimices el motor de reglas para conseguir una clasificación de posturas mucho más robusta, estable y consistente en condiciones reales y desde diferentes perspectivas de cámara.

En particular:

- Revisa los umbrales geométricos de clasificación.
- Evita que un lado corporal ambiguo invalide innecesariamente otro lado con evidencia fiable.
- Implementa histéresis y tolerancia temporal ante pequeñas fluctuaciones.
- Revisa el tratamiento de posturas intermedias, como agacharse, inclinarse o incorporarse.
- Evita reiniciar innecesariamente el historial del detector de caídas.
- Analiza si conviene suavizar los rasgos geométricos o los keypoints.
- Comprueba que los cambios no incrementan significativamente los falsos positivos ni la latencia.

No quiero que simplemente ocultes los UNKNOWN en el visor. Quiero que mejores el motor real y que los cambios sean reutilizables tanto en el visor web como en la ejecución con cámaras.

Utiliza los vídeos disponibles para diagnosticar, ajustar y evaluar las reglas. Reserva vídeos independientes para comprobar la generalización y evita sobreajustar los umbrales a una cámara concreta.

Mantén intacta la funcionalidad de permanencia y no modifiques los pesos de YOLO. No utilices posturas retenidas como evidencia nueva para confirmar caídas.

Compara cuantitativamente el funcionamiento antes y después de los cambios.  el problema parece estar en el tracking. Haz commit sin push y prueba a explorar lo que dice el otro agente. Pero tienes que verificar antes de hacer los cambios

### L14 — Evidencia disponible y decisión de evaluación
El usuario eligió «Pruebas + diagnóstico»: usar pruebas reproducibles y clips solo como diagnóstico; dejar pendiente cuantificar generalización y falsos positivos reales hasta disponer de anotaciones y un grupo independiente.

### L15 — Diseño y activación en cámara aprobados
El usuario aprobó la ruta conservadora: no ajustar umbrales sin etiquetas, tolerar solo incertidumbre breve sin sintetizar muestras ni alimentar caídas con posturas retenidas, y conservar reinicios ante discontinuidad real. También aprobó una activación optativa `camera --shadow-rules` con el comportamiento por defecto intacto.

### L16 — Orden de commits
El usuario indicó: «haz commit primero y despues opcion 1». Primero se confirma el trabajo ya realizado; después se implementa la opción optativa de cámara. No hacer push.

### L17 — Commit de referencia
- `ce78b5d feat: add shadow posture and fall rules` contiene el motor de reglas en sombra, su serialización/UI, pruebas y documentación.
- Verificación fresca antes del commit: 181 tests pertinentes pasaron; `git diff --check` terminó correctamente.
- Se excluyeron los datos, los vídeos, los pesos y los demás ficheros preexistentes sin seguimiento; no se hizo push.

### L18 — Integración CLI de cámara
- `camera --shadow-rules` activa `Pipeline(enable_shadow_rules=True)` explícitamente. Omitirlo mantiene el valor por defecto `False`; `_pipeline_de_camara` también usa `False` para `bench`, que comparte el constructor.
- Se actualizaron `README.md` y `docs/POSTURAS_Y_EVENTOS_REGLAS.md`; los eventos del motor no sustituyen ni modifican los avisos persistidos de permanencia.
- RED: `test_camera_expone_shadow_rules_solo_con_opt_in` falló porque el parser aún no exponía `shadow_rules`.
- GREEN: el test enfocado pasó; `camera --help` muestra la opción; la suite core posterior pasó 178 tests.
- Risk: none. Se añade una opción CLI optativa; el constructor compartido conserva la ruta de `bench`.
- La suite web completa no se ejecutó: falta `cv2` en el entorno de tests. No se conectó cámara física ni se hizo evaluación en clips.

### L19 — Solicitud de robustez del visor y evaluación emparejada
Perfecto. Ahora quiero que te centres en el funcionamiento del motor de reglas desde el visor web existente.

Confirma que has implementado todas las mejoras acordadas:

- Clasificación independiente de ambos lados corporales.
- Tolerancia temporal a UNKNOWN transitorios.
- Estabilización de posturas mediante histéresis.
- Conservación del historial de movimiento durante las caídas.
- Prevención de reinicios innecesarios del detector.

Si alguna todavía no está implementada, impleméntala.

Ejecuta los vídeos autorizados para diagnóstico y compara los resultados antes y después, utilizando los mismos pesos de YOLO y las mismas condiciones.

Quiero comprobar si disminuyen los UNKNOWN, si las posturas son más consistentes y si mejora la detección de caídas sin introducir falsos positivos en los clips analizados.

Asegúrate de que el visor web utiliza automáticamente el motor actualizado, sin necesidad de activar parámetros adicionales.

Mantén intacta la funcionalidad de permanencia, no modifiques los pesos de YOLO ni utilices los conjuntos reservados para ajustar las reglas.

Tienes autorización para continuar con la implementación y las pruebas sin solicitar más confirmaciones dentro de este alcance. Al finalizar, indícame los resultados y el comando exacto para ejecutar el visor web.

### L20 — Implementación de robustez y bloqueo del diagnóstico emparejado
- Se comprobó que la clasificación ya calculaba rasgos por lado, pero un lado ambiguo invalidaba al otro aunque fuera clasificable. `UNKNOWN` borraba inmediatamente la etiqueta estabilizada y la historia raw de movimiento; el estabilizador tampoco retenía la última postura durante la confirmación de una nueva.
- Se cambiaron las reglas para aceptar un único lado clasificable, conservar conflictos entre dos lados clasificados como `UNKNOWN`, retener la última postura confirmada solo hasta `max_gap_ns` en el visor, y no insertar muestras ni usar la postura retenida en el detector. El detector conserva muestras geométricas observadas a través de `UNKNOWN` transitorio, pero cancela candidatos no confirmados; discontinuidad, hueco real, pérdida, múltiples detecciones y sesión nueva siguen reiniciando estado.
- TDD RED observado en tres tests nuevos; GREEN observado en los módulos pertinentes. Suite core posterior: 185 tests pasaron.
- Se constató que el `.venv` y Python global disponibles no contienen `torch`, `cv2` ni `ultralytics`; la suite de vídeo/visor no puede arrancar. No se instalaron dependencias ni se transfirieron clips.
- Se buscó la herramienta `pia-gpu` en las herramientas MCP de esta sesión y en PATH; no aparece expuesta. No se ejecutó ni se transfirió material a un destino remoto. El antes/después solicitado queda pendiente hasta disponer de una vía autorizada.
- Risk: none. Se modifican reglas de prototipo en sombra; `FloorTimer`, pesos y datos no se tocaron. Las cifras de falsos positivos en clips no están medidas.

### L21 — Ruta local GPU encontrada
- Tras la indicación del usuario, se comprobó que Conda sí está instalado y contiene `pia-gpu`. Confirmación local: Torch `2.14.1+cu132`, CUDA disponible en NVIDIA GeForce RTX 4060 Laptop GPU, OpenCV `4.14.0` y Ultralytics `8.4.218`.
- Se verificó el SHA-256 local del peso: `a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646`.
- En ese momento, la inferencia diagnóstica emparejada quedó preparada para ejecutarse en `pia-gpu`; el resultado final se registra en L22.

### L22 — Comparación emparejada completada
- Con `pia-gpu` se procesaron los ocho clips autorizados: 1.908 frames decodificados y 540 decisiones a 8 Hz. Parámetros: peso SHA-256 `a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646`, `conf=0.25`, `imgsz=1280`, CUDA, `kconf=0.5`. Baseline `ce78b5d` y árbol actualizado usaron las mismas detecciones/keypoints.
- Raw `UNKNOWN`: baseline 251/505 (49,7 %), actualizado 79/505 (15,6 %). Salida estabilizada `UNKNOWN`: 347/540 (64,3 %), actualizado 180/540 (33,3 %).
- Eventos confirmados en clips etiquetados como caída: 0/4 → 3/4, en `gmdsca24_s1_fall_03` (3,768 s), `gmdsca24_s1_fall_07` (2,156 s) y `gmdsca24_s3_fall_07` (2,382 s). `gmdsca24_s3_fall_05` no produjo evento. Los cuatro clips ADL tuvieron cero eventos en ambos motores.
- Estos clips no son un set independiente ni tienen etiquetas por frame/evento: no permiten calcular precisión/recall, exactitud de postura ni generalización. No se usaron para ajustar umbrales.
- La suite completa de `tests/` bajo `pia-gpu` pasó 187 tests. El visor web instancia y actualiza `ShadowRuleEngine` automáticamente; no requiere opción adicional.
- Los keypoints intermedios se eliminaron del directorio temporal tras completar la comparación. No se modificaron pesos, vídeos, datos ni permanencia.
- Verificación de cierre: `conda run -n pia-gpu python -B -m unittest discover -s tests -p 'test_*.py' -q` pasó 187 tests; `git diff --check` terminó sin errores.

### L23 — Nueva solicitud de diagnóstico y optimización
Se traslada al navegador ? quiero decir puedo probarlo ahora?

digo a traves del bat

seguro que se ha trasladado?He probado el visor web y sigo observando problemas de clasificación, como puedes ver en la captura adjunta.

Comprueba lo siguiente:

- Que el visor web está utilizando realmente la última implementación del motor de reglas.
- Por qué una persona de pie con el tronco inclinado y keypoints de alta confianza sigue clasificándose como UNKNOWN.
- Si la segunda detección de baja confianza que aparece a la izquierda está interfiriendo en la clasificación o el seguimiento.
- Si los criterios geométricos actuales son demasiado restrictivos para las posturas cotidianas.
- Si la tolerancia temporal y la histéresis están funcionando correctamente durante la reproducción.

Reproduce el vídeo gmdsca24_s3_adl_19.mp4 y diagnostica el problema utilizando las evidencias reales de cada fotograma.

Después, continúa con la optimización experimental sobre un conjunto representativo de vídeos autorizados de entrenamiento y validación. No quiero que ajustes las reglas exclusivamente para solucionar este vídeo.

El objetivo es conseguir un motor robusto que reconozca correctamente las posturas cotidianas y las caídas, sin generar falsas alarmas innecesarias.

Mantén intactos los pesos de YOLO y el sistema de permanencia.

### L24 — Protocolo experimental aprobado
- El usuario eligió «Asociación + validación»: primero resolver asociación de una pose plausible frente a detecciones secundarias insuficientes, mantener abstención ante varios objetivos plausibles, calibrar en train y reservar val para una comparación final.
- Solo existen etiquetas por evento (`fall`, `not_fallen`, `mixed`) y keypoints predichos por otro tamaño de YOLO; no usar esos keypoints como ground truth de postura. La exactitud por postura quedará cualitativa mientras falten anotaciones humanas por fotograma.
- Riesgo y restricciones: no cambiar pesos ni `FloorTimer`; usar solo train/val, nunca test/holdout/test_real; no guardar fotogramas; no relajar reglas basándose solo en `gmdsca24_s3_adl_19.mp4`.

### L25 — Diseño experimental redactado
- Diseño: `docs/superpowers/specs/2026-12-10-web-rule-tracking-experiment-design.md`.
- Autorrevisión: contempla la asociación de una pose principal sin elegir por confianza global, abstención ante varios objetivos plausibles, train para calibrar y val como comparación final. Explicita que las etiquetas actuales no permiten medir exactitud postural por fotograma y que primero debe comprobarse el vínculo imagen-manifiesto.
- Aprobado en L26; se amplía antes de implementación para exigir medición de cadencia, timestamps verdaderos, configuración/modelo intercambiable, caché identificada y ablaciones controladas. La frase anterior sobre no cambiar una dimensión por vez se corrige.

### L26 — Aprobación y nuevas restricciones experimentales
Apruebo el diseño y la alternativa C. Continúa con la implementación y la evaluación experimental de forma autónoma.

Antes de comenzar, ten en cuenta lo siguiente:

- Comprueba la frecuencia temporal real de las imágenes preparadas. Si están extraídas a 2 FPS, el intervalo de 500 ms supera el hueco máximo actual de 350 ms y podría invalidar la evaluación temporal. No inventes observaciones intermedias ni alteres artificialmente los timestamps.
- Estoy entrenando un YOLO26n-pose especializado a 1280 que previsiblemente sustituirá al YOLO26s actual.
- Diseña los scripts de inferencia, caché, calibración y evaluación para que permitan cambiar los pesos fácilmente y repetir los experimentos con el modelo definitivo.
- Centraliza los parámetros configurables y evita introducir valores específicos de YOLO26s directamente en la lógica del motor.
- Corrige la frase «No cambiar una dimensión por vez»: quiero ablaciones controladas que permitan identificar qué aporta cada modificación.
- Investiga las posturas inclinadas como una fase posterior, sin forzar su clasificación ni comprometer la detección de caídas.
- Conserva las predicciones intermedias mientras sean necesarias para los experimentos.

Mantén las restricciones acordadas sobre permanencia, pesos y conjuntos reservados.

Tienes autorización para implementar, probar y realizar los experimentos dentro de este alcance sin solicitar más confirmaciones.

### L27 — Frecuencia medida en las secuencias train/val
- Se procesaron únicamente rutas de manifiesto train/val del conjunto real representado por `keypoints_l1280_split_v4.csv`: 674 secuencias train y 135 val. Todas sus rutas existían y cada directorio tenía exactamente su `n_frames`; los índices de archivo fueron contiguos.
- Cadencia declarada y contrastada con el frame index: train 633 secuencias a 2 FPS y 41 a 30 FPS; val 120 a 2 FPS y 15 a 30 FPS. Total en las rutas fuente: 23.758 frames train y 7.826 val. Intervalos derivados: 500 ms y ≈33,333 ms. No se crearon observaciones ni se alteraron timestamps.
- La carpeta preparada para YOLO contiene solo 19.473 train y 6.789 val imágenes etiquetadas; para continuidad temporal se usarán las secuencias completas de `frames_path` (solo train/val), incluyendo frames sin pose pseudoetiquetada. `Frame` en CSV solo lista keypoints de detecciones y no debe usarse como secuencia completa.
- El valor actual `max_gap_ns=350 ms` hace que una serie temporal a 2 FPS se reinicie en cada muestra. El experimento tendrá baseline a 350 ms y un baseline temporalmente calibrado al mayor intervalo real, con el mismo parámetro al comparar variantes de tracking.

### L28 — Revisión del protocolo y acceso a los originales
Tras comprobar que el 93,1 % de las secuencias están muestreadas a 2 FPS, quiero modificar parcialmente la estrategia experimental.

Continúa de forma autónoma con las siguientes tareas:

- Finaliza las mejoras de asociación temporal, elegibilidad de pose, seguimiento e histéresis.
- Completa las pruebas unitarias, de integración y regresión.
- Centraliza los parámetros configurables del motor y prepara la infraestructura reutilizable de inferencia, caché, calibración, ablaciones y evaluación.
- Asegúrate de que el visor web y su BAT utilizan automáticamente el motor actualizado.

Sin embargo, no inicies todavía la inferencia masiva ni la calibración definitiva con YOLO26s y las secuencias de 2 FPS.

Aumentar el max_gap_ns puede evitar reinicios, pero no recupera la información temporal perdida entre fotogramas. No quiero adaptar el comportamiento de producción a las limitaciones del dataset actual.

En su lugar, estudia y prepara la siguiente estrategia:

- Comprueba la disponibilidad de los vídeos originales correspondientes a los eventos autorizados de train y val.
- Prepara un script para procesarlos directamente a 8 FPS, respetando los timestamps originales y la asignación de eventos, sujetos y grupos a cada split.
- No es necesario almacenar nuevas imágenes. Guarda únicamente las predicciones completas de YOLO, incluyendo todas las detecciones, bounding boxes, keypoints, confianzas y timestamps, también cuando no exista ninguna detección.
- Permite configurar los pesos, resolución, frecuencia de muestreo y demás parámetros mediante configuración o CLI.
- Identifica cada caché mediante el hash de los pesos y la configuración utilizada, para garantizar la reproducibilidad.
- Estima la cobertura de vídeos disponibles, el almacenamiento necesario y el coste computacional antes de ejecutar el procesamiento masivo.

Actualmente estoy entrenando un YOLO26n-pose especializado a 1280. Cuando finalice, utilizaremos su best.pt para generar las predicciones y realizar la calibración definitiva del motor en condiciones representativas de producción.

No modifiques el dataset de entrenamiento de YOLO, los pesos, los manifiestos originales ni el sistema de permanencia. No utilices test, holdout ni test_real durante esta fase. No interpoles fotogramas ni inventes observaciones.

Puedes realizar pruebas pequeñas de diagnóstico si son necesarias, pero evita cargas intensivas de GPU mientras está activo el entrenamiento.

El objetivo es dejar completamente preparada la arquitectura del motor y la infraestructura experimental, de forma que cuando termine el entrenamiento solo sea necesario proporcionar el nuevo best.pt, generar la caché y ejecutar la calibración y evaluación.

Continúa sin solicitar confirmaciones adicionales dentro de este alcance.

### L29 — Ruta de los vídeos originales
C:\Users\mikel\Documents\pose-fall-monitor\data otra cosa los videos originales estan en otra carpeta, de necesitarlo solicitame acceso. Sigue.
- La ubicación está fuera del workspace actual y el usuario pidió que se solicite acceso si fuera necesario. No se han leído ni listado sus contenidos; T15 queda bloqueada hasta autorización explícita para inspeccionar exclusivamente los originales asociados a train/val.

### L30 — Autorización de lectura para auditoría de vídeos
Te autorizo a acceder en modo exclusivamente lectura a C:\Users\mikel\Documents\pose-fall-monitor\data para comprobar la disponibilidad de los vídeos originales correspondientes a train y val.

Puedes consultar sus metadatos, duración, FPS nativos y correspondencia con los manifiestos actuales.

No modifiques, elimines, copies ni extraigas archivos todavía. No ejecutes inferencias masivas ni utilices la GPU para esta auditoría.

Continúa con el resto de las tareas acordadas de forma autónoma.
- Alcance concedido: metadatos y correspondencia de medios de eventos train/val solamente. Nada de escritura, transferencia/copia, extracción de frames, inferencia o uso de GPU en la auditoría.
- T15 pasa a in progress; la auditoría se mantiene separada de la implementación del motor y la infraestructura de caché.

### L31 — Dataset temporal de imágenes extraídas
He decidido que prefiero conservar también los fotogramas extraídos a 8 FPS para facilitar la reproducibilidad, la inspección visual de errores, la comparación entre modelos y posibles anotaciones manuales futuras.

Adapta la infraestructura para:

- Crear un dataset temporal independiente del dataset de entrenamiento de YOLO.
- Extraer los fotogramas a 8 FPS en JPG de alta calidad (95), manteniendo la resolución original.
- Conservar los timestamps, índices originales, eventos, sujetos, grupos y splits.
- Reutilizar las secuencias de URFall disponibles a 30 FPS.
- Garantizar una extracción reproducible, verificable y reanudable.
- Estimar el almacenamiento necesario antes de realizar la extracción completa.
- Mantener la posibilidad de procesar directamente los vídeos sin guardar imágenes como alternativa configurable.

No modifiques el dataset de entrenamiento actual, los pesos, los manifiestos originales ni el sistema de permanencia.

No ejecutes todavía la extracción masiva ni la inferencia.

Cuando finalice el entrenamiento del YOLO26n-pose especializado, utilizaremos su best.pt para generar la caché de predicciones y calibrar las reglas.

Continúa de forma autónoma con las tareas pendientes.
- Añadir T16. Las imágenes extraídas, si luego se autoriza su generación, vivirán en un directorio dedicado al dataset temporal, nunca en el dataset YOLO actual. El pipeline debe ofrecer tanto `extract-images` como `direct-video` sin extracción.
- La inferencia y la extracción masivas siguen aplazadas. Esta implementación solo prepara y prueba el flujo; cualquier muestreo piloto debe ser acotado y no escribirse dentro del dataset actual.

### L32 — Infraestructura experimental y estimación de almacenamiento
- Se implementaron configuración/hash de caché, muestreo por timestamps observados, lectores de vídeo y URFall ZIP, escritura reanudable de JPG con checksum, caché JSONL de predicciones completas (incluye frames sin detecciones), configuración de cuatro ablaciones y métricas por evento. T12/T13 quedan cerradas con los tests ya añadidos; T14/T16 continúan abiertas hasta cerrar validación y revisión de integración.
- El manifiesto de fuentes `splits_v4.csv` no contiene todos los eventos autorizados. Se usa `keypoints_l1280_split_v4.csv` como allowlist train/val y `splits_v4.csv` para resolver rutas, grupos y etiquetas; ninguna fila reservada se usa.
- Auditoría CPU de 809 eventos: 674 train y 135 val; 0 fuentes ausentes; 89.771 muestras estimadas a 8 FPS; tamaño estimado 9,95 GiB de JPG y 10,00 GiB incluyendo índice/manifiestos. El tamaño se aproxima codificando muestras representativas limitadas en memoria, no por extracción completa.
- Hallazgo de integridad: `urfall__adl-37` contiene 350 PNG, pero su sidecar tiene timestamps solo para 330. No se asignan timestamps inventados; la estimación reporta la cobertura parcial y la extracción se detiene antes de escribir.
- Verificación actual: 221 tests completos pasaron con Python `pia-gpu`; `git diff --check` terminó correctamente; `--help` de los tres scripts experimentales respondió. No se ejecutó inferencia, extracción, GPU ni commit.
- Docs operativas: `docs/EXPERIMENTACION_TEMPORAL.md`. Pendiente: verificar el evaluador/caché de extremo a extremo con datos sintéticos, completar la comprobación de recuperación de manifiestos, revisar los flujos visor/BAT y ejecutar las comprobaciones pertinentes tras los cambios finales.
- Risk: item 6 (un error en elegibilidad o continuidad puede escapar a pruebas de regresión; el tracker y los switches de ablación ya tienen cobertura determinista, pero falta la prueba final del flujo compuesto de calibración/evaluación).

### L33 — Solicitud de recuperar timestamps y ejecutar piloto acotado
Investiga si es posible recuperar los 20 timestamps originales que faltan en urfall__adl-37, sin inventar ni interpolar datos.

Si no es posible recuperarlos de forma fiable, permite excluir explícitamente esa secuencia del dataset temporal, dejando constancia de la exclusión y manteniendo intactos los manifiestos originales.

Termina las pruebas de regresión y realiza una extracción piloto limitada en CPU para medir el rendimiento real y verificar la integridad de las imágenes y timestamps.

Si las pruebas son satisfactorias, hay espacio suficiente y no se perjudica significativamente el entrenamiento activo, autorizo la extracción completa a 8 FPS, JPG calidad 95 y resolución original.

Limita el consumo de CPU y no utilices la GPU. No ejecutes todavía inferencia masiva, calibración definitiva ni commits. Esperaremos al best.pt del Nano especializado.

continua

### L34 — T17 piloto verificado; extracción completa en curso
- La búsqueda local del identificador encontró solo el ZIP de 350 PNG y el CSV sidecar de 330 filas. Los PNG contienen `tIME` por segundo; sobre los 330 índices emparejados, esos metadatos abarcan 78 s mientras el sidecar abarca 11,117 s. No sirven para recuperar los timestamps originales por frame. Se excluirá `urfall__adl-37` únicamente del dataset temporal.
- El piloto CPU procesó `gmdcsa24__Subject_1_ADL_01` y `urfall__adl-01`: 24 frames por evento, 48 JPG, 7.761.546 bytes, 1,49 s (32,22 JPG/s); verificación completa adicional 2,364 s. Checksums, decodificación JPG, dimensiones, índices y timestamps de origen coinciden en los 48.
- Pruebas de regresión: 228 tests pasaron; `git diff --check` pasó. C: tenía 155,62 GiB libres antes de la extracción completa. Se observó el entrenamiento ocupando memoria GPU; no se ejecuta inferencia ni se usa GPU. La extracción corre en prioridad Windows IDLE, afinidad a un procesador lógico y OpenCV a un thread.
- Se inició la extracción completa train/val con exclusión documentada, a 8 FPS/JPG 95 y resolución original, salida `artifacts/temporal_dataset`. Ejecución de fondo `sh_261ef957a001svDBx1LcZ2pnS0`; pendiente de finalización y resultado observado.

### L35 — Recuperación segura tras primer fallo de extracción
- La primera ejecución se detuvo en `gmdcsa24__Subject_1_ADL_01`: OpenCV decodificó 245 frames fuente, mientras `n_frames=17` del manifiesto representa el muestreo preparado, no el vídeo original. La lectura errónea usaba `n_frames` como conteo fuente cuando faltaba `n_frames_source`.
- RED: nueva prueba `test_video_source_count_uses_sampled_frame_count_not_source_count` observó el rechazo falso (`2` frames decodificados frente a `17` muestreados). Fix: validar contra `n_frames_source` solo cuando existe; el conteo muestreado no se interpreta como tamaño del vídeo.
- GREEN/regresión: la suite completa pasó 229 tests; `git diff --check` terminó correctamente. La ejecución inicial dejó 67 JPG y un manifiesto parcial dentro del dataset temporal; se conservarán y reconciliarán por hash al reanudar, sin sobrescribirlos.
- La extracción se reiniciará con los mismos parámetros y exclusión; la salida continúa pendiente.

### L36 — Auditoría de 808 eventos y discrepancias de límites temporales
Antes de reanudar la extracción masiva, confirma que las discrepancias entre los fotogramas declarados y los decodificados se deben a metadatos imprecisos y no a segmentos temporales delimitados.

Audita conjuntamente los 808 eventos autorizados para identificar todas las discrepancias y evitar nuevas interrupciones individuales.

Si está justificado utilizar todos los fotogramas decodificados, registra las discrepancias en el informe de extracción, no únicamente como warnings en consola.

Mantén las comprobaciones estrictas de timestamps, continuidad, integridad, identidad del evento y límites temporales. No aceptes silenciosamente vídeos truncados o dañados.

Si todo es correcto, continúa automáticamente con la extracción, manteniendo las restricciones de CPU y sin utilizar la GPU.  sigue
- La allowlist local contiene 809 filas (674 train, 135 val); excluyendo la única secuencia ya autorizada, `urfall__adl-37`, el objetivo son 808 eventos (674 train, 134 val): 753 vídeos y 55 secuencias URFall. Las 55 URFall restantes tienen cobertura completa de timestamps. No se modificaron los manifiestos originales.
- La auditoría de cabeceras encontró 507 casos con recuento discrepante o ausente: 432 no declaran `n_frames_source` y 75 discrepan con un valor no nulo; esas 75 corresponden a FallVision y sus vídeos decodificados igualan el recuento de contenedor y conservan la duración declarada dentro de dos intervalos de frame.
- Al contrastar PTS de los 507 vídeos con discrepancia/falta de recuento, hay 22 clips GMDCSA24 con intervalos máximos de hasta 128,2 ms, todavía por debajo del límite operativo preexistente de 350 ms; PTS estrictamente crecientes. La señal de “>2× intervalo mediano” del primer auditor no equivale por sí misma a una discontinuidad que exceda `max_gap_ns`.
- Cuatro vídeos LE2I de `Coffee_room_01` decodifican menos duración que la declarada: `video_3` 12,160 s vs 12,354 s (−0,194 s; 24 frames muestreados), `video_30` 5,800 vs 6,421 (−0,621 s; 12), `video_46` 11,680 vs 11,820 (−0,140 s; 23), `video_5` 7,240 vs 7,540 (−0,300 s; 14). Sus diferencias superan la tolerancia de dos intervalos; no hay una copia alternativa ni sidecar de tiempo en la carpeta local inspeccionada. No se puede concluir si son límites intencionados o medios truncados. Extracción completa pausada hasta resolver esos cuatro.
- Los dos intentos previos dejaron 2.751 JPG parciales (≈0,48 GiB) en `artifacts/temporal_dataset`; se preservan, no se consideran dataset completo ni se borran. No hay proceso de extracción activo. No se realizó inferencia ni se usó la GPU.
- Decisión pendiente: autorizar una exclusión explícita adicional de esos cuatro eventos, o proporcionar/autorizar una fuente original verificable para resolver sus duraciones. No se ampliará la lista de exclusiones ni se afirmará que las discrepancias son solo imprecisión de metadatos sin esa evidencia.

### L37 — Autorización de exclusiones LE2I y extracción de 804 eventos
Autorizo la exclusión explícita de los cuatro eventos LE2I problemáticos, además de urfall__adl-37, únicamente del nuevo dataset temporal.

Documenta los motivos y la distribución final por dataset, split y clase. Conserva los 22 eventos GMDCSA24 con sus timestamps originales y registra las irregularidades detectadas.

Continúa automáticamente con la extracción completa de los 804 eventos restantes a 8 FPS, JPG calidad 95 y resolución original.

Reutiliza los archivos parciales cuando puedas verificar su identidad e integridad, teniendo en cuenta que las nuevas exclusiones pueden cambiar el identificador del dataset.

Mantén las restricciones de CPU, no utilices GPU y no modifiques el dataset de entrenamiento, los manifiestos originales ni los pesos.

No ejecutes inferencia ni calibración hasta disponer del best.pt especializado. Al finalizar, verifica la integridad y cobertura del dataset temporal.  sigue
- La distribución autorizada resultante es 670 train/134 val, 804 eventos. El motivo URFall es la falta de timestamps por frame verificables; los cuatro LE2I se excluyen porque sus duraciones decodificadas son menores que las declaradas más allá de dos intervalos y no se pudo resolver el límite del clip localmente.
- Estimación de espacio: 89.386 JPG y 9,983 GiB totales; 166.064.816.128 bytes libres en C:. ID nuevo: `d748a393d7a907b5baac66ce393dddb67e4e89211a539bbacff237bc647a69f4`. La salida antigua con un único motivo de exclusión se conserva.
- El primer comando en segundo plano expiró a los 120 s después de producir manifiesto y archivos verificables; dejó 144 manifiestos y 18.592 JPG en el destino nuevo. Se reanudó mediante el CLI con el mismo identificador y razones; terminó con código 0 en 1.706,709 s.
- Se añadió `--exclude-event-reason EVENT_ID=REASON`, probado para API y parseo CLI; la suite completa pasó 231 tests y `git diff --check` terminó sin errores de whitespace (solo avisos de conversión LF/CRLF). Informe operativo actualizado en `docs/EXPERIMENTACION_TEMPORAL.md`. Risk: none (opción CLI aditiva; no altera los defaults).
- Verificación final (`C:\Users\mikel\AppData\Local\Temp\opencode\fall-monitor-temporal-verification.log`): 804 eventos y 804 hashes de fuentes; 89.394 JPG (10.933.609.468 bytes); 804 ledgers completos y ninguno parcial; 75 warnings de recuento coinciden con la auditoría; índices/timestamps muestreados contrastados contra la fuente, monotonicidad/continuidad, SHA-256, decodificación y dimensiones originales validados. Los 18.301 registros previos coinciden con el dataset nuevo y todos sus hashes se verificaron; el directorio antiguo queda preservado.
- Informe final: `artifacts/temporal_dataset/d748a393d7a907b5baac66ce393dddb67e4e89211a539bbacff237bc647a69f4/extraction_report.json`, incluye distribución por dataset/split/clase, exclusiones y motivos, auditoría de fuentes y verificación. Resultado CPU: prioridad IDLE, un núcleo, OpenCV un hilo, sin GPU. No se ejecutó inferencia, calibración ni commit. Risk: none (dataset derivado separado y opción CLI aditiva; sin alteración de datos originales).
- Comprobaciones de cierre: `python -B -m unittest discover -s tests` — 231 tests OK; `git diff --check` — sin errores (avisos LF/CRLF); script de verificación integral — `status=verified`, 804 eventos y 89.394 imágenes.

### L38 — Prioridad T14 y aplazamiento de optimización empírica
Ten en cuenta que los keypoints actuales tienen frecuencias heterogéneas de 2 y 30 FPS, mientras que el nuevo dataset temporal está preparado a 8 FPS.

No quiero que introduzcas modificaciones para compensar artificialmente las limitaciones de la extracción anterior.

Prioriza completar T14, verificar la infraestructura y corregir únicamente errores estructurales independientes de la frecuencia de muestreo y del modelo de pose.

Realiza las pruebas temporales sintéticas tomando como referencia la cadencia objetivo de 8 FPS, incluyendo pérdidas puntuales y timestamps irregulares.

Aplaza cualquier optimización empírica del seguimiento, las transiciones y la detección de caídas hasta disponer de las nuevas predicciones del Nano especializado.

Mantén el resto de restricciones acordadas.
- Se mantiene el trabajo local en la rama existente; no se harán commits. Queda prohibido usar GPU/inferencia, acceder a splits reservados, modificar datos, pesos o permanencia, y calibrar umbrales. T14 precede al diagnóstico/optimización empírica del motor; no se intentará contrarrestar la cadencia histórica de 2/30 FPS. Las comprobaciones de 8 FPS son sintéticas y preservan solo los timestamps efectivamente suministrados.

### L39 — Benchmark CPU condicional y caché del Nano original
Quiero valorar la extracción de predicciones del YOLO26n-pose original sobre el nuevo dataset temporal a 8 FPS mientras continúa el entrenamiento del Nano especializado.

Realiza primero un benchmark ligero de inferencia exclusivamente en CPU, a resolución 1280, batch 1, con dos hilos y prioridad IDLE.

Utiliza únicamente imágenes de train. Mide FPS, consumo de RAM, CPU y posible impacto sobre el entrenamiento activo.

Si el impacto es insignificante, inicia la generación de la caché de train del Nano original utilizando la infraestructura T14, con capacidad de reanudación.

Si detectas ralentización significativa del entrenamiento, presión de memoria o problemas térmicos, detén la extracción.

No utilices la GPU bajo ninguna circunstancia. No modifiques pesos, datasets, umbrales ni permanencia. No hagas commits. analiza
- Esta autorización específica permite benchmark/inferencia del Nano original solo en train, sin tocar el modelo especializado. GPU queda prohibida; cualquier interacción con la GPU queda fuera. La caché solo arrancará si el benchmark evidencia impacto insignificante. No lanzar trabajo masivo si progreso del entrenamiento no es medible, hay presión de RAM, o no se pueden respetar CPU/hilos/prioridad. Los sensores térmicos del sistema devolvieron `Status=Unknown`; el riesgo térmico no puede afirmarse como medido.
- Preflight sin consultar GPU: `models/yolo26n-pose.pt` existe; el manifiesto del dataset temporal completo existe. El kernel Python 3.12 de Conda (PID 30336) tuvo un delta observado de 9,75 CPU-s durante 10 s y RAM aproximada de 418→427 MiB; el `results.csv` y `weights/last.pt` del entrenamiento no se actualizaban desde 08:47:28 (≈25 min antes del chequeo a las 09:12). RAM total visible 15,3 GiB, libre 1,1 GiB. Las sondas térmicas Windows notifican `Unknown`. La RAM disponible indica presión previa al benchmark; no se cargó el peso ni se leyó ninguna imagen, y no se inicia inferencia/cache hasta que desaparezca la presión. No se puede afirmar impacto insignificante ni progreso reciente del entrenamiento con la evidencia actual. Ningún acceso a GPU.

### L40 — T14: integridad temporal y replay sintético
- RED observado en `tests.test_prediction_cache.PredictionCacheWriterTest.test_refuses_non_monotonic_frame_indexes_or_timestamps`: ambas variantes (índice descendente y timestamp descendente) fueron aceptadas; `ValueError` no se lanzó. Causa: el escritor persistía cualquier orden y emitía un ledger completo, aunque el evaluador solo comprueba timestamps durante replay.
- Corrección estructural en `src/entrega_v2/experimentacion/prediction_cache.py`: se validan tipos/monotonicidad estricta de índice y timestamp al leer ledger existente, al recibir el stream, y al continuar después del último registro persistido. No se impone intervalo nominal ni se altera cadencia; cualquier secuencia creciente con separaciones irregulares conserva sus timestamps.
- GREEN enfocado: `$env:PYTHONPATH='src'; $env:CUDA_VISIBLE_DEVICES=''; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; & 'C:\Users\mikel\anaconda3\envs\pia-gpu\python.exe' -B -m unittest tests.test_prediction_cache -v` — 5 tests OK; incluye reanudación tras interrupción y ausencia de duplicados.
- Replay end-to-end con fixtures exclusivamente sintéticos train: `$env:PYTHONPATH='src'; $env:CUDA_VISIBLE_DEVICES=''; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; & 'C:\Users\mikel\anaconda3\envs\pia-gpu\python.exe' -B -m unittest tests.test_temporal_prediction_input -v` — 4 tests OK. Prueba 8 FPS objetivo, timestamps irregulares observados, detección previa y pérdida puntual; los nueve registros conservan sus índices/timestamps exactos, los frames sin detección mantienen `detections=[]`, el replay produce TN=1 y no inventa eventos.
- Suite pertinente de infraestructura/modelo-reglas en CPU: `$env:PYTHONPATH='src'; $env:CUDA_VISIBLE_DEVICES=''; $env:OMP_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'; & 'C:\Users\mikel\anaconda3\envs\pia-gpu\python.exe' -B -m unittest tests.test_experimental_predictions tests.test_prediction_cache tests.test_temporal_prediction_input tests.test_rule_experiment_metrics tests.test_temporal_dataset tests.test_temporal_dataset_cli tests.test_shadow_rule_settings tests.test_pose tests.test_motor_sombra tests.test_evento_caida -v` — 58 tests OK. Hilos limitados a 1; sin inferencia ni acceso al dataset real.
- Risk: none. Se endurece la integridad interna del ledger y se conservan entradas válidas, esquema COCO-17 y comportamiento del motor. No se tocaron pesos, imágenes, datasets, umbrales, permanencia ni commits.
- No se realizó el benchmark CPU solicitado ni se inició la caché real: preflight encontró 1,1 GiB libres y sondas térmicas no informativas. Quedan pendientes al recuperar margen de memoria y evidencia reciente del proceso de entrenamiento: benchmark 1280/batch 1/2 hilos/IDLE sobre train, medición de impacto, y caché train reanudable si se confirma impacto insignificante. La comprobación de visor/BAT también sigue pendiente; no se hizo trabajo empírico de seguimiento/transiciones/caídas.

### L41 — T14: cambio a checkpoint especializado y puerta de recursos
- El usuario sustituyó la estrategia de Nano original por predicciones provisionales del checkpoint especializado y seleccionó `last.pt`, aclarando que ya dejó una copia en `models/last.pt`. SHA-256 calculado sin cargar el checkpoint: `2e66da9ba64157befc9dbd45b951c0518934cb6313cf640cf835c04599a32298`; coincide con el `last.pt` de la carpeta de entrenamiento. El `best.pt` de la corrida tiene SHA distinto (`98aebe2a92b3c349013693ae48b4525cd828baaa259216c7351fa741fcd6a605`), por lo que no se usará ni mezclará.
- T14 sí cubre selección de imágenes preparadas, inferencia por evento, caché JSONL reanudable, hash del peso en la identidad de caché, todas las detecciones/keypoints COCO-17, frames vacíos y timestamps/índices originales. El CLI actual procesa una imagen por llamada y no tiene argumento de batch; el adaptador `PoseAdapter` valida una sola imagen. Ultralytics documenta fuentes en lista/lotes, pero el batching requiere integración y prueba de correspondencia/paridad antes del benchmark completo.
- Dataset metadata de train exclusivamente: 670 eventos y 69.832 ledgers de frame; no se leyó contenido JPEG ni ningún otro split. El replay existente recorre un evento y reinicia el motor entre eventos, por lo que los resultados se pueden evaluar desde caché en CPU, condicionado a memoria suficiente.
- Preflight de solo lectura tras el aviso de parada: kernel Jupyter PID 30336 permanece abierto; RAM libre 2,26/15,31 GiB. La RTX 4060 informa 0% utilización, 41 °C y 3.598/8.188 MiB libres (4.359 MiB ya ocupados). El proceso Python continúa presente; no se puede afirmar que RAM/VRAM se hayan liberado. No se consultó el contenido de los checkpoints mediante carga, no se abrió imagen, no hubo inferencia ni cómputo GPU.
- Estado `partial`: antes de inferencia se requiere que el usuario cierre el kernel y confirme recursos liberados. Después, integrar/testear batching (mantener batch 1 como fallback), benchmark/paridad corto en train con la copia inmutable `models/last.pt`, luego continuar solo si métricas e integridad son aceptables; no modificar entrenamiento, checkpoints originales, manifests, dataset, permanencia ni hacer commit.

### L42 — T14: selección definitiva del checkpoint de benchmark
- El usuario corrigió la selección del checkpoint: «venga dale prueba ahora pero usa best en vez de last que tiene mas sentido te lo he copiado y pegado ya». Se usa `models/best.pt`, nunca se mueve ni sobrescribe el original en la carpeta de la corrida.
- SHA-256 de `models/best.pt` y `runs/pose_split_v4/n1280_split_v4_lr001_final/weights/best.pt` coincide: `98aebe2a92b3c349013693ae48b4525cd828baaa259216c7351fa741fcd6a605`; tamaño 22.844.152 bytes. El registro CSV tiene máximo de `metrics/mAP50-95(P)=0.77252` en epoch 22 y la última época completada es 23.
- Preflight de solo lectura: no se observan procesos Python/Jupyter de entrenamiento; RAM disponible 3,35/15,31 GiB; RTX 4060 a 0 %, 41 °C, VRAM libre 7.956/8.188 MiB. El usuario confirma que detuvo el entrenamiento y pide probar ahora. Esto satisface la puerta previa a inferencia para el benchmark breve.
- Sin cambios a pesos, datos, manifests, reglas de permanencia o commits. T14 sigue partial hasta añadir y verificar batching o fallback batch 1, realizar el benchmark train inicial y verificar la extracción completa.

### L43 — T14: batching sintético y benchmark inicial
- TDD: las pruebas iniciales fallaron como se esperaba porque no existía `detect_batch` ni la identidad incluía batch size. Se implementó `PoseAdapter.detect_batch`, el buffer acotado de `--batch-size` en `_predict_frames` y `InferenceSettings.batch_size` (por defecto 1). El batch 1 conserva la ruta de inferencia unitaria; el cache ID distingue batch sizes. Se documentó la opción en `docs/EXPERIMENTACION_TEMPORAL.md`.
- Pruebas sintéticas: orden frame/resultado, lote final parcial, múltiples detecciones, COCO-17 y frame vacío; 27 pruebas pertinentes OK. Suite: 238 tests OK. `scripts/cache_video_predictions.py --help` muestra la opción y el valor por defecto vía documentación.
- Benchmark real permitido en train únicamente, evento `gmdcsa24__Subject_1_ADL_01`, 12 frames, `models/best.pt` SHA esperado, imgsz 1280, RTX 4060. Batch 1: 0,446 s, 26,91 frames/s; batch 2: 0,227 s, 52,83 frames/s (1,96×). Igual recuento y orden de detecciones en todos los frames; diferencia máxima batch1/batch2: cajas 0,098 px, keypoint XY 0,157 px, confianza de detección 0,0000372, confianza de keypoint 0,000462. No hay igualdad bit a bit; se conservará cada resultado de la configuración batch 2 sin mezclarlo con otra caché. Pico Torch CUDA reportado en proceso 153 MiB; preflight tras benchmark: 0 MiB GPU usado, 7.956 MiB VRAM libre, 40 °C, 2,59 GiB RAM libre, 151,7 GiB disco libre.
- ID de caché nueva, no existente: `b2c1b714c9664fb466d63c0454589ae4d30a14e0470eca5e36310f883724eb96`, bound to best SHA, dataset temporal `d748a393d7a907b5baac66ce393dddb67e4e89211a539bbacff237bc647a69f4`, split train, batch 2. El filtro del dataset incluye 670 de los 674 eventos autorizados por allowlist; los excluidos siguen excluidos.
- Decisión: el benchmark mostró casi 2× de throughput sin diferencia en recuento/orden y variaciones subpíxel; el preflight no muestra uso de GPU ni entrenamiento y hay disco suficiente. Se continúa con la extracción train solicitada, estimada inicialmente en ~22 min al throughput medido (el coste real puede ser mayor por lectura y escritura). T14 queda parcial hasta completar y verificar cobertura/integridad de toda la caché. No se toca val/reservados, modelos originales, entrenamiento, dataset/manifiestos ni permanencia; no se hace commit.

### L44 — T14: extracción y calibración provisional verificadas
- La extracción de caché terminó con exit code 0 tras reanudar desde 64 ledgers completos después del límite de 120 s del primer proceso. Resultado: cache ID `b2c1b714c9664fb466d63c0454589ae4d30a14e0470eca5e36310f883724eb96`, 670 ledgers train completos, cero `.partial`, 100.855.131 bytes; la raíz contiene solo `train`.
- Verificación integral, sin abrir imágenes ni consultar otros splits: los 670 eventos coinciden exactamente con los train incluidos del manifiesto temporal; cada ledger está completo, tiene hash de fuente/settings/cache ID correctos y cada par índice/timestamp coincide, en orden, con el manifiesto extraído del evento. Total observado: 68.492 frames, 78.128 detecciones, 1.328.176 keypoints, y 10.251 frames con lista vacía. No hay duplicados ni errores de forma/campos finitos; cada detección contiene caja, confianza y 17 keypoints. Se corrige el inventario preliminar de 69.832: no coincide con los manifests de los 670 eventos train retenidos; el recuento de esos manifests y de la caché es 68.492. No se atribuye aquí la diferencia de 1.340 a una causa no verificada.
- Ejecutada la calibración local solo en `train` sobre las cuatro variantes ya configuradas, sin reentrenar ni modificar umbrales. Informe: `artifacts/rule_experiments/best-batch2-train-calibration.json`. 670 eventos, 652 puntuables y 18 mixed excluidos. Métricas por evento: baseline TP102/FP0/TN259/FN291, recall 0,260, F1 0,412; pose_eligibility TP104/FP0/TN259/FN289, recall 0,265, F1 0,419; temporal_association TP116/FP0/TN259/FN277, recall 0,295, F1 0,456; combined TP115/FP0/TN259/FN278, recall 0,293, F1 0,453. El script no elige ganador. Esto no es precisión de postura por frame ni resultado de campo.
- Suite final: `PYTHONPATH=src; python -B -m unittest discover -s tests -q` — 238 tests OK. Verificación de identidad final: `models/best.pt` SHA-256 `98aebe2a92b3c349013693ae48b4525cd828baaa259216c7351fa741fcd6a605`; solo se usó el split train. La calibración queda provisional; T14 permanece partial hasta la comparación autorizada posterior con el checkpoint definitivo. Risk: none (nuevo método y opción con batch 1 predeterminado; comportamiento previo de `detect` permanece igual).

### L45 — T14: auditoría de alineación y diagnóstico visual train
- Auditoría corregida de los 670 eventos `train`: el manifiesto de keypoints sirve como allowlist, mientras que etiqueta y división se validan contra `splits_v4.csv` (`label_norm`). Se compararon nombres de dataset sin distinguir mayúsculas. Los cuatro eventos autorizados pero excluidos de la extracción temporal siguen siendo la única diferencia de cobertura.
- En 68.492 frames, nombres de imagen, `source_frame_index`, `timestamp_ns` y `frame_index` de caché coinciden en orden; se recalcularon SHA-256 y tamaño de los 68.492 JPEG y todos coinciden con `image_sha256`/`image_bytes`. Los 670 ledgers corresponden uno a uno con los manifests temporales y sus identidades/hash de fuente/caché; 78.128 detecciones y 10.251 frames vacíos. Los primeros avisos de discrepancia procedían de suposiciones incorrectas del auditor sobre el campo de etiqueta, el casing del dataset, el índice ordinal y el sufijo temporal del nombre; no eran fallos del dataset.
- Se generaron y revisaron cuatro hojas de contacto fuera del repositorio con cinco instantes equiespaciados de cada uno de los 40 eventos diagnósticos (200 frames); se eliminaron al terminar. Es una inspección visual exploratoria, no reproducción continua ni validación de campo. En la selección hay 13 FN, 10 TP, 14 ADL sin aviso y 3 eventos mixed excluidos de métricas. De los 13 FN seleccionados, 7 tienen cero frames `LYING` y 6 llegan a `LYING` pero no se confirman. Las etiquetas diagnósticas más frecuentes por frame en esos FN son pose no fiable (544), sin detección (468), evidencia ambigua (423), múltiples detecciones (155) e insuficiente (147); se solapan y no establecen causalidad. En las imágenes se observan algunos sujetos pequeños, ocluidos o junto a varias personas; requiere revisión temporal de secuencias antes de atribuir una causa.
- La revisión histórica de cinco rutas no puede demostrar que solo cambiara `diagnostico_train.csv`: los manifiestos actuales no están bajo seguimiento Git, por lo que no hay diff/base verificable. Los manifiestos usados por el evaluador son distintos de la selección de 40 eventos del reproductor.
- Se reprodujo el fallo del reproductor: `/estado` incluía rutas `WindowsPath` en el evento actual sin serializarlas, mientras `/lista` ya omitía esos campos y convertía los restantes a texto. Se aplicó la misma representación en `Reproductor.estado`; RED observado antes de la corrección, endpoint `/lista`→40 eventos y `/estado`→JSON válido después, sin campos de rutas. Riesgo: ninguno (reparación del endpoint local; no altera el motor ni los datos).
- Verificación de código: `PYTHONPATH=src;scripts`, `CUDA_VISIBLE_DEVICES=''`, hilos OMP/MKL=1, `python -B -m unittest discover -s tests -q` — 241 tests OK; `git diff --check -- scripts/probar_web.py tests/test_probar_web.py` — sin errores (avisos LF/CRLF).
- RDD figura `on (decided by default)`. `gentle-ai review assess --cwd <repo> --agent opencode --json` devolvió `gentle-ai.review-assessment/v1`, `risk=high`, `review_due=true`, pero `changed_paths=0` y `changed_lines=0`: la evaluación quedó `unassessable` porque `git ls-files --others --exclude-standard` supera 8 MiB (110.223 entradas NUL-terminated). No se inicia review con evidencia inválida. El skill de reporte `_shared/provider-defect-report.md` no está instalado; no se presentó reporte, no se pidió consentimiento ni se ejecutó GitHub. Se conserva aquí la evidencia y queda bloqueada solo la revisión nativa de este candidato.
- Referencia cuantitativa ya reproducible en `train`: motor actual TP115/FP0/TN259/FN278; entre FN, 177 no alcanzan `LYING` y 101 llegan a `LYING` sin confirmación. FallVision: 14/162 caídas detectadas, recall 8,64%, y 159/159 ADL sin falso positivo. Sin ajuste nuevo ni acceso a splits reservados. T14 permanece partial hasta comparar con el checkpoint definitivo y completar una inspección temporal de las secuencias seleccionadas. No se hicieron commits; `best.pt`, datos originales, manifests ni permanencia fueron modificados.

### L46 — Solicitud aprobada de calibración provisional en train
Damos por cerrada la auditoría de integridad. No dediques más tiempo a revisar la infraestructura, las rutas históricas ni el bloqueo de Gentle AI.

Continúa directamente con la mejora y calibración provisional del motor de reglas utilizando la caché actual de los 670 eventos train.

Prioriza reducir los falsos negativos, mejorar la clasificación de postura tumbada, la continuidad temporal y la confirmación de caídas, manteniendo controlados los falsos positivos.

Realiza experimentos iterativos, compara cada mejora con el baseline y conserva únicamente los cambios que aporten resultados justificados.

No esperes al checkpoint definitivo para mejorar el motor. Cuando termine el entrenamiento, repetiremos la evaluación y recalibraremos si es necesario.

Mantén todas las restricciones anteriores y trabaja de forma autónoma.

Apruebo el diseño. Empieza directamente con los experimentos y trabaja de forma autónoma, sin solicitar aprobación para cada ajuste.

No impongas cero falsos positivos como requisito absoluto. Evalúa también configuraciones que recuperen muchas caídas a cambio de un pequeño incremento de falsas alarmas.

Prioriza:

- Mejorar la clasificación de LYING.
- Reducir los UNKNOWN innecesarios.
- Mejorar la continuidad temporal y el seguimiento.
- Evitar cancelaciones prematuras de posibles caídas.
- Mejorar la confirmación de eventos.

Evalúa cada modificación por separado y posteriormente combina las mejoras compatibles. Compara recall, precision, F1, falsos positivos, abstenciones y resultados por dataset sobre los 670 eventos train.

Busca el mejor equilibrio entre sensibilidad y falsas alarmas, sin sobreajustar a vídeos o datasets concretos.

No vuelvas a dedicar tiempo a la auditoría ni a la infraestructura. Mantén todas las restricciones anteriores y registra los experimentos en el logbook y Engram.
- Se inicia T18 sin nueva autorización por ajuste individual. El diseño mantiene fijos el conjunto de 670 eventos y la caché; el objetivo es medir sensibilidad frente a falsas alarmas, con resultados desglosados por dataset y abstenciones. Las etiquetas disponibles no supervisan postura por frame, así que los cambios en LYING/UNKNOWN se describirán como distribución de salidas, no como exactitud de postura.

### L47 — Baseline por dataset y primera ablación controlada
- Baseline operacional `combined` (elegibilidad + asociación activadas), repetido en la caché actual con el mismo checkpoint/hash: 670 eventos, 652 puntuables y 18 `mixed` excluidos; TP115/FP0/TN259/FN278, precision 1,000, recall 0,293 y F1 0,453. UNKNOWN raw 16.501; abstenciones 16.136; salidas raw LYING 9.762.
- Se añadió desglose reproducible `by_dataset` al replay e indicadores descriptivos `lying_frames`; RED→GREEN observado en `tests.test_temporal_prediction_input.ExtractedPredictionInputTest.test_synthetic_train_cache_replays_irregular_8fps_and_missing_detections`. No se cambió la lógica del motor en esta etapa.
- Ablación independiente `lying_trunk_min_deg=55°` frente al combined de 65°: TP135/FP0/TN259/FN258, precision 1,000, recall 0,344, F1 0,511; +20 TP, +5,09 puntos de recall y +0,059 F1; UNKNOWN raw 14.560 (−1.941), abstenciones sin cambio, LYING raw 11.738 (+1.976). Ganancias por eventos distribuidas en FallVision +6, LE2I +8 y MCFD +6; GMDCSA24 y EDF sin cambios. No aumentaron FP entre las 259 ADL puntuables. Es un aumento de salidas LYING, no una medición de exactitud postural.
- Otras ablaciones independientes: `lying_bbox_aspect_min=0.9` TP116/F1 0,456; umbral de confianza de keypoints 0,35 TP117/F1 0,459; confirmación 375 ms TP117/F1 0,459; todas con FP0. `max_gap_ns=500 ms` en tracker/detector y timeout 3 s no alteraron resultados. El cambio de confirmación recuperó dos eventos solo en FallVision; no se adopta aisladamente por indicio de concentración en un dataset.
- Configuraciones y salida completas: `configs/provisional_train_calibration.json`, `artifacts/rule_experiments/provisional-train-ablation-stage1-2026-12-11.json`; baseline con breakdown también en `artifacts/rule_experiments/provisional-train-per-dataset-2026-12-11.json`.
- Segunda ablación/combinación sigue ejecutándose en CPU sobre la misma caché (PowerShell job `sh_264be9e470015vAY5uWNRxjBF6`); incluye robustez del efecto de 55° (60°), combinaciones con confianza/confirmación y disparadores de movimiento para medir el posible tradeoff con falsos positivos. No se ha adoptado aún un cambio del motor.
- Risk: none (se añadió desglosado opcional de métricas del evaluador; test de replay sintético pasa; sin cambio en umbrales de producción ni permanencia).

### L48 — Segunda ablación y combinación provisional
- El barrido de 60° frente a 65° recuperó 8 eventos (TP123, F1 0,477), menos que 55° (TP135, F1 0,511); por tanto, el efecto a 55° no depende de una diferencia marginal de umbral.
- Desde el baseline combined, confianza de keypoints 0,35 sola recuperó 2 eventos (TP117); confirmación 375 ms sola recuperó 2 (TP117). El umbral de descenso 0,14 solo recuperó 4 (TP119), sin falsos positivos; rotación mínima 20° y huecos/timeout ampliados no mejoraron por sí solos.
- Combinaciones con LYING a 55°: +confianza 0,35 → TP137; +confirmación 375 ms → TP139; +ambos → TP141, precision 1,000, recall 0,359, F1 0,528, FP0/TN259/FN252. Frente al baseline combined: +26 TP, +6,62 puntos de recall, +0,075 F1; UNKNOWN raw 14.224 (−2.277), abstenciones 16.000 (−136) y LYING raw 11.816 (+2.054). Recuperaciones de TP por dataset: GMDCSA24 +1, FallVision +9, LE2I +9, MCFD +7; EDF sin cambio (solo 6 eventos) y URFall contiene solo mixed/ADL puntuables. Cero FP en este train no demuestra riesgo nulo en datos independientes.
- Resultado stage 2: `configs/provisional_train_calibration_stage2.json`, `artifacts/rule_experiments/provisional-train-ablation-stage2-2026-12-11.json`. La configuración combinada es candidata, no desplegada ni declarada final; siguiente paso: comprobar tradeoff con una relajación adicional acotada y, según resultados, confirmar el candidato y ejecutar regresiones.

### L49 — Barrido acotado del tradeoff de sensibilidad
- Configuración candidata `LYING 55° + confianza 0,35 + confirmación 375 ms`: TP141/FP0/TN259/FN252; recall 0,359, precision 1,000 y F1 0,528.
- Relajar el umbral geométrico de descenso de 0,18 a 0,10 con esa configuración recuperó 9 eventos adicionales sin FP observados: TP150/FP0/TN259/FN243; recall 0,382, precision 1,000, F1 0,552. Por dataset frente al combined inicial: GMDCSA24 +2, FallVision +12, LE2I +10, MCFD +11; EDF sin cambio y URFall solo mixed/ADL. UNKNOWN raw 14.224 y abstenciones 16.000.
- Confirmación 250 ms llegó a TP148/F1 0,547, sin FP. Umbral LYING 50° produjo TP151 y un FP (LE2I), TN258, precision 0,993, recall 0,384, F1 0,554. Frente al candidato 55°/descenso0,10: una caída adicional detectada por una falsa alarma adicional y solo +0,002 F1; esto se conserva como punto operativo de mayor sensibilidad, no como ganador automático. La aparición del FP en LE2I advierte contra seguir relajando LYING.
- Salida reproducible: `configs/provisional_train_calibration_stage3.json`, `artifacts/rule_experiments/provisional-train-ablation-stage3-2026-12-11.json`. El punto de partida preferido es 55°/confianza0,35/confirmación375ms/descenso0,10; antes de fijarlo falta probar de forma independiente la tolerancia a UNKNOWN durante un candidato y revalidar el motor.

### L50 — Ampliación de calibración y tolerancia UNKNOWN provisional
Continúa con la tolerancia de 250 ms como candidato provisional, manteniendo el comportamiento original configurable.

Sin embargo, no des por finalizada la calibración. El recall del 39,44 % sigue siendo insuficiente.

Experimenta también con la velocidad mínima de descenso del hombro, la compresión corporal y las condiciones internas de activación y cancelación de candidatos de caída.

Si los ajustes de umbrales presentan rendimientos decrecientes, analiza mejoras estructurales de la lógica temporal basadas en los falsos negativos restantes.

Mantén las restricciones anteriores, realiza comparaciones controladas y trabaja de forma autónoma sin solicitar aprobación para cada experimento.
- Resultado stage 4, misma caché train: candidato base TP150/FP0/TN259/FN243 (recall 0,382, F1 0,552); tolerancia UNKNOWN 125 ms TP153/FP0/TN259/FN240 (F1 0,56); 250 ms TP155/FP0/TN259/FN238 (F1 0,57). No aumentaron UNKNOWN ni abstenciones; esto mide eventos etiquetados, no precisión de postura. Se adopta 250 ms solo como candidato provisional, con valor por defecto 0 para preservar el comportamiento normal. Archivo: `configs/provisional_train_calibration_stage4.json`; resultado: `artifacts/rule_experiments/provisional-train-ablation-stage4-2026-12-11.json`.
- El motor combina actualmente descenso mínimo Y velocidad mínima de hombro, con rotación mínima O compresión mínima; la activación del candidato es cancelada inmediatamente por postura STANDING/SITTING, expiración del timeout, UNKNOWN no tolerado, cambio de sesión o hueco temporal superior al máximo. Aún no se ha aislado el efecto de cada condición ni se ha atribuido causalmente cada FN restante.
- Siguiente: completar ablaciones univariadas y combinadas para velocidad de hombro/compresión y políticas de activación/cancelación; instrumentar el replay por evento para separar «sin candidato», «candidato cancelado» y «confirmación no alcanzada»; solo entonces proponer cambios estructurales apoyados por esos casos. No se altera el default ni el comportamiento de permanencia.

### L51 — Stages 5–10: umbrales, tolerancias y modo de activación
- Stage 5 (misma caché train): sobre el candidato stage-4 (TP155/FP0/F1 0,5657), descenso 0,05 → TP163/FP0/F1 0,5863; guardas débiles (velocidad 0,05, rotación 10°, compresión 0,10) → TP173/FP3/F1 0,6081 con FP en LE2I (2) y URFall (1); velocidad de hombro 0,25/0,10/0,05 → TP160/FP2; compresión 0,20 → TP155/FP2 y 0,10 → TP145/FP1. Archivos: `configs/provisional_train_calibration_stage5.json`, `artifacts/rule_experiments/provisional-train-ablation-stage5-2026-12-11.json`.
- Stage 6 (tolerancia a recuperación transitoria `STANDING`/`SITTING` durante candidato): 125 ms → TP156/FP0/F1 0,5683; 250 y 375 ms → TP156/FP1/F1 0,5673. Ganancia mínima y FP desde 250 ms; no se adopta. Archivos: `..._stage6*.json`.
- Stage 7 (combinaciones): descenso 0,05 + recuperación 125 ms → TP165/FP0/F1 0,5914; descenso 0,025 → TP168/FP1/F1 0,5979; guardas débiles + recuperación → TP176/FP3/F1 0,6154. Los FP siguen concentrados en LE2I. Archivos: `..._stage7*.json`.
- Stage 8 (modo de activación): se añadió `motion_activation_mode` optativo. `paired_vertical` mantiene descenso Y velocidad; `single_vertical_cue` acepta descenso O velocidad, conservando rotación O compresión. Con descenso 0,10 → TP178/FP2/F1 0,6213; con 0,05 → TP180/FP2/F1 0,6261 (GMDCSA24 +3 TP, FallVision +10, MCFD +10 frente a `paired_vertical` 0,10; LE2I y EDF sin cambio de TP). Los dos FP son `le2i__Home_02_video_52/53` (`not_fallen`): postura tumbada persistente confirmada tras secuencia `STANDING`/`SITTING` y sin recuperación observada. Archivos: `..._stage8*.json`; el análisis de errores ya registra FN y FP por separado.
- Stage 9 (barrido de confirmación con el modo nuevo): 375 ms TP178/FP2/F1 0,6213; 500 ms F1 0,6092; 625 ms F1 0,5893; 750 ms F1 0,5714. 375 ms sigue siendo el mejor punto. Archivo: `..._stage9*.json`.
- Stage 10 (recuperación transitoria sobre el modo nuevo): 0 y 125 ms dan exactamente TP180/FP2/F1 0,6261; la tolerancia reduce cancelaciones por recuperación de 29 a 21 eventos sin convertirlas en TP. Se mantiene `0` por defecto; la opción queda configurable pero sin justificación para activarse. Archivo: `..._stage10*.json`.
- Análisis estructural de los 213 FN del candidato: 146 nunca alcanzan estado candidato; 67 sí lo alcanzan y se cancelan o no confirman (29 con cancelación por recuperación). Entre los 146 sin candidato, 88 jamás muestran un frame raw `LYING` (límite de pose/seguimiento, no de activación) y 58 sí lo muestran. De esos 58, solo 6 combinan una postura erguida previa en la traza compacta con una racha `LYING` ≥ 375 ms. Una activación basada solo en cambio de postura recuperaría como máximo esos 6 eventos con riesgo real de falsa alarma en ADL (sentarse→tumbarse); no se considera justificada con esta evidencia y se registra como limitación.
- Código (opt-in, defaults intactos): `ShadowRuleSettings`/`FallRuleSettings` y `FallDetector` aceptan `candidate_recovery_tolerance_ns=0` y `motion_activation_mode="paired_vertical"`; `motor_sombra` los propaga vía `asdict`. Pruebas nuevas: recuperación transitoria, activación por una sola señal vertical, parsing y rechazo de valores inválidos. Documentación: `docs/POSTURAS_Y_EVENTOS_REGLAS.md` y `docs/EXPERIMENTACION_TEMPORAL.md`.
- Verificación: RED→GREEN observado en las pruebas nuevas; suite completa `PYTHONPATH=src; python -B -m unittest discover -s tests -q` → 250 tests OK; `git diff --check` sin errores (avisos LF/CRLF). Control de no regresión: la configuración stage-4/stage-5 reevaluada con el código actual (stage 6 `candidate_baseline`) reproduce TP155/FP0/TN259/FN238, idéntico al resultado previo a los cambios.
- RDD sigue `on (decided by default)`. `gentle-ai review assess --json` vuelve a dar `risk=high`, `review_due=true` con `changed_paths=0` por `unassessable` (el listado de no seguidos supera 8 MiB: 110.253 entradas). No se inicia review, no se pide consentimiento y no se ejecuta GitHub; el skill de reporte no está instalado. Sin commits; no se tocaron pesos, datos, manifiestos ni permanencia.
- Risk: none por defecto (parámetros opt-in con valores por defecto que preservan el comportamiento y suite verde). Activar el modo `single_vertical_cue` en producción no está autorizado ni recomendado: introduce 2 FP en train y requiere recalibrar con el checkpoint definitivo.

### L52 — Stages 11–12: seguimiento multi-detección, activación recumbente y análisis de perspectiva
- Análisis de FallVision por tipo (candidato previo TP180/FP2): recall cama 0,017 (TP1/FN58 de 59), silla 0,377 (TP20/FN33 de 53), de pie 0,340 (TP17/FN33 de 50). Nomenclatura verificada contra el original: `Fall/{Bed,Chair,Stand}/Raw` → `f_raw_b/c/s_N`, `No Fall` → `nf_raw_*`. Por carpeta, `f_raw_b_2` y `f_raw_b_4` tenían recall 0,000.
- Causa dominante por evento FN en FallVision: cama 23/58 por `multiples_detecciones`, 17 por calidad de pose, 8 sin detección; silla 13/33 multi-detección y 13 calidad; de pie 21/33 multi-detección. Inspección visual de `B_N_184`: el sujeto está tumbado en la cama al inicio y cae al suelo; las detecciones extra son una pierna en el borde izquierdo y otra persona a la derecha. El fallo es de seguimiento, no de geometría. El tracker abortaba siempre con ≥2 candidatos en el arranque (nunca iniciaba historial).
- Techo geométrico si el seguimiento eligiera la detección de mayor área: cama 37/58 clasifican `LYING` alguna vez (35/58 con racha ≥3 frames = 375 ms); silla 27/33 (22/33); de pie 22/33 (13/33). Confirma que el cuello de botella es el seguimiento, no el clasificador.
- Dependencia de perspectiva: entre frames con sujeto dominante, tronco y aspecto válidos 1.524, ambos fallan 1.208, solo tronco falla 439; el aspecto bloquea solo el 4,8 % de los frames con tronco tumbado (77/1.601). El ángulo de tronco es el discriminador principal; el aspecto no es el limitante. Postura inicial (primer frame, mayor área): cama 33/59 `LYING`, silla 26/53 `SITTING`, de pie 39/50 `STANDING`; muchas caídas de cama empiezan ya tumbadas.
- Stage 11 (arranque de seguimiento): se añadió `bootstrap_selection_mode` optativo (`"abstain"` conserva la abstención; `"dominant"` elige el mayor si supera `bootstrap_dominance_ratio` veces al siguiente). Con `1.3`/`1.5` → TP183/FP3/F1 0,6321 (FallVision +1 TP); con `2.0` → TP180/FP3. Redujo `multiples_detecciones` en cama de 381 a 46 frames, pero emergió `pose_no_fiable` como siguiente cuello de botella. FP nuevo: `gmdcsa24__Subject_3_ADL_06`. Archivo: `configs/provisional_train_calibration_stage11.json`; resultado `..._stage11...json`.
- Stage 12 (activación recumbente): se añadió `recumbent_activation_enabled` (default `False`) y `recumbent_min_descent_ratio` (default `0.6`), con `MotionSample.torso_length_px` normalizando el descenso de cadera por longitud de torso. Justificación directa: umbral ≥0,4 separa 151/393 caídas de 4/259 no-caídas; ≥0,6 125/393 vs 3/259; ≥1,0 73/393 vs 2/259. Las 4 no-caídas que cruzan 0,4 son ADL que implican ir al suelo (`le2i__Home_02_video_59`, `gmdcsa24 ADL_06`, `urfall adl-34`, `urfall adl-40`). Resultados: solo recumbente 0,4 → TP198/FP3/F1 0,6667 (FallVision TP51); bootstrap + recumbente 0,4 → TP205/FP4/F1 0,6811 (FallVision TP56); 0,6 → TP202; 0,8 → TP200. FP nuevos: `gmdcsa24 ADL_06` (por bootstrap) y `urfall__adl-34` (por recumbente); se aceptan como tradeoff de sensibilidad, análogo a los 2 FP LE2I ya aceptados. Archivos: `configs/provisional_train_calibration_stage12.json`; resultados `..._stage12...json`.
- Desglose por dataset del mejor candidato provisional (bootstrap + recumbente 0,4): GMDCSA24 TP23/FP1/FN14, edf TP5/FN1, fallvision TP56/FP0/FN106, le2i TP41/FP2/FN27, mcfd TP80/FN40, urfall TP0/FP1/TN22. Global TP205/FP4/TN255/FN188, recall 0,5216, precision 0,9809, F1 0,6811. No se cambian defaults de producción ni la permanencia.
- Código (opt-in, defaults intactos): campos nuevos en `TrackingRuleSettings`/`FallRuleSettings` y `FallDetector`; `MotionSample` exige `torso_length_px`; `motor_sombra` lo calcula desde los lados visibles. Pruebas nuevas: bootstrap dominante (selección, abstención por candidatos comparables, margen configurable, rechazo de modo/ratio inválidos), activación recumbente (opt-in, descenso pequeño ignorado, confirmación tras `LYING` persistente) y parsing de los nuevos ajustes. Suite completa → 263 tests OK. Documentación actualizada en `docs/POSTURAS_Y_EVENTOS_REGLAS.md`.
- Limitación: la cama sigue siendo el punto más débil de FallVision pese al avance. Con el mejor candidato provisional, recall por tipo: cama TP7/FN52 de 59 (0,119; antes 0,017), silla TP31/FN22 de 53 (0,585; antes 0,377), de pie TP18/FN32 de 50 (0,360; antes 0,340). Todos los FP nuevos son ADL que llevan al suelo; el umbral 0,4 se eligió por separación en train y debe recalibrarse con el checkpoint definitivo. La activación recumbente no distingue por sí sola una caída de una bajada intencionada al suelo; depende de la persistencia `LYING` y del descenso normalizado.
- RDD sigue `on (decided by default)`; `review assess` continúa inassessable por el listado de no seguidos > 8 MiB. Sin commits; no se tocaron pesos, datos, manifiestos ni permanencia.
- Risk: item 6 (la lógica de activación y seguimiento cambia comportamiento cuando se activa; cubierto por pruebas unitarias nuevas y suite verde). Por defecto (`abstain`, `recumbent_activation_enabled=False`) el comportamiento previo se preserva y el baseline se reproduce exacto.

### L53 — Cambio de prioridad (recall), frontera de Pareto y evaluación del multi-sujeto
- Petición del usuario (verbatim, resumen): priorizar recall aunque suban los FP; no usar precisión ~100 % como criterio; explorar fiabilidad de pose, clasificación geométrica, seguimiento, activación, confirmación y cancelación; combinaciones de evidencias alternativas; frontera de Pareto por presupuesto de FP (5, 10, 15, 20, 25, 30); usar F2 y F3; objetivo aspiracional 85–90 % de recall con falsas alarmas razonables, sin forzar ni hacer excepciones por vídeo/dataset; misma caché train, CPU, sin nueva inferencia, sin tocar pesos/datasets/permanencia, sin commits.
- Diagnóstico read-only de los 188 FN (candidato base L52), replay exacto (0 confirmados entre los FN): por frame 49,8 % clasificados, 18,8 % sin YOLO, 17,3 % `unknown_geometry`, 9,4 % `unknown_missing_joints`, 2,2 % multi-detección. Por evento: 86/188 llegaron a candidato sin confirmarse, 102/188 nunca llegaron; 170/188 tuvieron algún frame clasificado y 175/188 tuvieron alguna detección de mayor área clasificable. La causa ya no es solo pose: el reset total del detector ante cualquier pérdida de pose descartaba candidatos ya iniciados.
- Cambio estructural 1 (opt-in): `pose_gap_tolerance_ns=0` por defecto. `FallDetector.observe_missing` mantiene candidato y onset a través de frames sin muestra de movimiento (sin detección, no elegible, sin rasgos) mientras la pérdida consecutiva no supere la tolerancia, sin inventar geometría ni contar tiempo tumbado. `motor_sombra._fall_without_sample` solo lo consulta cuando la tolerancia está activada. Cambio estructural 2 (opt-in): `require_posture_cue=True` por defecto; con `False` el movimiento vertical basta para activar. Tests nuevos: evento_caida (gap preserva candidato y confirma después, gap se corta al superar la ventana, gap desactivado por defecto, `require_posture_cue` False activa sin rotación / True bloquea), motor_sombra (tolerancia preserva candidato, default reinicia) y parsing (defaults, overrides, rechazo de valores inválidos). Suite completa → 274 tests OK.
- Frontera de Pareto (44 variantes en 2 rondas; métricas por evento). Mejor recall por presupuesto de FP: FP≤5 `trunk40` TP223/FP4 (R 0,567; F2 0,620; F3 0,592); FP≤10 `conf125` TP238/FP9 (R 0,606); FP≤15 y ≤20 `structA` TP245/FP14 (R 0,623); FP≤25 `structC` TP262/FP22 (R 0,667); FP≤30 `structB` TP278/FP30 (R 0,707; F2 0,739); FP≤40 `aggr_desc005` TP303/FP37 (R 0,771); FP≤50 `aggr_rec01` TP315/FP41 (R 0,802); FP≤60 `aggr2` TP324/FP52 (R 0,824; P 0,862; F2 0,832; F3 0,828).
- Con `aggr2`, FallVision por tipo: cama 38/59 (0,644; antes 0,119), silla 39/53 (0,736; antes 0,585), de pie 30/50 (0,600; antes 0,360). No se alcanzan el 85–90 % aspiracional solo con umbrales y combinaciones del motor actual; el techo observado es 82,4 % de recall con 52 FP.
- FN restantes de `aggr2` (69): 27 sin frame `LYING` (muchos con candidato activo: el evento nunca llega a postura tumbada clasificada), 29 con algún `LYING` pero sin candidato, 13 con candidato pero sin confirmación. La razón de seguimiento dominante en los FN de FallVision sigue siendo `multiples_detecciones` con 2–6 detecciones por frame.
- Evaluación solicitada del seguimiento por persona (simulación de estimación superior: asociación greedy por IoU, un motor completo por track, misma configuración). Resultados multi-track vs single-track: `structB` TP292/FP43 (R 0,743 vs 0,707); `aggr_rec01` TP335/FP61 (R 0,852 vs 0,802); `aggr2` TP346/FP76 (R 0,880 vs 0,824). El seguimiento independiente por persona aporta +14 a +22 TP de forma consistente y alcanza el rango aspiracional 85–90 %, a cambio de +13 a +24 FP porque cada track adicional es otra oportunidad de falsa alarma. Es la dirección estructural que más rinde, pero requiere control de FP por track (persistencia mínima del track u hombro/tronco propios) antes de ser producción; no se implementó por ser un cambio arquitectónico mayor y no autorizado explícitamente.
- Archivos: `configs/provisional_train_calibration_stage13_frontier.json` (29 variantes), `..._stage13b_frontier.json` (15 variantes), `..._stage13_timing.json`; resultados `artifacts/rule_experiments/provisional-train-frontier-stage13-2026-12-11.json`, `...-stage13b...`, `...-aggressive-fn-floor...`, `...-aggr2-fn-causes...`, `...-multitrack-simulation...`.
- Limitación: todo es calibración provisional en train; el objetivo 85–90 % se alcanza solo con la estimación multi-track, no con el motor single-person actual. Los umbrales agresivos de `aggr2` maximizan recall con 52 FP (12,5 % de precisión perdida sobre los eventos positivos) y deben recalibrarse con el checkpoint definitivo. La simulación multi-track no es el algoritmo real (posibles intercambios de identidad) y sobreestima el techo; su implementación real exige control de FP y pruebas. La cama de FallVision sigue siendo el tipo más débil.
- RDD sigue `on (decided by default)`; `review assess` continúa inassessable por el listado de no seguidos > 8 MiB. Sin commits; no se tocaron pesos, datos, manifiestos ni permanencia.
- Risk: item 6 (nuevos caminos opt-in en la lógica temporal del detector; cubiertos por pruebas unitarias nuevas y suite verde). Con los defaults (`pose_gap_tolerance_ns=0`, `require_posture_cue=True`) el comportamiento previo se reproduce exacto: la variante `base` de la frontera repite TP205/FP4/FN188 de L52.

### L54 — Evaluación multi-track real e integración de los visores
- La implementación real y la configuración compartida se completan sin alterar permanencia ni el modo single-track por defecto. `scripts/motor_prueba.py` carga `configs/visor_prueba.json` para el reproductor web y la cámara; los visores presentan estado por track. La interfaz incluye tarjetas con ID, postura instantánea/estabilizada, estado de caída, motivo, hits y continuidad. Se conservaron los 40 vídeos, el replay cacheado y la selección de pesos para inferencia.
- La prueba de vencimiento de identidad encontró un error: el tracker expulsaba un track expirado después de calcular asociaciones; al reaparecer sin un frame vacío intermedio podía recuperar el ID. Se movió la expiración al inicio de la actualización, antes de asociar. RED observado (mismo ID tras el hueco largo); GREEN tras el cambio. El test de ausencia breve sigue conservando identidad.
- Se repitieron las 12 variantes usando únicamente las predicciones cacheadas en CPU: 670 eventos `train`, 68.492 frames; 18 eventos `mixed` excluidos y 652 puntuados. Selección `aggr2`, multi-track, `min_hits=2`: TP352/FP60/FN41/TN199; precisión 0,8544, recall 0,8957, F1 0,8745, F2 0,8871. Single-track `aggr2`: TP324/FP52/FN69/TN207; precisión 0,8617, recall 0,8244, F1 0,8427, F2 0,8316. Frente a la simulación multi-track (TP346/FP76), replay real: +6 TP, −16 FP. El desglose completo y las variantes están guardados en `artifacts/rule_experiments/provisional-train-multitrack-real-2026-12-11.json` y `configs/provisional_train_multitrack_real_2026-12-11.json`.
- Verificación final: `PYTHONPATH=src; CUDA_VISIBLE_DEVICES=''; OMP_NUM_THREADS=1; MKL_NUM_THREADS=1; python -B -m unittest discover -s tests -q` → 281 tests OK; `probar_camara.py --help` y `probar_web.py --help` → exit 0; `node --check` del JavaScript inline → OK; `git diff --check` → sin errores (solo avisos de conversión LF/CRLF). No se hizo una verificación visual con navegador real. No se ejecutó inferencia YOLO, cámara, ni evaluación fuera de `train`; no se modificaron pesos, conjuntos o cachés ni se hicieron commits.
- RDD figura `on (decided by default)`. La evaluación final `gentle-ai review assess --cwd ... --agent opencode --json` devolvió `risk=high`, `review_due=true`, `changed_paths=0`, motivo `unassessable`: el listado de no seguidos supera el límite determinista (110.275 entradas, 8 MiB). El STATUS v2 selectorless terminó con `invalid_request`/`mutation_outcome=not_started` por la misma causa. El skill de reporte de defectos del proveedor no está instalado; no se presentó consentimiento, no se inició review ni se ejecutó GitHub. Se conserva la evidencia literal en la transcripción del turno.
- Limitaciones: evaluación provisional de train, no resultados de campo; asociación geométrica greedy sin reidentificación visual, vulnerable a cruces y oclusiones largas. URFall aporta 11 FP; el riesgo de falsas alarmas requiere validación independiente. La comparación single-track/multi-track se midió en el mismo replay cacheado, no como evaluación independiente sobre personas o escenas nuevas.
- Risk: none (los nuevos caminos son opt-in y las invariantes de identidad, huecos, caducidad y aislamiento de estado están cubiertas por tests deterministas y la suite completa).

### L55 — Ritmo de reproducción 1x del visor web (sin tocar el motor)
- Causa raíz medida antes de modificar nada, reproduciendo con CPU y caché train el mismo camino del stream (`frame_jpeg` + `intervalo_stream`): en `gmdcsa24__Subject_1_ADL_01` (66 frames de caché, cobertura 8,144 s, dt medio 125,29 ms) el bucle dormía siempre `1/_fps_video` (125 ms) **después** de procesar cada fotograma (~11 ms), así que el periodo real era 136,3 ms → 7,335 fps efectivos (0,917x de la fuente; 0,248x de los 29,612 fps del vídeo original, esperado porque la caché observa a 8 FPS). En inferencia real el mismo diseño sumaba el coste de YOLO al sleep fijo de 40 ms, con ralentización proporcionalmente mayor. Además `_fps_video` cacheado estaba fijado a 8,0 en vez de derivarse de los timestamps reales.
- Corrección (solo cadencia de visualización, en `scripts/probar_web.py`): nueva clase `RitmoReproduccion` — se programa el instante objetivo del siguiente fotograma con el delta de la fuente y solo se espera lo que falte; el tiempo ya consumido por el procesado se descuenta y, si el procesado llegó tarde, la deuda se descarta (sin ráfagas de recuperación). En caché el delta es el real entre `timestamp_ns` consecutivos; en vídeo, `1/fps` del contenedor; la cámara conserva su reloj real (espera 10 ms). El ritmo se reinicia al cambiar de vídeo/evento y en cada vuelta del bucle. `intervalo_stream()` devuelve la espera restante. No se descartan observaciones: el motor recibe exactamente los mismos fotogramas con los mismos timestamps de antes; no se tocaron reglas, umbrales, seguimiento, permanencia ni configuración.
- Medición posterior (mismo procedimiento, CPU, tres primeros eventos de diagnóstico): ADL_01 reprodujo 66 frames en 8,070 s (8,178 fps, 0,991x de la cobertura de 8,144 s; −0,203 s frente a los 8,274 s del vídeo original, diferencia explicada por la primera/última observación de la caché); ADL_04 5,768 s vs cobertura 5,776 s (0,999x vs vídeo 5,809 s); Fall_03 5,883 s vs 5,888 s (0,999x vs vídeo 5,922 s). Si el procesado es más lento que la fuente (inferencia CPU), no se duerme y la reproducción sigue el ritmo del hardware sin saltar frames.
- Verificación en navegador real (Chrome con perfil temporal aislado, servidor cacheado CPU en 127.0.0.1:8765): la página cargó con esqueletos/cajas, lista de 40 vídeos, tarjeta «ID 1 · Tumbada → Tumbada · 62 detecciones · continuo», detector «Sin candidato» y seguimiento continuo; por CDP se midió el avance reanudado: **+48 fotogramas en 6,0 s = 8,000 fps** (contador de fotogramas vía `/estado`, atravesando el reinicio del bucle del evento). Durante la comprobación el stream quedó inicialmente en pausa (`pausado=true`, se repite el último JPEG cada 150 ms sin avanzar el motor); tras despausar con `POST /pausa` avanzó a 1x: era el estado de pausa del visor, no un defecto del ritmo. Capturas en el temporal del sistema (`visor_web_1.png`, `visor_web_2.png`).
- Verificación: tests deterministas nuevos con reloj falso (`RitmoReproduccionTest`: espera residual, sin deuda acumulada si el procesado es lento, reinicio de vuelta; `test_cache_pacing_uses_timestamp_delta_not_fixed_fps` con caché sintética: primer delta 125 ms, último frame sin espera) → `tests.test_probar_web` 9 tests OK; suite completa 285 tests OK; `git diff --check` de los archivos de la tarea OK (solo avisos LF/CRLF). No se ejecutó inferencia real (restricción CPU/cacheado): en inferencia se garantiza la ausencia de esperas añadidas, pero el 1x dependerá de la cadencia de YOLO en el dispositivo elegido. No se tocaron pesos, datasets, cachés ni manifiestos; sin commits.
- Risk: none (cambio limitado a la cadencia de visualización del visor; motor, timestamps entregados y comportamiento de detección intactos, cubiertos por tests deterministas y suite completa).
