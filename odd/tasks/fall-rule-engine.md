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

## Tasks
- T0 — S1,S4,S5,S6 — Inline — done — commit: pending
- T1 — Geometría COCO-17 por lado — S2,S4 — Inline — done — commit: pending
- T2 — Clasificación estática de postura — S2,S3,S4 — Inline — done — commit: pending
- T3 — Asociación y estabilización causal — S2,S3,S4,S5 — Inline — done — commit: pending
- T4 — Máquina temporal de caída — S3,S4,S5 — Inline — done — commit: pending
- T5 — Integración shadow y discontinuidades — S2,S3,S5 — Inline — done — commit: pending
- T6 — Evaluación y ablaciones sintéticas — S4,S5,S6 — Inline — done — commit: pending
- T7 — Rendimiento y protocolo real — S1,S4,S5,S6 — Inline — done — commit: pending
- T8 — Robustez bilateral y tolerancia temporal raw-only — S7 — Inline — pending — commit: pending
- T9 — Activación optativa del motor en `camera` — S8 — Inline — pending — commit: pending
- T10 — Comparación sintética antes/después y diagnóstico en clips — S6,S7 — Inline — pending — commit: pending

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
