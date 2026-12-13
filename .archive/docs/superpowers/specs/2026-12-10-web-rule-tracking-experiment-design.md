# Diseño: continuidad del motor de reglas y evaluación train/val

## Estado

Diseño aprobado por el usuario el 10-12-2026; alternativa C autorizada para implementación y evaluación experimental autónoma. La inferencia/calibración masiva con YOLO26s queda expresamente aplazada hasta disponer del `best.pt` YOLO26n-pose especializado.

## Problema observado

Se reprodujeron los 98 fotogramas de `assets/videos/gmdsca24_s3_adl_19.mp4` en memoria, usando el peso local `models/pesos/yolo26s-pose.pt`, `conf=0.25`, `imgsz=1280`, CUDA y `kconf=0.5`. No se escribieron fotogramas.

- En 51/98 fotogramas el detector devuelve dos cajas; 45 tienen una y 2 no tienen ninguna.
- En el fotograma 86 (5,716 s), la persona principal tiene confianza de caja 0,873 y se clasifica individualmente como `STANDING`; sus ocho keypoints de hombros, caderas, rodillas y tobillos están entre 0,96 y 1,00.
- Ese mismo fotograma contiene otra caja estrecha junto al borde izquierdo (`x=0,2..37,6`), con confianza 0,294 y keypoints mayoritariamente por debajo de 0,40.
- `ShadowRuleEngine` recibe la lista completa de detecciones (`scripts/probar_web.py:464-468`). `SinglePersonTracker.update` reinicia y devuelve `multiples_detecciones` cuando la longitud no es exactamente uno (`src/entrega_v2/reglas/seguimiento_postura.py:103-110`). Por ello, el motor no publica el `STANDING` de la detección principal y la continuidad se pierde.
- En el fotograma 85 (5,649 s), cuando solo aparece una caja, la persona principal también es `STANDING`, pero la salida estabilizada aún espera los 300 ms de confirmación. La detección doble del fotograma siguiente vuelve a interrumpir la acumulación.
- Durante la inclinación intensa, hay ejemplos con tronco de 73–87°, cadera de 60–74°, rodilla de 158–164° y caja más alta que ancha. No satisfacen la regla actual de `LYING` (tronco ≥65° y caja apaisada), ni las reglas de `STANDING` o `SITTING`. El clasificador no representa explícitamente «de pie inclinado»; no debe relajarse el umbral hasta poder separar esa postura de una transición hacia una caída.

El BAT presente en este repositorio cambia al directorio raíz del paquete, prefiere `C:\Users\mikel\anaconda3\envs\pia-gpu\python.exe` y ejecuta `scripts\probar_web.py` desde allí (`lanzadores/probar_web.bat:5,31-35`). El visor de esa raíz instancia el motor en cada fuente (`scripts/probar_web.py:303`) y lo actualiza con las mismas detecciones del pipeline. No había ningún servidor escuchando en el puerto 8765 durante la inspección; por ello se puede verificar la ruta del BAT actual, pero no identificar retrospectivamente un proceso ya cerrado a partir de la captura.

## Decisión de diseño

Separar tres preguntas que actualmente se mezclan:

1. **¿Hay una pose suficientemente observable para asociarla?** Evaluarla con confianza/cobertura de keypoints y geometría de caja, sin exigir que la postura ya sea clasificable.
2. **¿Qué detección pertenece al objetivo seguido?** Si existe objetivo previo, asociar por continuidad espacial y aceptar solo una coincidencia clara. Al iniciar, elegir solo si existe un candidato observable único; si hay varios candidatos plausibles, abstenerse.
3. **¿Qué postura se puede afirmar?** Aplicar el clasificador actual a la pose asociada. `UNKNOWN` sigue siendo una salida válida y no se sustituye por la postura retenida. La estabilización conserva sus límites temporales; las interrupciones reales y ambigüedades de identidad no deben fabricar continuidad.

No se elegirá simplemente la caja de mayor confianza: puede corresponder a otra persona. Una detección secundaria no clasificable podrá dejar de invalidar la pose principal solo cuando su asociación/calidad la descarte como candidata al mismo objetivo. Si dos personas son plausibles, el motor conserva el comportamiento seguro de abstención.

No se ajustarán todavía los límites geométricos de postura. Los manifiestos disponibles etiquetan clips como `fall`, `not_fallen` o `mixed`, y los CSV contienen keypoints predichos por `yolo26l-pose.pt`; no hay verdad terreno de posturas por fotograma. Por tanto, esos datos no permiten medir exactitud supervisada de `STANDING`, `SITTING`, `LYING` o `UNKNOWN`.

## Alternativas consideradas

### A. Subir el umbral global de confianza de detección

Es sencillo, pero puede descartar personas reales con baja confianza y no aprovecha continuidad ni calidad específica de keypoints. No separa una detección secundaria de un segundo objetivo real. No recomendado.

### B. Elegir siempre la detección con más confianza

Probablemente eliminaría la caja parcial del borde en el clip mostrado, pero puede cambiar de persona cuando la puntuación fluctúa y ocultar una segunda persona plausible. No recomendado como regla general.

### C. Asociación temporal con elegibilidad de pose y abstención segura

Utiliza continuidad del objetivo y evidencia de pose observable; descarta candidatos que no reúnen evidencia suficiente, mantiene el objetivo solo cuando la asociación es única y se abstiene ante ambigüedad real. Permite conservar el clasificador geométrico como está hasta disponer de referencias posturales. **Recomendado.**

## Protocolo experimental

- **Datos y cadencia (medición completada):** solo se han inspeccionado metadatos/archivos de imagen train/val. Hay 674/135 secuencias reales; todos sus directorios contienen exactamente `n_frames` imágenes con índices contiguos. El split de keypoints incluye 633/120 secuencias a `fps_muestreo=2.0` y 41/15 a `30.0`; suma 23.758/7.826 frames. Los intervalos correspondientes son 500 ms y ≈33,333 ms. El valor productivo de 350 ms no se cambia: las secuencias a 2 FPS no sirven para evaluar continuidad temporal de producción. No interpolar ni alterar timestamps.
- **Predicciones comparables y reutilizables:** los CSV existentes son pseudoetiquetas de YOLO26l, no detecciones completas del modelo del visor. Cuando esté disponible el `best.pt` especializado, se inferirán los vídeos originales autorizados a frecuencia objetivo de 8 FPS seleccionando frames existentes y preservando sus timestamps originales. No se generarán ni almacenarán imágenes. Cachear cada frame muestreado incluso si no contiene detecciones; incluir todas las cajas, keypoints y confianzas y metadatos de evento, sujeto, grupo, split, modelo/configuración y timestamp. Identificar caché con hashes SHA-256 de pesos, configuración y manifiestos permitidos más versión del esquema y entorno. Cada ablación reutilizará idénticas predicciones.
- **Parámetros centralizados:** separar configuración de inferencia (peso, `imgsz`, umbral de detección, dispositivo) de configuración de reglas (confianza de keypoints, asociación, `max_gap_ns`, histéresis y detector). No fijar valores de YOLO26s en el motor ni sustituir/editar el peso actual; proporcionar el peso futuro mediante configuración/CLI.
- **Separación:** calibrar parámetros/candidatos solo en `train`; congelar la elección antes de procesar `val` como comparación final. `mixed` se informa aparte y no se fuerza dentro de una clase binaria.
- **Controles/ablaciones controladas:** mantener configuración de producción del motor como baseline; añadir únicamente elegibilidad/calidad de pose; añadir únicamente asociación temporal; combinación de ambas y combinación comparada con el control que descarta secundarias no elegibles. Todas usan el mismo `best.pt`, inferencia a 8 FPS, predicciones cacheadas, timestamps y configuración de reglas salvo el factor del brazo. Calibrar solo en train; congelar antes de medir val. Incorporar inclinación/encorvamiento solo como investigación posterior, sin forzar una clase ni debilitar la detección de caídas.
- **Métricas observables:** detecciones y poses asociables; razón de `UNKNOWN` raw/estabilizado (solo cobertura, no exactitud); continuidad/reinicios y causa; número de clips `fall` con evento confirmado; falsos eventos por clip `not_fallen`; y latencia adicional de reglas. Reportar cada resultado por split y por conjunto/dataset cuando el manifiesto lo permita.
- **Límite de interpretación:** las etiquetas son por clip, no por fotograma ni por instante de evento. La presencia de un evento puede medirse como detección positiva del clip, no como precisión/recall temporal de eventos ni exactitud de posturas. Los clips no son prueba de campo independiente.
- **Criterio para conservar una variante:** no aumentar los falsos eventos en clips `not_fallen` de validación respecto al baseline y no reducir la cantidad de clips `fall` con evento; además, la prueba sintética debe demostrar abstención ante dos objetivos plausibles y continuidad ante una secundaria no elegible. Si no se cumplen, se conserva el baseline y se informan las causas; no se ajusta repetidamente contra val.

## Verificación y límites

- Antes de modificar el tracker, añadir pruebas públicas/regresión para la caja secundaria débil, dos objetivos plausibles, pérdida de detección, salto temporal, estabilidad y reinicio de sesión. Observar RED y luego GREEN.
- Probar en cadencias irregulares reales, incluidos huecos >350 ms; no interpolar. El algoritmo nunca infiere muestras ausentes.
- Antes de procesar masivamente: comprobar disponibilidad/cobertura de vídeos originales train/val, estimar cantidad de frames a 8 FPS, tamaño de caché y coste computacional. La inferencia masiva y calibración quedan aplazadas mientras se entrena YOLO26n-pose.
- Ejecutar la suite completa con el entorno local `pia-gpu`; medir el microcoste del nuevo paso de asociación.
- Confirmar que `FloorTimer`, avisos y estado persistido de permanencia no cambian.
- No afirmar mejora de exactitud postural sin referencias humanas por fotograma. Si val muestra una variación no concluyente, mantener umbrales geométricos y pedir anotaciones de postura antes de optimizarlos.
- No realizar commits: las instrucciones del proyecto requieren petición explícita para ello.

## Acceso a los vídeos originales

El usuario indicó que los originales están bajo `C:\Users\mikel\Documents\pose-fall-monitor\data` y pidió solicitar acceso si fuese necesario. No se ha inspeccionado esa ubicación externa desde este workspace. La cobertura real, el mapa de eventos y el almacenamiento no pueden cerrarse sin autorización explícita para leer solo los vídeos train/val vinculados al manifiesto.
