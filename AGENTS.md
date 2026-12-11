# AGENTS.md — Detector de caídas

Instrucciones para trabajar en este proyecto. Antes de proponer o realizar cambios,
comprueba el código, la documentación y las pruebas actuales. No inventes rutas,
cifras ni capacidades.

## 1. Objetivo del proyecto

El objetivo del proyecto es detectar caídas mediante visión por computador.
La cadena de decisión combina:

1. **Pose:** el modelo estima una caja y 17 keypoints por persona.
2. **Reglas temporales:** medidas de postura y su persistencia determinan el
   estado observado y cuándo generar un aviso.

El modelo de pose describe el cuerpo; no determina por sí solo que haya ocurrido
una caída. Distingue entre detección por fotograma y resultado por evento. No
presentes resultados de pruebas como resultados de campo.

Describe siempre la capacidad implementada, no solo el objetivo final: si una
versión detecta permanencia en el suelo pero aún no determina una caída, dilo
explícitamente.

## 2. Criterios de trabajo

- Comprueba el comportamiento existente antes de diagnosticar o cambiarlo.
- Mide antes de afirmar mejoras. Cita el fichero, el conjunto de datos y el split
  usados; si no se midió, indícalo.
- Cambia una cosa cada vez y verifica el efecto correspondiente.
- No confundas una mejora por fotograma con una mejora por evento.
- Prioriza la solución más sencilla que cumpla el objetivo y encaje con el código
  existente.

## 3. Código y comentarios

- Escribe código que una persona pueda leer y entender sin depender de una
  explicación del autor.
- Usa nombres descriptivos y un flujo explícito. Evita abreviaturas, compactación
  y abstracciones innecesarias.
- Mantén el estilo y las convenciones del proyecto.
- Escribe comentarios fáciles de entender y solo cuando expliquen una decisión,
  una limitación o un caso no obvio. No repitas en comentarios lo que el código
  ya dice.
- No hagas refactors ni limpiezas ajenos al cambio solicitado.

## 4. Datos y experimentos

- Trata `frozen/` como datos de solo lectura. No modifiques sus imágenes,
  manifiestos ni particiones.
- No uses `test`, `holdout` ni `test_real` para elegir modelos, ajustar parámetros
  o tomar decisiones de entrenamiento. Usa únicamente los splits autorizados
  para ese fin; reserva los de evaluación final para medir, no para ajustar.
- No entrenes modelos ni ejecutes notebooks de entrenamiento sin autorización
  explícita del usuario. Estos procesos pueden tardar horas y generar o modificar
  datos, pesos y resultados.
- No extraigas fotogramas ni uses `ffmpeg` sin autorización explícita.
- Conserva las salidas existentes. No borres ni sobrescribas datos, pesos o
  resultados para resolver un conflicto sin autorización.

## 5. Exploración y fuentes

- Cuando la pregunta sea sobre cómo funciona el código o dónde se encuentra algo,
  usa **CodeGraph primero**. Si no basta, consulta los ficheros, pruebas y
  documentación pertinentes.
- Para dudas sobre APIs, versiones, opciones o comportamiento de bibliotecas,
  consulta **Context7**. Si la documentación y el entorno instalado discrepan,
  verifica el entorno y explica la discrepancia.
- Usa **TinyFish** para dudas que necesiten información externa actualizada o
  cuando no esté claro qué fuente consultar. Prefiere documentación oficial y
  distingue los hechos verificados de las hipótesis.
- No uses investigación externa cuando la respuesta pueda obtenerse de forma
  fiable en el propio proyecto.

## 6. Skills disponibles

Usa las skills pertinentes a la tarea; no es necesario invocarlas todas.

| Skill | Cuándo usarla |
|---|---|
| `computer-vision-scientist` | Decisiones de visión, diseño de evaluación, métricas, leakage o interpretación de resultados. |
| `yolo-models` | Elegir o comparar modelos YOLO. |
| `yolo-datasets` | Formatos de datos, etiquetas, particiones o errores de carga del dataset. |
| `yolo-inference` | Predicción, vídeo, cámara o despliegue de inferencia. |
| `yolo-training` | Entrenamiento autorizado y sus parámetros. |
| `yolo-tuning` | Comparación sistemática y ajuste de hiperparámetros autorizados. |
| `test-driven-development` | Cambios de lógica o comportamiento cuando hay una prueba reproducible. |
| `systematic-debugging` | Fallos, errores inesperados o resultados que no coinciden con lo esperado. |
| `code-review-and-quality` | Revisión de cambios y evaluación de su calidad. |
| `code-simplification` | Simplificación de código sin cambiar su comportamiento. |
| `verification-before-completion` | Antes de afirmar que un cambio está completo o verificado. |
| `git-workflow-and-versioning` | Cambios de ramas, commits u otras operaciones Git. |

## 7. Cambios y verificación

- No cambies el comportamiento por defecto ni amplíes el alcance sin autorización.
- Antes de editar, comprueba los ficheros y convenciones existentes; incluye pruebas
  para el comportamiento cambiado cuando haya un runner adecuado.
- Ejecuta las comprobaciones pertinentes y comunica exactamente qué se ejecutó y
  qué resultado se observó. No afirmes que una comprobación pasó si no se ejecutó.
- No entrenes ni ejecutes evaluaciones costosas como sustituto de pruebas de
  código.
- No hagas commits salvo petición explícita del usuario.
- Antes de cualquier operación Git, comprueba que la raíz detectada por
  `git rev-parse --show-toplevel` corresponde al repositorio del proyecto. Si no
  coincide, no añadas ni confirmes archivos y comunica el problema.

## 8. Rutas y documentación

- Comprueba que una ruta existe antes de citarla o usarla como instrucción.
- Para entender el comportamiento actual, prefiere el código, las pruebas y la
  documentación presentes en el repositorio. No des por existentes contratos,
  planes o directorios que no estén aquí.
- Mantén la documentación y los mensajes coherentes con el idioma y las
  convenciones ya usados en el contexto correspondiente.
