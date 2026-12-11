# Problemas del visor web cacheado: causas y correcciones

Investigación sobre la caché `train` existente (CPU, sin inferencias nuevas) tras las pruebas
visuales del reproductor cacheado. No se han modificado las reglas, los umbrales, el seguimiento
multi-track ni la lógica interna de permanencia; la configuración que produce
TP 352 / FP 60 / FN 41 / TN 199 (recall 89,57 %) permanece intacta.

| # | Problema | Causa | Estado |
|---|---|---|---|
| 1 | Contador de permanencia en `IDLE` con 0,0 s pese a `CONFIRMED` | El modo cacheado nunca alimentaba la permanencia (temporizador simulado a cero) y, además, el evaluador geométrico de persona única recibe `multiples_detecciones` en 37/41 fotogramas de `Fall_07` | Corregido en dos pasos: cableado real y, tras autorización expresa, permanencia independiente por track (§1.2) |
| 2 | Silla detectada como persona (ID 2, `STANDING`, `CANDIDATE`) | Falso positivo de YOLO en la caché, con keypoints anatómicamente incoherentes sobre la silla | Diagnosticado; sin cambios de umbrales por instrucción expresa |
| 3 | Panel que tapa el vídeo en resoluciones pequeñas | Panel y fuentes de tamaño fijo (560×118 px) para cualquier resolución | Corregido: dibujo proporcional |
| 4 | `fall_no_detectada` en la lista lateral de un evento confirmado | Era el `diag:` histórico del manifiesto, mostrado sin etiquetar | Corregido en la representación; manifiesto intacto |

## 1. Contador de permanencia

### 1.1 Causa de integración (corregida)

En modo cacheado, `Reproductor._frame_jpeg_cacheado` no usaba ningún `FloorTimer`: construía un
`TimerUpdate` ficticio (`IDLE`, `credited_ns=0`) y una observación neutra derivada de la postura
estabilizada del motor sombra (`LYING → FLOOR`). Por eso la interfaz mostraba a la vez
`SUELO DETECTADO 0.0 / 3 s` (de la postura sombra) y un contador a cero permanente: eran dos
mecanismos mezclados sin conectarse.

Corrección (solo integración, sin tocar la lógica de permanencia): el modo cacheado ahora
instancia el mismo `GeometryEvaluator` + `FloorTimer` que el modo inferencia, con los mismos
criterios por defecto de los argumentos del visor, y los alimenta con las detecciones cacheadas.
Se reinician en cada evento y en cada vuelta del bucle. El estado y el tiempo acreditado que
muestra la interfaz son los del temporizador (`IDLE/ACCUMULATING/ALERTED`, segundos acreditados,
motivo de la observación); el `CONFIRMED` del detector de caídas sigue en su tarjeta de diagnóstico
y sigue gobernando las alertas a juzgar por el operador. El BAT cacheado incorpora además
`--tolerar-huecos`, como ya hacían los de inferencia/cámara, para que el criterio sea el mismo.

No se acreditan segundos sin observaciones válidas: solo se acumula con observaciones `FLOOR`
del evaluador geométrico, y cualquier postura tumbada del motor sombra ya no activa el contador.

### 1.2 Permanencia independiente por track (autorizada e implementada después)

Con solo el evaluador de persona única, el replay de `Fall_07` daba 37/41 fotogramas
`UNKNOWN/multiples_detecciones` y un acreditado máximo de 0,1 s: la segunda detección persistente
(la silla fantasma del §2) rompía la asociación en cada fotograma. Tras la autorización expresa
del usuario se implementó `PermanenciaMultiTrack`
(`src/entrega_v2/reglas/permanencia_multi.py`): cada identificador del multi-track existente
dispone de su propio `GeometryEvaluator` + `FloorTimer` **sin modificar la lógica interna de
ninguno ni el camino single-track**. Garantías heredadas por track:

- Solo se acredita con observaciones `FLOOR` de la geometría de **su** detección; nunca desde
  `LYING`/`CONFIRMED` del motor sombra, y se puede acumular sin que se haya observado caída alguna.
- Otros tracks no interrumpen el contador; el tiempo nunca se transfiere entre identificadores
  (una identidad nueva empieza a cero, y un salto de caja dentro del mismo ID rompe su episodio
  por el chequeo IoU ya existente del evaluador).
- Un track ausente recibe `UNKNOWN` en cada fotograma: en modo estricto no se abona el intervalo
  no observado y la acumulación se conserva solo dentro de `max_gap`; con `tolerar_huecos` se
  conserva el comportamiento demo ya existente (hueco breve abonado, acotado por `max_gap`).
- Recuperación y rearme son por track: que una persona se levante no rearma ni bloquea a otra.

Con este gestor, el mismo `Fall_07` acumula de verdad: ID 1 en `ACCUMULATING` a mitad del clip y
`ALERTED` con 3,1 s al final, mientras el ID 2 fantasma permanece `IDLE` con 0,0 s sin interferir.
La interfaz muestra el estado y los segundos acreditados de cada persona (tarjetas web, etiqueta
con segundos sobre cada caja y panel con el track de mayor acreditación; consola del visor de
cámara con la misma información por ID).

### 1.3 Variante bilateral experimental integrada en los visores de prueba

Tras la calibración offline (`experiments/permanencia/`), el usuario autorizó integrar la
variante de máxima sensibilidad, `bilateral_sombra_35_0.4`, **solo en los visores de prueba**:
cualquier lado fiable con tronco ≥35° y aspecto ≥0,4 clasifica `FLOOR` (el resto conserva la
lógica original 60°/1,1 como referencia). El factory `crear_permanencia_multi` la activa con
`bilateral_sombra=True` únicamente desde la web (inferencia y cacheado) y la cámara; el
evaluador por defecto del gestor y todos los valores predeterminados de producción quedan
intactos. En este repo, la permanencia bilateral creció de 129/217 a 197/217 alertas en TP
evaluables a cambio de 30→45 falsas alertas en no-caídas.

**Limitación expresa:** con esta variante, «permanencia» significa *horizontal persistente*,
no contacto literal con el suelo. Una persona tumbada en una cama o un sofá también clasifica
`FLOOR` y acumula; estar tumbado **no** equivale a estar en el suelo. Distinguir la superficie
exige el sistema de zonas del §6, que está diseñado pero **no implementado**.

## 2. Detecciones fantasma de objetos

### 2.1 El caso verificado: la silla de `Fall_07`

- La detección está **en la caché** (no la crea el visor ni el tracker): caja
  `[10, 322, 279, 655]` en 1280×720, confianza de detección 0,30–0,49 en el clip, presente en
  37/41 fotogramas. Sobre la imagen original cubre exactamente la silla marrón de la izquierda.
- Es un **falso positivo de YOLO** sobre la estructura de la silla (respaldo, reposabrazos, asiento
  y patas leídos como torso/brazos/piernas), agravado por **keypoints anatómicamente incoherentes**:
  en el fotograma 4 los puntos de cara tienen confianza 0,008–0,103 (no hay cara), mientras que
  hombros/codos/muñecas/caderas/rodillas/tobillos caen sobre la silla con confianza 0,93–1,00.
  La confianza media de keypoints corporales (0,69) es por tanto engañosa como filtro único.
- El tracker hace correctamente su trabajo con esa evidencia repetida: asocia la misma caja
  estática durante 37 detecciones seguidas (ID 2), la clasifica `STANDING` (tronco vertical sobre
  la silla) y el detector entra en `CANDIDATE` en 28 fotogramas por microvariaciones de la
  detección estática con la configuración agresiva actual.
- No es una identidad residual ni una duplicación del visor: el esqueleto dibujado coincide con
  los keypoints cacheados sobre la silla.

### 2.2 ¿Aparece en otros vídeos de train?

Barrido heurístico sobre los 670 eventos (tracks secundarios estáticos: ≥16 detecciones, ≥2 s,
desplazamiento del centro <12 px y confianza de detección media <0,55): **21 tracks candidatos en
15 eventos**, entre ellos `gmdcsa24__Subject_3_ADL_07` (patrón `STANDING`+`CANDIDATE` muy parecido)
y varios de MCFD/FallVision. Advertencia: el heurístico también marca a **personas reales
inmóviles tras una caída** (p. ej. tracks `LYING` confirmados largos en MCFD), así que no es una
cifra de fantasmas confirmados: solo `Fall_07` está verificado visualmente fotograma a fotograma.
El resto requiere revisión visual antes de contarlos como falsos positivos de YOLO.

### 2.3 Qué no se ha hecho (por instrucción)

Sin cambios de umbrales, reglas ni configuración multi-track. Si el YOLO especializado definitivo
reduce estas detecciones se comprobará con la comparación de cachés ya preparada
(`experiments/temporal_classifier/comparar_yolo.py`), sin tocar el motor congelado.

## 3. Resolución y escalado

### 3.1 Inventario (40 eventos de diagnóstico) y tamaño del problema

| Resolución | Eventos | Área del panel antiguo (560×118 fijo) |
|---|---:|---:|
| 320×180 | 1 | 65,6 % |
| 320×240 | 9 | 49,2 % |
| 640×480 | 7 | 21,5 % |
| 720×480 | 8 | 19,1 % |
| 1100×1080 | 1 | 5,6 % |
| 1280×720 | 7 | 7,2 % |
| 1920×1080 | 7 | 3,2 % |

### 3.2 Transformación de coordenadas: correcta

No hay error de escalado entre inferencia, caché e imagen mostrada: las coordenadas cacheadas
viven en píxeles de la imagen temporal, y esta tiene el mismo tamaño que el vídeo original
(comprobado en `Fall_07` 1280×720 y `le2i__Office_video_12` 320×240; las cajas siguen alineadas
con las personas en las capturas). La página además fija la relación de aspecto de la imagen con
`ancho/alto` del estado. El problema era solo de representación: panel, fuentes y etiquetas de
confianza de tamaño fijo en píxeles.

### 3.3 Correcciones de representación

- El panel se dimensiona midiendo sus textos, con fuente/grosor escalados por
  `min(ancho, alto)/720` (tope 1,0): a 720p se ve como antes; a 240p ocupa una esquina pequeña.
- Por debajo de 400 px de alto se omite del vídeo la línea de detalle (avisos/umbral/motivo);
  en la web ya se muestra fuera del vídeo, en las tarjetas.
- Las etiquetas de track (ID/postura/estado) escalan igual y se desplazan para quedar dentro del
  fotograma; las confianzas de keypoints escalan y se recortan a los bordes; el aviso grande de
  permanencia también escala. Esqueletos y cajas ya escalaban con el ancho y no cambian.
- Verificado en navegador real (Chrome aislado, capturas CDP) en 320×240 (`Office_video_12`,
  la persona ya no queda tapada y la permanencia acumula: `ACCUMULATING 0.2 s`), 1280×720
  (`Fall_07`) y 1920×1080 (`fallvision__f_raw_b_1__B_D_0001`). La cadencia sigue a 1x:
  +48 fotogramas en 6,0 s = 8,000 fps en el reproductor cacheado.

## 4. Etiquetas de la lista de vídeos

La columna `stratum` del manifiesto (`gmdcsa24_fall` para `Fall_07`) no era el problema: el tercer
segmento de la fila era el `diag: fall_no_detectada` de la columna `notas`, un resultado de la
evaluación diagnóstica **histórica** con el que se seleccionaron los 40 clips (sus flags dicen
`exceso_abstencion;multideteccion;perdida_seguimiento;fall_lying_sin_confirmar`, previos al
multi-track). La fila lo mostraba sin etiquetar, mezclado con `dataset` y `stratum`.

Corrección solo de presentación (manifiesto intacto): la fila muestra ahora
`<dataset> · <etiqueta real: caída real / no caída> · diag. anterior: <resultado histórico>`,
y el tooltip del elemento enumera etiqueta real, estrato y diagnóstico histórico por separado.
El resultado del motor actual sigue visible en la cabecera (`<evento> · <dataset> · fall`) y en
las tarjetas de diagnóstico.

## 5. Verificación

- Tests: 3 nuevos/actualizados en `tests/test_probar_web.py` (permanencia cacheada que acredita
  con observaciones `FLOOR`, panel proporcional en 320×240, etiquetas explícitas en el HTML).
  Suite completa: **301 tests OK**.
- Navegador real con la caché en CPU: `Fall_07`, `Office_video_12` y un evento 1920×1080;
  cadencia 8,000 fps medida por `/estado` (+48 fotogramas/6 s).
- Al arrancar el servidor apareció un proceso antiguo en el mismo puerto 8765 sirviendo código
  anterior; se detuvo y se re-verificó contra el proceso correcto.
- Sin commits en esta tarea; sin inferencias nuevas; sin tocar pesos, datasets, imágenes,
  cachés, manifiestos, splits ni el entrenamiento en curso.

## 6. Diseño futuro: zonas configurables por cámara fija (sin implementar)

Las cámaras de una residencia serán fijas, así que la distinción suelo/cama/sofá puede
calibrarse una vez por cámara. Diseño propuesto, **no implementado** en esta tarea:

1. **Configuración por cámara**: polígonos normalizados (0–1) `suelo`, `cama`, `sofá` y,
   opcionalmente, zonas excluidas (pasillos), guardados con un `camera_id` y el hash del
   fotograma de referencia usado para calibrar. Una herramienta asistida en el visor
   (marcar esquinas sobre un fotograma representativo) genera el archivo; se versiona por
   cámara, nunca por evento.
2. **Evidencia de contacto**: una observación `FLOOR` de permanencia exigiría postura horizontal
   *y* contacto con la zona suelo: los puntos más bajos del cuerpo (tobillos/caderas/rodillas)
   y el centro inferior de la caja dentro del polígono de suelo, o una fracción mínima de
   keypoints de apoyo dentro. Tumbarse en la cama no acreditaría (contacto en zona cama),
   aunque la postura sea horizontal.
3. **Transiciones**: caer de la cama al suelo cruza de zona; la acreditación solo corre mientras
   el contacto está en suelo. El detector de caídas permanece independiente de las zonas
   (postura + temporal), igual que hoy la permanencia es independiente de él.
4. **Integración técnica**: nuevo evaluador de zona (punto-en-polígono) inyectado junto al
   evaluador geométrico en el gestor por track; la config viaja con el perfil de la cámara,
   no con el evento. Si una cámara no tiene zonas calibradas, se degrada al comportamiento
   actual (horizontal persistente) **avisando en la interfaz**, nunca en silencio.
5. **Riesgos a validar**: oclusión de los puntos de contacto, deriva si se mueve la cámara
   (detectar cambio de escena contra el fotograma de referencia y exigir recalibración),
   traspaso entre cámaras de la misma persona, y falsos contactos en alfombras/objetos bajos
   dentro de la zona suelo. Requiere casos etiquetados por zona para calibrar y medir.

## 7. Pendiente de decisión

1. **Fantasmas de YOLO** (§2): esperar al modelo definitivo y medir con la comparación de cachés
   preparada; la lista heurística de candidatos necesita revisión visual para contar prevalencia real.
   La permanencia por track ya no se bloquea por ellos, pero siguen generando tracks `CANDIDATE`
   en el detector de caídas, cuya configuración permanece congelada.

## 8. Lentitud de `probar_web.bat` (inferencia): diagnóstico sin cambios

El BAT de inferencia (`--pesos models\pesos\yolo26s-pose.pt --dispositivo cpu`, `imgsz=1280`
por defecto) reproduce a cámara lenta porque está **limitado por el procesado**, no por el
ritmo de visualización: el reproductor procesa todos los fotogramas del vídeo en orden y sin
esperas añadidas (ritmo por timestamps), así que su velocidad = fps de proceso ÷ fps del vídeo.

Medición en este equipo, con el entrenamiento definitivo aún en curso en otro proceso
(kernel de Jupyter con ~94.000 s de CPU acumulados; 16 hilos lógicos), 12 fotogramas de
`le2i__Office_video_12` y prioridad baja:

| Medida | Media |
|---|---:|
| YOLO26s en CPU @1280 (solo detect, ya en caliente) | ~357 ms/fotograma → ~2,8 fps |
| YOLO26s en CPU @640 (solo detect) | ~128 ms → 7,8 fps |
| YOLO26n en CPU @1280 / @640 (solo detect) | ~168 ms → 6,0 fps / ~62 ms → 16 fps |
| Sombra multi-track | ~0,2 ms/fotograma |
| Permanencia multi-track | ~0,1 ms/fotograma |
| Dibujo + JPEG | ~0,8 ms/fotograma |

Es decir, >99 % del tiempo es la inferencia YOLO en CPU a 1280; quitar geometrías duplicadas
no movería la aguja. A 25 fps de vídeo, el resultado es ~0,11x (cámara lenta severa). El modo
**cacheado no está afectado**: sigue a 8,12–8,15 fps efectivos (0,998–1,000x de su fuente),
re-medido tras todos los cambios.

Soluciones posibles (ninguna aplicada; requieren decisión):

1. **Muestrear el vídeo a 8 fps antes de inferir** (como la caché, con la que la configuración
   está calibrada): recorta el trabajo un ~68 % a 25 fps, pero a 1280 seguiría a ~0,35x por el
   coste por fotograma. Es el cambio estructural correcto si se quiere revisar vídeo en CPU.
2. **Bajar `imgsz` a 640** (`probar_web.bat --imgsz 640`): ~5x menos coste de detect; combinado
   con muestreo a 8 fps puede acercarse a tiempo real en CPU. Cambia la entrada del modelo
   respecto a la caché calibrada (1280): habría que revalidar métricas antes de adoptarlo.
3. **Modelo n** (`--pesos models\yolo26n-pose.pt`): ~2x más rápido que el s a igual tamaño.
4. **GPU cuando esté libre** (`--dispositivo cuda` tras el entrenamiento; el BAT ya protege
   con margen de memoria): es la vía natural a tiempo real sin tocar nada más, no medida aquí
   para no interferir con el entrenamiento en curso.
5. Lo que **no** sirve de mucho: optimizar dibujo/JPEG/geometrías (<1 ms/fotograma medido),
   ni tocar el ritmo de visualización (ya no añade esperas cuando el procesado manda).

## 9. Correcciones S23: validación de cachés y origen visible del fallback

- **Cachés truncadas ya no se aceptan en silencio.** `_iter_cache_frames` delega ahora en
  `evaluar_reglas_cacheadas._read_event_cache` (la misma validación que usa la evaluación:
  cabecera, marcador `complete`, recuento de fotogramas y split por frame). Sin `complete`,
  truncada o con recuento inconsistente, la apertura del evento falla con
  «caché no válida para ‹evento›: …» antes de reproducir nada; no se repara ninguna caché.
  Las cachés válidas siguen funcionando (suite + navegador con `Fall_07`).
- **Origen del resultado visible.** `/estado` y el diagnóstico incluyen `origen_resultado`:
  `multi_track` (experimental, con permanencia bilateral por track), `legacy_single_track`
  (respaldo del `Procesador` cuando no hay tracks elegibles en inferencia) o
  `sin_track_elegible` (cacheado sin tracks). La primera línea del diagnóstico web lo muestra
  como «Origen del resultado: …» y la consola de la cámara local marca `(legacy)` su línea
  de estado. El fallback no se elimina ni cambian sus condiciones: solo se identifica.
- **Impacto de no abonar huecos** (semántica S21, re-medido en la calibración): la variante
  bilateral pasa de 197/217 a **193/217 (88,9 %)** alertas evaluables y 45→44 falsas;
  la configuración actual, de 129→122 y 30→29. El detector de caídas no se ve afectado
  (replay exacto TP352/FP60/FN41/TN199).
