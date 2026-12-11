# Evidencia, fuentes y reutilización

## Evidencia local disponible antes de construir

Las rutas de la tabla son del repositorio del autor. Las copias exactas de
esos ficheros están en `archive/referencias/` del proyecto, que no viaja en
la entrega; los hashes del final permiten comprobarlas contra el original.

| Referencia | Qué aporta | Qué no trasladar a v2 |
|---|---|---|
| `src/reglas.py` | Geometría de caja y tronco, y estado de duda. | El nombre `suelo` del legado no acredita contacto físico. No cambiar el archivo ni importar el módulo desde el runtime nuevo. |
| `src/demo/demo_camara_ramaB.py` y `src/demo/demo_camara_postura.py` | Patrones de adquisición, selector dominante, confirmación y rearme. | Los selectores son heurísticos; no certifican identidad. R3 es ausencia, no permanencia. No usar la demo vieja como dependencia. |
| `src/experimentos/piloto_rt/benchmark.py` y `src/experimentos/piloto_rt/diagnostico.py` | Verificación de hashes, reloj inyectable y medición. | Resultados de pocos clips no prueban latencia en la sala. Evitar arrastrar el programa entero. |
| `entrega/README.md` | Referencia de empaquetado anterior y límites reconocidos. | `entrega/` es una envoltura de la demo, no evidencia de que v2 se instale sola. |
| `entrega/results/fase0_pose/tabla.md` (v4_estricto val) | Detección de caídas: `n@640` 55/77 y 32 FP, `s@1280` 57/77 y 35 FP. | No son recall de permanencia ni falsas alarmas por cámara-hora en sala. No reejecutar ni escoger el modelo usando esa tabla. |
| `results/exploracion_e8_combinado/informe.md` (ensayo histórico de veto de muebles E8) | El veto por mueble quitó 10 FP de fase y también vetó 13 alarmas de caída. | No es una medición de `entrega_v2`. Sí justifica no dar por hecho que solapar un mueble sea evidencia contra un aviso. |
| `openspec/project.md` y [`NOTICE.md`](../NOTICE.md) | Entorno histórico y avisos de licencia de activos. | Verificar versiones instaladas y licencia antes de copiar o entregar material. |

Si se copia una función, conservar su licencia y registrar archivo y
versión/hash de origen, motivo, modificaciones y prueba de paridad cuando
se pretenda conservar su comportamiento. Solo copiar a `entrega_v2/`.
No incluir material personal, pesos, datasets, PDFs docentes ni derivados
por mera disponibilidad local.

## Context7 y fuentes primarias obtenidas con TinyFish

| Consulta | Decisión que respalda | Comprobación pendiente |
|---|---|---|
| Context7 `/ultralytics/ultralytics`; [pose](https://docs.ultralytics.com/tasks/pose/), [predicción](https://docs.ultralytics.com/modes/predict/), [despliegue](https://docs.ultralytics.com/guides/model-deployment-options/) | Conservar el índice común de caja y puntos; evitar procesar acumulaciones de imágenes antiguas; medir antes de exportar. | Context7 devolvió `8.4.189` como versión cercana a `8.4.218`. Probar la versión instalada y la fuente propia. |
| Context7 `/opencv/opencv`; [VideoCapture](https://docs.opencv.org/4.x/d8/dfe/classcv_1_1VideoCapture.html) y [geometría de contornos](https://docs.opencv.org/4.0.0/d5/d45/tutorial_py_contours_more_functions.html) | Leer y cerrar la captura explícitamente; usar polígonos en coordenadas de imagen; no asumir que el backend expone el mismo reloj o búfer. | Context7 no indexó `5.1.0` exactamente. Probar resolución real, reloj, reconexión y retraso del backend de Windows. |
| Context7 `/opencv/opencv` y `/ultralytics/ultralytics`; [prueba punto–polígono](https://docs.opencv.org/5.0/tutorials/imgproc/shapedescriptors/point_polygon_test/point_polygon_test.html) y [detección de objetos](https://docs.ultralytics.com/tasks/detect/) | La prueba distingue interior, exterior y borde. Un detector devuelve cajas con clases y confianzas: no son polígonos de apoyo ni prueban contacto con el suelo. Tratarlo como propuesta de calibración, no como veto. | Validar la transformación a píxeles originales y el caso de suelo delante de la cama. La comparación A/B/C debe medir el efecto en `calibration`; la API no predice su resultado. |
| Context7 `/python/cpython`; [relojes](https://docs.python.org/3.12/library/time.html#time.monotonic), [tests](https://docs.python.org/3.12/library/unittest.html), [PyPA y pyproject](https://packaging.python.org/en/latest/guides/writing-pyproject-toml/) | Reloj monotónico inyectado; tests sin hardware; paquete local con comando reproducible. | Registrar versiones concretas y probar instalación desde una ubicación independiente. |
| Context7 `/opencv/opencv` y `/python/cpython`; [propiedades de vídeo](https://docs.opencv.org/4.x/d4/d15/group__videoio__flags__base.html) y [relojes de Python 3.12](https://docs.python.org/3.12/library/time.html#time.monotonic) | Las marcas del medio dependen del backend; usar tiempo del vídeo válido para replay y reloj de recepción monotónico en cámara. No usar la velocidad del procesador como duración del episodio. | Validar marcas en el backend instalado. Si el vídeo termina antes de observar la ventana, no completar la duración con marcas inventadas. |
| [OmniFall](https://arxiv.org/abs/2505.19889) y [métodos de evaluación en condiciones reales](https://pmc.ncbi.nlm.nih.gov/articles/PMC6068511/) | Separar caída, estado posterior, pruebas escenificadas y exposición de campo. | Verificación con las sesiones de `sala_v2`, no con una métrica de otro trabajo. |
| [HARE, registro oficial](https://zenodo.org/records/24432867) | Referencia externa de iluminación y actividades/caídas escenificadas; no es una prueba de permanencia en esta sala. | Verificar versión, anotaciones y licencia antes de cualquier incorporación. |
| [AEPD, orientación para hogares de personas mayores](https://www.aepd.es/guias/orientaciones-videocamaras-hogar-personas-mayores.pdf) y [licencia de Ultralytics](https://www.ultralytics.com/license) | Minimizar capturas y usos; revisar derechos del software y activos antes de distribuir. | La guía doméstica no aprueba un ensayo en residencia. Requiere revisión y autorización propias. |

Las referencias justifican decisiones de diseño, no la eficacia de un
modelo concreto ni el uso asistencial. Los resultados nuevos deben citar
perfil, hardware, partición y limitaciones verificadas.

## Hashes del material citado

SHA-256 (16 primeros caracteres) del original en el repositorio en el momento de
la entrega (2026-12-10). Sirven para comprobar que una copia coincide con el
original; `archive/referencias/LEEME.md` las registra junto a su mapa de rutas.

| Fichero | SHA-256 |
|---|---|
| `src/reglas.py` | `269cff920ff653e8` |
| `src/demo/demo_camara_ramaB.py` | `992531350274f06b` |
| `src/demo/demo_camara_postura.py` | `344378999695bfcc` |
| `src/experimentos/piloto_rt/benchmark.py` | `971b8d9fe12754ce` |
| `src/experimentos/piloto_rt/diagnostico.py` | `605ae579cb888615` |
| `entrega/README.md` | `b83fb00bf737868d` |
| `entrega/results/fase0_pose/tabla.md` | `9cdd28ae7eecbf7a` |
| `results/exploracion_e8_combinado/informe.md` | `cd0d7cdc8a3e9d90` |
| `openspec/project.md` | `1365fe21e4e94646` |
