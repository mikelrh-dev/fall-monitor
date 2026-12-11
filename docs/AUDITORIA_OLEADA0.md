# Auditoría — Oleada 0: mapa del sistema y baseline congelada

Solo lectura: no se ha modificado código, configuración funcional, pesos ni datos.
El modelo definitivo especializado **todavía no existe como designación estable**
(`models/best.pt`/`last.pt` están presentes y en uso por el entrenamiento en curso),
así que toda cifra numérica de esta oleada caduca al cambiar los pesos: habrá que
re-ejecutar replay y cadencia sobre la nueva caché (plan ya preparado en
`experiments/temporal_classifier/comparar_yolo.py`) antes de comparar. Los hallazgos
de arquitectura de esta oleada no dependen de los pesos.

## 1. Mapa de entrypoints y flujo de datos

```text
Runtime producción (src/entrega_v2/app.py Pipeline / cli.py)
  fuente → PoseAdapter → GeometryEvaluator(single) → FloorTimer(single)
                        └→ ShadowRuleEngine() opcional (defaults single-track)

Visores de prueba (scripts/)
  web cacheado:  caché b2c1… (JSONL) ──→ ShadowRuleEngine(visor_prueba, multi)
                                        └→ PermanenciaMultiTrack(bilateral, por track)
  web inferencia/red/IP: YOLO (PoseAdapter vía Procesador)
                        ├→ GeometryEvaluator+FloorTimer legacy (respaldo)
                        ├→ ShadowRuleEngine(visor_prueba, multi)
                        └→ PermanenciaMultiTrack(bilateral, por track)
  cámara local (probar_camara.py): id. circuito inferencia, ventana OpenCV
  probar_videos.py: solo Procesador legacy (sin sombra ni multi-track)
Experimentos (experiments/, fuera del runtime): replay de cachés con la misma sombra.
```

## 2. Matriz de configuración efectiva por modo

| Modo | Detecciones | Tracker / sombra | Permanencia | Timestamps |
|---|---|---|---|---|
| Runtime `Pipeline` (perfil `s1280`) | YOLO por perfil (sha `a083adb4…` = `yolo26s-pose.pt`), imgsz 1280, conf 0,25, CPU en perfil | `ShadowRuleEngine()` con defaults de `configuracion.py` solo si `enable_shadow_rules`; multi-track **off** por defecto | `FloorTimer` único desde `timing` (persistencia 120 s, rearme 2 s, `max_gap` 0,2 s, 8 decisiones/s); geometría `CRITERIOS_AGNOSTICOS` (60°/1,1, kconf 0,5) al ser `geometry: null` | Reloj de la fuente/`monotonic_ns` inyectado; huecos por generación de fuente |
| Web cacheado | Caché `b2c1b714…` train (JSONL + JPEG temporales) | `visor_prueba.json`: multi on, `min_hits=2`, kconf postura 0,15, `pose_gap` 2,5 s | Multi-track bilateral experimental (`35°/0,4` por lado, `configs/permanencia_experimental.json`), persistencia de visor 3 s, huecos tolerados sin abono desde S21 | `timestamp_ns` de caché (deltas reales); cadencia por `RitmoReproduccion` |
| Web inferencia / red / IP | YOLO en vivo (BAT: `yolo26s-pose.pt`, CPU, imgsz 1280 por defecto) | Id. sombra de visor; respaldo single-track del `Procesador` si no hay tracks | Id. multi bilateral; el temporizador legacy del `Procesador` solo manda sin tracks elegibles | Vídeo: tiempo sintético `1/fps` del contenedor; cámara IP: reloj de pared desde el arranque |
| Cámara local | YOLO en vivo (mismos pesos/BAT) | Id. sombra de visor + multi bilateral | Id. multi bilateral; `fps_objetivo` 8 por defecto en el bucle | `monotonic_ns` absoluto (deltas correctos; el texto usa origen relativo desde S21) |
| `probar_videos.py` | YOLO en vivo | Sin sombra ni multi-track | Legacy single-track del `Procesador` | Tiempo sintético por fotograma procesado |

Hashes de configuración (prefijo): `visor_prueba.json` `f298d13659238eb7`,
`permanencia_experimental.json` `66d88654a314c6f9`, `s1280.json` `c3d2d65a8c9a02c8`,
`demo_synthetic.json` `75eb8a798ff8aad2`. Pesos originales en disco:
`yolo26n-pose.pt` 7,51 MB, `pesos/yolo26s-pose.pt` 23,03 MB, `pesos/yolo26l-pose.pt` 55,31 MB;
`best.pt`/`last.pt` (21,79 MB c/u) existen pero están siendo escritos por el entrenamiento
en curso: **no** se toman como referencia estable ni se hashean como baseline.

## 3. Baseline numérica (medida en esta oleada)

- **Detector de caídas (replay solo-sombra, CPU 1 hilo): TP 352 / FP 60 / FN 41 / TN 199,
  mezclados 18 excluidos; P 0,8544 / R 0,8957 / F1 0,8745.** Exactamente la referencia congelada.
- **Cacheado**: 3 eventos de diagnóstico a 8,16–8,19 fps efectivos (0,989–1,000x de su
  fuente de 8 FPS; coberturas 8,144/5,776/5,888 s reproducidas en 8,055/5,758/5,880 s).
- **Inferencia** (referencia de L63, no re-medida para no competir con el entrenamiento):
  pipeline completo ~2,8 fps con YOLO26s@1280 en CPU (~0,11x sobre vídeo a 25 fps),
  con la inferencia como >99 % del coste.
- **Suite**: 318 tests en verde; 30,8 s de pared bajo contención del entrenamiento
  (histórico ~7 s sin él): los tiempos de test no son comparables entre estados de carga.

## 4. Hallazgos de la Oleada 0

| Sev. | Hallazgo | Evidencia |
|---|---|---|
| Media | Triple camino geométrico en inferencia: el `Procesador` legacy (`GeometryEvaluator`+`FloorTimer`) se ejecuta siempre aunque la permanencia multi-track sea la visible; sin tracks elegibles el resumen cambia de fuente en silencio | `visor_comun.Procesador.procesar` + rama multi/respaldo en `probar_web` |
| Media | Configuración dispersa en cuatro capas (perfiles runtime JSON, `visor_prueba.json`, `permanencia_experimental.json`, defaults de parser/BAT) sin precedencia única documentada hasta esta matriz | Matriz §2; `config.py` vs `configuracion.py` vs BATs |
| Baja | `probar_videos.py` sigue en legacy sin sombra ni multi-track, sin aviso en su salida | Solo instancia `Procesador` |
| Baja | El modelo definitivo aún no tiene ruta/designación: los BAT seguirán usando el s original; `best/last` mutan con el entrenamiento | Inventario §2; plan de comparación ya preparado con IDs por hash |
| Info | Toda cifra de esta baseline caduca al cambiar los pesos (nueva caché = nuevo `cache_id`) | Identidad de caché por hash de pesos en `predicciones.cache_identity` |

## 5. Criterios de la Oleada 0 (plan)

- [x] Mapa reproducible desde código (CodeGraph + lectura de entrypoints).
- [x] Matriz de configuración efectiva por modo con hashes.
- [x] Baseline numérica archivada (métricas exactas, cadencia cacheada, suite verde).
- [x] Inventario BAT/rutas/pesos/dependencias (`requirements.txt` fija versiones;
  `pyproject.toml` solo stdlib para el runtime base).

Sin cambios de código en esta oleada. Siguiente paso: Oleada 1 (correctitud y coherencia
entre modos) cuando se autorice expresamente.
