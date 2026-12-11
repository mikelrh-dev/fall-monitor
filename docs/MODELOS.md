# Modelos y origen de los pesos

Este documento pertenece a `entrega_v2`. Su objetivo es separar lo que usa
esta entrega de lo que se entrenó en otros experimentos del repositorio.

## Lo que usa `entrega_v2`

| Peso | Origen | ¿Entrenado en el proyecto? | Uso en v2 |
|---|---|---|---|
| `yolo26s-pose.pt` | Ultralytics, preentrenado en COCO | No | **Sí**: pose a `imgsz=1280`, `conf=0.25`, `kconf=0.5` |
| `yolo26n-pose.pt` | Ultralytics, preentrenado en COCO | No | No; solo comparación histórica |
| `yolo26m-pose.pt` | Ultralytics, preentrenado en COCO | No | No |
| `yolo26l-pose.pt` | Ultralytics, preentrenado en COCO | No | No; solo sondas históricas |

`entrega_v2` **no entrena ningún modelo**. No usa el fine-tune de pose ni los
clasificadores de evento de otros experimentos. El fine-tune existe y tiene
hash local, pero no se ha medido bajo este contrato.

## Pesos entrenados en el proyecto, fuera de v2

| Peso | Qué es | Procedencia | ¿Lo usa v2? |
|---|---|---|---|
| `yolo26n_pose_ft_n640.pt` | Fine-tune de `yolo26n-pose.pt` | Entrenado el 2026-12-03 (40 epochs, 283 train / 59 val, 421 s); SHA-256 `77fff749...ed14a13`, coincide con el `best.pt` de `mlruns/1/f4eab...`; generó `keypoints_ft_train_v3` | **No** en v2. El artefacto existe y es trazable localmente, pero el train contiene 45,6 % de `omnisyn` sintético y etiquetas pseudo; no se adopta sin medir |
| `v6b_gru_L10.pt`, `v6b_gru_L20.pt` | Clasificadores de evento (GRU) | Entrenados por `p0b_entrenar_v6b.py` sobre 224 eventos de `train`, con OOF | **No** |
| `v6b_logistico_L10.json`, `v6b_logistico_L20.json` | Clasificadores de evento (logística) | Mismo entrenamiento que los GRU | **No** |
| `simuletic_nano.onnx` | Modelo de terceros (Simuletic) | No entrenado en este proyecto | **No** |

`evento_prob_v5*.json` y `evento_prob_v6_nativo.json` son parámetros de
probabilidad/umbral, no pesos de pose de esta entrega.

## Métricas y split

La partición de `entrega_v2` es `sala_v2` (`calibration`, `acceptance`,
`shadow`), descrita en [EVALUACION.md](EVALUACION.md). Como todavía no hay
sesiones de `sala_v2`, **no existe recall de aceptación de v2**.

Las cifras obtenidas sobre `splits_v2`, `splits_v4_estricto` o `split_v3` son
antecedentes de otros protocolos. No se presentan como métricas de
`entrega_v2` ni se usan para elegir el modelo de esta entrega.
