# Reproducir el replay de métricas (cache15)

Cómo obtener, paso a paso y sin entrenar ni ejecutar YOLO, los números de la
tabla de `README.md` (TP 330 / FP 20 / FN 63 / TN 239, precisión 0,943,
recall 0,840 sobre 652 eventos binarios).

## Cadena que se está probando

1. **Caché de predicciones** — 670 JSONL por evento (cabecera + frames con
   detecciones + cierre) en
   `archive/experiments-disco/h6_alta_frecuencia/cache15/f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a/train/`.
   La cabecera declara `confidence 0.1`, `imgsz 1280`, `iou 0.7`,
   `sample_fps 15` y `weights_sha256 62bb56ea…` (el de `models/best.pt`).
   La caché **no está en git** (~202 MB, fuera por diseño): sin ella no hay
   prueba; si vive en otra ruta, se pasa con `--cache-dir`.
2. **Lector/validador** — `scripts/evaluar_reglas_cacheadas.py`
   (`_read_event_cache` valida `cache_id`, `split`, cierre y `frame_count`
   de los 670 ficheros; `_detection_from_record` convierte cada registro en
   una `Detection`).
3. **Evaluador** — `scripts/evaluar_replay_cache15.py`: por evento crea un
   `SimpleRuleEngine` nuevo, le pasa los frames cacheados con sus
   `timestamp_ns` y marca «caída predicha» si emite evento en cualquier
   frame (incluido el vaciado del veto de sentado). La etiqueta sale del
   campo `label` de la cabecera JSONL; los `mixed` se excluyen.
   `metricas_binarias` cuenta TP/FP/FN/TN y calcula
   `precision = TP/(TP+FP)`, `recall = TP/(TP+FN)`.
4. **Motor y config** — `src/fallmonitor/reglas/motor_simple.py` con
   `configs/motor_simple_v1_experimental.json`
   (SHA-256 `31cac0a563d3134f504aa8704b13ca0fc13010c328484562b4e4f385bbcf054d`).
5. **Contraste de etiquetas** — `data/manifests/manifest_train670.csv`:
   670 filas = 393 `fall` + 259 `not_fallen` + 18 `mixed`.

## Nota sobre la ubicación de los scripts (2026-12-14)

El evaluador y el lector vivían solo en `archive/scripts/`, y `/archive/`
está ignorado por git (`.gitignore:50`): existían en el disco local pero no
en el repo entregado. Se copiaron a `scripts/` (copias byte a byte idénticas
a las archivadas; SHA-256 `dfc3da73…` y `2afde7a8…` respectivamente). Las
copias de `scripts/` son las canónicas y trackeables; el histórico de
`archive/` queda intacto en local. Al volver a `scripts/`, el script
resuelve solo la raíz del repo y la config por defecto.

## Comandos (PowerShell, desde la raíz del repo)

```powershell
# 1) La caché y el manifiesto cuadran
$cache='archive\experiments-disco\h6_alta_frecuencia\cache15\f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a\train'
(Get-ChildItem $cache -Recurse -Filter *.jsonl).Count
Import-Csv 'data\manifests\manifest_train670.csv' | Group-Object label

# 2) Peso y config son los que declara la cabecera de la caché
(Get-FileHash 'models\best.pt' -Algorithm SHA256).Hash.ToLower()
(Get-FileHash 'configs\motor_simple_v1_experimental.json' -Algorithm SHA256).Hash.ToLower()

# 3) El replay completo, sin cargar YOLO (escenario regular)
python scripts\evaluar_replay_cache15.py --cache-dir $cache --escenarios regular
```

Salida esperada (recuperada en esta verificación):

```json
{
  "cache_id": "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a",
  "eventos": 670,
  "config_sha256": "31cac0a563d3134f504aa8704b13ca0fc13010c328484562b4e4f385bbcf054d",
  "veto_sitting_enabled": true,
  "semilla_random20": 12345,
  "escenarios": {
    "regular": {
      "TP": 330, "FP": 20, "FN": 63, "TN": 239,
      "precision": 0.9428571428571428,
      "recall": 0.8396946564885496,
      "mixtos_excluidos": 18
    }
  }
}
```

Con `--escenarios regular,stride2,stride3,random20,burst1s` se obtienen
también las simulaciones de cadencia del README (la aleatoria usa la
semilla 12345 fijada en el código).

## Problemas frecuentes

- `ModuleNotFoundError: fallmonitor` → ejecutar desde la raíz del repo; el
  script inserta `src/` y `scripts/` en `sys.path` al arrancar.
- Caché no encontrada → ajustar `--cache-dir` a la ruta local de la caché;
  `cache_id` debe ser `f2d423dc…` o el validador la rechaza.
- El cuaderno `notebooks/reproducir_replay.ipynb` sigue un flujo equivalente,
  pero contiene un markdown histórico con los números del motor anterior
  (352/32/41/227); la aserción vigente y el README son los de esta tabla.

## Alcance honesto

Es un **replay in-sample sobre train** (el YOLO se entrenó en ese reparto):
mide el sistema sobre datos conocidos, no rendimiento de campo ni recall de
aceptación. No confundir con el recall 0,905 de pose, que sale de la
validación de Ultralytics por imagen y no de esta cadena.
