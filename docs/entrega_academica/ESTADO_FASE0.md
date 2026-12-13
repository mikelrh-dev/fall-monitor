# Fase 0 — Estado inicial registrado (2026-12-13)

Registro de seguridad y línea base antes de reestructurar. Rama de trabajo:
`feature/entrega-academica` (local; el objetivo prohíbe push). Logbook:
`odd/tasks/entrega-academica-coherencia-camara-video.md`.

## Git y checkpoint

- Raíz verificada: `C:/Users/mikel/Documents/fall-monitor-simplificado`.
- Punto de partida: `feature/motor-simplificado` @ `f9fd183`, sincronizada con
  `origin/feature/motor-simplificado` por el push autorizado justo antes de
  este objetivo. Sin cambios trackeados pendientes al empezar.
- `99ba025` ("filtro estatico por altura, det0.65 y perfil sin duplicados") no
  es ancestro de HEAD ni pertenece a rama alguna (padre común `b97c711`).
  Preservado como referencia histórica con el tag local `historico/99ba025`.
- Checkpoint recuperable:
  - tag `checkpoint-entrega-fase0` @ `f9fd183`;
  - bundle verificado (`git bundle verify`: "is okay"):
    `C:\Users\mikel\AppData\Local\Temp\opencode\entrega-academica-checkpoint\fall-monitor-simplificado-checkpoint-f9fd183.bundle`
    (contiene la rama `feature/entrega-academica` y ambos tags);
  - manifiesto de no versionados en la misma carpeta:
    `MANIFIESTO_UNTRACKED_FASE0.txt` (contiene hashes SHA256 de
    `regresion_36b/`; los pesados quedan en su sitio, sin duplicar).

## No versionados deliberados (en su sitio, no se suben)

| Ruta | Contenido |
|---|---|
| `experiments/h6_alta_frecuencia/cache15/` | 670 ficheros, 201,7 MB (caché de predicciones 15 FPS `f2d423dc…`) |
| `experiments/motor_simplificado/expansion120/videos/` | 80 ficheros, 547,8 MB |
| `experiments/regresion_36b/` | 14 ficheros, 3,8 MB (scratch de otra línea, con hashes en el manifiesto) |

## Estructura inicial (tracked: 511 ficheros)

experiments 267 · tests 68 · configs 40 · src 36 · docs 36 · odd 25 ·
scripts 14 · lanzadores 9 · data 5 · assets 2 · raíz 8.
Extensiones: `.py` 279 · `.json` 106 · `.md` 81 · `.csv` 12 · `.jsonl` 11 · `.bat` 7.

## Pesos

`models/best.pt` (local, ignorado por `*.pt` en `.gitignore`; no trackeado):
SHA256 `62BB56EA4D5C3D2969BB4418CCFB99CB705412F8B87EFF5B1FA260E8494E855D`,
7.922.734 bytes. Es el peso definitivo ya usado en las cachés medidas.

## Dependencias

Declaradas en `requirements.txt` (índice cu132): ultralytics==8.4.218,
torch==2.14.1+cu132, torchvision==0.29.2+cu132, opencv-python==5.1.0.95,
numpy==2.5.2, PyYAML==6.0.3, pillow==12.3.0.
Entorno medido al registrar: Python 3.12.14, ultralytics 8.4.218,
torch 2.14.1+cu132 (CUDA disponible), cv2 4.14.0, numpy 2.5.2.
`pyproject.toml`: paquete `entrega-v2` 0.1.0, `requires-python >=3.12`,
`dependencies = []` (el paquete solo usa stdlib; CLI `entrega-v2`).
CodeGraph: este worktree no tiene `.codegraph/` (los `.gitignore` lo excluyen);
no se ha creado índice. Fase 1/2 usa grep/read con evidencia `path:line`.

## Tests baseline

- Focalizados (`test_filtro_estatico`, `test_motor_simple`, `test_config`,
  `test_motor_prueba`): **38/38 OK**.
- Suite completa (`unittest discover -s tests`): **819 tests, FAILED
  (failures=4)**. Los 4 son preexistentes y de una sola familia
  (`tests/test_regresion_cama_36b117d.py`): flexión confundida con tumbado,
  sentarse y tumbarse en cama, tumbado voluntario en sofá, ya tumbado
  rodando en cama. Log guardado fuera del repo:
  `…\entrega-academica-checkpoint\suite_fase0.log`.

## Métricas baseline del motor actual

Replay sobre `experiments/h6_alta_frecuencia/manifest_train670.csv` (670
eventos) con la caché 15 FPS `f2d423dc…` y el perfil
`configs/motor_simple_v1_experimental.json`, HEAD `f9fd183` (incluye la
excepción pareada desde SENTADO), medido en Fase 0:

| Config | TP | FP | FN | TN | Episodios |
|---|---:|---:|---:|---:|---:|
| Filtro OFF | 352 | 32 | 41 | 227 | 478 |
| Filtro ON | 352 | 32 | 41 | 227 | 477 |

Admitidos gold 124 → 12 con el filtro; sin eventos perdidos ni ganados entre
OFF/ON. Referencia previa sin la excepción desde SENTADO (misma caché/perfil,
medida antes de este objetivo): TP 359 / FP 38 / FN 34 / 494 episodios.
`lost[] gained[]` en la comparación OFF/ON de Fase 0.

## Lanzadores habituales y configuración efectiva por ruta

Todos viven en `lanzadores/` y cambian a la raíz del paquete (`cd /d %~dp0..`).
Ninguno pasa `--persistencia-s`: los visores usan el default demo de 3,0 s
(`scripts/visor_comun.py:121-126`, descrito allí como no equivalente al
contrato de 120 s). `--tolerar-huecos` está en cámara y vídeo habitual.

| Lanzador | Script | Perfil | Dispositivo | imgsz | conf | FPS obj. | Entrada / reloj |
|---|---|---|---|---|---|---|---|
| `probar_camara.bat` | `probar_camara.py` | motor_simple_v1 | cuda | 640 | 0.10 | 15 | Webcam local; rejilla por timestamp de captura o `monotonic_ns` |
| `probar_web_camara.bat` | `probar_web.py --camara` | motor_simple_v1 | cuda | 640 | 0.10 | 15 | MJPEG IP Webcam (`config_camara.txt`, visor :8090) |
| `probar_web_simple.bat` | `probar_web.py` | motor_simple_v1 | cuda | 1280 (default, sin arg) | 0.10 | 15 | Vídeo local |
| `probar_web_red.bat` | `probar_web.py` | h6…agrupado_dedup (acumulativo) | cuda | 1280 (default) | 0.10 | 15 | Vídeo local en red (puerto de `config_red.txt`) |
| `probar_web.bat` | `probar_web.py` | h6…agrupado_dedup (acumulativo) | cuda | 1280 (default) | 0.10 | 15 | Vídeo local |
| `probar_web_cacheado15.bat` | `probar_web.py` | motor_simple_v1 | cpu | — (caché) | 0.10 | 15 | Caché 15 FPS `f2d423dc…`, sin YOLO |
| `probar_web_cacheado.bat` | `probar_web.py` | sin `--perfil` en el BAT | cpu | — (caché) | 0.25 (default) | — | Caché clásica 8 FPS |

Perfil habitual `motor_simple_v1` (`configs/motor_simple_v1_experimental.json`),
valores clave: postura (tronco tumbado ≥25°, aspecto ≥0.8, keypoints ≥0.15,
sitting gana conflicto lateral); tracking dominant 1.05, `min_iou` 0.05,
`max_gap_ns` 750 ms, multi-track con `min_hits` 2, supresión de tracks
estáticos y grouping de duplicados activos, filtro estático anti-fantasmas
activo con `min_dur` 400 ms, dedup temporal de caída en 0 (sin ventana),
herencia de episodios activa; estabilización 125 ms / hueco 750 ms; caída:
ventana de movimiento 100 ms–(máx. del motor), confirmación tumbado 125 ms,
descenso mínimo 0.05, tolerancias UNKNOWN/recuperación 750 ms, timeout de
candidata 4 s, activación recumbente con descenso relativo ≥0.3, modo de
activación `single_vertical_cue` en config (el código exige además ambas
señales desde SENTADO — excepción experimental `f9fd183`, a revisar en T9),
recuperación 2 s.

## Diferencias preliminares cámara vs vídeo (a demostrar en Fase 2)

1. **Resolución de inferencia**: cámara y cámara-móvil a 640; vídeo web
   habitual al default 1280. Los keypoints y ángulos de postura no son los
   mismos.
2. **Reloj y selección**: cámara selecciona por rejilla de timestamps de
   captura/monotonic; el vídeo usa timestamps del contenedor
   (`CAP_PROP_POS_MSEC`, `probar_web.py:258-262`) con rejilla racional.
3. **Perfil**: cámara y vídeo simple comparten motor_simple_v1; los otros dos
   visores de vídeo usan el acumulativo H6 (no son la ruta habitual del motor
   simple).
4. **Caché vs inferencia**: el replay/cacheado elimina la variabilidad de
   captura e inferencia; la cámara real acumula ambas.

Pendiente de Fase 2: trazar la rejilla y el hilo de cámara de `probar_web.py`
(≈:622-700), los umbrales de permanencia runtime frente a demo, y simular
cadencias irregulares/pérdidas sobre idénticas detecciones.
