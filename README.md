# Detector de caídas — motor simple (entrega académica)

Detección de caídas de personas en vídeo y cámara mediante visión por
computador, en dos capas:

1. **Pose**: el modelo YOLO Pose estima una caja y 17 keypoints por persona.
2. **Reglas temporales**: medidas de postura (vertical/sentado/tumbado) y su
   persistencia determinan el estado observado y cuándo se confirma una
   caída. Por separado, la **permanencia en horizontal** avisa si una persona
   sigue tumbada tras el umbral configurado.

El modelo de pose describe el cuerpo; no determina por sí solo que haya
ocurrido una caída. Se distingue entre detección por fotograma y resultado
por evento, y ningún resultado de replay se presenta aquí como resultado de
campo.

## Estado medido (replay, no campo)

Caché de predicciones a 15 FPS (`f2d423dc…`, pesos `models/best.pt`
SHA256 `62BB56EA…855D`), manifiesto `manifest_train670.csv`, perfil
habitual `motor_simple_v1`. Los 670 eventos son 652 binarios
(393 `fall` + 259 `not_fallen`) y 18 `mixed` (`urfall__fall-*`) que se
cuentan aparte.

| Configuración (652 binarios) | TP | FP | FN | TN | Precisión | Recall |
|---|---:|---:|---:|---:|---:|---:|
| Con excepción pareada desde SENTADO (actual) | 352 | 32 | 41 | 227 | 0,917 | 0,896 |
| Sin excepción (histórico `bdd6547`) | 359 | 38 | 34 | 221 | 0,904 | 0,913 |

- Eventos `mixed`: 16/18 con predicción de caída en ambas variantes
  (1 episodio por evento predicho; sin predicción `urfall__fall-03` y
  `urfall__fall-19`). No se puntúan como TP/FP.
- Filtro de fantasmas activo: detecciones gold admitidas 124 → 12, sin
  cambiar TP/FP de evento frente a desactivado.
- Suite de tests: 824 tests con **4 fallos conocidos** de una sola familia
  (`tests/test_regresion_cama_36b117d.py`: sentarse/tumbarse/rodar en cama o
  sofá y flexión confundida con tumbado). Están abiertos y documentados; no
  se ocultan tras esta tabla. Ver `docs/entrega_academica/`.
- Verificación en vivo (Playwright, inferencia real CUDA a 1280): ver
  `docs/entrega_academica/VERIFICACION_T11.md`.

## Arranque rápido (lanzadores)

Doble clic en `lanzadores\` (buscan `%PYTHON%`, el entorno `pia-gpu`, `.venv`
local o el `python` del PATH, en ese orden):

| Lanzador | Ruta habitual | Perfil | imgsz | Notas |
|---|---|---|---:|---|
| `probar_web_simple.bat` | Vídeo web local :8765 | `motor_simple_v1` | 1280 (default del visor) | La ruta de referencia del motor simple |
| `probar_camara.bat` | Webcam local (ventana) | `motor_simple_v1` | 640 | Rejilla por timestamp, objetivo 15 FPS |
| `probar_web_camara.bat` | Móvil IP Webcam en navegador | `motor_simple_v1` | 640 | IP/puerto en `config_camara.txt` (visor :8090) |
| `probar_web_cacheado15.bat` | Web sobre caché 15 FPS (sin YOLO) | `motor_simple_v1` | — | Solo funciona con la caché local presente |
| `probar_web_cacheado.bat` | Web sobre caché clásica 8 FPS (sin YOLO) | default del código | — | Caché antigua, sin `--perfil` en el BAT |
| `probar_web.bat` | Vídeo web local :8765 | acumulativo agrupado | 1280 (default) | **No** es el motor simple; es el acumulativo |
| `probar_web_red.bat` | Vídeo web en red local | acumulativo agrupado | 1280 (default) | Puerto en `config_red.txt`; sin autenticación |

Todos pasan `--conf 0.10`, objetivo 15 FPS y `--tolerar-huecos` salvo los
cacheados clásicos. Los argumentos tras el BAT prevalecen (`%*` va el último).
Los visores usan una persistencia **demo de 3 s**; el contrato de runtime
configurado es de 120 s (`configs/s1280.json`). No confundirlos.

A mano, equivalente al habitual de vídeo:

```bat
python scripts\probar_web.py --carpeta <carpeta-con-mp4> --pesos models\best.pt ^
  --dispositivo cuda --perfil motor_simple_v1 --conf 0.10 --imgsz 1280 ^
  --fps-objetivo 15 --tolerar-huecos --puerto 8765 --abrir
```

`assets/videos` no trae clips en este worktree: apunta `--carpeta` a tus
vídeos. Sin cámara física no hay medición de campo de las rutas de cámara.

## Instalación

```bat
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`requirements.txt` fija ultralytics 8.4.218, torch 2.14.1+cu132 (índice
cu132 incluido en el propio fichero), torchvision, opencv, numpy, PyYAML y
pillow. El paquete `entrega_v2` (`pyproject.toml`) solo usa la biblioteca
estándar; `doctor`/`demo`/`evaluate` y la suite no necesitan las dependencias
pesadas ni GPU.

El peso `models\best.pt` **no está en git** (`*.pt` ignorado): es un fichero
local de 7.922.734 bytes con el SHA256 de arriba. Sin ese mismo peso, las
cifras de replay no se reproducen exactamente.

## Tests y reproducibilidad

```bat
python -m unittest discover -s tests
```

La suite es reproducible desde el repo solo (824 tests; 4 fallos conocidos
citados arriba). El replay de los 670 **no** es reproducible desde un clon
limpio: necesita artefactos locales no versionados preservados en el
worktree (caché 15 FPS de 201,7 MB en
`experiments/h6_alta_frecuencia/cache15/`, vídeos de expansion120 de
547,8 MB y el scratch `experiments/regresion_36b/`). Están inventariados con
tamaños y hashes en el registro de Fase 0
(`docs/entrega_academica/ESTADO_FASE0.md`).

## Estructura

```
src/entrega_v2/        runtime: contratos, CLI y reglas/
  reglas/              motor_simple (habitual), motor_sombra (acumulativo),
                       filtro_estatico (anti-fantasmas), postura, permanencia
scripts/               probar_web.py, probar_camara.py, visor_comun.py,
                       motor_prueba.py (perfiles) y utilidades
lanzadores/            BAT de doble clic + config_camara.txt / config_red.txt
configs/               perfil habitual motor_simple_v1_experimental.json,
                       s1280.json de runtime y candidatas experimentales
tests/                 suite completa y fixtures
docs/entrega_academica/ registro Fase 0, diagnóstico Fase 2, verificación T11
docs/                  documentación del producto (EVALUACION, etc.)
.archive/              histórico retirado de la entrega activa (INDEX.md:
                       original, destino, motivo y restauración por lote)
experiments/           trabajo histórico de motores y replay (h6, s*, ...)
odd/tasks/             logbooks de desarrollo (fuente de decisiones)
data/manifests/        manifiestos de eventos y splits
models/                LEEME y best.pt local (no versionado)
assets/web/            página del visor
```

## Configuración habitual (`motor_simple_v1`)

Resumen de `configs/motor_simple_v1_experimental.json` (el fichero manda):
postura tumbada con tronco ≥25° y aspecto ≥0.8 y keypoints ≥0.15; tracking
multi-track con grouping de duplicados y supresión de tracks estáticos;
filtro estático de fantasmas activo (mínimo 0,4 s, confianza media <0,72,
aspecto <1,0, liberación por confianza/movimiento/aspecto); estabilización
125 ms y huecos tolerados de 750 ms; activación por descenso de cadera o
velocidad de hombro —desde SENTADO se exigen **ambas** (excepción pareada:
reclinarse en una cama baja el hombro sin descenso de cadera)—; confirmación
tumbado 125 ms; recuperación 2 s. El detalle cámara-vs-vídeo y la
comparativa de la excepción están en `docs/entrega_academica/FASE2_DIAGNOSTICO.md`.

## Limitaciones conocidas

- **Acostarse o moverse en cama/sofá** puede confirmar caída: es la familia
  de los 4 tests rojos citados. Enseñar al motor a distinguir «tumbarse
  voluntario» de «caer» sin perder caídas reales desde silla/cama sigue
  abierto (ver Fase 2, H2).
- **Caídas frontales desde sentado** con escaso descenso de cadera en imagen
  pueden no activar por la excepción pareada (7 TP en replay); la permanencia
  sigue avisando si la persona queda tumbada e inmóvil.
- **Resolución distinta por ruta**: cámara a 640 y vídeo habitual a 1280. El
  efecto de esa diferencia sobre los keypoints no está medido (Fase 2, H1).
- **Huecos largos**: un stall >0,75–1 s en la entrega de frames puede matar
  una candidata (simulación `burst1s`: −96 TP). La rejilla de cámara no crea
  frames durante un stall (Fase 2, C2/H3; sin medición física).
- **Sin recall de aceptación**: no hay sesiones independientes de aceptación
  ni medición de campo; el replay es sobre train cacheado.
- La asociación de tracks tras cruces u oclusiones largas es greedy: no
  reidentifica personas de forma robusta.

## Documentación

- `docs/entrega_academica/ESTADO_FASE0.md` — auditoría inicial, checkpoint y baseline.
- `docs/entrega_academica/FASE2_DIAGNOSTICO.md` — cámara vs vídeo: causas demostradas, simulación de cadencia, T9/T10.
- `docs/entrega_academica/VERIFICACION_T11.md` — Playwright CUDA real y verificación de lanzadores.
- `MOTOR_BASELINE.md` — baseline histórico del motor.
- `docs/EVALUACION.md` — protocolo de evaluación del paquete.
- `.archive/INDEX.md` — qué se retiró de la entrega activa y cómo restaurarlo.
- `odd/tasks/entrega-academica-coherencia-camara-video.md` — logbook de esta entrega.
