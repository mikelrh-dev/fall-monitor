# Plan de archivo por oleadas — qué no actúa en el flujo definitivo

Objetivo: aparcar en `.archive/` lo que no actúa con el motor elegido y
definitivo (`motor_simple_v1` + visor), sin modificar el comportamiento
actual. Este documento es solo el plan: ninguna oleada se ejecuta sin su
censo whole-repo previo, su regresión y su fila en `.archive/INDEX.md`.

Cifras base medidas (censo + CodeGraph): superficie activa
`src/`+`scripts/`+`tests/` = 116 ficheros `.py`, 33.511 líneas.
Referencia de comportamiento que debe quedar intacta tras cada oleada:
suite con los mismos fallos conocidos (salvo la oleada 3, ver nota),
replay670 **352 TP / 32 FP / 41 FN / 227 TN**, episodios 479, gold 124→12.

## Oleada 1 — módulos muertos en `src/` (riesgo ~0)

Contenido: `reglas/evaluation_rules.py`, `reglas/geometria_compartida.py`,
`reglas/zonas_superficie.py`, `reglas/sincronia_operativa.py` (654 líneas, 4
ficheros) + tests `test_evaluation_reglas.py` y `test_zonas_superficie_s31.py`
(716 líneas). Por qué es seguro: cero importadores en `src/` (verificado por
censo AST y grafo); solo los usan esos tests y 1–2 experimentos.

- Verificación: suite sin esos 2 ficheros (baja el conteo, mismos 4 fallos);
  replay idéntico (el motor no los importa).
- Qué se reduce: −654 líneas de paquete, −716 de tests.

## Oleada 2 — tooling offline de caché (riesgo bajo)

Contenido: `scripts/cache_video_predictions.py` y
`preparar_dataset_temporal.py` (1.005 líneas),
`experimentacion/{dataset_temporal,fuentes_video,prediction_cache}.py`
(807) y tests `test_temporal_dataset{,_cli}.py` +
`test_temporal_prediction_input.py` (872). Total: 8 ficheros, 2.684 líneas.

- Precondición: confirmar en el censo de la oleada que el modo cacheado del
  visor no los necesita (`evaluar_reglas_cacheadas.py` y
  `experimentacion/predicciones.py` **se quedan**: son la vía de lectura de
  caché y la rejilla equivalente).
- Verificación: suite sin esos tests (mismos 4 fallos); replay intacto;
  smoke Playwright cacheado15 si se quiere el extra.

## Oleada 2.5 — extracción de tipos compartidos (prerrequisito de la 3)

Sin mover nada a `.archive`: extraer de `evento_caida.py` (769 líneas) y
`motor_sombra.py` (650) los tipos que el motor simple sí usa
(`FallEvent`, `FallStatus`, `FallUpdate`, `CandidateTrace`,
`TrackRuleUpdate`, `ShadowRuleUpdate`, `_bbox_area`) a un módulo neutro
(por ejemplo `reglas/tipos_evento.py`), y actualizar imports en
`motor_simple`, `motor_sombra`, `diagnostico_sombra` y tests. Comportamiento
idéntico por construcción (mover definiciones, no lógica): suite + replay
idénticos son la puerta. Sin este paso, archivar el acumulativo rompería el
simple.

## Oleada 3 — retirar CLI + acumulativo (decisión de producto, riesgo medio)

Contenido tras la 2.5: `cli.py`, `app.py`, `source.py`, `telemetry.py`,
`config.py`, `evaluation.py`, `reglas/resolucion_perfiles.py` (2.740
líneas), la lógica restante de `motor_sombra.py`+`evento_caida.py`
(1.507 menos lo extraído), 19 configs candidatas/`visor_*` (821 líneas) y
14 tests asociados (5.151 líneas), entre ellos `test_regresion_cama_36b117d`
— **al archivar ese test, los 4 fallos conocidos salen de la suite** y el
baseline pasa a 0 fallos. Eso hay que decidirlo a sabiendas: es retirar la
superficie acumulativa entera, no esconder un rojo.

- Queda en `src/`: contracts, pose, config (si el CLI se va, evaluar su
  resto), y de `reglas/`: motor_simple, seguimiento, seleccion, agrupacion,
  clasificador, rasgos, filtro, configuracion (a adelgazar tras retirar
  perfiles), tipos_evento, permanencia(_multi), postura.
- Verificación: suite (nuevo conteo documentado antes de mover), replay
  idéntico, Playwright web ordinaria (la ruta habitual no toca nada de
  esto), BATs (los perfiles acumulativos dejan de estar en el allowlist:
  actualizar comentarios de opt-in).

## Oleada 4 — `experiments/` por sub-lotes (riesgo nulo para el motor)

El árbol de experimentos (py): `temporal_classifier` 6/1.456,
familia s27–s49 ≈30/17.000, `s25_motor` 9/7.622, `h6_alta_frecuencia`
92/8.114 py (159 ficheros totales), `motor_simplificado` 36/1.963 py
(62 totales) y 17 tests experimentales (4.819 líneas) que se moverían con
sus módulos. Orden sugerido dentro de la oleada:

1. `temporal_classifier` + su test (familia ML descartada, autocontenida).
2. Sondas s27–s37 + tests s27/o2/o4/diagnóstico asociados.
3. Cadena s41–s49 completa (con sus logbooks archivados en el lote 3 y los
   que quedaron por referencias en cabeceras): moverla entera restaura al
   revertir; por piezas rompe sus rutas `parents[2]`.
4. `s25_motor`, `permanencia`: revisar antes quién los importa en tests
   (`test_trazas_cache_tracks` no; s46 sí importa s25, pero s46 ya se fue en 3).
5. `h6_alta_frecuencia` y `motor_simplificado`: **los últimos, pero también
   se mueven** (decisión 2026-12-13: los experimentos solo valen como
   información documental). Sostienen la reproducibilidad de la caché de
   15 FPS y de expansion120, así que su fila en el INDEX debe decir cómo
   restaurarlos y qué cachés locales necesitan. Al cerrar la oleada,
   `experiments/` desaparece de la raíz del repo.

## Resumen de reducción (superficie `src+scripts+tests`, hoy 33.511 líneas)

| Oleada | Líneas que salen de la superficie | Riesgo |
|---|---:|---|
| 1 Muertos en src | 1.370 | ~0 |
| 2 Tooling caché | 2.684 | Bajo |
| 2.5 Extracción de tipos | 0 (mueve ~200 líneas entre ficheros) | Bajo |
| 3 CLI + acumulativo | ~9.400 py + 821 json | Medio (decisión) |
| 4 Experimentos | ~38.000 py fuera de `src/scripts/tests` | Nulo para el motor |

Tras las oleadas 1–3 la superficie activa rondaría 20.000 líneas py y el
paquete quedaría con el núcleo del motor simple y su infraestructura
compartida, sin CLI ni acumulativo. Cada oleada: censo whole-repo antes,
`git mv` a `.archive/` espejando rutas, fila en `INDEX.md` (origen,
destino, motivo, restauración), regresión (suite con conteo actualizado
registrado + replay) y un commit reversible. Nada llega a origin sin
validación verde.

## Estructura final acordada (tras las oleadas 1–4)

```
fall-monitor-simplificado/
  src/fallmonitor/          paquete: contracts, pose, reglas/ (motor simple
                            + infraestructura compartida y tipos_evento)
  scripts/                  probar_web, probar_camara, visor_comun,
                            motor_prueba, diagnostico_sombra,
                            evaluar_reglas_cacheadas, grabar_replay,
                            reproducir_replay
  tests/                    solo tests de la superficie activa
                            (~355 tests estimados; los de oleadas archivadas
                            viven en .archive/tests/)
  configs/                  motor_simple_v1_experimental.json, s1280.json,
                            permanencia_experimental.json (+ demo si sigue referenciada)
  lanzadores/               BATs habituales unificados (motor_simple_v1, 1280)
  docs/                     documentación de producto + entrega_academica/
  data/manifests/           manifiestos
  assets/web/               página del visor
  models/                   LEEME (+ best.pt local, no versionado)
  odd/tasks/                solo logbooks corrientes (v1, v2, reestructura)
  .archive/                 experiments/, src/, scripts/, tests/, docs/ y
                            odd/ archivados por oleadas, con INDEX.md como
                            mapa de restauración (incluye dependencias
                            cruzadas: restaurar experimentos que importan el
                            acumulativo exige restaurar también la oleada 3)
```

La suite activa resultante rondaría los **355 tests** (837 definiciones hoy
menos 479 archivadas entre las oleadas 1–4), con **0 fallos** tras retirar
`test_regresion_cama_36b117d` junto al acumulativo en la oleada 3. Esas
bajas son el objetivo declarado de cada oleada, nunca un efecto oculto:
cada fila del INDEX y cada commit registran cuánto baja el conteo.
