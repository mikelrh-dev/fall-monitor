# T11 — Playwright CUDA real y verificación de lanzadores (2026-12-13)

## Ruta ejecutada en vivo (equivalente a `probar_web_simple.bat`)

El BAT habitual no pasa `--imgsz` (default del visor: 1280), así que el
comando ejecutado lo hace explícito, con una carpeta temporal de dos vídeos
(hardlinks, sin duplicar datos) y puerto 8791 para no chocar con un visor ya
abierto en 8765. Resto de parámetros idénticos al BAT:

```bat
python -B scripts\probar_web.py --carpeta <tmp-con-2-videos> ^
  --pesos models\best.pt --dispositivo cuda --perfil motor_simple_v1 ^
  --conf 0.10 --imgsz 1280 --fps-objetivo 15 --tolerar-huecos --puerto 8791
```

Vídeos (etiquetas de `experiments/motor_simplificado/expansion120/seleccion80.csv`,
split dev): `edf__jinhui__view1__rgb__jinhui_view1_rgb.mp4` (fall) y
`fallvision__raw__nf_raw_b_3__nf_raw_b_3__B_M_12.mp4` (not_fallen).
Navegación con Playwright (Chromium): `browser_navigate`, esperas,
`browser_snapshot`, clic en «Siguiente ▶» y `browser_take_screenshot`.
Consola del navegador en nivel error (toda la sesión): **0 errores**.
El servidor se paró al terminar (PID verificado muerto) y su log confirma
`pesos: models\best.pt (dispositivo: cuda)` y los avisos de permanencia.

| Vídeo | Resultado observado en vivo | Proceso (UI) | Captura |
|---|---|---|---|
| EDF jinhui view1 (fall) | **CAÍDA DETECTADA**: registro 23,2 s CONFIRMED (caída del motor) y 26,1 s ALERTED (permanencia); ID 2 `LYING CONFIRMED`, esqueleto dibujado sobre la persona tumbada | 19,7 → 19,2 fps | `capturas/t11_caida_1280.png` |
| Fallvision B_M_12 (not_fallen) | **SIN CAÍDA**: persona acostada con esqueleto completo, permanencia contando (2,1 s en la captura, avisos de caída 0, «Sin candidato»); sin caja/esqueleto sobre los muebles del cuarto | 13,9 fps | `capturas/t11_adl_1280.png` |

Notas de lectura: «proceso» es la cadencia que muestra la propia UI del visor
(fotogramas procesados por segundo real, dependiente de la escena), no una
medición de recall. La persistencia visible es la demo de 3 s de los visores.

Captura alternativa para la animación (T13): en la captura EDF la persona
queda recortada en el borde inferior; para la animación se capturó además
`GMDCSA24__Subject_2__Fall__17.mp4` (fall, dev) con el cuerpo entero tumbado
en la esterilla, `LYING CONFIRMED` y registro de caída a los 3,2 s
(proceso 14,9 fps): `capturas/t11_caida_gmdcsa17_1280.png`. La captura EDF
original se conserva como evidencia de la corrida T11 de arriba.

## Verificación estática de los lanzadores habituales

Sin cámara física (restricción del objetivo): las rutas de cámara **no** se
han ejecutado en vivo en esta verificación.

| Lanzador | Script existe | `--help` | Pesos/config | Estado |
|---|---|---|---|---|
| `probar_web_simple.bat` | `probar_web.py` | exit 0 (tras fix `≤`→`<=`, `f5c343a`) | `models\best.pt` ✓, `motor_simple_v1` ✓ | **En vivo vía Playwright** (arriba) |
| `probar_web.bat` / `probar_web_red.bat` | `probar_web.py` | exit 0 | best.pt ✓, perfil acumulativo ✓ | Estático (misma ruta de código que la ejecutada) |
| `probar_web_camara.bat` | `probar_web.py --camara` | exit 0 | best.pt ✓, `config_camara.txt` ✓ | Estático; **sin ejecutar** (sin móvil/cámara autorizada) |
| `probar_camara.bat` | `probar_camara.py` | exit 0 | best.pt ✓ | Estático; **sin ejecutar** (sin webcam autorizada) |
| `probar_web_cacheado15.bat` | `probar_web.py` | exit 0 | caché local presente ✓ | Estático en esta tanda (sin inferencia que ejercer) |
| `probar_web_cacheado.bat` | `probar_web.py` | exit 0 | sin pesos por diseño ✓ | Estático |

Comprobaciones comunes ejecutadas: los 19 perfiles del allowlist de
`scripts/motor_prueba.py` resuelven a configs existentes (19/19);
`scripts/probar_web.py`, `scripts/probar_camara.py`, `models/best.pt`,
`configs/motor_simple_v1_experimental.json`, `config_camara.txt`,
`config_red.txt` y el intérprete `pia-gpu` de los BAT existen. Los tests de
los BAT (`LanzadoresInferenciaBATest`, `BatReversibleSimpleTest`) pasan como
parte de la suite.

## Hallazgo menor corregido en T4

`probar_web.py --help` terminaba con `UnicodeEncodeError` (exit 1) en consola
Windows cp1252 por un carácter `≤` en el texto de `--modo`. Sustituido por
`<=` (commit `f5c343a`): `--help` sale con exit 0 sin tocar el entorno y
`test_probar_web` pasa (32 tests).
