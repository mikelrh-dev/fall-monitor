# Entrega v2 · Permanencia en el suelo en tiempo real

Prototipo autónomo para el TFG: detecta **permanencia** de una persona en el
suelo dentro de una zona visible, con una cámara local. No deduce que se haya
producido una caída y no emite avisos operativos: el modo cámara es de sombra,
sin grabar imágenes ni audio.

## Estado

| Parte | Estado |
|---|---|
| F1–F3 · paquete, captura, pose, geometría y temporizador | Implementado y probado con dobles. |
| F4 · composición `demo`/`camera`/`bench` | Implementado. `camera` y `bench` **no se adaptan a la sala**: el suelo es el fotograma completo y los umbrales son provisionales. |
| F5a · evaluador offline | Implementado y probado con fixtures. |
| F5b · registro real de avisos | `camera --events-out` escriben un JSON evaluable con base temporal de sesión. **Falta la aceptación** con participantes independientes. |
| F6 · sombra | Pendiente de permiso institucional. |
| F7 · empaquetado y defensa | Pendiente de cerrar cifras; la instalación limpia y la demo ya funcionan. |

Las cifras de las fixtures **no son resultados de campo**. La generalización
entre habitaciones o personas no está medida.

## Modelo y evaluación

El **runtime** de `entrega_v2` no entrena ningún modelo. Usa el checkpoint
preentrenado de Ultralytics `yolo26s-pose.pt` a 1280 (`conf=0.25`, `kconf=0.5`).

El paquete incluye además un [cuaderno de entrenamiento](notebooks/entrenar_pose_split_v4_estandar.ipynb)
preparado y **sin ejecutar**: entrena un `yolo26n-pose` a 1280 imitando
`yolo26l-pose` sobre `splits_v4`, con los datos ya copiados en `data/`. Es un
ejercicio aparte del runtime y su resultado no se usa en la demo ni en las
cifras de este documento.

La partición de v2 es `sala_v2` (`calibration`, `acceptance`, `shadow`),
documentada en [EVALUACION.md](docs/EVALUACION.md). Todavía no hay sesiones de
`sala_v2`, así que **no hay recall de aceptación de v2**. Las cifras de
`splits_v2`, `splits_v4_estricto` o `split_v3` son antecedentes de otros
protocolos y no se presentan aquí como métricas de v2.

Prueba funcional de los **8 clips** de `assets/videos` (no es recall):

| Prueba | Resultado |
|---|---:|
| Caídas que generan aviso | 4/4 |
| Actividades cotidianas sin aviso | 4/4 |

Con ocho clips no se calcula un intervalo ni se presenta como recall; solo
comprueba que la cadena completa funciona en ambos sentidos.

## Instalación rápida

```bash
cd entrega_v2
python -m venv .venv
./.venv/Scripts/python.exe -m pip install .
./.venv/Scripts/python.exe -B -m unittest discover -s tests -p 'test_*.py' -v
```

La suite y la demo no necesitan GPU, cámara ni red. `camera` y `bench` sí
necesitan los pesos locales; no hay nada que calibrar antes de arrancar.

## Comandos

```bash
# Preflight: no abre cámara; verifica perfil y pesos.
./.venv/Scripts/python.exe -m entrega_v2 doctor \
  --profile configs/s1280.json \
  --weights <ruta-a-yolo26s-pose.pt>

# Demo sintética: temporizador real sobre una traza, sin hardware.
./.venv/Scripts/python.exe -m entrega_v2 demo --trace tests/fixtures/floor_120s.jsonl

# Cámara con avisos de permanencia; el motor de reglas es optativo.
PYTHONPATH=src ./.venv/Scripts/python.exe -B -m entrega_v2 camera \
  --profile configs/s1280.json \
  --weights <ruta-a-yolo26s-pose.pt> \
  --camera-url http://192.168.1.139:8080/video \
  --shadow-rules \
  --session-id prueba-01 \
  --events-out work/avisos/prueba-01.json

# Rendimiento real: cadencia, descartes y p95.
PYTHONPATH=src ./.venv/Scripts/python.exe -B -m entrega_v2 bench \
  --profile configs/s1280.json \
  --weights <ruta-a-yolo26s-pose.pt> \
  --camera-url http://192.168.1.139:8080/video \
  --duration-s 120 --output work/bench/prueba-01.txt

# Evaluación offline de una sesión anotada.
./.venv/Scripts/python.exe -m entrega_v2 evaluate \
  --inventory <inventario.json> --annotations <anotaciones.json> \
  --events <avisos.json> --output <informe-nuevo.json>
```

`camera` y `bench` validan el perfil y el hash de los pesos **antes** de abrir
la cámara. `camera`, `bench` y `evaluate` no sobrescriben ficheros. No se
descargan pesos ni se instala nada desde el runtime.
`camera --shadow-rules` activa las salidas experimentales de postura y evento;
si se omite, la ruta de permanencia conserva su comportamiento habitual.

## Prueba rápida: cámara y vídeos en bucle

Dos lanzadores independientes para ver la cadena funcionando en cualquier
sala, sin adaptar nada. Usan umbrales provisionales (3 s de permanencia por
defecto, para que los clips cortos lleguen a avisar) y el fotograma completo
como suelo; no son el runtime evaluado ni producen cifras de recall.

```bat
cd C:\Users\mikel\Documents\pose-fall-monitor\entrega_v2

REM Cámara IP Webcam (ventana con cajas, keypoints, estado y avisos)
C:\Users\mikel\anaconda3\envs\pia-gpu\python.exe scripts\probar_camara.py ^
  --pesos models\pesos\yolo26s-pose.pt ^
  --url http://192.168.1.139:8080/video

REM Cámara local por índice
C:\Users\mikel\anaconda3\envs\pia-gpu\python.exe scripts\probar_camara.py ^
  --pesos models\pesos\yolo26s-pose.pt --indice 0

REM Los ocho clips de assets/videos, en bucle hasta pulsar 'q'
C:\Users\mikel\anaconda3\envs\pia-gpu\python.exe scripts\probar_videos.py ^
  --pesos models\pesos\yolo26s-pose.pt

REM Un vídeo concreto y umbral corto para ver un aviso rápido
C:\Users\mikel\anaconda3\envs\pia-gpu\python.exe scripts\probar_videos.py ^
  assets\videos\gmdsca24_s3_fall_05.mp4 ^
  --pesos models\pesos\yolo26s-pose.pt --vueltas 1
```

Si el equipo no tiene CUDA disponible, añadir `--dispositivo cpu`. Con `q` o
ESC se cierra la ventana. `--sin-ventana` permite probar sin pantalla. Los
clips y su procedencia están en `assets/videos/README.md`.

### Visor web local

La misma prueba, pero con la interfaz en el navegador: vídeo anotado, estado,
avisos y botones **Anterior / Pausa / Siguiente**. Cada clip se repite en
bucle; al rebobinar se reinicia la sesión, así que el estado vuelve a IDLE y
el aviso puede repetirse. Por defecto solo escucha en `127.0.0.1` y no expone
archivos.

El reproductor y el visor de cámara comparten el motor experimental y la
configuración seleccionada `configs/visor_prueba.json`. El modo de prueba
muestra cajas, esqueletos, IDs, postura, estado de caída y motivo por persona.
Esto no cambia la lógica interna del motor de permanencia ni el default single-track del runtime: en los visores, cada track tiene su propio estado y contador de permanencia (independiente del detector de caídas, sin transferir tiempo entre personas), visible en las tarjetas y en la etiqueta de cada caja.

La reproducción va a 1x: la cadencia de visualización se calcula con los
timestamps de la fuente y descuenta el tiempo que ya costó procesar cada
fotograma, así que no se suman esperas. En modo cacheado, 8 FPS significan
ocho observaciones por segundo real de vídeo. Si el hardware no puede seguir
el ritmo (por ejemplo, inferencia en CPU), se reproduce tan rápido como
permita el procesado, sin saltarse observaciones ni dormir de más.

```bat
cd C:\Users\mikel\Documents\pose-fall-monitor\entrega_v2
C:\Users\mikel\anaconda3\envs\pia-gpu\python.exe scripts\probar_web.py ^
  --pesos models\pesos\yolo26s-pose.pt --puerto 8765 --abrir
```

Abre <http://127.0.0.1:8765/>. Teclas: flecha izquierda anterior, flecha
derecha siguiente, espacio pausa. `Ctrl+C` en la consola detiene el servidor.
Si el puerto está ocupado, cambia `--puerto`.

Cuando salta un aviso aparece una tarjeta con **Sí, es caída** y **Falsa
alarma**. El veredicto se guarda en memoria, junto al segundo de vídeo y el
estado, y se ve en el «Registro de avisos» y en los contadores de la cabecera
(confirmadas, falsas, sin juzgar). Nunca se escribe en disco. Las alertas se
pueden volver a juzgar mientras el visor siga abierto.

### Visor en red local

Para abrirlo desde el móvil u otro equipo de la misma red, usa el lanzador de
doble clic `lanzadores\probar_web_red.bat`. Publica el servidor en `0.0.0.0` y
abre la IP de **este** equipo, que detecta solo al arrancar. Solo hay que
elegir el puerto en `lanzadores\config_red.txt`:

```text
PUERTO=8080
```

La IP no se escribe a mano a propósito. Antes había un `IP=` y fue la causa de
un fallo real: apuntaba al móvil con IP Webcam y el navegador abría la página
del teléfono en vez del visor.
Los lanzadores prueban `%PYTHON%`, el entorno `pia-gpu`, el `.venv` del paquete y
el `python` del PATH, y se quedan con el primero que pueda importar
`ultralytics`; si ninguno sirve, avisan y paran en vez de fallar a medias. La
primera vez Windows
puede pedir permiso de firewall: hay que aceptar la red privada. El visor no
tiene autenticación; úsalo solo en una red de confianza.

### Visor web con la cámara del móvil

`lanzadores\probar_web_camara.bat` hace lo mismo con la cámara de IP Webcam en
vez de con los clips: abre la URL del móvil, dibuja la pose y publica el
resultado en `http://<IP del PC>:8090/`, así que también se ve desde el propio
móvil. La app tiene que estar en «Start server» y en la misma wifi que el PC.

La configuración vive en `lanzadores\config_camara.txt`:

```text
MOVIL=192.168.1.139
PUERTO_MOVIL=8080
PUERTO_VISOR=8090
```

`MOVIL` es la «IPv4 address» que muestra la app. Si se deja vacío, el lanzador
la pregunta cada vez; si el router le da otra, cambia solo esa línea. Con cámara se ocultan la lista y los botones de
navegación, porque no hay clips que recorrer. Si el móvil deja de entregar
fotogramas, el visor reintenta y reabre la conexión en vez de quedarse helado.

### Lanzadores de validación

Desde la raíz del repositorio, abre con doble clic:

| BAT | Qué inicia |
|---|---|
| `lanzadores\probar_web_cacheado.bat` | Reproductor web con predicciones de la caché train; no carga YOLO ni usa GPU. |
| `lanzadores\probar_web.bat` | Reproductor web con inferencia real, CPU por defecto. |
| `lanzadores\probar_camara.bat` | Webcam local (`--indice 0`), CPU por defecto. |
| `lanzadores\probar_web_camara.bat` | Visor web con cámara IP existente. |

Para cambiar los pesos YOLO, arranca el BAT desde una consola y añade
`--pesos "ruta\al\peso.pt"`; los argumentos añadidos prevalecen sobre los
valores predeterminados del lanzador. La configuración de reglas no ofrece
selectores en la interfaz.

La selección actual es `aggr2` multi-track con `multi_track_min_hits=2`.
En la caché train (670 eventos, 68.492 fotogramas; 18 `mixed` excluidos de la
métrica) dio TP 352, FP 60, FN 41, TN 199, precisión 0,854, recall 0,896,
F1 0,875 y F2 0,887. El single-track `aggr2` dio TP 324, FP 52, FN 69,
TN 207 y recall 0,824. Son resultados de replay
provisional sobre train, no resultados de campo; la implementación real
superó la simulación previa (346 TP/76 FP) en este replay, pero la asociación
greedy no reidentifica personas tras cruces u oclusiones largas.

También se puede hacer a mano:

```bat
REM Clips, accesible desde otros equipos; --abrir-en-red detecta la IP del PC
python scripts\probar_web.py ^
  --pesos models\pesos\yolo26s-pose.pt ^
  --host 0.0.0.0 --puerto 8765 --abrir --abrir-en-red

REM La cámara del móvil, sin pasar por los lanzadores
python scripts\probar_web.py ^
  --pesos models\pesos\yolo26s-pose.pt ^
  --camara http://192.168.1.139:8080/video ^
  --host 0.0.0.0 --puerto 8090 --abrir --abrir-en-red
```

## Una sola regla para cualquier sala

Todo el fotograma es suelo y los umbrales son los mismos en todas las
habitaciones. La detección se apoya en la postura (ángulo del tronco y
aspecto de la caja), que no depende de la resolución ni de dónde esté la
cama: por eso `camera` y `bench` arrancan con `configs/s1280.json` sin marcar
polígonos ni grabar una sesión guiada.

El precio es que una persona tumbada en una **cama o sofá** también cuenta
como suelo. Es una decisión consciente: la alternativa medida en OmniFall fue
peor (al vetar el mueble se perdían más caídas reales que falsas alarmas).

## Decisiones

- **Pesos:** `yolo26s-pose.pt` preentrenado, `imgsz=1280`, `conf=0.25`,
  `kconf=0.5`, lote 1. `entrega_v2` no entrena ningún modelo.
- **Sin entrenamiento.** El TFG mide observación, sensibilidad de permanencia,
  falsas alarmas, cobertura y demora por separado.
- **Una sola decisión** (pesos, umbrales y temporizador) compartida entre
  habitaciones, sin calibración por sala: el suelo es el fotograma completo.
- **Cama/sofá:** cuentan como suelo. Vetar el mueble se midió y se descartó
  porque también silenciaba caídas reales; el solape de la caja con el mueble
  no veta un aviso.
- **Tres particiones:** `calibration`, `acceptance` y `shadow`. No se abre
  `test`, `holdout` ni `test_real`.

## Límites conocidos

- El zoom, la luz o los muebles cambian el aspecto de la escena y no hay
  nada que avise de ello: no existe calibración que revalidar.
- El suelo es todo el fotograma: una cama o un sofá en el encuadre pueden
  producir falsos positivos.
- No hay recall de aceptación de `entrega_v2`: requiere sesiones de `sala_v2`
  que todavía no existen. Las cifras históricas de otros splits no lo sustituyen.
- Sin cámara real no hay medición de latencia de captura ni de apertura del
  stream; solo de software.
- Sin sesiones independientes no hay recall de aceptación; sin permiso no hay
  evidencia de sombra.
- Una primera prueba en casa demuestra funcionamiento, no generalización.

## Qué hay en el paquete

```
entrega_v2/
  src/
    entrega_v2/     runtime (no importa nada de fuera del paquete)
      reglas/       motor: postura.py (estado) y permanencia.py (aviso)
    LEEME.md        mapa de cada módulo del runtime
  scripts/          visores de cámara, vídeos y web
    procedencia/    los dos scripts que generaron los keypoints (copias)
  lanzadores/       probar_web.bat, probar_web_red.bat, probar_web_camara.bat
                    y sus config_red.txt / config_camara.txt
  configs/          perfiles de ejecución (s1280 y demo sintética)
  models/
    pesos/          yolo26s-pose.pt (runtime) y yolo26l-pose.pt (etiquetas)
    yolo26n-pose.pt peso base del cuaderno
  data/             manifiestos, keypoints (22 MB) y dataset (4,5 GB)
  notebooks/        cuaderno de entrenamiento
  assets/videos/    los ocho clips de la prueba
  tests/            suite y fixtures
  docs/             documentación del producto
  archive/          staging local: docs retirados, copias citadas y artefactos
                    (no se entrega)
  NOTICE.md         avisos de licencia
```

### Qué no se entrega

Se queda fuera del zip y se puede regenerar: `.venv/`, `build/`, `dist/`,
`src/*.egg-info/`, `__pycache__/`, `runs/` y `notebooks/mlflow.db` (los crea el
cuaderno al entrenar). `archive/` es un cajón local para lo retirado, con su
motivo en `archive/LEEME.md`: no forma parte del paquete.

`frozen/` es lo único que queda fuera, y el cuaderno lo exige como carpeta
hermana antes de arrancar. El dataset ya copiado en `data/pose_split_v4` (4,5 GB)
viaja dentro, así que `frozen/` no se lee mientras el dataset esté completo: de
ahí solo se reconstruiría si faltase. Ver [data/LEEME.md](data/LEEME.md) y
[models/LEEME.md](models/LEEME.md).

## Documentación

1. [Contrato funcional](docs/SPEC.md).
2. [Protocolo de evaluación](docs/EVALUACION.md), incluido el formato de avisos.
3. [Modelos y origen de los pesos](docs/MODELOS.md).
4. [Fuentes y reutilización](docs/FUENTES.md).
5. [Cumplimiento del enunciado del reto](docs/CUMPLIMIENTO_RETO.md).
6. [Plan por fases para cumplir el reto](docs/PLAN_CUMPLIMIENTO_RETO.md).
7. [Definición operativa de caída](docs/DEFINICION_CAIDA.md).
8. [Guion de defensa de 12 minutos](docs/GUION_DEFENSA.md).
9. [Notebook para entrenar pose con splits_v4](notebooks/entrenar_pose_split_v4_estandar.ipynb).

Los planes y análisis retirados del paquete están en `archive/docs/`, con su
motivo en `archive/LEEME.md`.

## Pendiente de cierre (borrar al entregar)

Lista para el autor, no para el lector del paquete. Se elimina cuando esté hecho.

- [ ] **Renombrar la carpeta a `pose-fall` cuando acabe el entrenamiento** (no
      antes: el cuaderno tiene resuelta la ruta y escribe `runs/`). Después:
      reescribir `data/pose_split_v4/data*.yaml`, borrar `labels/*.cache`
      (guardan rutas absolutas) y revisar las menciones de ruta en este README,
      `docs/`, `scripts/` y `src/LEEME.md`.
- [ ] Oleada B: mover `runs/` y `notebooks/mlflow.db` a `archive/generados/` y
      reinstalar el entorno (`.venv` aún tiene la copia anterior a `reglas/`).
- [ ] Generar el zip sin `.venv/`, `runs/`, `archive/`, `notebooks/mlflow.db` ni
      `__pycache__/`.
- [ ] `docs/DEFINICION_CAIDA.md` §2: la lista numerada salta del 3 al 5.
