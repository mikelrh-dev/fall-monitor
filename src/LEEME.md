# Mapa histórico del runtime (`src/entrega_v2`, archivado)

> Nota de la reestructura: este mapa describe el paquete legado ya archivado,
> no el runtime vigente. Hoy el código vive en `src/fallmonitor/` y se ejecuta
> con los visores de `scripts/` vía `lanzadores/`; no hay CLI activa.
> Se conserva como referencia de cómo se componía la cadena original.

Son 13 ficheros y 3.772 líneas.
Ninguno importa nada del repositorio padre: solo la biblioteca estándar y, para
cámara y entrenamiento, lo que declara `requirements.txt`.

La idea para leerlo: cada módulo responde a **una** pregunta y no sabe del
resto. El estado de una persona es una cosa; decidir que se ha caído, otra; y
pintarlo por consola, una tercera.

## La cadena de datos

```
FrameSource → FramePacket → PoseAdapter → Detection
    → GeometryEvaluator → Observation → FloorTimer → aviso
                Telemetry mide latencias y descartes
                    Pipeline une todo; cli lo expone
```

Un `FramePacket` lleva la imagen y dos relojes. `PoseAdapter` lo convierte en
`Detection` (caja y 17 keypoints con confianza). `GeometryEvaluator` mide el
cuerpo y emite un `Observation` con estado (`FLOOR`, `CLEAR_UPRIGHT`,
`CLEAR_OTHER`, `UNKNOWN`) y motivo. `FloorTimer` acumula ese estado en el
tiempo y emite un aviso único. Nadie más decide nada.

## Resumen

| Fichero | L | Responsabilidad | Lo usan |
|---|---:|---|---|
| `contracts.py` | 319 | Tipos y contrato de la traza | 7 módulos, visores, 7 tests |
| `config.py` | 373 | Validar el perfil y el hash de pesos | `app`, `cli`, `postura` |
| `pose.py` | 199 | Adaptador de Ultralytics | `app`, `cli`, 4 scripts |
| `source.py` | 283 | Captura, relojes y frames viejos | `app`, `cli` |
| `reglas/postura.py` | 294 | Estado por fotograma | `app`, `cli`, visores |
| `reglas/permanencia.py` | 290 | Permanencia, aviso y rearme | `app`, visores |
| `telemetry.py` | 207 | Contadores y p95 de latencia | `app` |
| `app.py` | 370 | Componer la cadena | `cli` |
| `evaluation.py` | 764 | Medir sesiones ya anotadas | `cli` |
| `cli.py` | 601 | Los cinco comandos | `__main__` |
| `__main__.py` | 8 | `python -m entrega_v2` | — |
| `__init__.py` | 17 | Versión y mapa del paquete | `importlib.metadata` |

## Uno a uno

### `contracts.py`

**Qué hace.** Define el vocabulario compartido: `State`, `FramePacket`,
`Keypoint`, `Detection`, `Observation`, `FloorPersistenceEvent` y `Trace`, con
la validación de los campos que importan. También `read_trace`, que lee el JSONL
de una prueba y falla con línea y motivo.

**Si faltara.** Cada etapa inventaría su propio diccionario y el error se
descubriría al final de la cadena, no al principio. Por eso lo importan casi
todos los módulos: no es un fichero de paso, es el contrato.

### `source.py`

**Qué hace.** Abre cámara, vídeo, carpeta o stream y entrega imágenes con reloj
monotónico. Descarta frames viejos si el backend acumula retraso y traduce un
fallo de lectura a `FrameStatus`, nunca a una detección vacía.

**Si faltara.** Se perdería la regla más importante de esta etapa: un fallo no
produce pose. Un `UNKNOWN` honesto vale más que un `FLOOR` inventado.

### `pose.py`

**Qué hace.** Una sola frontera con Ultralytics: `PoseAdapter.detect` devuelve
`Detection` con caja, 17 keypoints y sus confianzas. `detections_from_arrays`
separa el parseo puro para poder probarlo sin GPU, y `PoseModel` es el `Protocol`
que permite inyectar un doble en los tests.

**Si faltara.** `app` tendría que hablar YOLO directamente y los tests
necesitarían tarjeta gráfica.

### `reglas/postura.py`

**Qué hace.** Mide lo que no depende de la escala: ángulo del tronco respecto a
la vertical, aspecto de la caja, extensión de la pierna y solapamiento con la
detección anterior. Traduce esas medidas a `State` y conserva la continuidad del
episodio.

**Si faltara.** No habría forma de decir "está en el suelo" sin usar un detector
que no sabe hacerlo. Es la etapa que convierte píxeles en una descripción del
cuerpo.

### `reglas/permanencia.py`

**Qué hace.** `FloorTimer.update` acumula tiempo acreditado solo cuando el
estado es `FLOOR`, tolera huecos cortos, bloquea avisos repetidos y vuelve a
armarse cuando la persona se levanta. El aviso sale una vez, a los 120 s por
defecto.

**Si faltara.** Cualquier fotograma en el suelo dispararía alarma: estar tumbado
no es haberse caído. Es la mitad de la decisión del proyecto.

### `telemetry.py`

**Qué hace.** Cuenta frames recibidos, descartados, viejos y lecturas fallidas,
mide latencia de punta a punta y calcula p95. No guarda imágenes ni metadatos.

**Si faltara.** `bench` no tendría nada que imprimir y no habría forma de
distinguir "va lento" de "el backend entrega tarde".

### `app.py`

**Qué hace.** `Pipeline` une fuente, pose, postura, temporizador y telemetría en
un ciclo (`step`, `step_if_due`). Encima construye los tres modos: `run_trace`
(demo sintética), `run_camera` (sombra hasta que el operador pare) y `run_bench`
(medición con cadencia). Aquí vive también `DEFAULT_DEMO_TIMING`, espejo de
`configs/demo_synthetic.json`, que un test compara para que no se separen.

**Si faltara.** Cada comando repetiría el orden de las llamadas, y ese orden es
justamente lo que se evalúa.

### `cli.py`

**Qué hace.** Define y ejecuta `doctor`, `demo`, `camera`, `bench` y `evaluate`.
Valida perfil y hash de pesos **antes** de abrir la cámara, imprime en español y
devuelve códigos de salida estables.

**Si faltara.** El paquete no tendría interfaz; los `.bat` de `lanzadores/` y el
README dejarían de funcionar.

### `evaluation.py`

**Qué hace.** El subcomando `evaluate`: lee inventario, anotaciones y avisos,
valida su esquema (clave desconocida = error) y calcula aciertos, demoras,
falsas alarmas por hora y desgloses por escena y sesión, con los hashes de los
tres ficheros en el informe.

**Si faltara.** Se perdería la medición del protocolo F5a; `camera` seguiría
funcionando, pero no habría forma de evaluar una sesión grabada.

### `config.py`

**Qué hace.** Carga y valida el perfil JSON: pesos, umbrales de geometría y
temporización. Rechaza claves desconocidas y verifica el SHA-256 de los pesos
antes de usar la GPU.

**Si faltara.** `doctor` no podría comprobar nada y un perfil con un error de
teclado pasaría desapercibido hasta mitad de la ejecución.

### `__init__.py` y `__main__.py`

**Qué hacen.** 25 líneas de pegamento: versión del paquete, mapa en el docstring
y el `main()` que permite `python -m entrega_v2`.

## El paquete `reglas/`

```
reglas/
  __init__.py       reexporta lo público (una sola puerta)
  postura.py        ¿qué postura hay en este fotograma?
  permanencia.py    ¿lleva suficiente tiempo así?
```

Están separados porque el proyecto mide las dos cosas por separado: la postura
en `val` (85 % con el criterio de aspecto) y el recall por evento, que no mejora
solo por detectar mejor. Un fichero único de 630 líneas haría imposible esa
distinción.

`__init__.py` existe para que el resto del paquete y los visores importen
`from entrega_v2.reglas import ...` y no dependan de cómo se reparte el código
por dentro.

## Reglas, una a una

Estos son los números del paquete tal y como se entrega. `configs/s1280.json` y
`configs/demo_synthetic.json` declaran `geometry: null`, así que el runtime usa
`CRITERIOS_AGNOSTICOS` para la postura y la temporización del perfil para la
permanencia. Si un perfil declarase `geometry`, sus valores sustituirían a los
provisionales.

| # | Regla | Valor por defecto | Qué mide | Qué evita |
|---|---|---|---|---|
| 1 | Una sola persona asociada | exactamente 1 detección | identidad del episodio | mezclar dos personas y transferirles el contador |
| 2 | Confianza de keypoints | `kconf` 0.5 (tronco y piernas) | puntos fiables | calcular un ángulo con puntos inventados |
| 3 | Aspecto de la caja | `box_aspect_min` 1.1 | ancho/alto de la caja | estar de pie o sentado en una silla |
| 4 | Ángulo del tronco | `trunk_angle_max_deg` 60° desde la vertical | inclinación del torso | caminar, agacharse, estar sentado |
| 5 | Extensión de la pierna | `min_leg_extension_deg` 160° | cadera-rodilla-tobillo | “sentado en el suelo” con las rodillas dobladas |
| 6 | Continuidad | `min_association_iou` 0.3 | solape con la caja anterior | saltar a otra persona en un cruce |
| 7 | Permanencia | 120 s de `FLOOR`, hueco máximo 0.2 s | tiempo seguido en el suelo | caída breve con recuperación |
| 8 | Aviso único y rearme | 1 aviso; rearme con 2 s de `CLEAR_UPRIGHT` | ciclo de la alarma | repetir el aviso en cada fotograma |

Las reglas 1–6 viven en `reglas/postura.py` y las 7–8 en
`reglas/permanencia.py`. Los umbrales se ajustan en `configs/s1280.json`
(bloque `geometry` y `timing`) o en `CRITERIOS_AGNOSTICOS` si el perfil no los
declara. La explicación conceptual, con qué sí y qué no cuenta como caída, está
en [`docs/DEFINICION_CAIDA.md`](../docs/DEFINICION_CAIDA.md).

Dos matices que suelen confundirse:

- **`conf` y `kconf` son distintos.** `conf` (0.25 en `s1280`) filtra cajas;
  `kconf` (0.5) filtra keypoints. Subir uno no arregla el otro.
- **No hay regla de zona.** El suelo es el fotograma completo: ni polígonos ni
  veto de muebles. Una cama o un sofá en el encuadre cuentan como suelo, y eso
  es un límite declarado, no un olvido.

Además, si tras el aviso se pierde la asociación, la sesión queda **bloqueada**:
no habrá un segundo aviso automático. El operador puede reiniciarla a mano.

## Qué no hay aquí, y es a propósito

- **Nada de sala**: ni polígonos de suelo, ni perfiles de escena, ni veto de
  muebles. El suelo es el fotograma completo.
- **Nada de entrenamiento**: el cuaderno vive en `notebooks/` y este paquete no
  lo importa.
- **Nada de `utils.py`**: los ayudantes pequeños viven en el módulo que los usa,
  para que cada error siga siendo del módulo que lo lanza (`ConfigError`,
  `ContractError`, `SourceError`…).
- **Nada de descargas**: ni pesos ni modelos; si falta algo, se avisa.

## Cómo comprobarlo

```bash
# Suite completa (sin GPU, cámara ni red)
PYTHONPATH=src python -B -m unittest discover -s tests -p "test_*.py"

# Entorno y pesos, sin abrir cámara
PYTHONPATH=src python -m entrega_v2 doctor --profile configs/s1280.json \
    --weights models/pesos/yolo26s-pose.pt

# Traza sintética: 120 s en el suelo deben dar exactamente un aviso
PYTHONPATH=src python -m entrega_v2 demo --trace tests/fixtures/floor_120s.jsonl
```

Si el paquete está instalado en el entorno activo, los mismos comandos
funcionan sin `PYTHONPATH`. Ojo con un detalle: mientras el `.venv` del paquete
no se reinstale, contiene la versión anterior a la separación de `reglas/`; en
ese caso usa `PYTHONPATH=src` o reinstala con `pip install --force-reinstall --no-deps .`.
