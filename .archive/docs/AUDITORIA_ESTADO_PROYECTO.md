# Auditoría técnica del estado actual (solo diagnóstico, sin cambios)

Alcance: modos cacheado/inferencia/webcam/IP del visor web y de cámara, runtime de
producción, rearme, timestamps, memoria, BATs/deps, aislamiento bilateral, UI y
contaminación entre splits. CPU, solo train vía caché existente, sin inferencias nuevas.
Métricas del detector congeladas verificadas por replay: **TP 352 / FP 60 / FN 41 / TN 199**.
Suite completa: **314 tests OK**.

## Resumen por gravedad

| Sev. | Hallazgo | Evidencia breve |
|---|---|---|
| Alta | La UI afirma «suelo» literal con la variante bilateral, que solo acredita horizontal | Strings «s en suelo», «SUELO DETECTADO», «PERMANENCIA EN SUELO», tarjeta «EN EL SUELO / confirmando caída» |
| Alta | Dos procesos pueden escuchar el mismo puerto y servir código distinto | `ThreadingHTTPServer.allow_reuse_address = 1`; incidente observado: servidor antiguo en 8765 sirviendo código anterior durante una verificación |
| Media | `tolerar_huecos` difiere por BAT: la misma escena acredita o reinicia según el lanzador | Con tolerar: web, web-cacheado, web-cámara. Sin tolerar: web-red, cámara local |
| Media | Tras una alerta, perder la asociación bloquea ese track para siempre; con ID nuevo la misma persona puede re-alertar | Sonda: `ALERTED` → salto de caja → `BLOCKED` permanente con el mismo ID; con ID nuevo, segunda alerta a los 4 fotogramas |
| Media | Semántica de avisos distinta por modo y por bucle | Cacheado registra alertas de la sombra y suma una por vuelta (probado: `_avisos` 1→2 en dos vueltas); inferencia registra permanencias por track; la lista `_alertas` nunca se limpia al cambiar de vídeo aunque `_avisos` sí se reinicia |
| Media | El runtime de producción no usa nada de esto (ni multitrack ni bilateral ni config de visores) | `Pipeline` crea `ShadowRuleEngine()` con defaults single-track y un solo `FloorTimer` |
| Media | Calibración de permanencia validada in-sample | Umbrales elegidos y evaluados sobre los mismos eventos train; denominador «evaluable» proxy de la sombra; FallVision evaluable n=20 |
| Media | Con `tolerar_huecos`, los huecos breves (≤`max_gap`, ausencias incluidas) sí se abonan al volver a `FLOOR` | Semántica preexistente del demo (`FloorTimer._on_floor`), invisible para el operador según el BAT usado |
| Baja | El visor de cámara local imprime segundos de reloj con origen `monotonic` absoluto | `event_ns/1e9` sin referencia (el cálculo interno por deltas es correcto) |
| Baja | El diagnóstico cacheado muestra `confidence_threshold` de los argumentos (0,5), no el del motor (0,15) | Solo afecta al texto mostrado |
| Baja | Los BAT prueban antes una ruta absoluta de `pia-gpu` que el `.venv` del proyecto | En otra máquina cae al `.venv`; `requirements.txt` sí existe y fija versiones, pero `pyproject.toml` declara `dependencies = []` (solo stdlib) |
| Baja | Una excepción del gestor de permanencia en la ruta de stream no está en el `try` principal | Mataría el hilo de esa conexión (el servidor sobrevive y lo imprime), en vez de degradar al último fotograma |
| Baja | `probar_videos.py` sigue en el camino legacy single-track sin sombra ni multi-permanencia | No está entre los modos auditados, pero convive con ellos sin aviso |

## 1. Mismo motor en los cuatro modos (con matices)

Verificado: web cacheado, web inferencia, webcam local e IP web comparten
`crear_motor_prueba()` → `configs/visor_prueba.json` (multi-track, `min_hits=2`) y
`crear_permanencia_multi(..., bilateral_sombra=True)` vía `visor_comun`. No hay copias
del motor en los scripts. Matices:

- El `Procesador` single-track sigue ejecutándose en inferencia/cámara como respaldo
  cuando no hay tracks elegibles; su criterio geométrico es el original (60°/1,1).
- El runtime (`app.Pipeline`, CLI `camera --shadow-rules`) **no** usa este factory:
  defaults single-track, un solo `FloorTimer`. Los resultados de los visores no son
  transferibles a producción sin una integración explícita.
- `tolerar_huecos` no es uniforme entre BATs (tabla arriba).

## 2. Reinicios

Al abrir otro vídeo/evento se recrean captura, procesador, motor sombra, gestor de
permanencia, suavizador y ritmo; al girar el bucle se reinician motor, permanencia,
geometría (en el camino legacy) y ritmo, con sesión nueva. Correcto salvo la lista
de alertas (media, arriba). Al perder la conexión del stream no hay reinicio: el
estado se conserva, lo cual es seguro en vídeo/cacheado (los tiempos son de la fuente)
y en cámara los huecos reales los cortan `max_gap`/timeouts al reconectar.

## 3. Alertas únicas y rearme

- Sombra: un evento por confirmación; puede repetirse si el track se fragmenta
  (ID nuevo tras oclusión) y se repite por vuelta en cacheado (probado).
- Permanencia por track: una alerta por episodio; rearme solo con erguido sostenido
  de la misma asociación. Tras perder la asociación *después* de alertar, el
  temporizador queda `BLOCKED` para siempre en esa sesión (sonda), y con un ID nuevo
  la misma persona puede generar otra alerta (sonda). Es la semántica histórica de
  `FloorTimer` (seguridad ante cambio de objetivo), pero en multi-track conviene
  decidirla expresamente.

## 4. Tiempos no observados

En estricto, `FloorTimer` solo abona intervalos entre `FLOOR` consecutivas de la misma
asociación y las ausencias alimentan `UNKNOWN` por fotograma desde el gestor multi:
sin crédito por huecos. Con `tolerar_huecos` (defecto en tres BAT) el hueco breve se
abona al volver a `FLOOR` si ≤ `max_gap` (0,5 s): semántica demo preexistente, pero
visible en la UI según el lanzador sin ningún indicador.

## 5. Timestamps y FPS

- Cacheado: deltas reales de `timestamp_ns` (cadencia verificada 8,0 fps en navegador).
- Inferencia de vídeo: tiempo sintético por `CAP_PROP_FPS` del contenedor; si ese
  metadato miente, los tiempos del motor derivan (el ritmo de visualización sigue al
  procesado, sin esperas añadidas desde L55).
- Cámaras: deltas de reloj correctos para acreditación; solo falla el texto impreso
  en la cámara local (origen monótono absoluto). Si el procesado va más lento que la
  captura, se descartan fotogramas de cámara (último disponible) y los huecos resultantes
  los cortan `max_gap`/timeouts en vez de acreditarse en estricto.

## 6. Memoria y procesos

- Contextos de permanencia por track: poda probada (30 tracks efímeros espaciados 2 s →
  1 contexto vivo; horizonte por defecto `max(2·max_gap, persistencia)`).
- Contextos sombra: purgados por `active_ids` del tracker. Suavizador: listas del
  tamaño del nº de detecciones. `_alertas`: tope 200 con descarte del más antiguo
  (silencioso). Caché cacheada: solo el evento actual en memoria.
- Riesgo principal de procesos: el puerto reutilizable (alta, arriba) y un lector de
  cámara bloqueado en `VideoCapture.read` cuyo hilo puede sobrevivir al cierre
  (join con timeout); el proceso principal no queda huérfano al cerrar la ventana.

## 7. BAT, rutas y dependencias

Los cinco BAT se sitúan en la raíz del paquete, eligen intérprete por
`%PYTHON%` → `pia-gpu` (ruta absoluta del equipo) → `.venv` → PATH comprobando
import de `cv2`/`ultralytics`, y pasan los pesos por defecto permitiendo sobrescribir
con argumentos finales (`--pesos`, `--dispositivo`, `--puerto` mandan al ir detrás).
`requirements.txt` fija el entorno medido (ultralytics/torch/opencv…); el `pyproject`
solo declara stdlib para el runtime base, lo que puede confundir qué aplica a los visores.
Puertos por defecto: 8765 (web/cacheado), 8080 (red, configurable), 8090 (cámara IP).

## 8. Aislamiento de la variante bilateral

Correcto en lo esencial: el factory exige `bilateral_sombra=True` explícito desde los
visores; por defecto usa el evaluador original; `multi_track_enabled=False` sigue siendo
el default en `configuracion.py`; el runtime no importa el gestor nuevo. Deuda menor:
los umbrales 35°/0,4 viven como constantes en `visor_comun`, no en un archivo de
configuración experimental declarado.

## 9. UI: suelo literal (hallazgo alta)

Con la variante bilateral, «permanencia» es horizontal persistente: cama y sofá acumulan
igual que el suelo (ya ocurría en menor grado con la original). Sin embargo la UI afirma
suelo en varios sitios: `"{acreditado} s en suelo"`, `SUELO DETECTADO`,
`PERMANENCIA EN SUELO` (`visor_comun`), tarjeta «EN EL SUELO / confirmando caída»
(`prueba.html`) y `_texto_estado`. Hasta tener zonas (§6 del diagnóstico del visor) esos
textos deben rebajarse a «horizontal persistente» o llevar la salvedad visible.

## 10. Contaminación entre splits / etiquetas en inferencia

- Sin fugas en inferencia: ningún camino pasa etiquetas al motor (en `probar_web` la
  etiqueta solo se carga como metadato de visualización; en `reglas/` no existe `label`).
- Experimentos: solo caché `train`, `mixed` excluidos de las métricas binarias, splits
  oficiales intactos; las etiquetas se usan únicamente para agregar métricas offline.
- Riesgo metodológico (media, arriba): la calibración de permanencia es in-sample y el
  denominador «evaluable» deriva de la propia sombra; las tasas de la variante bilateral
  son optimistas hasta validarlas con particiones por grupos/sujeto no vistas en la elección.

## Propuestas (sin implementar, por orden)

1. Renombrar en la UI «suelo» → «horizontal persistente» mientras no haya zonas (alta).
2. Guardia de puerto al arrancar (comprobar libre y avisar con el PID) o bind exclusivo (alta).
3. Unificar `tolerar_huecos` en todos los BAT o mostrar el modo activo en la interfaz (media).
4. Decidir la semántica post-alerta ante pérdida de asociación e ID nuevo (media).
5. Unificar la fuente de avisos por modo y limpiar la lista al cambiar de vídeo (media).
6. Declarar la configuración bilateral en un JSON experimental de visores en vez de constantes (baja).
7. Validación de la variante con partición por grupos dentro de train antes de producción (media).
8. Corregir el texto de segundos en cámara local y el `confidence_threshold` mostrado en cacheado (bajas).

Sin cambios de código en esta auditoría; sin commits; métricas del detector verificadas
por replay exacto (TP 352 / FP 60 / FN 41 / TN 199) y suite completa verde (314 tests).

## 11. Resolución (S21, tras autorización posterior)

Corregido sin tocar el detector de caídas ni los umbrales bilaterales (nuevos umbrales en
`configs/permanencia_experimental.json`, exactos 35°/0,4):

1. **UI «suelo» → «horizontal»**: overlay, etiqueta de track, panel y tarjeta web dicen ahora
   «en horizontal» / «horizontal persistente». Estar tumbado en cama o sofá acumula horizontal,
   no suelo literal (limitación documentada).
2. **Guardia de puerto**: sonda sin `SO_REUSEADDR` + servidor con `allow_reuse_address=False`;
   un segundo arranque en el mismo puerto sale con error claro y código 2 (verificado en vivo).
3. **`tolerar_huecos` unificado y sin abono de huecos**: los cinco BAT pasan `--tolerar-huecos`;
   `FloorTimer` conserva el episodio ante dudas breves pero ya **no abona** el hueco al volver a
   `FLOOR` (test actualizado). Impacto medido reejecutando la calibración: bilateral 197→**193/217**
   alertas evaluables (90,8 %→88,9 %) y 45→44 falsas; actual 129→122 y 30→29.
4. **Alertas separadas y deduplicadas**: `tipo` (`caida`/`permanencia`) y `track_id` en cada aviso,
   contadores `avisos_caida`/`avisos_permanencia`, deduplicación por episodio de track en ambos
   mecanismos y registro unificado en cacheado, inferencia, web-cámara y cámara local.
5. **Limpieza al cambiar de vídeo y por vuelta**: `_reiniciar_alertas()` en aperturas y en los
   bucles de ambos modos (contadores, historial e IDs a cero), además de los reinicios existentes.
6. **Bloqueo post-alerta recuperable solo tras recuperación**: el gestor sustituye el temporizador
   bloqueado de un track únicamente cuando observa `CLEAR_UPRIGHT` válido para ese mismo ID
   (empieza de cero, sin transferir acreditación; la persona debe reacumular toda la persistencia
   para re-alertar). Un ID distinto nunca hereda el contador anterior.
7. **Cámara local**: segundos mostrados relativos a un origen monótono explícito; el gestor de
   permanencia entra en el `try` de procesado como el resto.
8. **Confianza mostrada en cacheado**: el diagnóstico usa el umbral del motor (config), no el de
   argumentos del visor.
9. **Excepciones de stream**: un fallo puntual se imprime y se reintenta (0,1 s) en vez de tumbar
   el hilo; los fallos de procesado degradan al último fotograma con `error` visible en la UI.
10. **BAT**: `.venv` del proyecto se prueba antes que la ruta absoluta `pia-gpu` (compatibilidad
    mantenida como respaldo), y todos aceptan `--pesos/--dispositivo/--puerto` finales.

Pendiente y no implementado: zonas suelo/cama/sofá (§6 del diagnóstico del visor, solo diseño),
integración en el runtime de producción (solo plan en `docs/PLAN_INTEGRACION_RUNTIME.md`) y
validación de la variante con partición por grupos no vista durante su elección.
