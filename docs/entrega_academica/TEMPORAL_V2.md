# Coherencia temporal v2 — simulaciones profundas, tolerancias e interfaz

## Alcance y exclusión de holdout

Todo lo de este documento usa la caché **train** de 670 eventos (652 binarios
+ 18 mixtos) y vídeos `dev` de expansion80 para el contraste en vivo. El
conjunto holdout de expansion120 **no se ha usado en ninguna comparación de
esta feature** (ni para resoluciones, ni para tolerancias, ni para perfiles):
queda excluido de cualquier selección de configuración.

## Simulaciones (detecciones idénticas, timestamps originales)

Mismo motor y perfil que la baseline salvo que se indique. `event_ns` es el
original de la caché en todas las variantes salvo `arrival_queue`, donde es
el tiempo de llegada simulado con una cola FIFO (servicio 20–50 ms por frame,
semilla fija) y queda etiquetado como simulado.

| Variante | TP | FP | Perdidas vs regular | Track-ids |
|---|---:|---:|---:|---:|
| regular | 352 | 32 | — | 2479 |
| stride2 fase 0 / fase 1 | 344 / 345 | 29 / 27 | 8 / 9 | 2366 / 2377 |
| stride3 fases 0/1/2 | 331 / 336 / 332 | 28 / 28 / 27 | 22 / 16 / 21 | ≈2330 |
| stall 0,5 s @40 % | 341 | 32 | 11 | 2501 |
| stall 0,75 s @25/40/60 % | 317 / 302 / 307 | 32 / 29 / 31 | 35 / 50 / 45 | ≈3350–3400 |
| stall 1,5 s @40 % | 235 | 27 | 117 | 3159 |
| delay constante +250 ms | 352 | 32 | 0 | 2479 |
| cola de llegada (servicio 20–50 ms) | 350 | 32 | 3 (−1 ganada) | 2486 |
| rejilla con jitter ±20 ms | 348 | 31 | 4 | 2456 |

Lectura:

- La **fase de muestreo apenas importa** a stride 2 (8 frente a 9 perdidas) y
  varía ±5 TP a stride 3, donde todo va mal. El problema es la cadencia
  efectiva, no el alineamiento con la rejilla.
- Un stall de **0,75 s ya es letal** y además fragmenta la identidad: los
  track-ids suben de 2479 a ≈3400. El de 0,5 s también pierde (11), por otro
  mecanismo: la evidencia de movimiento envejece aunque no se supere el
  hueco máximo.
- La **latencia constante no hace nada** (resultados idénticos): lo que daña
  es la irregularidad y los huecos, no el retardo uniforme. La cola de llegada
  y el jitter suave cuestan 3–4 TP, en otro orden de magnitud que los stalls.

## Ablación de tolerancias y validación por duración/posición

Subir las cinco tolerancias de hueco a 1000 ms (tracking, estabilización,
pose-gap y candidatas) recuperaba 26 de las 50 pérdidas del stall de 0,75 s,
pero costaba +1 FP en regular. La ablación separó los grupos:

| Configuración | Regular | Stall 0,75 s @40 % |
|---|---|---|
| Base 750 ms (todo) | TP352 FP32, ids 2479 | TP302 FP29, ids 3397 |
| Solo tracking+estabilización 1000 ms | TP352 FP32, ids 2315 | **TP328 FP31, ids 2354** |
| Solo candidatas/pose-gap 1000 ms | TP352 FP33, ids 2479 | TP302 FP30, ids 3397 |
| Todo a 1000 ms | TP352 FP33, ids 2315 | TP328 FP32, ids 2354 |

El trabajo lo hace el grupo de **tracking+estabilización**. Las tolerancias
de candidata no recuperan nada bajo el stall y cuestan un FP en regular. Por
eso el cambio aplicado es mínimo: solo `tracking.max_gap_ns` y
`stabilization.max_gap_ns` del perfil v1 pasan de 750 a 1000 ms.

Validación del cambio mínimo en duraciones y posiciones (mismos TP base):

| Hueco | Base 750 → tracking/estab. 1000 ms |
|---|---|
| 0,5 s @40 % | 341 → 341 (sin cambio: otra causa) |
| 0,75 s @25 % | 317 → 341 (+24) |
| 0,75 s @40 % | 302 → 328 (+26) |
| 0,75 s @60 % | 307 → 328 (+21) |
| 1,0 s @40 % | 269 → 269 (sin recuperación) |
| 1,5 s @40 % | 235 → 235 (sin recuperación) |

El precipicio se desplaza de ≈0,75 s a ≈0,9–1,0 s. Más allá manda la ventana
de movimiento (1,2 s por defecto): con hueco de 1,1 s ni siquiera la
confirmación posterior llega a tiempo, medido también en el test unitario.

**Identidad tras el hueco.** Menos track-ids no es mejor tracking por sí
mismo, así que medimos la asociación, no el conteo: en eventos multipersona
con stall de 0,75 s @40 %, para cada track presente antes y después del hueco
comprobamos si el centro pre-hueco más cercano es el mismo id. Con 750 ms no
sobrevive ninguna identidad común (0 asignaciones). Con 1000 ms hay
**330/330 asignaciones** cuyo vecino más cercano es el mismo id, con
desplazamiento medio del mismo id de 36,5 px en esos eventos. Es una
aproximación por proximidad (no hay ground truth de identidad en la caché),
pero descarta la explicación contraria: los ids conservados no son fusiones
con otra persona cercana en esta muestra. Cruces con desplazamiento mutuo
grande seguirán siendo ambiguos a cualquier tolerancia.

## Incoherencia motor-interfaz corregida: el chip «Se recuperó»

En el visor, la pastilla verde «Se recuperó (ya no está en el suelo)» aparecía
mientras el banner mostraba CAÍDA DETECTADA con `recuperacion_no_observada`
(sigue tendida). La causa está en `assets/web/prueba.html`: la condición era
`razon.includes("recuper")`, que también casa con `recuperacion_no_observada`.
Ahora exige `recuperacion_observada` o `rearme_observado` exactos. El chip
sigue saltando cuando el motor de verdad observa recuperación o rearme.

## Validación en vivo tras los cambios (Playwright, vídeos completos)

Visor web ordinario, inferencia CUDA real a 1280, conf 0,10, objetivo 15 FPS,
perfil `motor_simple_v1` ya con las tolerancias nuevas. Dos vídeos completos
en bucle, sin caché:

| Vídeo | Antes (750 ms, chip viejo) | Después (1000 ms, chip corregido) |
|---|---|---|
| GMDCSA24 Fall 17 (fall) | CAÍDA DETECTADA, aviso de caída + permanencia; chip «Se recuperó» verde visible en falso | CAÍDA DETECTADA (3,2 s) + permanencia a los 6,1 s; **sin chip de recuperación**; proceso 14,8 fps |
| fallvision B_M_12 (not_fallen) | SIN CAÍDA, acostado, permanencia contando | SIN CAÍDA, acostado, avisos 0, proceso 14,6 fps |

Capturas: `capturas/v3_fall_tol1000.png` y `capturas/v3_adl_tol1000.png`.
La reproducción no inyecta stalls (el fichero no tiene apagones), así que el
efecto del hueco se midió en simulación y el de la interfaz en vivo; el
resultado del motor sobre estos vídeos no cambia, que es la regresión que
había que descartar. Suites: tests nuevos en verde y suite completa con los
mismos 4 fallos conocidos.

## Lo que queda abierto en lo temporal

- El stall de 0,5 s sigue perdiendo 11 caídas con cualquier tolerancia: la
  ventana de evidencia envejece antes de expirar el hueco. Atacarlo exige
  mirar las referencias de movimiento, no solo los huecos.
- A partir de ≈1 s no recupera nadie con este perfil, por la ventana de
  movimiento. Subirla es otro experimento con su propio coste en FP.
- La frecuencia real de huecos y stalls en cámara (MJPEG/red) sigue sin medir
  sin una sesión física; el protocolo de grabación/replay sincronizado es T4.

## Flash visible de fantasmas de 1–2 frames (corregido solo en dibujo)

En `Fall_05` de GMDCSA24 aparecía en un frame suelto una caja fantasma sobre
el panel floral derecho. Medido sobre la caché: seis tracklets secundarios
de 1 frame (y uno de 2) con confianza 0,10–0,29 y aspecto ancho (1,05–1,66)
en las marcas 1,54 / 4,42 / 5,02 / 6,67–6,90 / 7,74 s, frente a la persona
real (151 frames, confianza 0,88). La retención visual de recién nacidos no
los tapaba porque su conjunción exige aspecto <1,0; estos fantasmas son
anchos. En toda la caché hay 363 de estos flashes (1–2 frames, anchos, conf
<0,72) en 157/670 eventos.

Corrección aplicada exclusivamente en `FiltroEstaticoPistas.visible()`:
todo track con menos de 3 observaciones y confianza media <0,72 no se dibuja,
sea cual sea su aspecto. `actualizar()` (admisión al motor), tracking,
reglas de caída y permanencia no cambian. Verificado:

- En Fall_05 los seis flashes pasan de visibles (1, 0, 1, 1, 2, 1 frames) a
  **0 frames visibles**; la persona real se dibuja desde el frame 0 (151/151).
- Retraso visual medido: detecciones fiables (conf ≥0,72) se dibujan al
  instante; un humano con confianza inicial baja se incorpora al dibujo en
  su tercer frame (≤133 ms a 15 FPS), sin parpadeo posterior.
- Replay670 idéntico (352/32, episodios 479, gold 124→12): la vía de dibujo
  no alimenta ninguna decisión; los únicos consumidores de `visible()` son
  `detecciones_visibles` en los visores web/cámara.
- Playwright en vídeos completos de tres conjuntos (ADL fallvision sin
  caída, caída GMDCSA24 Fall 17 y Fall_05): esqueletos dibujados normales,
  caídas confirmadas igual que antes y ningún fantasma en las capturas
  `capturas/v4_*_flashfix.png`.

Quedan fuera, deliberadamente, los fantasmas anchos de 3+ frames (390
tracklets en la caché, muchos personas tumbadas reales): sin una evidencia
que los separe con seguridad, perseguirlos arriesga el proyecto para ganar
cosmética.
