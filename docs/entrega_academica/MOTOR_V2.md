# Motor v2 — fallos agrupados por causa común (T5/T6)

Análisis sobre el replay train670 con el perfil actual (incluye tolerancias
de tracking/estabilización a 1000 ms de T3). Holdout excluido de toda
selección: solo train/cache y vídeos dev de expansion80. Scripts y JSON en
`…\entrega-v2-checkpoint\analisis_fallos_v2.py/.json`.

## FN (41) por categoría/dataset

| Categoría | gmdcsa24 | fallvision | le2i | mcfd | Total |
|---|---:|---:|---:|---:|---:|
| Sin candidatura (nunca candidata) | 2 | 10 | 1 | 0 | 13 |
| Candidata sin confirmar | 1 | 14 | 6 | 1 | 22 |
| Candidata caducada | 1 | 0 | 3 | 2 | 6 |

Dos subfamilias dentro de los FN de fallvision/le2i:

1. **Evidencia de postura pobre**: fracción UNKNOWN alta (0,55–1,0) y razón
   dominante `pose_no_fiable`. La estabilización no fija postura y la
   activación nunca llega o no se sostiene. Es el grupo mayoritario.
2. **Señales de activación por debajo de umbral con postura conocida**:
   serie `B_D_0014–B_D_0017` (fracción UNKNOWN 0,07–0,33, 1–2 tracks): la
   postura se conoce, pero descenso/velocidad no alcanzan los umbrales del
   perfil. Son caídas de poca altura en imagen (cama), donde el descenso de
   cadera proyectado es pequeño.

Variantes medidas para atacar el grupo 1/«caducada» (mismas detecciones):
subir `candidate_unknown_tolerance` a 1500 ms no cambia nada (352/32);
`candidate_timeout` a 8 s gana exactamente **1 TP** sin coste en FP. Un solo
evento no es evidencia suficiente para tocar el perfil; se mantiene como
está y la variante queda registrada por si un análisis futuro con más casos
justifica revisarlo.

## FP (32) por familia de evento

La activación del motor simple no expone `activation_source` en el evento que
devuelve `update` (solo timestamps y sesión), así que la agrupación es por
familia de evento/dataset, no por fuente interna:

| Familia | FP |
|---|---:|
| le2i Home_02 vídeos 41–60 (misma sala/sujeto) | 11 |
| urfall adl-* | 10 |
| gmdcsa24 Subject_3 ADL | 4 |
| fallvision nf_* | 4 |
| le2i Office_23 | 1 |
| gmdcsa24 otros ADL / fallvision B_M_02, B_D_0008 | 3 |

Todos son actividades cotidianas sin caída: sentarse, tumbarse y moverse en
cama/sofá. Es la familia F5 conocida, sin regla generalizable nueva sin
repetir experimentos ya descartados en la v1. Los 4 tests rojos de la suite
pertenecen a esta familia pero ejercitan el `FallDetector` acumulativo con
configuración de visor (`visor_prueba.json`), no el motor simple: conviene
no atribuirlos al perfil habitual.

Duplicados: solo 1 FP tiene 2 episodios y ningún FP llega a 3. Los eventos
con ≥3 episodios son 6 caídas de edf (clips con caídas repetidas), no un
problema de re-disparo general. Episodios prematuros (primer episodio en el
primer 10 % del evento) hay 25 TP, pero en mcfd la caída empieza pronto por
diseño del clip; sin anotación de inicio de caída es solo una cota, no un
conteo de errores. Fragmentación: hay ≥5 track-ids en 104 eventos fall de
mcfd, pero ese conteo incluye todas las personas y fondos de escenas
multipersona; no mide la fragmentación de la persona principal.

## Excepción SENTADO con evidencia nueva (stall)

| | Regular | Stall 0,75 s @40 % |
|---|---:|---:|
| Pareada (actual) | TP352 FP32 | TP328 FP31 |
| Stock (sin excepción) | TP359 FP38 | TP334 FP36 |

Bajo stall la excepción pierde 6 TP y ahorra 5 FP, prácticamente el mismo
intercambio que en regular (−7/+6). No hay amplificación del daño por los
huecos ni beneficio nuevo: **se mantiene** la decisión T9 de la v1 con el
coste ya documentado (caídas frontales desde sentado con poco descenso de
cadera en imagen).

## Supresión de humanos inmóviles por el filtro de fantasmas

Comprobado a nivel de `FiltroEstaticoPistas` (secuencia sintética 10 s @15 FPS):

| Escenario | Resultado |
|---|---|
| Sentado (bbox 80×140), conf 0,65, quieto | Admitido 6/150 frames; suprimido desde 0,4 s; no visible al final |
| Sentado, conf 0,85, quieto | Admitido siempre |
| Sentado, conf 0,65, deriva 25 px/s | Suprimido a los 0,4 s y liberado al crecer el rango (147/150) |
| Tumbado (aspecto >1), conf 0,65, quieto | Admitido siempre |
| De pie, conf 0,65, quieto | Igual que sentado estrecho: suprimido |

Es decir: un humano sentado o de pie, inmóvil y con confianza media <0,72 en
una caja estrecha (aspecto <1) queda suprimido por diseño, aunque sea real.
La liberación por movimiento/confianza/aspecto funciona.

¿Se puede liberar por evidencia de keypoints sin reintroducir fantasmas?
Medido sobre la caché: los 2 sospechosos gold (Fall_07/ADL_07) tienen
`kp_vis` 12,0–13,4, confianza de keypoints 0,64–0,68 y dispersión 0,73–0,79,
indistinguibles de los 14 sospechosos «otros» con pinta de humano inmóvil
(kp_vis ≥11, ≥4 s). Una liberación por keypoints readmitiría los fantasmas
gold. **Descartada por medición.** La limitación queda declarada: durante la
supresión el humano inmóvil no entra al motor (sin contexto ni permanencia
visible); si después se mueve o cae, la liberación por movimiento lo
readmite en el mismo frame, pero el historial previo se ha perdido.

## Conclusión T5/T6

Ningún cambio de código nuevo en esta tarea: la única palanca con evidencia
era tracking/estabilización (T3). Los FN dominantes son de evidencia de
postura y de señales bajo umbral en caídas de poca altura proyectada; los FP
son la familia voluntaria conocida. Ambos se quedan documentados como
limitaciones, sin reglas por vídeo ni por error.
