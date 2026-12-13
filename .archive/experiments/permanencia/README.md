# Calibración experimental de la geometría de permanencia (aislada, sin integrar)

> Ejecutar con CPU y un hilo, prioridad baja:
> `python experiments/permanencia/calibrar_permanencia.py`
> (salidas en `salidas/`, ignoradas por el `.gitignore` local; informe en `INFORME_CALIBRACION.md`).
> Ninguna configuración funcional de los visores cambia con este experimento.

## Qué se evaluó

Un único replay sombra congelado (TP 352 / FP 60 / FN 41 / TN 199 reproducido) alimenta, por
track, ocho variantes de criterio `FLOOR` de la permanencia multi-track con persistencia demo
de 3 s. «Evaluable» = TP de la sombra cuyo span `LYING` (proxy) alcanza ≥3 s: sin observación
suficiente no existe alerta posible y no se cuenta como fallo de la variante.

| Variante | Alertas TP evaluables | Falsas alertas en no-caídas |
|---|---:|---:|
| `actual_60_1.1` | 129/217 (59,4 %) | 30/259 |
| `multivia_aspecto` | 142/217 (65,4 %) | 30/259 |
| `intermedia_45_0.8` | 166/217 (76,5 %) | 34/259 |
| `multivia_completa` | 171/217 (78,8 %) | 37/259 |
| `intermedia_40_0.6` | 180/217 (82,9 %) | 37/259 |
| `sombra_media_35_0.4` | 185/217 (85,3 %) | 38/259 |
| `bilateral_sombra_35_0.4` | 197/217 (90,8 %) | 45/259 |
| `bilateral_intermedia_45_0.8` | 174/217 (80,2 %) | 37/259 |

Lecturas principales:

- El cuello de botella es el **ángulo de tronco >60°** bajo perspectiva elevada/diagonal
  (en `mcfd__chute08_cam3`: mediana 38,9° en fotogramas `LYING`, aspecto y confianza correctos).
  La variante `actual` deja 43 TP evaluables con acreditado exactamente 0.
- `multivia_aspecto` (actual **o** aspecto ≥1,6 con tronco >35°) **domina a la actual**:
  +13 alertas evaluables con las mismas 30 falsas alertas. Es la mejora gratuita.
- La frontera de sensibilidad/especificidad la forman `multivia_aspecto` → `intermedia_40_0.6`
  → `sombra_media_35_0.4` → `bilateral_sombra_35_0.4`. `multivia_completa` y
  `bilateral_intermedia_45_0.8` quedan dominadas por `intermedia_40_0.6`.

## Candidata recomendada (pendiente de autorización para integrar)

**`intermedia_40_0.6`** (tronco medio >40° y aspecto ≥0,6, con la lógica actual bilateral de
confianza y la misma asociación por track): 180/217 alertas evaluables (83 %) frente a 129/217
de la actual, a costa de 37 frente a 30 falsas alertas en no-caídas (14,3 % vs 11,6 %).
En `chute08` pasa de no alertar a alertar (máx. 3,0 s acreditados).

Alternativas si se prioriza otra cosa: `multivia_aspecto` si no se acepta ninguna falsa alerta
extra sobre la actual; `bilateral_sombra_35_0.4` si se acepta el máximo de sensibilidad
(90,8 % evaluable) a cambio de 45 falsas alertas.

> **Re-medición tras S21 (huecos no abonados):** al eliminar la acreditación de huecos breves,
> la bilateral baja a 193/217 (88,9 %) con 44 falsas alertas y la actual a 122/217 con 29.
> El orden de variantes y la conclusión no cambian; las cifras de la tabla son las originales
> (con abono de huecos) y las nuevas están en `INFORME_CALIBRACION.md`.

**Estado (2026-12-11):** el usuario autorizó integrar `bilateral_sombra_35_0.4` como
configuración *experimental* de permanencia en los visores de prueba (web y cámara), por
priorizar sensibilidad. Los defaults de producción y el camino single-track no cambian.
La semántica sigue siendo «horizontal persistente», no suelo literal: tumbarse en cama o
sofá también acumula hasta que exista el sistema de zonas de la siguiente sección.

## El problema cama/sofá no se resuelve con umbrales

Las falsas alertas ya actuales se concentran en permanencias intencionadas sobre cama de
FallVision (24/60 eventos `sin_caida_intencional_cama` alertan ya con la configuración actual;
30/60 con la bilateral más laxa). Los fotogramas `LYING` de eventos no-caída superan el criterio
actual (62 %) incluso más que los de caídas (50 %): la postura no identifica la superficie.
Aflojar umbrales compra sensibilidad a cambio de acreditar cama/sofá como si fuera suelo.

### Diseño futuro: zonas por cámara (no implementado)

Las cámaras de una residencia serán fijas, así que cabe calibrar por cámara, una vez:

1. **Polígonos normalizados por cámara** (`suelo`, `cama`, `sofá`, …) en una config versionada
   por `camera_id` con su hash; herramienta asistida en el visor para marcar esquinas sobre un
   fotograma representativo.
2. **Evidencia de contacto**: una observación `FLOOR` exigiría postura horizontal *y* contacto
   con la zona suelo (puntos más bajos del cuerpo / centro inferior de la caja dentro del
   polígono, o fracción de keypoints de apoyo dentro), no solo solape de la caja.
3. **Transiciones**: una caída desde la cama cruza de zona cama a suelo; la permanencia solo
   acredita mientras el contacto está en suelo. El detector de caídas sigue siendo
   independiente de zonas.
4. **Validación y deriva**: casos etiquetados por zona para calibrar; si la cámara se mueve,
   la config deja de ser válida (hash de escena/pose de referencia) y se degrada avisando al
   modo actual sin zonas, nunca en silencio.

Hasta disponer de zonas o de etiquetas de contacto, toda mejora de umbrales debe presentarse
como «horizontal persistente», no como «en el suelo» literal.

## Limitaciones

- El denominador «evaluable» usa el span `LYING` de la propia sombra como proxy de tiempo
  observable; no hay instante de caída ni etiquetas de superficie salvo los codificados en el
  `group` (FallVision b/c/s, verificado en el logbook L52) y MCFD `chute` (colchoneta, verificado
  visualmente en `chute08`). El resto de datasets se reporta sin etiqueta de superficie.
- Evaluación con persistencia demo de 3 s; con el contrato de 120 s las tasas de alerta
  serían incomparables entre sistemas sin normalizar por tiempo observable (de ahí el denominador).
- `mediana t-alerta proxy` se mide desde el primer fotograma `LYING` de la sombra del mismo
  track, no desde la caída real (sin anotar).
