# Resumen transferible — cierre investigación detecciones fantasma (para el agente principal)

**Decisión: NO incorporar R3/R3-lite, ResNet18, GroundingDINO ni ningún otro
validador visual al runtime.** Investigación cerrada. Todo el material vive
fuera de los repos en esta carpeta (`fall-ghost-investigation-20261212/`).

## Qué se midió, sobre qué versión (leer antes de aplicar cifras)

- Medido sobre copia aislada por `git archive` del commit **`18a47ec`**
  (motor simple, perfil `motor_simple_v1`), baseline reproducido exacto
  **363 TP / 37 FP / 30 FN / 512 episodios** sobre caché 15 FPS `f2d423dc…`.
- La referencia actual del worktree simplificado es **`774c58e`**, que difiere
  de `18a47ec` solo en `src/entrega_v2/reglas/motor_simple.py`
  (+122/−41, «coherencia temporal de evidencia, recuperación, caducidad y
  herencia»). **Las cifras de episodios de este paquete corresponden a
  `18a47ec`; antes de usarlas sobre `774c58e` hay que re-medir su baseline.**
  Lo que sí es independiente del motor: las cajas duplicadas/fantasma viven
  en la caché de YOLO (pesos `62bb56ea…`), no en la versión del motor.
- En el motor acumulativo C2 (@8 FPS) la puerta R3-sombra dio 350/47 vs
  baseline 352/47: conclusión idéntica (sin beneficio, FP intactos).

## Hallazgo que cambia la prioridad

Los 166 episodios «extra-origin» del motor simple **no son fantasmas**:
revisión visual de los 125 eventos (láminas en `paquetes_revision/`):

| Etiqueta visual | Eventos | Episodios |
|---|---:|---:|
| Persona principal real (el sujeto que cae) | 108 | 141 |
| Duplicada / fragmentada (misma persona, 2 cajas) | 14 | 14 |
| Incierto (pendiente humano) | 3 | 11 |
| **Mueble/objeto confirmado** | **0** | **0** |

El «extra» era un artefacto de nuestro proxy (primario = tracklet más largo;
suele ganar un espectador quieto). El tracker del motor confirma al sujeto
correctamente en esos 141 episodios.

## Los 14 casos duplicada/fragmentada (accionable real, si acaso)

Todos en FallVision salvo dos; patrón: YOLO emite dos cajas solapadas sobre
la misma persona tumbada (IoU 0,25–0,70) y el motor confirma episodio por
track. 4 de ellos están en eventos `not_fallen` (persona tumbada voluntaria:
FP de episodio, no de mueble).

| # | Evento | Label | Ep. | Solo-extra | Len track | det₁ | IoU vs primario | Lámina |
|---|---|---|---|---|---|---:|---:|---|
| 6 | `fallvision__f_raw_b_1__B_D_0007_resized` | fall | 1 | sí | 13 | 0,228 | 0,669 | sheet_02 |
| 20 | `fallvision__f_raw_b_2__B_N_192_resized` | fall | 1 | sí | 7 | 0,224 | — | sheet_04 |
| 21 | `fallvision__f_raw_b_2__B_N_194_resized` | fall | 1 | sí | 33 | 0,179 | 0,292 | sheet_04 (fragmentada) |
| 28 | `fallvision__f_raw_b_4__B_M_104` | fall | 1 | sí | 11 | 0,493 | 0,693 | sheet_05 |
| 29 | `fallvision__f_raw_b_4__B_M_109` | fall | 1 | no | 10 | 0,105 | 0,582 | sheet_05 |
| 31 | `fallvision__f_raw_b_4__B_M_118` | fall | 1 | no | 15 | 0,370 | 0,515 | sheet_06 |
| 32 | `fallvision__f_raw_b_4__B_M_119` | fall | 1 | sí | 3 | 0,531 | 0,695 | sheet_06 |
| 67 | `fallvision__nf_raw_b_1__B_N_117_resized` | not_fallen | 1 | sí | 45 | 0,163 | 0,446 | sheet_12 |
| 68 | `fallvision__nf_raw_b_1__B_N_120_resized` | not_fallen | 1 | sí | 30 | 0,159 | 0,628 | sheet_12 |
| 69 | `fallvision__nf_raw_b_1__B_N_129` | not_fallen | 1 | no | 26 | 0,102 | 0,425 | sheet_12 |
| 70 | `fallvision__nf_raw_b_1__B_N_130` | not_fallen | 1 | no | 35 | 0,210 | 0,303 | sheet_12 |
| 71 | `fallvision__nf_raw_b_4__B_D_0008_resized` | not_fallen | 1 | sí | 19 | 0,103 | 0,251 | sheet_12 (fragmentada) |
| 73 | `le2i__Office_video_16` | fall | 1 | sí | 106 | 0,738 | 0,664 | sheet_13 |
| 122 | `mcfd__chute15_cam1` | fall | 1 | no | 127 | 0,520 | 0,692 | sheet_21 |

Causa probable: en postura tumbada YOLO segmenta el cuerpo en dos cajas
(superior/inferior o completa/parcial) con confianza a menudo baja en la
segunda (0,10–0,23 en los de ADL). El perfil simple ya trae grouping +
herencia; aun así confirma por track. Si se trabaja algo, que sea ahí
(conteo de episodios), no en validación visual.

## Matices que no deben perderse

1. **Persona real ≠ caída correctamente confirmada.** Que el origen sea una
   persona real valida la *detección*, no el *evento*: una persona tumbada
   voluntariamente (casos `not_fallen` de arriba) es un FP de episodio
   aunque la detección sea perfecta. Los 141 episodios «principal real»
   caen en eventos `fall` (bien), pero la clase del evento la sigue
   decidiendo el motor, no esta auditoría.
2. **Sin muebles en alertas de caída ≠ sin falsas alertas de permanencia.**
   La permanencia no se evaluó en estos replay (solo el motor de caída).
   Los fantasmas gold de S30 (silla estática de pie) ni siquiera cumplen el
   criterio FLOOR teórico, pero tracks fantasma o duplicados *podrían*
   acumular permanencia en los visores: no medido. No afirmar lo contrario.
3. **El problema fantasma queda reducido en prioridad, no resuelto.**
   Siguen existiendo en pantalla los 3 tracks gold de S30 (nunca confirmaron
   caída), las cajas duplicadas de arriba, y tracks secundarios sin
   etiquetar en general (el proxy «extra» del linker no es verdad de campo).

## Pendiente humano (único cabo suelto)

3 eventos `incierto` (11 episodios): `edf__peter_view2_rgb_peter_view2_rgb`
(fall), `mcfd__chute14_cam6` (fall), `urfall__fall-17` (mixed) — láminas 01 y
21. En las imágenes se intuye persona en los tres; no se certifican. Si la
revisión humana hallara un mueble, el techo sería 11/512 episodios (2,1%).

## Artefactos (ruta base: esta carpeta)

- Informes: `INFORME_FANTASMAS_YOLO.md`, `INFORME_A1_CUARENTENA.md`,
  `INFORME_CONSOLIDADO_R3.md`, `INFORME_R3LITE_MOTOR_SIMPLE.md`,
  `INFORME_VALIDACION_VISUAL.md`, `INFORME_PRUEBA_VIABILIDAD.md`,
  `INFORME_REVISION_166.md`, `CIERRE_R3.md`, `CIERRE_VIABILIDAD_VISUAL.md`.
- Etiquetas/evidencia: `paquetes_revision/etiquetas_auditoria.csv`,
  `manifiesto_paquetes.csv`, `sheet_01…21.png`;
  `resultados_visual/episodios_extra_origin.csv`.
- Scripts y resultados: `scripts/` (8 scripts, 1 sin ejecutar:
  `generar_paquetes_e0.py`), `resultados*/`, `MANIFIESTO.sha256`.
- Copia aislada del motor medido: `motor-simple-18a47ec/`.

**Recomendación final al agente principal**: no tocar el runtime por esta
línea. Si en el futuro se reabre, el orden es: (1) revisión humana de los 3
inciertos, (2) re-medir baseline en `774c58e` antes de comparar nada,
(3) solo entonces valorar deduplicación de episodios por caja duplicada.
