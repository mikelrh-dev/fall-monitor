# Plan de cumplimiento del reto · revisión 2

Fecha: 2026-12-09. **Estado: planificación. No se ha entrenado, no se ha abierto
`test`, no se ha tocado ningún notebook de la profesora y no se ha cambiado el
runtime por defecto.**

Esta revisión sustituye al plan anterior. Cambios de alcance decididos por el
usuario:

- **Fuera:** vídeos sintéticos, cuota 70/15/15, demo en webcam y paquete de
  entrega. La demo y el paquete los prepara el usuario.
- **Dentro:** definición de caída, guion de defensa, notebook propio, medición,
  entrenamiento si se autoriza y una sola regla para cualquier sala (el suelo
  es el fotograma completo; no hay calibración).
- **Split:** el mejor disponible, no el que impone el PDF.

## 1. Qué se ha hecho ya

| Documento | Estado |
|---|---|
| `docs/DEFINICION_CAIDA.md` | Escrito: caída atendible = 120 s en suelo elegible |
| `docs/GUION_DEFENSA.md` | Escrito: 12 minutos, demo, fallback y preguntas |
| `docs/CUMPLIMIENTO_RETO.md` | Auditoría de lo que falta |

La definición y el guion no dependen del entrenamiento. Se pueden usar aunque
el `best.pt` existente no llegue a validarse para la entrega.

## 2. Split elegido

No se usa 70/15/15. El pool de vídeos de clase no está disponible y forzar esa
cuota daría un test pequeño y poco informativo. Se usa el mejor reparto
disponible para cada pregunta:

| Reparto | Para qué | Por qué |
|---|---|---|
| `split_v3` train/val | Antecedente de entrenamiento | 0 cruces de sujeto; train 20 grupos/457 positivos; val 4 sujetos/352 segmentos. Sustituido por `splits_v4` (ver abajo) |
| `splits_v4` train/val | Entrenar y elegir época | 0 eventos compartidos entre train y val: mcfd va por chute completo, no por cámara |
| `sala_v2` | Aceptación prospectiva | `calibration`/`acceptance`/`shadow`; separa sesiones y personas |
| `splits_v2` | Antecedente canónico | No es la partición de v2; no se usa para aceptación |
| `splits_v4_estricto` | Descartado | Selección y grupos cruzados; no es evaluación independiente |
| `test` de cualquier split | **No se abre** | `AGENTS.md` lo prohíbe; sin test no hay cifra final |

Matiz importante: `split_v3` val ya se usó para seleccionar variantes. Sirve
para **entrenar y elegir época**, no para presentar una aceptación
independiente. La aceptación es `sala_v2`, y hoy no tiene sesiones.

## 3. Viabilidad del entrenamiento

### 3.1. Hardware

- RTX 4060 Laptop GPU, 8 GB.
- `torch 2.14.1+cu132`, CUDA disponible.
- `ultralytics 8.4.218`.

No hay problema de cómputo para un pose nano/small.

### 3.2. El `best.pt` que ya existe

No hay que empezar de cero para tener un artefacto entrenado. El peso
`models/pesos/yolo26n_pose_ft_n640.pt` coincide exactamente con el `best.pt`
del run `mlruns/1/f4eab7650e014d2f8d7f76b2b31751d6`:

- SHA-256: `77fff749f64c07e2f82a88a986e0ef90722d4d033d233c3e78c55f065ed14a13`;
- 40 epochs, 640 px, batch 8, `freeze: 10`, 421 s;
- 283 imágenes de train y 59 de val;
- última epoch registrada: caja mAP50 0,925 y pose mAP50 0,820.

Lo que impide presentarlo sin más como `best.pt` de entrega:

- el train contiene 129 imágenes de `omnisyn` (45,6 %), sintéticas;
- las etiquetas de `work/pose_finetune` son en su mayoría pseudo-etiquetas;
- el run no tiene `meta.yaml`, `params` ni `metrics`; solo `args.yaml` y
  `results.csv`;
- v2 no lo usa y no se ha comparado con `s@1280`.

Por tanto hay dos caminos: **medir el existente** (rápido, sin entrenar) o
**reentrenar limpio** (necesita A1 y etiquetas humanas).

### 3.3. Tiempo medido

Hay una referencia real en el repositorio: el fine-tune
`yolo26n_pose_ft_n640.pt` se entrenó con **283 imágenes de train y 59 de val,
40 epochs, en 421 s** (≈7 min) en esta máquina.

Estimación proporcional, sin contar carga de datos ni aumentos:

| Tamaño train/val | 40 epochs | 80 epochs |
|---|---:|---:|
| 300 / 60 | 7–8 min | 15–16 min |
| 600 / 120 | 15–17 min | 30–34 min |
| 1.000 / 200 | 25–30 min | 50–60 min |

Tres corridas de 600 imágenes y 80 epochs: **1,5–2 h de GPU**. El coste real no
es la GPU.

### 3.3b. El split completo no cabe en 7 minutos

La referencia de 421 s es para 283 train / 59 val, no para el split completo.
La versión materializada de `splits_v3.csv` tiene:

- train: 1.132 ventanas, **20.452 frames**;
- val: 119 ventanas, **6.933 frames**;
- total: **27.385 frames por epoch**.

El cuaderno de esta entrega ya usa `splits_v4.csv`, que cambia solo mcfd: 1.228
ventanas en train y 135 en val, sin `omnisyn`. El número de fotogramas por epoch
sube un tercio, así que el argumento de esta sección sigue valiendo y con más
motivo.

Escalando desde el run medido de `n@640` (10,5 s/epoch para 342 frames):

| Modelo / resolución | 1 epoch | 40 epochs |
|---|---:|---:|
| `n@640` | 14 min | 9,4 h |
| `n@1280` (≈4× píxeles) | **56 min** | **≈37 h** |
| `s@640` (≈2,5× `n`) | 35 min | 23 h |
| `s@1280` (≈4× píxeles) | **2,3 h** | **≈90 h** |

Rango razonable para `s@1280` completo: **75–110 h** (3–5 días seguidos),
dependiendo de batch, `freeze`, augmentations y si el 8 GB obliga a bajar el
batch. No incluye paradas, reintentos ni evaluaciones extra.

Para `n@1280` completo, el rango es **30–45 h** (1,5–2 días). El `n` tiene menos
capacidad, pero a 1280 puede compensar parte de la pérdida de resolución sin
pagar el coste de `s`; es el mejor compromiso si no se quiere invertir 90 h.

Si se reduce el train:

| Frames train | `s@1280`, 40 epochs |
|---|---:|
| 1.000 | ≈3,5 h |
| 2.000 | ≈7 h |
| 5.000 | ≈17 h |
| 20.452 (completo) | ≈90 h |

Con `imgsz=640` y el split completo, `s` baja a ≈23 h; sigue siendo un día
entero, no una tarde.

**Conclusión:** para una primera prueba, no lanzar `s@1280` sobre 20k frames.
Medir 1 epoch o entrenar un subconjunto estratificado; si la señal aparece,
entonces valorar el completo. La GPU no es infinita y el split completo no es
un experimento de 7 minutos.

### 3.4. El cuello de botella son las etiquetas

Estado real de los datos:

- `datasets/pose/v1`: 560 frames, pero `PROCEDENCIA.json` dice
  `entrenable=false`; son pseudo-etiquetas de `yolo26n-pose`.
- `datasets/etiquetar/v1`: 590 imágenes, 530 labels; `dataset_train_v1.csv`
  marca **590/590 como `origen_label=pseudo`**.
- `datasets/etiquetar/v2`: 186 imágenes, solo **17 labels** locales.
- `work/pose_finetune`: 283/59, pero se construyó con esos datos y el
  fine-tune usó un 45,6 % de `omnisyn`; no es una base limpia.
- No hay un conjunto de pose **humano** suficiente y trazable.

Conclusión:

- **Viable técnicamente:** sí; la GPU entrena en minutos.
- **Viable científicamente con los datos actuales:** **no**. Entrenar con
  pseudo-etiquetas es destilar el modelo contra sí mismo. El `best.pt` sería
  un artefacto, no una mejora demostrable.

### 3.4b. Actualización: el cuaderno ya no usa `n@640`

El cuaderno de `notebooks/entrenar_pose_split_v4_estandar.ipynb` se ha reescrito para
leer `keypoints_l1280_split_v4`, que son predicciones de `yolo26l-pose` a 1280, y
para dejar fuera `omnisyn`. Son **809 eventos** (674 train / 135 val) y **31.584
fotogramas**, con el 84 % con pose detectada. Los datos están copiados en
`data/`, así que el cuaderno no depende de `work/` ni de `datasets/`.

El reparto es `splits_v4` y no `splits_v3` porque en v3 cada chute de mcfd tenía
una cámara en `train` y otra en `val`: la misma caída en los dos lados. En v4 las
ocho cámaras de un chute caen juntas. Se pierde la prueba de «cámara nueva», que
v3 sí hacía, así que el `val` de mcfd mide generalización a eventos nuevos, no a
puntos de vista nuevos.

Esto cambia la naturaleza del ejercicio: ya no es el modelo imitándose a sí
mismo a peor resolución, sino destilación de un modelo grande en uno pequeño.
Sigue sin ser una mejora demostrable frente a `l@1280`, porque el alumno no
puede superar a su profesor; lo que se puede defender es el coste de
inferencia, no la precisión.

### 3.5. Coste de etiquetar

Para un mínimo defendible hacen falta **300–500 frames humanos**, cubriendo:

- de pie, a dos distancias;
- sentado en silla y en suelo;
- tumbado en suelo despejado y delante de la cama;
- tumbado en cama/sofá;
- transición y oclusión parcial;
- negativos de ADL.

Estimación:

| Modo | 300 frames | 500 frames |
|---|---:|---:|
| Etiquetado desde cero, 1–2 min/frame | 5–10 h | 8–17 h |
| Corregir preanotación, 30–60 s/frame | 2,5–5 h | 4–8 h |
| Control de calidad (+20 %) | +1–2 h | +1,5–3 h |

Si el profesor ya entrega las fotos etiquetadas de la clase, este coste
desaparece. Si no, es el trabajo que decide si el entrenamiento es viable.

### 3.6. Escenario mínimo

| Escenario | Datos | GPU | Calendario realista |
|---|---|---|---|
| Mínimo | 300 frames humanos + 40 epochs + 1 corrida | ~10 min | 1 día de etiquetado + 1 h de medida |
| Recomendado | 500 frames + 80 epochs + 2–3 corridas | ~1 h | 2–3 días |
| Completo | 1.000 frames + 80 epochs + comparación | ~2 h | 3–5 días |

No garantizo que `best.pt` supere a `yolo26s-pose` a 1280. Con 300–500 frames
es probable que no. El objetivo del entrenamiento es **cumplir el artefacto y
medirlo**, no prometer una mejora.

## 4. Fases revisadas

### F0 — Definición y guion

**Hecho.** `DEFINICION_CAIDA.md` y `GUION_DEFENSA.md`.

### F1 — Auditoría de etiquetas y dataset de pose

**Sin autorización de entrenamiento.**

- Confirmar qué frames tienen etiqueta humana y cuáles pseudo.
- No usar `datasets/pose/v1` tal cual.
- No usar `work/pose_finetune` como base limpia.
- Construir `work/pose_reto_v1/` solo con etiquetas humanas.
- Separar train/val por vídeo/sujeto de `split_v3`; no por frame.

**Salida:** `docs/AUDITORIA_ETIQUETAS_POSE.md` y `work/pose_reto_v1/data.yaml`.
**Puerta:** hay al menos 300 frames humanos y 0 cruces de sujeto.
**Si falla:** no se entrena; se declara que no hay un `best.pt` nuevo defendible
(el existente sigue siendo un artefacto histórico).

### F2 — Congelar el split de entrenamiento

**Sin abrir test.**

- Usar `split_v3` train/val para entrenamiento y selección.
- Documentar que val está reutilizado y no es aceptación.
- No usar `splits_v4_estricto` ni `splits_v2` para elegir.
- No abrir `test`.

**Salida:** `docs/SPLIT_ENTRENAMIENTO.md` con recuentos y hashes.
**Puerta:** 0 cruces de sujeto y el test sigue cerrado.

### F3 — Notebook y entrenamiento

**Requiere A1 para reentrenar.** Medir el `best.pt` existente no requiere A1.
Si faltan frames, requiere A5.

- Crear `entrega_v2/notebooks/10_pose_reto.ipynb`; no tocar
  `docs/notebooksPropuestas/`.
- El notebook debe:
  1. auditar el dataset;
  2. mostrar train/val;
  3. entrenar o fine-tunear;
  4. guardar `best.pt`;
  5. calcular SHA-256;
  6. mostrar métricas de `val` (caja y keypoints);
  7. escribir una model card.

- Empezar con `yolo26n-pose` o `yolo26s-pose` a 640; probar 1280 solo si hay
  memoria y tiempo.
- 40 epochs para la primera corrida; 80 solo si hay señal.

**Atajo sin A1:** el notebook puede limitarse a cargar
`models/pesos/yolo26n_pose_ft_n640.pt`, verificar su hash, reproducir su
`val` y documentar que no se reentrena. Eso no lo convierte en un modelo
limpio, pero permite medirlo y decidir.

**Salida:** notebook ejecutado, `best.pt` (nuevo o existente), `MODEL_CARD.md`,
curvas y métricas.
**Puerta:** `best.pt` reproducible, con hash y métricas de `val`.
**Rollback:** pesos nuevos en `runs/pose/reto_v1/`; si no pasan, no se integran.

### F4 — Medir `best.pt` y decidir

**Requiere A1.**

- Copiar `best.pt` a una ruta de entrega y verificar hash.
- Ejecutar con el mismo perfil y los mismos 8 clips.
- Comparar con `yolo26s-pose@1280`:
  - avisos correctos;
  - falsos positivos;
  - latencia;
  - calidad de pose.
- Medir en `split_v3` val solo como diagnóstico; no llamarlo aceptación.
- Si `best.pt` empeora, no se adopta como defecto; se documenta y se decide
  con el tutor si se entrega igualmente por requisito del PDF.

**Salida:** `docs/COMPARATIVA_BEST_PT.md`.
**Puerta:** el peso que se enseña es el que se entrega y está medido.

### F5 — Una sola regla para cualquier sala

**Sin calibración.** El plan original pedía una escena con polígonos de suelo y
exclusiones de cama y sofá; se retiró el 2026-12-10 porque la medición de
OmniFall mostraba que el veto silenciaba más caídas de las que ahorraba.

- Usar `configs/s1280.json` tal cual: sin `scene`, sin geometría obligatoria.
- Verificar con `doctor` que el perfil es completo para modo cámara.
- Probar: de pie, sentado, tumbado lejos del mueble, tumbado delante del
  mueble y tumbado sobre la cama (este último avisa: límite conocido).
- No presentar a nadie tumbado en la cama como negativo del guion.

**Salida:** paquete con el perfil único y el límite documentado.
**Puerta:** `doctor` acepta y la demo explica la cama antes de que pregunten.

### F6 — Cierre documental

- Actualizar `CUMPLIMIENTO_RETO.md` con lo que se ha cerrado y lo que no.
- Añadir el resultado de `best.pt` o la decisión de no entrenar.
- Dejar claro qué falta: test, vídeos sintéticos, demo, paquete.

## 5. Qué no se hace

- No se generan vídeos sintéticos.
- No se fuerza 70/15/15.
- No se abre `test`, `holdout` ni `test_real`.
- No se tocan los notebooks de la profesora.
- No se entrena sin A1.
- No se presenta la demo como medición de recall.
- No se cambia el umbral de 120 s para que la demo quede bonita.

## 6. Decisión que necesito

Solo hay una puerta que desbloquea el trabajo pendiente:

- **A1:** autorizar reentrenamiento/fine-tune y uso de GPU. No hace falta para
  medir el `best.pt` existente.
- **A5:** autorizar extracción de frames nuevos, solo si los actuales no
  alcanzan los 300 humanos.

Sin A1, el plan puede llegar hasta F2 y medir el `best.pt` existente; lo que no
puede es producir un `best.pt` limpio. Sin etiquetas humanas, ni siquiera con
A1 hay un `best.pt` defendible.

**Recomendación:** autorizar F1 (auditar etiquetas, sin entrenar) y medir el
`best.pt` existente. Con esa medida se decide si merece la pena reentrenar. Si
hay 300+ frames humanos, entonces A1; si no, aceptar que el `best.pt` existente
es un artefacto histórico, no una entrega limpia.
