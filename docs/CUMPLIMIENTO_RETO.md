# Cumplimiento del enunciado del reto

Fuente: `docs/reto/01_Enunciado_reto_caidas.pdf` (8 páginas) y
`docs/reto/02_Guia_etiquetado.pdf` (5 páginas). Fecha de revisión: 2026-12-09.

> **Nota de alcance (revisión 2):** el usuario ha decidido no generar vídeos
> sintéticos, no forzar 70/15/15, no adaptar nada a la sala (el suelo es el
> fotograma completo) y asumir la demo y el paquete de entrega. El plan vigente es `PLAN_CUMPLIMIENTO_RETO.md`. Esta
> auditoría se conserva como lista de huecos, no como plan de ejecución.

## Veredicto

**`entrega_v2` no cumple sola la entrega del reto tal como está escrita.** Cumple
la arquitectura de decisión y parte de la evaluación, pero le faltan
entregables explícitos: modelo reentrenado `best.pt`, notebooks ejecutados,
vídeos sintéticos y demo en webcam. No es un problema de calidad del código: es
un problema de alcance y de artefactos.

## Matriz de requisitos

| Requisito del PDF | Qué hace v2 | Veredicto |
|---|---|---|
| Definir qué es caída y qué no | Define **permanencia en suelo** a 120 s, no el impacto de la caída | **Parcial**: es una definición defendible, pero no es “detectar la caída” |
| Modelo de pose con 17 puntos en orden COCO | Usa `yolo26s-pose`; índices 5-6, 11-12, 13-16 correctos | **Cumple** |
| Reentrenar el modelo con las fotos de clase | v2 no entrena; usa un peso preentrenado | **No cumple** |
| Entregar `best.pt` | Existe `yolo26n_pose_ft_n640.pt`, que coincide con el `best.pt` del run `mlruns/1/f4eab...`; v2 no lo usa | **Parcial**: hay artefacto, no está validado como entrega |
| Notebooks ejecutados | v2 es un paquete Python, no un notebook | **No cumple** |
| Al menos 4 vídeos sintéticos: 2 caídas y 2 sin caída | Los 8 clips son GMDCSA24 reales, no sintéticos | **No cumple** |
| Dividir 70/15/15 por vídeos, sin repetir persona o habitación | v2 usa `sala_v2` prospectiva, no ese reparto | **No cumple literal**; es una alternativa más rigurosa, pero no la pedida |
| Reglas y zona de duda | `FLOOR`, `CLEAR_UPRIGHT`, `CLEAR_OTHER`, `UNKNOWN`; geometría y temporizador | **Cumple** |
| Avisar a una persona, nunca al 112 | Solo estado/aviso local | **Cumple** |
| No grabar vídeo ni reconocer caras | El modo cámara no graba ni identifica | **Cumple**, si se mantiene la configuración |
| No usar `test` para ajustar | `sala_v2` y documentos lo prohíben | **Cumple** |
| Distinguir tumbado en cama de tumbado en suelo | No lo distingue: la cama cuenta como suelo. El veto por polígono se midió y costaba más caídas reales que falsas alarmas | **No cumple**: límite declarado |
| Caída lenta desde silla o cama | La geometría y la persistencia pueden acabar detectando el estado, pero no la transición | **Parcial** |
| Caída detrás de un mueble o desaparición | `UNKNOWN` y pérdida de asociación; no se inventa pose | **Parcial**: hay que explicar qué se muestra al operador |
| Demo en directo con webcam | `camera` está implementado, pero no se ha probado con cámara real | **Pendiente** |
| Defensa de 12 minutos y preguntas | Documentación y tests abundantes; falta ensayo y guion | **Parcial** |
| Declaración de uso de IA | No está en v2 | **No cumple** |

## Los cuatro huecos duros

### 1. `best.pt` y entrenamiento

El PDF dice: “Reentrenar el modelo con las fotos de toda la clase” y “el modelo
`best.pt`”. v2 dice explícitamente que **no entrena** y usa
`yolo26s-pose.pt`. Eso no es intercambiable: `best.pt` es el artefacto de un
entrenamiento, no un peso preentrenado.

**Corrección (2026-12-09):** sí existe un `best.pt` de pose entrenado. El peso
`models/pesos/yolo26n_pose_ft_n640.pt` tiene SHA-256
`77fff749f64c07e2f82a88a986e0ef90722d4d033d233c3e78c55f065ed14a13` y coincide
exactamente con `mlruns/1/f4eab7650e014d2f8d7f76b2b31751d6/artifacts/weights/best.pt`.
El run consta como 40 epochs, 640 px, batch 8, `freeze: 10`, 421 s, con 283
imágenes de train y 59 de val. No es un peso inexistente.

Lo que falta no es el archivo, sino su validez como entrega:

- el train contiene **129 imágenes de `omnisyn` (45,6 %)**, sintéticas y
  excluidas por decisión en varios documentos;
- las etiquetas de `work/pose_finetune` vienen de `etiquetar/v1|v2`, en su
  mayoría pseudo-etiquetas;
- el run no tiene `meta.yaml`, `params` ni `metrics` de MLflow; solo `args.yaml`
  y `results.csv`;
- v2 no lo usa y no se ha comparado con `yolo26s-pose@1280` bajo este contrato.

Opciones:

- **A. Auditar y medir el `best.pt` existente.** Es el camino más corto: verificar
  hash, reconstruir el run, medirlo con los 8 clips y compararlo con `s@1280`.
  No requiere entrenar, pero tampoco lo convierte en un modelo limpio.
- **B. Reentrenar sin `omnisyn` y con etiquetas humanas.** Produciría un
  `best.pt` defendible; requiere autorización y, sobre todo, etiquetas.
- **C. No usar el `best.pt` existente** y declarar que no se cumple el
  requisito. Es honesto, pero deja el PDF incompleto.

### 2. Notebooks ejecutados

El PDF pide los notebooks ejecutados. v2 no tiene notebook propio; los de
`docs/notebooksPropuestas/` son material de la profesora y no se tocan. Hace
falta un notebook propio, ejecutado, que al menos:

1. cargue el dataset de clase;
2. entrene o fine-tune el pose;
3. guarde `best.pt`;
4. muestre una predicción;
5. deje claro qué se usó para train, val y test.

### 3. Vídeos sintéticos

El PDF pide **4 vídeos por pareja**: 2 con caída y 2 sin caída, con personas
mayores, cámara fija y cuerpo entero. v2 tiene 8 clips reales de GMDCSA24, que
sirven para demo, pero no son los vídeos sintéticos del reto.

Si ya están generados en otra carpeta, hay que enlazarlos y documentar la
herramienta, el prompt y el rol de IA. Si no, hay que generarlos. No se
extienden con `ffmpeg` ni se inventan frames.

### 4. Demo en webcam y cama vs suelo

El PDF evalúa “funciona en directo con la webcam”. v2 tiene `camera`, pero no se
ha ejecutado con cámara real por falta de autorización. Además, la pregunta
explícita “¿sabe distinguir tumbado en la cama de tumbado en el suelo?” no se
responde sola: la cama es suelo. Se intentó excluirla con polígonos y se
descartó con la medición de OmniFall: quitaba 10 falsas alarmas de fase y
silenciaba 13 avisos de caída real (las caídas de `songsong` ocurren sobre un
sofá). Lo que queda por hacer no es calibrar, sino **grabar la demo con la
cama en el encuadre y decir en voz alta que cuenta como suelo**; y buscar una
señal de escena que separe mueble y suelo sin depender de polígonos.

## Lo que v2 sí aporta

No todo es incumplimiento. v2 aporta cosas que el PDF valora:

- separación entre **modelo** (pose) y **reglas** (decisión);
- estado de duda explícito (`UNKNOWN`) en vez de fingir una postura;
- aviso único, rearme y no duplicación;
- no grabar ni identificar personas;
- protocolo de evaluación con denominadores, no solo un porcentaje;
- tests y documentación que permiten defender el código.

Eso es exactamente lo que el PDF dice que “más cuenta”: saber explicar por qué
el sistema decide lo que decide.

## Qué haría para cumplir sin tirar v2

1. **Mantener v2 como runtime y capa de reglas.**
2. **Añadir un notebook propio ejecutado** que entrene el pose y produzca
   `best.pt`; no tocar los de la profesora.
3. **Medir v2 con ese `best.pt`** y decidir si sustituye a `yolo26s-pose.pt` o
   se queda como comparación. No cambiar el peso por obligación si empeora.
4. **Añadir los 4 vídeos sintéticos** y usarlos como demo, no como test.
5. **Grabar la demo de webcam** con la cama en el encuadre y declararla como
   límite: la cama cuenta como suelo y no se presenta como negativo.
6. **Mantener `sala_v2`** para la evaluación seria, pero explicar en la defensa
   por qué el reparto del PDF (70/15/15) y el de v2 (`sala_v2`) no son lo mismo.
7. **Añadir la declaración de uso de IA** y el guion de 12 minutos.

## Decisión

Si la pregunta es “¿v2 cumple el PDF?”, la respuesta es **no, todavía no**. Si
la pregunta es “¿v2 sirve como base para cumplirlo?”, la respuesta es **sí**:
es la parte de reglas, estado y evaluación; faltan los artefactos de
entrenamiento y demo que el PDF exige.

El error sería presentar v2 como entrega completa sin un `best.pt` validado,
sin notebook y sin webcam. El acierto sería usarlo como núcleo y añadir esos
tres entregables alrededor. Un `best.pt` que existe pero no se ha medido no es
un entregable validado.
