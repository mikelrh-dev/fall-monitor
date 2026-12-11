# Guion de defensa · 12 minutos

Fecha: 2026-12-09. Este guion asume que la demo y el paquete de entrega los
prepara el usuario. Aquí solo se fija qué decir, en qué orden y qué enseñar.

## 0. Antes de entrar

Comprobar, sin abrir la cámara todavía:

```bash
cd entrega_v2
PYTHONPATH=src ./.venv/Scripts/python.exe -B -m entrega_v2 doctor \
  --profile configs/s1280.json \
  --weights <ruta-a-best.pt-o-yolo26s-pose.pt>
```

Checklist:

- [ ] El suelo es el fotograma completo: no hay escena que cargar ni aprobar.
- [ ] `doctor` dice «perfil completo para modo cámara».
- [ ] Los pesos existen y su SHA-256 coincide con el perfil.
- [ ] El temporizador está a 120 s; no se cambia en directo.
- [ ] Hay un vídeo de respaldo por si falla la cámara.
- [ ] Se sabe si se usa `best.pt` o `yolo26s-pose.pt`; no se dice “el modelo
      entrenado” si no se ha medido.

Si se usa `best.pt`, decir su procedencia y su métrica de `val`. Si no se ha
entrenado, decirlo: “el PDF pedía `best.pt`; en esta entrega uso el
preentrenado y documento que no he reentrenado”.

## 1. Reparto del tiempo

| Tramo | Minutos | Qué se dice |
|---|---:|---|
| Problema y cliente | 0:00–1:00 | Miren, residencia, tiempo en el suelo, avisar a una persona |
| Definición | 1:00–2:30 | Caída atendible = 120 s en suelo elegible; no impacto |
| Datos y split | 2:30–3:30 | Qué se usó, qué se descartó, por qué no hay test |
| Modelo | 3:30–4:30 | Pose 17 puntos, `yolo26s-pose`, 1280, `conf/kconf` |
| Reglas y duda | 4:30–6:00 | postura, `UNKNOWN`, temporizador, rearme |
| Demo | 6:00–9:00 | tres escenas y un negativo; 120 s reales o replay |
| Resultados y límites | 9:00–10:30 | qué se midió y qué no; cama/suelo; oclusión |
| Cierre | 10:30–12:00 | decisión, límites, siguiente paso |

## 2. Guion literal

### 0:00–1:00 · Problema

> “Miren vive en una residencia. El problema no es solo el golpe: es pasar
> mucho tiempo en el suelo sin que nadie lo sepa. El sistema no llama al 112;
> avisa a una persona para que revise. Esa persona decide.”

No empezar por la arquitectura. Empezar por el caso.

### 1:00–2:30 · Definición

> “Para esta entrega, una caída atendible es una persona que queda en una zona
> de suelo elegible y sigue ahí 120 segundos. No detectamos el impacto:
> detectamos la consecuencia. Es una decisión, no un accidente del código.”

Añadir:

- 120 s es operativo, no clínico.
- Si se baja el umbral, hay que volver a medir falsos positivos.
- Caída rápida, lenta, desmayo o resbalón: si acaba en suelo 120 s, cuenta.
- Caída detrás de la cama sin pose visible: `UNKNOWN`, no “todo bien”.

### 2:30–3:30 · Datos y split

> “No uso el 70/15/15 del PDF porque el pool de vídeos de clase no está
> disponible y forzarlo daría un test pequeño y engañoso. Uso el mejor reparto
> histórico por sujeto para entrenar y `sala_v2` para aceptación.”

Si se pregunta por el split:

- `split_v3`: 0 cruces de sujeto; train 20 grupos/457 positivos; val 4
  sujetos/352 segmentos. Es el mejor antecedente para **entrenar y validar**.
- `sala_v2`: `calibration`, `acceptance`, `shadow`; es el único protocolo
  prospectivo para **aceptación**. Todavía no hay sesiones.
- `splits_v4_estricto`: no sirve para evaluación independiente; selección y
  grupos cruzados.
- `test`: no se abre. No hay cifra de test y no se inventa.

### 3:30–4:30 · Modelo

> “El modelo no dice ‘caída’. Devuelve 17 puntos y una caja. `yolo26s-pose` a
> 1280, `conf=0.25`, `kconf=0.5`. La decisión es de las reglas.”

Puntos que hay que saber explicar:

- 17 puntos COCO; cadera izquierda = 11.
- `conf` filtra cajas; `kconf` es el umbral de keypoints.
- 1280 mejora la detección de personas tumbadas; no garantiza recall de
  permanencia.
- Si se usa `best.pt`, decir con qué datos se entrenó y qué mAP de `val` tiene.

### 4:30–6:00 · Reglas y zona de duda

> “El estado por fotograma sale de la zona y de la postura. `FLOOR` exige
> aspecto de caja y ángulo de tronco. Si no hay evidencia suficiente, no
> inventamos: `UNKNOWN`.”

Enseñar el flujo:

1. centro inferior de la caja dentro de suelo elegible;
2. fuera de cama/sofá;
3. postura tumbada;
4. misma asociación;
5. 120 s acumulados;
6. aviso único;
7. rearme solo tras 2 s de `CLEAR_UPRIGHT`.

Frase clave:

> “`UNKNOWN` no es un estado decorativo: es la diferencia entre ‘no hay nadie’
> y ‘no sé qué hay’. Un sistema que confunde las dos cosas es peligroso.”

### 6:00–9:00 · Demo

No cambiar umbrales durante la demo. Si se usa un clip de 130 s, decir que es
replay; no llamarlo demo en directo.

#### Escena 1 · persona de pie, camina y se sienta (20 s)

- Debe salir `CLEAR_UPRIGHT` o `CLEAR_OTHER`.
- No debe aparecer aviso.
- Qué decir: “el sistema no avisa por estar de pie, sentado o agachado”.

#### Escena 2 · sentado en el suelo (20 s)

- Debe salir `CLEAR_OTHER` con motivo `sin_extension_pierna`.
- No debe acumular.
- Qué decir: “sentado no es tumbado: falta la extensión de la pierna”.
- No poner como negativo a nadie tumbado sobre una cama: el sistema lo
  contaría como suelo (ver la pregunta 3).

#### Escena 3 · tumbado en el suelo, 120 s (2 min)

- Debe salir `FLOOR`, subir el contador y avisar a los 120 s.
- Enseñar el estado, el motivo y el aviso.
- Qué decir: “el aviso no es instantáneo; es una permanencia”.

#### Escena 4 · oclusión o pérdida (20 s)

- Debe salir `UNKNOWN`; el contador no debe avanzar.
- Qué decir: “si no ve, no acredita; no dice ‘todo bien’”.

Si la cámara falla:

> “La demo en directo no está disponible; paso al replay. Es un vídeo, no una
> cámara en vivo, y no lo presento como si lo fuera.”

Si `best.pt` no está listo:

> “Uso el preentrenado. El `best.pt` está pendiente; no voy a presentar como
> entrenado un peso que no lo está.”

### 9:00–10:30 · Resultados y límites

Decir solo lo medido:

- 8 clips de demo: 4/4 caídas con aviso, 0/4 ADL con aviso; **no es recall**.
- `sala_v2` no tiene sesiones: no hay recall de aceptación.
- `split_v3` val es descriptivo, no aceptación independiente.
- Cama/suelo: no se distingue; permanecer tumbado sobre la cama cuenta como
  suelo. Vetar el mueble se midió y costaba más caídas reales que falsas
  alarmas evitadas.
- Oclusión total: no hay pose; el sistema muestra `UNKNOWN`.
- Generalización a otras salas: no medida.

Frase:

> “Lo que no está medido, no lo presento como resultado. Prefiero un límite
> claro a un número bonito.”

### 10:30–12:00 · Cierre

> “La aportación no es un modelo nuevo: es separar observación de decisión.
> El modelo describe; las reglas deciden; la persona confirma. Y cuando no hay
> evidencia, el sistema lo dice.”

Terminar con la limitación principal y el siguiente paso:

> “El siguiente paso es medir con sesiones independientes y, si se autoriza,
> entrenar un `best.pt` y compararlo. Hoy no hay recall de aceptación.”

## 3. Preguntas previsibles

### 1. ¿Por qué 120 s y no 5 s?

Porque el daño principal es el tiempo en el suelo. 120 s reduce falsos
positivos de actividades cotidianas. Es un parámetro operativo, no clínico; si
se baja, hay que medir de nuevo. La demo no cambia el umbral para que salga
antes.

### 2. ¿Detectáis la caída o solo que está en el suelo?

Solo la permanencia en suelo. No detectamos impacto ni velocidad. Es una
limitación consciente: la pose en el impacto es inestable y “en el suelo” no
siempre es “caído”. El sistema avisa de la consecuencia sostenida.

### 3. ¿Cómo distinguís cama de suelo?

No las distingo, y es una decisión medida. Vetar el mueble con polígonos
suprimía falsas alarmas, pero también avisos de caídas reales: en OmniFall
hubo 10 falsas alarmas menos y 13 caídas silenciadas, porque buena parte de
las caídas del dataset ocurren sobre un sofá. Una regla que calla caídas no
es una mejora. Preferí un sistema que avisa de más con la cama en el encuadre
y que lo declara como límite.

### 4. ¿Qué pasa si la persona desaparece detrás de la cama?

Antes del aviso: `UNKNOWN`, no se acredita tiempo; no decimos “todo bien”.
Después del aviso: la sesión se bloquea y el aviso sigue visible. El operador
tiene que comprobar. No inventamos una pose que no vemos.

### 5. ¿Y si hay dos personas o se cruzan?

Dos detecciones no son una pérdida breve: rompen la asociación y producen
`UNKNOWN`. El contador no se transfiere. Es preferible no avisar a avisar por
la persona equivocada.

### 6. ¿Por qué no usáis el test del PDF?

Porque no se ha abierto. `AGENTS.md` lo prohíbe y, si se usa para ajustar,
deja de ser test. No presento una cifra de test que no existe. El reparto
elegido es `split_v3` para train/val y `sala_v2` para aceptación.

### 7. ¿Por qué no hay 4 vídeos sintéticos?

No se generaron en esta fase. La demo usa clips reales de GMDCSA24. Es un
requisito del PDF que queda fuera del alcance actual; no lo presento como
cumplido.

### 8. ¿Por qué no entrenasteis `best.pt`?

Porque el PDF lo pide, pero la fase actual no lo autoriza y los datos
disponibles son en su mayoría pseudo-etiquetas. Entrenar con ellos sería
destilar el modelo contra sí mismo. Si se autoriza, el plan está en
`PLAN_CUMPLIMIENTO_RETO.md`; el coste real es etiquetar, no la GPU.

### 9. ¿Qué mejora `best.pt`?

No lo sé hasta medirlo. El fine-tune existente usó 283 imágenes y 40 epochs,
pero no tiene hash trazable y no se ha comparado en este contrato. No afirmo
que mejore; lo mediría con el mismo perfil y los mismos clips.

### 10. ¿Esto sirve en una residencia real?

No como despliegue. Es un prototipo local, sin avisos operativos, sin evidencia
de campo y sin generalización medida. Sirve para demostrar la cadena y para
fijar qué habría que medir antes de desplegar.

## 4. Frases que no se deben decir

- “Detecta caídas con un 85 % de recall” si no hay aceptación.
- “El modelo entrenado” si se usa el preentrenado.
- “No hay nadie” cuando el estado es `UNKNOWN`.
- “La cama está resuelta”. No lo está: cuenta como suelo.
- “El test da…” si no se ha abierto.
- “Es clínicamente válido” o “puede sustituir al cuidador”.

## 5. Cierre de 30 segundos

> “El sistema no diagnostica: observa, acumula evidencia y avisa a una persona.
> Cuando no puede observar, lo dice. Lo que falta es medir con personas y salas
> independientes; eso no se sustituye con una demo.”
