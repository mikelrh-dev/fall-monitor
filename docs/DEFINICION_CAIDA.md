# Definición operativa de caída

Fecha: 2026-12-09. Esta definición describe **lo que `entrega_v2` decide**, no
una definición clínica ni biomecánica de caída.

## 1. Decisión

Para esta entrega, una **caída atendible** es un episodio en el que una persona
queda en una zona de suelo elegible y permanece ahí **120 segundos
acumulados**, sin que el sistema pueda acreditarla en una postura erguida.

El sistema no detecta el impacto ni la velocidad del descenso. Detecta la
**consecuencia observable**: la persona está en el suelo y no se ha levantado.
Es una decisión deliberada: lo que produce daño en una persona mayor no es solo
el golpe, sino el tiempo que pasa en el suelo sin ayuda.

Por eso el aviso llega a los 120 s y no en el fotograma de la caída. Si se
quiere avisar antes, se cambia `persistence_s` en el perfil y se vuelve a
medir; no se cambia la definición a escondidas.

## 2. Cuándo se considera que hay caída

Se acumula evidencia de caída cuando se cumplen **todas** estas condiciones:

1. **Persona observada.** Hay exactamente una detección de persona asociada al
   episodio. Dos o más detecciones no son una caída: son una pérdida de
   asociación y producen `UNKNOWN`.
2. **Suelo.** Todo el fotograma cuenta como suelo: no hay polígonos ni
   exclusiones que consultar.
3. **Postura.** La caja es suficientemente ancha respecto a su altura
   (`box_aspect_min`) **y** el tronco supera el ángulo máximo respecto a la
   vertical (`trunk_angle_max_deg`). Los umbrales son provisionales y los
   mismos para cualquier sala; no se copian de otro contrato.
5. **Continuidad.** La caja de la misma persona mantiene una asociación
   suficiente (`min_association_iou`). Un salto de caja, un cruce o un cambio de
   persona rompe el episodio.
6. **Tiempo observado.** Se acumulan 120 s de estados `FLOOR` consecutivos. Un
   hueco de más de `max_gap_s` (0,2 s en el perfil base) reinicia la
   acumulación. `UNKNOWN` no abona tiempo.
7. **Aviso único.** Se emite como máximo un aviso por episodio. El aviso no se
   repite mientras la persona siga en el suelo.

## 3. Qué no se considera caída

- **Tumbado en la cama o en el sofá: no se excluye.** Cuenta como suelo y
  puede avisar. Se midió la alternativa de vetar el mueble y salía peor: se
  perdían más caídas reales que falsas alarmas se evitaban. Es un límite
  declarado, no un comportamiento deseado.
- **Sentado en el suelo.** Si la postura no es concluyente, el estado es
  `CLEAR_OTHER`; no acumula y no rearma.
- **Caída breve con recuperación.** Si la persona se levanta antes de 120 s, el
  episodio se descarta; no hay aviso. Esto es un negativo del guion, no un
  fallo del temporizador.
- **Caminar, agacharse o sentarse en una silla.** No cumplen la postura de
  suelo; no acumulan.
- **Persona fuera del encuadre o detrás del mueble.** Sin pose no hay
  evidencia: `UNKNOWN`. El sistema no debe decir “todo bien”; debe mostrar que
  no está observando.
- **Dos personas o cruce.** `UNKNOWN` y ruptura de asociación; el contador no
  se transfiere a otra persona.
- **Cámara perdida o imagen caducada.** `UNKNOWN`; no se fabrica pose ni se
  acredita el intervalo.

## 4. Qué pasa después del aviso

- El aviso queda emitido aunque la persona siga en el suelo.
- Para rearmar hacen falta **2 s de `CLEAR_UPRIGHT`** con la misma asociación.
  `CLEAR_OTHER` no rearma: sentarse o quedarse en el suelo no borra el aviso.
- Si después del aviso se pierde la asociación, la sesión queda **bloqueada**:
  no habrá un segundo aviso automático. Es preferible que el operador revise a
  que el sistema invente una recuperación.
- El operador puede reiniciar la sesión explícitamente; eso descarta la
  acumulación y vuelve a `IDLE`.

## 5. Casos del enunciado

### Caída rápida, resbalón, desmayo o caída lenta

No se distinguen por velocidad. Si el resultado es una persona en suelo
elegible durante 120 s, el sistema avisa. Esto cubre la caída lenta desde la
silla o la cama, el desmayo vertical y el resbalón, siempre que la pose final
sea observable y el centro inferior esté en suelo.

Lo que no cubre es la caída que ocurre entera detrás de un mueble y no deja
pose visible. En ese caso el sistema muestra `UNKNOWN`; no puede afirmar que no
ha pasado nada. La solución honesta es encuadre, no inventar una detección.

### Caída y desaparición detrás de la cama

El sistema no interpreta “no hay detección” como “no hay persona”. Si la
persona desaparece antes del aviso, no se acredita tiempo y el estado es
`UNKNOWN`. Si desaparece después del aviso, la sesión se bloquea y el aviso
sigue visible. El operador debe comprobar la escena; el sistema no decide por
él.

### Tumbado en la cama frente a tumbado en el suelo

El sistema no las distingue: ambas son una persona horizontal durante 120 s
en el fotograma, y la segunda cuenta como permanencia en el suelo. Vetar el
mueble con polígonos se implementó y se descartó con su medición: en OmniFall
suprimía 10 falsas alarmas y también 13 avisos de caída real, porque muchas de
las caídas del dataset ocurren sobre un sofá.

Consecuencia para la demo: no se presenta a nadie tumbado en la cama como
negativo. Si el encuadre incluye muebles, se dice que están dentro del
suelo y que eso es un falso positivo conocido.

## 6. Límites que hay que decir en voz alta

- No es un detector de impacto, de lesión ni de gravedad.
- No identifica personas ni reconoce caras.
- No llama al 112; avisa a una persona para que revise.
- No graba imágenes ni audio en modo cámara.
- No sustituye a un cuidador ni a un servicio de emergencias.
- 120 s es una elección operativa, no un umbral clínico. Se puede bajar, pero
  hay que volver a medir falsos positivos y latencia.
- La generalización a otras salas, cámaras o personas no está medida.

## 7. Frase para la defensa

> “No decimos que alguien se haya caído por la forma del cuerpo en un
> fotograma. Decimos que hay una persona en el suelo elegible, que no se ha
> levantado en 120 segundos y que el sistema puede señalar dónde está. La
> decisión de avisar es nuestra; la de comprobar es de la persona que recibe el
> aviso.”
