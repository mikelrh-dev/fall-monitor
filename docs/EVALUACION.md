# Particiones, protocolo y métricas

## 1. Qué split se usa y por qué

**`entrega_v2` no entrena un modelo.** Usa pesos de pose preentrenados. Su
partición principal será **`sala_v2`**, un protocolo prospectivo por sesiones,
no una partición por fotogramas:

| Partición | Uso permitido | Por qué va separada |
|---|---|---|
| `calibration` | Ajustar calidad mínima, geometría y política de huecos; medir `s@1280`. Ejecutar `n@640` como comparación solo si se autoriza. | Ajustar un perfil consume esa evidencia. Sus resultados no son el recall de aceptación. |
| `acceptance` | Guion controlado con voluntarios, perfil congelado, evaluación por episodios completos. | Comprueba generalización a sesiones y personas distintas dentro de la sala, sin retocar la configuración. |
| `shadow` | Actividad cotidiana autorizada, observación independiente, sin avisos operativos. | Estima carga de avisos y cobertura en ese contexto. No se usa para ajustar ni para afirmar recall clínico. |

Antes de cada ejecución, registrar `partition`, `site_id`, `camera_profile_id`,
`session_id`, `participant_id` pseudónimo, bloques de tiempo, condiciones y
`profile_sha256` donde corresponda. Asignar personas y sesiones completas
antes de medir; no repartir dos tomas de la misma persona entre calibración y
aceptación. La sala/cámara puede ser la misma por diseño: **no hay evidencia
de generalización a otra cámara o residencia**. Separar también las sesiones
de sombra de las usadas para calibrar. Si no se puede separar personas o no
hay una sesión nueva, etiquetar la evidencia como diagnóstico, no como
evaluación independiente. No ajustar el umbral ni escoger perfil al ver
`acceptance` o `shadow`. Si hay un cambio, versionar el perfil y evaluar en
sesiones nuevas sin borrar el resultado anterior.

### Fuentes antiguas y no objetivos

- **`splits_v4_estricto.csv`, `val`:** antecedente publicado de detección de
  caídas para comparar tamaños de pose bajo su regla y su protocolo, no un
  split de ocupación. Citar el informe original (`entrega/results/fase0_pose/tabla.md`, en el repositorio)
  sin volver a ejecutar ni escoger modelo por ese resultado. Reutilizarlo para
  medir recall sería evaluar sobre el conjunto que ya se usó para seleccionar:
  un resultado descriptivo y optimista, no una evaluación independiente.
- **`splits_v2.csv`:** base del pipeline canónico de `src/evaluar_omnifall.py`,
  no la partición de `entrega_v2`. No se usa para aceptación ni para escoger el
  modelo de esta entrega.
- **`splits_v4.csv`, `train/val`:** el que usa el cuaderno de esta entrega.
  Todas las cámaras de un chute de mcfd caen en el mismo split, así que ningún
  evento de `val` aparece en `train`; en `split_v3` sí, con `cam1` en uno y
  `cam3` en otro. Lo que queda: los grupos `adl` y `caidas` de `urfall` siguen
  en los dos lados, porque el dataset solo tiene esos dos escenarios. El `val`
  sirve para elegir época, no como aceptación independiente; esa es `sala_v2`.
- **`split_v3.csv`, `train/val`:** antecedente de S10 y de `dedupe_negative_v2`,
  reutilizado entre ensayos. No se mezcla con `sala_v2` ni se usa para ajustar
  esta tarea. No se abre `test`, `holdout` ni `test_real`.
- **HARE:** posible banco auxiliar de iluminación y actividades escenificadas,
  no fuente primaria de permanencias cronometradas ni residencia, y no incluido
  en el alcance inicial. Antes de usarlo, verificar edición, licencia y nivel
  de etiquetas. No descargar ni redistribuir como parte de este plan.
- **Sin permiso de campo:** `shadow` queda pendiente. La entrega puede seguir
  siendo una demo autónoma evaluada en ensayos controlados; no se sustituye
  la evidencia de campo por vídeos escenificados o por `val` histórico.

### Qué hace válida una métrica de v2

1. **Independencia:** el conjunto de evaluación no puede haber servido para
   elegir pesos, reglas, umbrales ni variantes.
2. **Agrupación:** ninguna persona, sala o cámara puede aparecer a la vez en
   desarrollo y evaluación. El reparto se hace por grupo completo, no por clip.
3. **Protocolo congelado:** métrica, ventana, perfil y criterio de decisión se
   fijan antes de mirar la evaluación. La evaluación se ejecuta una vez.
4. **Métrica correcta:** recall por evento de permanencia, falsas alarmas por
   cámara-hora y latencia. La detección de una caja no es recall de permanencia.

Si no se cumplen las cuatro, el resultado puede ser un diagnóstico o una
reproducción de un antecedente, pero no una cifra de aceptación de v2.

### Clips cortos y prueba en casa

Los clips antiguos de caídas o actividades cotidianas pueden servir para
diagnosticar pose y postura (si su anotación lo permite) y citar el benchmark
histórico. **No sirven como prueba de recall del aviso a 120 s** si no se
observa la duración de la permanencia. Una caída seguida de 12 s en suelo
antes de que se corte el clip es un episodio censurado: no es un negativo
ni un FN del temporizador. Solo es negativo temporal si se observó que el
episodio acabó antes de 120 s. No repetir el último fotograma, concatenar
clips ni rellenar huecos para simular una permanencia. En trazas sintéticas
sí se prueban duraciones, pero el resultado es una prueba de software, no
una medida de recall.

En un ensayo nuevo, registrar si el corte impide observar el final o el
plazo de aviso. No incorporar cortes no adjudicables al denominador de
recall a tiempo. En cambio, **si el observador certifica el episodio y su
ventana completa**, que el sistema pierda pose o cobertura no censura el
caso: se registra el fallo. No extrapolar falsas alarmas por cámara-hora
de clips aislados seleccionados a funcionamiento continuo.

En casa se puede comprobar la cadena con sesiones de calibración y un
guion posterior con el perfil congelado, en cámara o en un vídeo continuo
aportado explícitamente para replay. Si una sola persona calibra y actúa
en ambos guiones, clasificar el resultado como **prueba de funcionamiento**;
no sustituye la aceptación con participantes independientes ni un ensayo
residencial. Las grabaciones no se generan en el modo cámara ni se incluyen
en la entrega. El vídeo de replay, si se autoriza, se lee localmente con
sus tiempos originales. El temporizador y su regla son los mismos que en
vivo; lo que cambia es la fuente de tiempo. El replay no demuestra ritmo
ni latencia de cámara real.

## 2. Suelo único: lo que se midió y se descartó

La entrega no adapta la zona a la sala: todo el fotograma es suelo y el
perfil no declara polígonos. No hay, por tanto, un A/B/C de mobiliario que
comparar en `calibration`: ese brazo se cerró antes de la entrega.

La medición que lo decidió está en `results/exploracion_e8_combinado/`
(OmniFall, `train`): vetar el mueble por polígono suprimía 10 falsas alarmas
de fase, pero también 13 avisos dentro de eventos de caída real. La señal de
escena que sí bajó falsas alarmas sin perder caídas fue Simuletic en el
fotograma del aviso (17 a 4 falsas alarmas de fase, 0 eventos perdidos), y
aun así no se integra en el runtime.

Caso conocido y aceptado: permanecer tumbado sobre una cama o un sofá cuenta
como permanencia en el suelo. El guion de aceptación conserva sus positivos y
negativos, pero anota la posición real del participante: si el encuadre no
permite separar suelo y mueble, el caso se declara no adjudicable en lugar de
contarlo como acierto.

## 3. Guion y aceptación

Un observador no usa el resultado del detector para anotar. Sincronizar el
inicio de sesión y guardar marcas relativas de comienzo y fin por escenario.
Los voluntarios representan posturas con colchoneta; no se provocan caídas.
Proponer como mínimo de aceptación **12 positivos**, repartidos entre al menos
tres voluntarios que no participaron en calibración, con posiciones cercanas
y lejanas y más de una condición de iluminación. Este tamaño comprueba el
guion; no certifica una sensibilidad poblacional. Una persona o sesión con
varias tomas no proporciona el mismo número de observaciones independientes.

- **Positivos:** permanecer tumbado en suelo elegible durante 180 s; levantarse
  y repetir en un episodio separado y con rearme comprobado. Incluir oclusión
  parcial compatible con el ámbito declarado y al menos un positivo en suelo
  delante de la cama con solape de la caja y centro inferior fuera de la
  exclusión. Comprobar solo el perfil congelado, no volver a hacer A/B/C.
- **Negativos:** caminar, agacharse, sentarse y salir del plano; tumbarse en
  cama durante 10 min; sentarse en el suelo más de 120 s; tumbarse en suelo
  menos de 120 s; cruce y oclusión que rompe identidad; pérdida simulada de
  cámara. Para cruce o avería, comprobar también la indicación de no observabilidad.
- **Paso propuesto:** exactamente un aviso por positivo entre 120 y 130 s
  desde el inicio anotado, antes de terminar el episodio, ningún aviso en
  negativos del guion, y ningún contador transferido a otra persona. Si el
  detector pierde pose dentro de un positivo elegible, el caso es un fallo y
  se conserva su motivo. La ausencia de anotación o de sincronización se
  registra aparte; no se convierte en positivo o negativo por conveniencia.

Objetivo inicial de modo sombra: **al menos 10 cámara-horas programadas**, en
distintas franjas si hay autorización y observador; publicar las efectivamente
observables y las evaluables. Si no se alcanza la exposición prevista,
presentar un resultado parcial. No enviar avisos operativos, no depender del
sistema para asistir a nadie y no grabar imagen o audio.

## 4. Contrato del evaluador

- **Emparejamiento:** un aviso como máximo por episodio. Para aceptación,
  `inicio+120 s <= aviso <= inicio+130 s` y `aviso < fin`. Aviso antes del umbral
  no es un acierto. Los avisos fuera de ventana se desglosan por anticipado,
  tardío, duplicado, falso en tiempo negativo o no adjudicable; no se
  silencian mediante deduplicación del informe.
- **Recall de permanencia:** episodios elegibles con aviso válido /
  episodios elegibles anotados. Reportar recuentos por persona/sesión y motivo
  del fallo, con incertidumbre compatible con el agrupamiento; nunca por
  fotograma como si cada uno fuera un ensayo independiente. En sombra, si
  no existen positivos verificables, informar **no estimable**, no `0 %`.
- **FA por cámara-hora negativa evaluable:** falsas alarmas en intervalos
  anotados como negativos / horas negativas evaluables. Publicar también
  horas programadas, horas observables, fracción no adjudicable, y conteos de
  duplicados/tardíos. Hacer visible el tiempo que el sistema no observa: una
  tasa baja con cobertura baja no supera la evaluación.
- **Demora:** inicio anotado hasta aviso, mediana y p95 si el volumen permite
  interpretarlos, y recuento. **Latencia del software:** recepción hasta
  publicación del estado o aviso, medida por separado. Publicar qué tramos
  no están instrumentados, cadencia útil, máximo hueco y latencia p95.
- **Incertidumbre:** con cero FA, presentar el límite superior unilateral del
  95 % `−ln(0.05)/horas` solo como aproximación Poisson, indicando la
  suposición. Con pocas sesiones o FA agrupadas, enseñar los recuentos por
  sesión, sin proclamar ausencia de error ni capacidad de despliegue.

El evaluador escribe un artefacto con versión, hashes de perfil e inventario,
recuentos y denominadores, y no reconfigura el detector ni corrige etiquetas.

### 4.1 Formato del registro de avisos

`camera --events-out` escribe un JSON estricto con una sola sesión:

```json
{
  "schema_version": 1,
  "session_id": "sala-calib-01",
  "time_base": "session_relative",
  "session_start_ns": 123456789,
  "session_start_utc": "2026-12-09T10:00:00+00:00",
  "alerts": [
    {
      "alert_id": "sala-calib-01-aviso-001",
      "session_id": "sala-calib-01",
      "scene_id": "sala",
      "event_ns": 121000000000
    }
  ]
}
```

- `event_ns` es **relativo al primer fotograma publicado**, no el reloj
  monotónico absoluto. Así las anotaciones de la misma sesión comparten base
  con el registro.
- `session_start_ns` y `session_start_utc` son procedencia: permiten al
  observador alinear sus marcas con el inicio real. El evaluador no los usa
  para emparejar.
- El documento declara una única sesión. Un aviso con otro `session_id` es un
  error, no se ignora.
- `time_base` solo admite `session_relative`; cualquier otra base se rechaza
  en vez de reinterpretarse.
- Los avisos de un registro pueden evaluarse sin edición manual. Si el
  fichero se generó sin ningún fotograma, no lleva ancla y no debe usarse para
  evaluar.

El registro no incluye imágenes, coordenadas corporales ni `episode_id`: el
emparejamiento con episodios se resuelve por tiempo dentro de la sesión.
