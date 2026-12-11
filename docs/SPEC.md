# Contrato de `entrega_v2`

**Estado:** especificación para revisión; no es evidencia de ejecución.
**Objetivo:** detectar que una persona permanece tumbada en una zona de suelo
observable, medir la demora y emitir un aviso local de prueba. El prototipo se
destina a la demostración y evaluación del TFG, no al uso asistencial.

## S1 · Alcance y resultados observables

- Una cámara fija, un único objetivo visible y todo el fotograma como zona de
  suelo. Ante varias personas detectadas o un cambio de objetivo, no se
  atribuye continuidad a ninguna.
- Evento de interés: persona **tumbada** de forma sostenida en una zona de
  suelo elegible, con independencia de cómo llegó ahí. Una caída sin
  permanencia, una persona sentada y estar tumbado en una cama no son positivos.
- Aviso único por episodio: **«Permanencia en suelo»**. Separar visualmente
  `NO OBSERVABLE` de `SIN PERMANENCIA`; no se presenta una pérdida de cámara
  como ausencia de riesgo.
- Fuera de alcance: inferir causa de caída, asistencia o avisos reales,
  reconocimiento facial o identidad nominal, seguimiento multipersona,
  entrenamiento, nube, grabación de vídeo o audio, HARE en producción,
  Simuletic y R3 como generadores del aviso. No se toca ningún archivo fuera
  de `entrega_v2/`, ni se abre `test`, `holdout`, `test_real` o vídeos no
  autorizados. Un replay de un vídeo local aportado expresamente es un
  diagnóstico opcional, no parte del modo cámara ni de los datos empaquetados.

## S2 · Componentes e interfaces internas

| Componente | Entrada → salida | Responsabilidad |
|---|---|---|
| `config.py` | Perfil local validado → configuración inmutable | Pesos y hash, geometría, temporización y modo. No inferir rutas al repo padre. |
| `source.py` | Cámara local / traza sintética → `FramePacket` | Número de secuencia, tiempo de evidencia, marca monotónica de recepción y estado de la fuente. En cámara, una sola imagen pendiente: se sustituye por la más reciente. |
| `pose.py` | `FramePacket` → detecciones | Caja, confianza y los 17 puntos con sus confianzas para el mismo índice de detección. No selección ni reglas aquí. |
| `reglas/postura.py` | Detecciones → `Observation` | Asociación local, calidad, postura y motivo de incertidumbre. No consulta la sala, no maneja temporizadores ni envía avisos. |
| `reglas/permanencia.py` | `Observation` ordenada → estado y eventos | Acumular evidencia, suspender/resetear, bloquear duplicados y rearmar. Sin OpenCV, GPU ni reloj global. |
| `app.py` / `telemetry.py` | Estado y eventos → salida local | Mostrar estado y salud, registrar metadatos cuando se autorice y medir latencia. Nunca grabar imágenes ni enviar alertas. |
| `evaluation.py` | Intervalos anotados + eventos y cobertura → informe | Emparejamiento uno a uno, métricas por sesión y resumen con denominadores; no ajusta el perfil. |

`FramePacket` transporta `frame_id`, `event_ns`, `received_ns`, `image` y, si el backend
aporta una marca fiable, `source_time_ns` con su procedencia. Una `Observation`
transporta `event_ns`, `session_id`, `episode_key` local no persistente,
`state` y `reason`. Los estados de entrada son `FLOOR`, `CLEAR_UPRIGHT`,
`CLEAR_OTHER` y `UNKNOWN`. El núcleo recibe las marcas desde fuera para poder
probar exactamente los límites sin `sleep`. `event_ns` es el reloj causal:
en cámara parte de recepción monotónica y en una traza o replay autorizado
representa el tiempo transcurrido de la fuente, nunca el tiempo que tardó
en procesarse. No inventar tiempos de vídeo si faltan marcas fiables ni
avanzar artificialmente el final del clip. `received_ns` queda para
instrumentar latencia de software; no equivale a latencia cámara-a-pantalla.

## S3 · Perfil inicial y criterio de postura

- `s1280`: `yolo26s-pose.pt`, `imgsz=1280`, `conf=0.25`, lote 1, objetivo de
  8 decisiones/s, `persistence_s=120`, `rearm_s=2` y `max_gap_s=0.20`.
  Verificar los pesos de partida por SHA-256:
  `a083adb42303728ae14c4bd6bd56d80da46f82fb2564dbd6f31dcc92ea321646`.
  No descargar por nombre; el operador proporciona la ruta local. Un hash
  incorrecto impide el arranque en modo cámara.
- El perfil no declara la sala: no hay polígonos, resoluciones exigidas ni
exclusiones que validar. Todo el fotograma es suelo y la decisión depende
solo de la postura, de modo que el mismo perfil sirve en cualquier
habitación y resolución.
- Una caja finita y no degenerada y puntos de tronco fiables son requisitos
  para decidir `FLOOR`. Combinar **aspecto de caja** y **orientación de tronco**
  para distinguir tumbado de sentado; `CLEAR_UPRIGHT` requiere además evidencia
  positiva de extensión de la pierna, no basta `no FLOOR`. Implementar estos
  criterios como geometría documentada y configurable; el perfil puede fijar
  los mínimos de confianza de puntos, aspecto y ángulos. Si no los fija se
  usan los provisionales del paquete, que son los únicos medidos hasta ahora.
  No trasladar valores de `reglas.py` sin validarlos para esta tarea.
- Asociación inicial conservadora: aceptar una detección válida única y
  continuar solo si la siguiente coincide espacialmente con la última caja
  mediante un mínimo de IoU fijado en el perfil. Cero/múltiples detecciones,
  rechazo de continuidad, edad excesiva del frame o geometría insuficiente
  generan `UNKNOWN` con motivo. Un cambio identificable de objetivo rompe el
  episodio antes del aviso. Una nueva identidad no puede heredarlo. El
  resultado es continuidad observada, no identidad certificada.

### S3.1 · Suelo único y límite conocido

No se dibuja el suelo ni se excluyen muebles. El suelo es el fotograma
completo; el centro inferior de la caja solo interviene para asociar
detecciones de la misma persona, no para decidir la zona.

Se probó lo contrario —polígonos de suelo y exclusiones de cama o sofá— y se
descartó con su medición. En OmniFall las caídas de `songsong` ocurren
**sobre un sofá**, así que vetar el mueble suprimía 10 falsas alarmas pero
también 13 avisos de caída real. Un veto que calla caídas no es una mejora de
precisión; el detalle está en `openspec/changes/` y no se reintroduce sin un
dato nuevo que lo contradiga.

Consecuencia aceptada: una persona tumbada en una cama o un sofá cuenta como
permanencia en el suelo. Por eso el modo cámara es de sombra y la aceptación
con participantes independientes sigue pendiente.

## S4 · Temporizador causal y fallos

1. El primer `FLOOR` inicia un episodio con cero tiempo acreditado. Dos
   observaciones `FLOOR` consecutivas de la misma asociación, sin estado
   intermedio y separadas por `0 < Δt <= 0.20 s`, acreditan `Δt`. No contar
   ticks teóricos ni tiempo transcurrido sin observaciones.
2. Un `UNKNOWN` breve no incrementa el contador. Si se recupera el mismo
   objetivo dentro del límite desde la última observación válida, se conserva
   lo acreditado, pero no se abona el intervalo no observado ni se alerta
   durante él. Si se supera el límite, se reinicia la acumulación previa
   al aviso. Un `CLEAR_*` confirmado o el cambio de objetivo también la rompe.
3. Emitir cuando un `FLOOR` válido eleva el tiempo acreditado a **120 s o más**.
   Una vez emitido, el aviso se sigue considerando emitido durante pérdidas
   de observación: no se rearma por incertidumbre ni por cambio de caja.
   Rearmar solo tras **2 s acreditados** de `CLEAR_UPRIGHT` de la asociación
   original. Si no puede recuperarse esa asociación, queda bloqueado hasta
   que el operador finalice la sesión y abra otra; nunca hay un segundo
   aviso automático a partir de ese mismo episodio incierto.
4. Rechazar marcas repetidas o anteriores sin generar evidencia. Un cambio de
   sesión, reloj inválido o reinicio de cámara invalida la continuidad.
   Mostrar el estado degradado. No fabricar cajas, pose ni postura intermedia.
5. A 8 Hz puede haber 250 ms entre observaciones válidas al perder un tick;
   **el perfil base de 200 ms reinicia en ese caso**. Si una campaña de
   medida muestra que ese límite domina los fallos, documentar una variante limitada
   antes de la aceptación: se debe justificar su máximo individual y su
   máximo acumulado de incertidumbre; nunca acredita tiempo no observado.
   No se activa un puente de huecos ni se cambia el perfil a partir de
   resultados de aceptación o de modo sombra.

## S5 · CLI, telemetría y aceptación técnica

La CLI propuesta tendrá `doctor`, `demo`, `camera`, `bench` y `evaluate`; los
comandos completos están en el [README](../README.md). `doctor` verifica entorno y
pesos sin abrir una cámara. `demo` no necesita pesos, cámara ni red. `camera`
requiere pesos verificables y una fuente autorizada, y usa el fotograma
completo como suelo. El `--device-index` identifica la cámara local,
no la GPU; `inference_device` del perfil fija CPU/GPU.

Telemetría desactivada salvo ruta autorizada. En caso de activarla: sesiones
pseudónimas, estados, motivos, marcas relativas, métricas de rendimiento y
hash del perfil. Sin imágenes, puntos corporales, cajas, nombres, audio ni
identificadores persistentes. Eventos y perfiles tienen versión de esquema.
El informe distingue exposición programada, exposición observable, positivos,
negativos y periodos no adjudicables. Los resultados y criterios se definen en
[EVALUACION.md](EVALUACION.md).

**Aceptación técnica propuesta en el equipo destino:** después del
calentamiento, al menos 7,5 decisiones procesadas por segundo de media y p95
de recepción a publicación de estado ≤250 ms en 120 s de prueba, sin cola
creciente ni avisos con imágenes caducadas. Medir también p95 de edad de la
imagen y mayor hueco entre observaciones válidas en suelo; aprobar el ritmo
no prueba que se alcancen 120 s de evidencia de postura. Anotar los límites
exactos de la instrumentación y la configuración del equipo. No presentar
estas cifras propuestas como rendimiento medido.
