# Defectos funcionales detectados en la campaña UI/UX — solo documentación

Campaña de validación/coherencia (dic. 2026), muestra aleatoria estratificada de 215 vídeos
jugables de los 670 de train (semilla 20261213) ejecutados por web ordinaria con inferencia
real CUDA (best.pt, imgsz1280, conf 0,10, 15 FPS) y cruzados evento a evento contra la caché
cache15 con el mismo motor y perfil. **Por la restricción de campaña, ninguno de estos puntos
se implementa sin autorización expresa del usuario; el motor no se ha tocado.**

## D1. Duplicidad de avisos de caída dentro de un mismo vídeo (observado, motor)

- Evidencia: 14 de 215 vídeos con ≥2 avisos de caída en vivo (mcfd 12, fallvision 1, edf 1);
  en caché, 15 con ≥2 eventos (mcfd 12, fallvision 2, edf 1). La duplicidad existe igual en
  vivo y en caché: no es del cableado web, es comportamiento del motor (re-disparo tras
  recuperación/rearme o por tracks múltiples dentro del mismo evento).
- Impacto visible: el contador «avisos» del visor sube a 2–5 en vídeos mcfd (p. ej.
  `mcfd__chute12_cam2` con 5 en la primera pasada de medición).
- Posible solución (requiere autorización): trazar por evento los `fall.event` del motor en
  esos vídeos (track_id, motivo, instantes) y decidir si la deduplicación por episodio debe
  aplicarse también dentro del mismo vídeo/track. No implementado.

## D2. El rótulo final no refleja el aviso emitido durante la pasada (presentación/sincronización)

- Evidencia: en la muestra, 17 vídeos `fall` terminan con banner «SIN CAÍDA» y 17 en
  «POSIBLE CAÍDA» pese a que el máximo de avisos de caída durante la pasada es ≥1 en los
  detectados (TP vivo = TP caché = 114; divergencia vivo/caché = 0). El banner refleja el
  instante final (candidatura caducada, recuperación o reinicio de bucle), no el historial
  de la pasada.
- Tratamiento: dentro de la restricción de presentación, la oleada UI separa estado actual
  de historial («Último aviso» con su instante) para que la contradicción desaparezca sin
  tocar el motor.

## D3. Artefacto de medición de la campaña (resuelto, informativo)

- La primera ejecución de la muestra infracontó los avisos en vivo (TP54 frente a TP114 de
  caché) porque el snapshot por tiempo caía tras el reinicio de bucle, que pone a cero el
  contador de avisos (`scripts/probar_web.py:1027-1047`). Corregido midiendo el máximo de
  avisos de caída durante la pasada y cortando en el reinicio de `instante_s`. Con la
  medición corregida, vivo y caché coinciden exactamente en los 215 eventos.
- 23 vídeos cortos no dispararon la detección de reinicio y cerraron por timeout (94 s);
  su máximo de avisos cubre varias vueltas idénticas del mismo vídeo, por lo que el veredicto
  por evento no cambia — aun así queda registrado como límite de la instrumentación.

## Sin defectos funcionales en el cableado

- Vivo ≡ caché por evento (0 divergencias en 215): la cadena YOLO → motor simple →
  tracking → permanencia → web es coherente tras las oleadas 1–4 de limpieza.
- Rendimiento en vivo: fps de proceso mediana 15,0 (mín. 9,5; mcfd ~19,5 — su cadencia
  fuente es mayor). Sin caídas del servidor durante el lote.
- Los 13 eventos URFall en zip de fotogramas PNG no son reproducibles por el visor ordinario
  (solo glob `*.mp4`); no es un defecto, es un límite de formato ya conocido de esa fuente.
