# Protocolo webcam v2 — sesión real sin presencia para la ejecución

Objetivo: medir en cámara real lo que la simulación no puede (huecos,
identidad tras oclusiones, coste extremo a extremo) y dejar sesiones
reproducibles con `scripts/grabar_replay.py`. La ejecución es automática;
la presencia solo hace falta para montar la escena con seguridad.

## Seguridad y montaje (presencia de 2 minutos)

- Cámara a la altura y distancia habituales de la sala, cuerpo entero en
  plano si es posible. Esterilla/colchón en el suelo para cualquier caída
  simulada. Nada de caídas reales desde altura ni sobre muebles.
- Persona que ejecuta: una sola por bloque. Nadie más en plano salvo el
  bloque de cruce, con dos personas ensayado y sin contacto.

## Grabación (automática)

```bat
REM Webcam local por índice (sesión libre, sin límite salvo --duracion-s si se añade en el futuro)
python scripts\grabar_replay.py --indice 0 --salida sesiones\camara_%FECHA%.jsonl --imgsz 1280 --conf 0.10 --dispositivo cuda --fps-objetivo 15

REM Móvil IP Webcam
python scripts\grabar_replay.py --url http://<ip-movil>:8080/video --salida sesiones\movil_%FECHA%.jsonl --imgsz 1280 --conf 0.10 --dispositivo cuda --fps-objetivo 15
```

La sesión guarda cabecera (perfil, imgsz, conf, hash de pesos) y por frame
los timestamps de captura y proceso, descartes de rejilla y detecciones.
No guarda imágenes. Para interrumpir: Ctrl+C; el JSONL conserva todo lo
grabado hasta el último frame completo.

## Bloques (en orden, 30–60 s cada uno)

1. **Entrada y salida**: entrar en plano, cruzar, salir. Mide nacimientos y
   muertes de track sin huecos.
2. **De pie quieto 30 s** y **sentado quieto 30 s** (confianza típica de la
   escena). Comprueba la supresión de inmóviles del filtro: debe verse en
   el replay si la pista desaparece sin movimiento.
3. **Acostarse en la cama despacio** y quedarse 20 s. Control negativo: no
   debe confirmar caída (sí permanencia tras su umbral).
4. **Rodar en la cama** ya tumbado, 20 s. Control negativo de re-disparos.
5. **Levantarse y volver a tumbarse** dos veces. Mide rearme/recuperación.
6. **Cruce de dos personas** en sentidos contrarios, dos pasadas. Mide
   identidad tras el cruce (ids en el replay, sin ground truth: comparación
   por continuidad de posición).
7. **Oclusión breve**: pasar tras un mueble 1–3 s y reaparecer. Mide huecos
   de 1 s y si la identidad vuelve (con tolerancia de 1000 ms debe volver
   tras <1 s; tras >1 s puede nacer otro id, y queda registrado).
8. **Caída simulada** sobre la esterilla desde de pie y, si el montaje lo
   permite con seguridad, desde sentado en el borde. Mide confirmación y
   permanencia posterior; levantarse tras 10 s para ver la recuperación.
9. **Luz baja** (misma escena 2 y 3 con luz reducida). Mide confianza de
   keypoints y postura en el límite.

## Análisis posterior (sin presencia)

```bat
python scripts\reproducir_replay.py sesiones\camara_%FECHA%.jsonl
```

De cada sesión se extraen, del propio JSONL y del resumen del replay:
FPS efectivo (frames seleccionados/segundos por `timestamp_ns`), huecos
(distribución de `timestamp_ns` entre frames), descartes de rejilla por
bloque, episodios emitidos y su timestamp, track-ids distintos e identidad
pre/post hueco en el bloque 7. Criterios de lectura (no de aceptación
automática): ningún hueco >1 s sin explicación en la escena; identidad
conservada tras huecos <1 s; bloques 3–4 sin episodios de caída; bloque 8
con episodio; el chip «Se recuperó» solo cuando el replay muestra
recuperación observada.

## Qué no cubre este protocolo

No hay ground truth de identidad ni de inicio de caída (se anota el bloque
y la hora relativa a mano en el nombre del fichero si hace falta). No
sustituye sesiones de aceptación con participantes independientes (F5b),
ni mide recall de campo. Sirve para cerrar H3 (distribución real de huecos)
y detectar incoherencias motor-interfaz en dispositivo real.
