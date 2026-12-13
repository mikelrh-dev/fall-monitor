# Grabación/replay sincronizado de sesiones (T4 v2)

Para poder repetir una sesión sin volver a ejecutar el modelo, y sin estar
presente: se graban las detecciones ya calculadas con sus timestamps y el
replay las alimenta al motor tal cual. Sirve para futuros vídeos de cámara
real y para comparar configuraciones del motor sobre exactamente las mismas
observaciones. Ojo al alcance (sección 4 del goal): comparar tolerancias o
perfiles en replay no sustituye la validación funcional en vivo.

## Formato (JSONL)

Primera línea, cabecera:

```json
{"tipo":"cabecera_sesion","version":1,"perfil":"motor_simple_v1","imgsz":1280,"conf":0.1,"dispositivo":"cuda","pesos_sha256":"62BB56EA…855D","fuente":"…","fps_objetivo":15.0,"fps_nativo":29.9}
```

Una línea por frame seleccionado en la rejilla de 15 FPS:

```json
{"frame_index":0,"timestamp_ns":0,"received_ns":123456789,"descartados":0,"detections":[{"bbox_xyxy":[x1,y1,x2,y2],"confidence":0.9,"keypoints":[[x,y,c], …]}]}
```

- `timestamp_ns`: instante de la fuente (en fichero, índice/fps nativo; en
  cámara o URL, `monotonic_ns` al leer el frame).
- `received_ns`: `monotonic_ns` al procesar. La pareja permite reconstruir
  latencias y huecos de proceso sin inventar observaciones.
- `descartados`: frames descartados por la rejilla desde el seleccionado
  anterior. Un hueco queda registrado como hueco, nunca como permanencia.
- `detections`: mismo esquema que la caché de predicciones existente
  (`bbox_xyxy`, `confidence`, `keypoints`).

## Uso

```bat
REM Vídeo (ejemplo de validación de esta feature)
python scripts\grabar_replay.py --video <mp4> --salida sesion.jsonl --imgsz 1280 --conf 0.10 --dispositivo cuda --fps-objetivo 15

REM Sesión real sin presencia: webcam por índice o URL de cámara
python scripts\grabar_replay.py --indice 0 --salida sesion_camara.jsonl --max-frames 9000
python scripts\grabar_replay.py --url http://…/video --salida sesion_movil.jsonl

REM Replay (perfil de la cabecera o el que se pase)
python scripts\reproducir_replay.py sesion.jsonl
python scripts\reproducir_replay.py sesion.jsonl --perfil motor_simple_v1
```

La grabación usa el `PoseAdapter` del repo y la rejilla `_MuestreadorVideo`
del visor web; el replay crea el motor con `motor_prueba.crear_motor_prueba`.
No se guardan imágenes: el replay reproduce decisiones del motor, no el
render del visor.

## Validación (vídeos completos, CUDA real, sin caché)

| Vídeo | Grabación | Replay |
|---|---|---|
| `GMDCSA24__Subject_2__Fall__17.mp4` (fall, dev) | 194 frames leídos → 97 seleccionados, 97 descartados por rejilla | **1 episodio** a los 3,215 s (track 1), igual que el registro en vivo (3,2 s) |
| `fallvision__raw__nf_raw_b_3__B_M_12.mp4` (not_fallen, dev) | 91 leídos → 45 seleccionados, 46 descartados | **0 episodios**, igual que el estado SIN CAÍDA en vivo |

Sesiones generadas fuera del repo (regenerables con los comandos de arriba):
`…\entrega-v2-checkpoint\sesiones\gmdcsa17.jsonl` (SHA256 `9577C913…15D3C`,
150.368 bytes) y `adl_bm12.jsonl` (SHA256 `810BCCFC…AD64`, 105.491 bytes).

Tests automatizados sin presencia: `tests/test_grabar_replay.py` cubre el
roundtrip de serialización, la grabación de un vídeo sintético con un
adaptador doble (sin modelo) y el replay de una caída sintética contando el
episodio. Formularios de uso en sesiones reales prolongadas (duración,
rotación de ficheros) quedan para el protocolo webcam de T10.
