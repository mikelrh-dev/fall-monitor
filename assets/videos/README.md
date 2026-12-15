# Clips de prueba

Ocho copias históricas de clips de `data/GMDCSA24`, elegidas **midiendo** una a una
con `yolo26s-pose@1280` y los umbrales provisionales del visor (3 s de
permanencia). Cuatro son caídas y cuatro son actividades cotidianas; en los ocho
el modelo se comporta como se espera. No son datos de evaluación ni de
aceptación. Esos nombres antiguos ya no están en esta carpeta: la copia actual
contiene la selección diagnóstica de 40 de abajo, con los nombres del manifiesto.

| Archivo | Tipo | Origen | Resolución | Duración | Detección | `FLOOR` máx. | Aviso (3 s) |
|---|---|---|---|---|---|---|---|
| `gmdsca24_s1_fall_03.mp4` | caída | `data/GMDCSA24/Subject_1/Fall/03.mp4` | 1280x720 | 5,9 s | 100 % | 3,3 s | sí |
| `gmdsca24_s1_fall_07.mp4` | caída | `data/GMDCSA24/Subject_1/Fall/07.mp4` | 1280x720 | 5,2 s | 100 % | 3,5 s | sí |
| `gmdsca24_s3_fall_05.mp4` | caída | `data/GMDCSA24/Subject_3/Fall/05.mp4` | 1280x720 | 10,0 s | 99 % | 4,9 s | sí |
| `gmdsca24_s3_fall_07.mp4` | caída | `data/GMDCSA24/Subject_3/Fall/07.mp4` | 1280x720 | 9,0 s | 100 % | 5,4 s | sí |
| `gmdsca24_s1_adl_04.mp4` | actividad | `data/GMDCSA24/Subject_1/ADL/04.mp4` | 1280x720 | 5,8 s | 99 % | 0,0 s | no |
| `gmdsca24_s2_adl_06.mp4` | actividad | `data/GMDCSA24/Subject_2/ADL/06.mp4` | 1280x720 | 10,8 s | 100 % | 0,0 s | no |
| `gmdsca24_s3_adl_19.mp4` | actividad | `data/GMDCSA24/Subject_3/ADL/19.mp4` | 640x480 | 6,5 s | 98 % | 0,1 s | no |
| `gmdsca24_s4_adl_18.mp4` | actividad | `data/GMDCSA24/Subject_4/ADL/18.mp4` | 640x480 | 14,1 s | 100 % | 0,0 s | no |

- Las cuatro caídas dan **un aviso** cada una con el umbral de demo de 3 s.
- Las cuatro caídas terminan **en el suelo**, comprobado en el último fotograma.
  Se descartaron las que acababan sobre la cama (por ejemplo, `Subject_2/Fall/03`).
- Las cuatro actividades **no** llegan a `FLOOR` sostenido y no avisan.
- Los porcentajes son de fotogramas, no de eventos; no se presentan como
  recall.

Medido en esta sesión con `models/pesos/yolo26s-pose.pt`, `imgsz=1280`,
`kconf=0.5`, `aspecto_min=1.1`, `angulo_max=60`, `extension_min=160`,
`iou_min=0.3`, `max_gap=0.5`. Todos los originales siguen intactos en
`data/GMDCSA24/`; las copias tienen el mismo SHA-256 que su origen.

Los clips pertenecen al dataset GMDCSA24, con sus propias condiciones de uso.
Se mantienen aquí para prueba funcional local: no se redistribuyen con la
entrega y su licencia debe revisarse antes de publicar cualquier material que
los incluya. No se han extraído fotogramas ni transformado los vídeos.

## Selección de diagnóstico train (40 vídeos, por dataset)

Esta carpeta contiene los 40
eventos seleccionados a partir del diagnóstico de la caché train
(`data/manifests/diagnostico_train.csv`), organizados por dataset en
subcarpetas `gmdcsa24/ fallvision/ mcfd/ le2i/ urfall/ edf/`, con nombre
` <event_id>.mp4`. La columna `video_local` del manifiesto apunta a ellos con
rutas relativas a la raíz del repo, así que el proyecto se puede trasladar a
otro ordenador conservando la estructura.

- En su día, 6 clips GMDCSA24 presentes en la raíz se movieron a `gmdcsa24/`
  tras verificar SHA-256 (sin duplicados); en la copia actual esa subcarpeta
  contiene los clips de la selección de 40, con nombres de manifiesto. Los
  otros 2 clips históricos (`gmdsca24_s2_adl_06.mp4`,
  `gmdsca24_s4_adl_18.mp4`) **no** forman parte de la selección de 40 y no
  están en esta carpeta en la copia actual.
- El resto se copió desde los orígenes indicados en `video_original`
  (verificado por SHA-256) sin modificar los originales.
- Los 6 de UR Fall no existían como MP4: se generaron desde sus secuencias
  PNG (`adl/`, `caidas/`) con `cv2.VideoWriter` (mp4v), 640x480, un PNG por
  frame en orden y FPS constante derivado de los timestamps del sidecar
  (≈30 fps; 29,75-30,00). URFall se distribuye bajo licencia académica no
  comercial (`NOTICE.md`): no redistribuir sin cumplir sus condiciones.
- En el manifiesto se corrigieron 5 `video_original` que apuntaban al vídeo
  de otro evento (fallvision C_N_05 y S_N_02, le2i video_20 y video_45,
  urfall fall-12); la corrección quedó anotada en `notas`.
- Tamaño total de la selección: 238 531 739 bytes ≈ 227,5 MiB (incluye EDF,
  los tres vídeos más largos). Todo `assets/videos/` ocupa ≈244 MiB contando
  los 2 clips históricos no seleccionados.

Uso: `scripts/probar_web.py --pesos <cualquier-peso>.pt` sin rutas posicionales
ni `--carpeta` reproduce estos 40 en inferencia real; `--modo cacheado` sigue
siendo la herramienta interna de diagnóstico/calibración. Los `.mp4` están
excluidos de git (`.gitignore`): no se publican con el repositorio.

En un clon limpio esta carpeta solo trae este README. Si quieres probar el
visor, copia tus propios `.mp4` aquí dentro (también valen subcarpetas) y
lánzalo sin rutas: los encuentra solos. Ningún vídeo se sube a git con el
repositorio. Ojo: si alguno de los 40 del manifiesto existe en disco, esa lista
manda y los clips extra copiados no aparecen; usa `--carpeta` para forzar tu carpeta.
