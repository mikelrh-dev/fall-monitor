# Diagnóstico caché train (8 FPS, Nano) — 2026-12-11

- Caché `b2c1b714…` verificada completa: 670/670 eventos train, 0 `.partial`, 0 errores de cabecera/cierre/conteo; ids idénticos a temporal `d748a393…`.
- Checkpoint: `weights_sha256=98aebe2a…` = `models/best.pt`; ajustes `imgsz=1280, sample_fps=8.0, confidence=0.25, iou=0.7, device=0`.
- Etiquetas caché: fall 393, not_fallen 259, mixed 18.
- Motor actual sin tocar parámetros sobre los 670 (script `scripts/diagnosticar_cache_train.py`, salida `data/manifests/diagnostico_eventos_train.csv`): fall detectada 115/393, no detectada 278; ADL sin aviso 259/259, **falsos positivos ADL = 0**; mixed_con_aviso 4, mixed_sin_aviso 14.
- Por dataset (detectada/no/ADL sin aviso): GMDCSA24 15/22/38; fallvision 14/148/159; le2i 25/43/39; mcfd 56/64 (sin ADL); edf 5/1; urfall 4 mixed_con/14 mixed_sin/23 ADL.
- Flags globales: exceso_unknown 217, multideteccion 201, exceso_abstencion 201, perdida_seguimiento 201, fall_sin_lying 177, transiciones_frecuentes 113, fall_lying_sin_confirmar 101, sin_deteccion_frecuente 64, keypoints_poco_fiables 32.
- Selección definitiva (~40) en `data/manifests/diagnostico_train.csv`: fall_detectada 10, fall_no_detectada 13, adl_sin_aviso 14, mixed_con 1, mixed_sin 2. Al no existir FP reales en ADL con parámetros actuales, no se incluyen FP inventados; los ADL próximos a transición se usan como sustituto y quedan anotados en `notas`.
- Reproductor cacheado: `scripts/probar_web.py --modo cacheado [--manifiesto …]` — CPU, sin YOLO/GPU, imágenes del temporal sincronizadas por `timestamp_ns`/`frame_index`, detecciones de la caché y el mismo `ShadowRuleEngine` + `serializar_diagnostico` que la inferencia real. UI en `assets/web/prueba.html` muestra dataset/estrato/outcome. Tests: `tests/test_probar_web.py` (3 passed, incluye sintético cacheado).
- Sin calibración de umbrales, sin inferencias nuevas, sin acceso a val/test/holdout/test_real, sin commits.
- Vídeos materializados (2026-12-11): los 40 de la selección están físicamente
  en `assets/videos/<dataset>/<event_id>.mp4` (227,5 MiB; 6 GMDCSA24 movidos
  tras verificar SHA-256, 28 copiados verificados, 6 UR Fall generados por
  `cv2.VideoWriter` mp4v a 640x480 y ≈30 fps desde los timestamps). El
  manifiesto usa rutas relativas (`video_local`; temporal/caché relativizados)
  y se corrigieron 5 `video_original` erróneos (nota en `notas`). Inferencia
  real por defecto desde el manifiesto: `probar_web.py --pesos …`; el modo
  cacheado se conserva como herramienta interna. Ver `assets/videos/README.md`
  (licencias: UR Fall no comercial; no redistribuir los vídeos fuera de sus
  condiciones). Verificados: 40/40 abren con cv2 y duran lo declarado; tests
  `tests/test_probar_web.py` 5 passed. Sin inferencias YOLO nuevas.
