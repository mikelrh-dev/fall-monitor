# MOTOR_BASELINE — Referencia congelada del motor de reglas

Documento de cierre de la campaña de correcciones verificadas en la web
ordinaria (probar_web.py con inferencia real). Congela el motor actual como
referencia para una futura arquitectura simplificada. No iniciar la
simplificación desde este documento sin leer las limitaciones.

## Identificación

| Elemento | Valor |
|---|---|
| Commit del motor (contenido) | `26c851f5661bcbeef356f60d261c6584b7976678` |
| Tag de referencia | `motor-acumulativo-v1` (apunta al commit que contiene este documento; resolver con `git rev-parse motor-acumulativo-v1`) |
| Rama | `feature/fall-rule-engine` |
| Base previa | `48f3430` (feat(h6): alta frecuencia hasta piloto…) |
| Pesos (externos, no versionados) | `models/best.pt` SHA256 `62bb56ea4d5c3d2969bb4418ccfb99cb705412f8b87eff5b1fa260e8494e855d` |
| Configuración acumulativa activa | `configs/candidata_h6_equilibrado_estatico_sentado_d005_agrupado_dedup_experimental.json` SHA256 `036378db63c345fbaa110686e4ab0566e50464594275f5ffb1927733dd96b403` |
| Configuración base visor (C2) | `configs/visor_prueba.json` SHA256 `42410a1e2ed4f89a204be4347b057bc82b1a91c349f49088538012a09449c2fe` |
| Parámetros efectivos de verificación | best.pt definitivo, imgsz 1280, conf 0,10, 15 FPS, dispositivo CUDA |

`models/best.pt` está ignorado por git: para restaurar hay que colocar el
fichero con el SHA256 indicado y verificarlo con
`Get-FileHash models/best.pt -Algorithm SHA256`.

## Perfil acumulativo (experimental, opt-in)

`h6_equilibrado_estatico_sentado_d005_agrupado_dedup`, compuesto por:

1. `h6_equilibrado` — `recumbent_min_descent_ratio=0.3` (candidata H6).
2. Supresión de tracks estáticos de baja confianza (fantasmas sobre
   muebles; cae la silla de Fall_07 sin tocar a la persona).
3. Desempate de sentado `sitting_wins_side_conflict` (ADL_04: SITTING
   1→32/87 detecciones en caché; verificado sentado en vivo).
4. `min_descent_ratio=0.05` en activación por movimiento (ADL_01/02/03 y
   B_N_121 dejan de confirmar en replay y en vivo sin CANDIDATE).
5. Agrupación de duplicados + `recovery_ns=2s` (chute01: 3→1 episodios
   en replay; 2→1 avisos en vivo).
6. Dedup espacial/temporal de episodios (ventana 15 s + distancia de
   centros ≤0,75 alturas): nunca bloquea caídas lejanas/tardías ni de
   otra persona.

Default de doble clic en los 4 BAT de inferencia
(`lanzadores/probar_web.bat`, `probar_web_red.bat`,
`probar_web_camara.bat`, `probar_camara.bat`). El default en código sigue
siendo C2 (`c2`); `--perfil c2` u otro perfil histórico se pide vía `%*`.
Se conservan todos los perfiles históricos registrados en
`scripts/motor_prueba.py`.

## Métricas y evidencia funcional

Replay @15 FPS sobre caché derivada (solo regresión secundaria):
TP 362 / FP 38 / FN 31 / episodios 477 (base equilibrado: 363/47/632).

Verificado en la web ordinaria con inferencia real (Playwright):
Fall_07 (persona confirma, silla suprimida), Fall_03, ADL_01 (sin
CANDIDATE), ADL_04 (sentado reconocido, sin confirmar), chute01 (1 aviso),
chute05/08/04 (1 aviso), Le2i Coffee/Home/Office12 (1 aviso), URFall
fall-01/05/12 (1 aviso), adl de URFall y Home38/Office19 (sin confirmar).

Suite en el árbol de trabajo al congelar: 873 tests, solo 4 fallos
conocidos (abajo). El subconjunto commiteado incluye los tests del motor
y la regresión cotidiana; los tests de líneas experimentales ajenas
(lab/zonas/S56–S70) no forman parte de este commit.

## Los 4 RED conocidos (tests/test_regresion_cama_36b117d.py)

- `test_flexion_confundida_con_tumbado_no_confirma` (fallo con
  configuración de visor; la variante conservadora sí pasa)
- `test_sentarse_y_tumbarse_en_cama_no_confirma`
- `test_tumbado_voluntario_en_sofa_no_confirma`
- `test_ya_tumbado_en_cama_rodando_no_confirma`

Son la especificación pendiente del problema cotidiano en cama/sofá;
quedan rojos por diseño con los defaults actuales.

## Limitaciones abiertas (no resueltas, no ocultarlas)

- **Office_video_23 (FP en vivo)**: persona flexionada sostenida
  clasificada LYING; la abstención por flexión y la compuerta de
  estabilización se verificaron en vivo ineficaces y no se incorporaron
  (mecanismos opt-in en código, perfiles `h6_flexion_prueba` y
  `h6_gate_prueba` solo para A/B).
- **Confirmaciones prematuras MCFD** (chute03/06/07): aviso en los
  primeros segundos (esqueleto en borde/entrada) además de la caída real.
- **CANDIDATE sostenido** en transiciones a sentado/cama sin confirmar
  (visible en banner durante la transición).
- **EDF 38/39**: pasadas en vivo solo por segmentos (timeout de
  Playwright); sin confirmar en los primeros 24 s.
- **B_N_121 / B_N_141 / C_D_0025**: sin mp4 en el repo; no evaluables en
  la web ordinaria sin montar vídeo desde fotogramas (ffmpeg prohibido
  sin autorización expresa).
- **Permanencia sobre camas/sofás y contexto visual automático**: no
  abordados (línea de contexto sin cablear; prohibido el veto por
  superficie en esta campaña).
- **Contradicciones banner/tarjetas/historial** observadas en capturas
  (p. ej. chip «Se recuperó» simultáneo a CAÍDA DETECTADA) sin corregir.

Mecanismos experimentales evaluados y **rechazados** (documentados en
`odd/tasks/h6-alta-frecuencia.md` L1–L38 e `experiments/h6_alta_frecuencia/`):
subir `sitting_knee_max` a 170°, `paired_vertical` como modo por defecto,
secuencia de transición 4/300 ms, `candidate_recovery_tolerance_ns=0`,
timeout de candidata 1,5 s, edad mínima de track 2–4 s, umbrales de
confianza de keypoints 0,30/0,50, shift/gap de asociación, compuerta
estabilizada y abstención por flexión.

## Exclusiones del commit

Cachés de inferencia (~977 MB: `cache15/`, `cache_corregida/`,
`cache_maestra/`), secuencias `.npz`, capturas y fotogramas
(`salidas/playwright_h6/`, `salidas/auditoria_h6_6/`), datasets,
`tools/` (laboratorio, trabajo no autorizado aquí), y el trabajo ajeno
sin commitear (p. ej. `zonas_superficie.py` modificado, docs y
experimentos de otras líneas), que permanece en el árbol de trabajo.

## Restauración

```powershell
git clone --branch motor-acumulativo-v1 <repo> .\fall-monitor-baseline
# colocar models/best.pt con SHA256 62bb56ea… (ver arriba) y verificar:
Get-FileHash .\fall-monitor-baseline\models\best.pt -Algorithm SHA256
$env:PYTHONPATH='src;scripts'
# suite del subconjunto commiteado (esperar solo los 4 RED conocidos):
python -m unittest discover -s tests
# uso personal (doble clic o explícito):
.\lanzadores\probar_web.bat                                        # acumulativo dedup
.\lanzadores\probar_web.bat --perfil c2                            # referencia original
```

Backups previos verificables en
`C:\Users\mikel\Documents\fall-monitor-backups\` (prefijos `pre-H6-`,
`pre-cableado-correccion-`, `pre-supresion-estatico-`, `pre-sentado-`,
`pre-flexion-`, `pre-cooldown-`, `pre-dedup-`, `pre-gate-`,
`pre-partialgate-`).

Ledger completo de la campaña: `odd/tasks/h6-alta-frecuencia.md`
(L1–L38) e informe `experiments/h6_alta_frecuencia/INFORME_H6.md` (§10).
