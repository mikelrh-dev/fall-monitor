# Campaña validación + coherencia UI/UX (solo presentación)

Objetivo: validar la reestructuración/limpieza (oleadas 1–4) y mejorar coherencia funcional-aparente, UI y UX sin perder estabilidad. Checkpoint local `checkpoint-pre-campana-ui` en `becc89b`; sin push; commits locales reversibles por bloque. Jupyter fuera.

**RESTRICCIÓN PRIORITARIA (usuario):** solo se autorizan modificaciones de UI/UX y representación de estados en la capa de presentación. Motor de reglas, tracking, permanencia, recuperación, rearme y configuración funcional: solo lectura. Todo defecto funcional se documenta (causa, evidencia, posible solución) y NO se implementa sin autorización expresa. Las decisiones del motor se preservan exactamente.

## Specs

- S1 Validación de cableado: YOLO→motor simple→tracking→permanencia→visores/cámara/web/lanzadores; imports, configuración efectiva, rutas, contratos y cero dependencias accidentales de `.archive`; cámara local/móvil solo sin activar cámaras físicas (estático/ayudas); suite completa y replay670 (352/32/41/227, 479 episodios, gold 124→12).
- S2 Muestra de vídeos: desde el manifiesto cache15 (670 eventos), ≥200 vídeos distintos aleatorios con semilla reproducible y representación por dataset y positivos/negativos; ejecución por web ordinaria con inferencia real CUDA (`best.pt`, imgsz1280, conf 0.10, objetivo 15 FPS); la caché es referencia, no sustituto. Registro por vídeo y conclusiones cuantitativas/cualitativas, distinguiendo sistemático de aislado; sin ajustes vídeo a vídeo.
- S3 Auditoría UI/UX: tumbado en rojo con SIN CAÍDA; de pie con POSIBLE CAÍDA/EN HORIZONTAL; temporizadores overlay vs panel; recuperación/rearme/estados residuales; instantánea vs estabilizada; redundancia e historial confundido con estado actual. Clasificar origen: motor / integración / sincronización / UI.
- S4 Coherencia visual (SOLO presentación): desacoplar postura de nivel de alerta; colores centralizados por track (verde normal, amarillo evaluando, naranja permanencia sin caída, rojo caída activa, gris incierto); «POSIBLE CAÍDA» → «Evaluando movimiento»; separar estado actual de historial y permanencia de caída; simplificar redundancias y jerarquía; detalles técnicos desplegables; escritorio y móvil.
- S5 Coherencia funcional (SOLO auditoría + representación): estados por persona/ID/fotograma/timestamp coherentes entre overlay y panel; UNKNOWN/pérdida ≠ recuperación; LYING ≠ FLOOR automático. Defectos del motor: documentar, no implementar.
- S6 Validación final: repetir la muestra de 200 tras consolidar mejoras UI; comparar por evento; preservar replay670, suite, rendimiento y filtro de fantasmas; capturas/trazas/conclusiones/commits reversibles; verificación independiente obligatoria.

## Tasks

- T1 Fase 1 validación cableado | S1 | parent+explorer | en curso
- T2 Muestra 200 aleatoria + ejecución Playwright baseline | S2 | parent (script Temp) | pendiente
- T3 Auditoría UI/UX (mapa de estados/colores/DOM) | S3,S5 | explorer read-only | pendiente
- T4 Implementación UI/UX (único escritor, commits separados visual/funcional-aparente) | S4 | delegated | bloqueada por T2/T3
- T5 Registro de defectos funcionales (documento, sin implementar) | S5 | parent | pendiente
- T6 Repetición muestra + verificación independiente | S6 | parent+verify | pendiente

## Log

### L1 — objetivo y restricción del usuario (2026-12-13)
"validar la reestructuración y limpieza de Fall Monitor y mejorar su coherencia funcional, UI y UX sin perder estabilidad" con fases VALIDACIÓN / CAM DE VÍDEOS (≥200 aleatorios de 670, Playwright, inferencia real CUDA) / AUDITORÍA UI-UX / COHERENCIA VISUAL / COHERENCIA FUNCIONAL / SEGURIDAD Y CALIDAD / VALIDACIÓN FINAL; y la restricción prioritaria de solo presentación (arriba). Sin entrenar, sin pesos, sin holdout, sin instalar dependencias, sin cámaras físicas, sin push. Jupyter fuera.

### L2 — checkpoint y preparación de muestra (2026-12-13)
- Tag local `checkpoint-pre-campana-ui` en `becc89b`; rama 6 commits por delante de origin (sin push en esta campaña).
- Fase 1 parcial: suite 246 OK re-ejecutada. Playwright Python no está en el entorno; sí hay paquete Playwright de Node en caché npx (`%LOCALAPPDATA%\npm-cache\_npx\30729...`) — vía de automatización sin instalar nada, a confirmar navegadores.
- Manifiesto 670: fallvision 321, mcfd 120, le2i 107, GMDCSA24 75, urfall 41, edf 6; label fall 393 / not_fallen 259 / mixed 18. Muestreo estratificado semilla 20261213 (redondeo por estrato: 199; se amplía a ≥210 intentados para garantizar ≥200 completados). Duración estimada de la muestra por líneas de caché15 (/15 fps): ~44 min para 199 vídeos. Muestra provisional en Temp `campana200_muestra.csv`.

### L3 — Ejecución baseline de la muestra y corrección de medición (2026-12-13)
- Muestra final: 228 filas (215 base + 13 de relleno mp4). De las 215 base, 202 eran mp4 y 13 secuencias de frames PNG en zip (URFall): el visor ordinario solo reproduce mp4 (`probar_web.py:1703`), así que esas 13 quedan registradas como `SKIP_ZIP_FRAMES` sin usar ffmpeg. Jugables: 215 mp4 (202 + 13 de relleno).
- Primera ejecución (v1): los 215 completaron. Cruce inicial vivo-vs-caché sobre la misma muestra: caché TP114/FN13/FP7 frente a vivo TP54/FN73/FP8 — divergencia aparentemente enorme.
- **Artefacto de medición detectado y corregido**: el reproductor reinicia motor y contador de avisos en cada vuelta (`probar_web.py:1027-1047`), y el snapshot por tiempo de la v1 caía ~25 % dentro de la segunda pasada, infracontando avisos. La v2 polla `/estado` cada 500 ms, corta en el reinicio de `instante_s`, conserva el máximo de avisos de caída durante la pasada y el banner previo al reinicio. Smoke v2: `mcfd__chute05_cam6` (fall) pasa de «SIN EVIDENCIA/avisos 0» (v1) a «CAÍDA DETECTADA, avisos_caida_max=1». La configuración de detección viva es idéntica a la de caché (conf 0,10, imgsz 1280, mismo SHA de pesos, cabecera cache15): la divergencia restante tras corregir la medición será el objeto del documento de defectos funcionales (T5), sin implementar nada del motor.

### L4 — Baseline v2 cruzada y documento de defectos (2026-12-13)
- Ejecución v2 completa: 215 jugables (13 zip saltados), 23 cierres por timeout sin reinicio detectado (máximo de avisos sobre varias vueltas idénticas; veredicto por evento intacto).
- **Vivo ≡ caché exactamente en los 215 eventos**: TP114 FP7 FN13 TN81 en ambos, 0 divergencias por evento y por dataset (mcfd TP39/39 en ambos; fallvision TP44/FN8 en ambos). fps proceso: mediana 15,0, mín. 9,5, máx. 20,4. El cableado YOLO→motor→web es coherente tras las oleadas 1–4; la divergencia de la v1 era el artefacto de medición descrito en L3.
- Comportamiento visible residual (presentación/integración, no motor): banner final «SIN CAÍDA» en 17 fall y «POSIBLE CAÍDA» en 17 fall pese a aviso emitido en la pasada; «POSIBLE CAÍDA» en 10 not_fallen; «SIN EVIDENCIA» en 4 fall. Duplicados ≥2 avisos: 14 en vivo / 15 en caché (mcfd 12 en ambos) — comportamiento del motor, documentado en T5 sin implementar.
- T5 creado: `docs/entrega_academica/DEFECTOS_FUNCIONALES_CAMPANA.md` (D1 duplicidad del motor, D2 rótulo final vs historial, D3 artefacto de medición resuelto). Ningún defecto funcional implementado, por la restricción de campaña.
- Siguiente: oleada UI (T4) con escritor único; repetición de la muestra (T6) tras consolidar.

### L5 — Oleada UI ejecutada y verificada visualmente (2026-12-13)
- Escritor único (sesión `ses_d904592ccffeeVlpVpjX0rJFOi`), solo presentación: color de caja/esqueleto/etiqueta desacoplado de la postura y gobernado por nivel de alerta (verde normal incluido tumbado, amarillo evaluando, naranja permanencia con aviso ya emitido —campo existente `TimerUpdate.alerted` por track—, rojo caída confirmada, gris sin evidencia); «POSIBLE CAÍDA» → «Evaluando movimiento» (grep en assets/scripts/src: 0 hits); chip de permanencia con ID real del track representativo; tarjeta «Permanencia en suelo»; panel «Último aviso pendiente de juicio» separado del «Historial de avisos»; reset de `maxFotogramaVisto` al cambiar de vídeo; leyenda de niveles; clases `.pastilla` alineadas al mapeo. `probar_web.py` sin tocar (cadencia de `62ae366` preservada byte a byte; el aviso de HEAD movido se incorporó reelendo los ficheros).
- Verificación del escritor: suite 246 OK, smoke HTTP 200, harness DOM-stub del mapeo. Spot-checks del padre: bats solo líneas `rem` (0 no-rem), comparadores nuevos solo en la función de mapeo de color.
- Playwright padre (CUDA, vídeos completos): ADL B_M_12 tumbado ahora en **verde** con «Sin caída» y chip «Permanencia ID 2» (captura `v8_adl_ui.png`); Fall_17 con «Caída detectada» en rojo e historial separado (capturas `v8_fall_ui.png`, `v8_fall_ui2.png`); consola sin errores.
- Siguiente: repetición de la muestra de 215 con la UI nueva (T6) y comparación por evento contra el baseline.

### L7 — Cierre de campaña (2026-12-13)
- T6 completada con la salvedad decidida por el usuario: la repetición post-UI se detuvo en 172 vídeos jugables ejecutados (el baseline v2 sí completó los 215). Comparación sobre los 172 comunes: 0 divergencias de veredicto, «POSIBLE CAÍDA» residual 0 (L6).
- Verificación independiente `gentle-ai-verify` (`ses_d8fd6363bffeW4MD2EbZxF7Kik`) sobre `becc89b..9c0677b`: **sin bloqueantes; todos los ítems MET**. Con WIP concurrente de otro agente en el worktree (filtro/motor/probar_web sin commitear), repitió las sondas clave sobre snapshot puro de HEAD (hashes de blob verificados): suite 246 OK, replay670 352/32/41/227 episodios 479, gold 12/124; su propio check Playwright (visor en limpio) sin incidencias. Scratch retirado por el padre.
- Estado final: commits de campaña locales `77f6c23` (docs baseline), `255c77d` (UI), `38f4a55` (bats), `9c0677b` (micro-fix; incluye por arrastre los renombres de notebooks ya staged por el usuario, al 100 % sin cambios de contenido) sobre el remoto del usuario en `e0472b3`. Sin push de campaña. El WIP del otro agente (filtro de fantasmas/motor/probar_web) queda intacto y fuera de esta campaña; los defectos funcionales observados siguen documentados en `DEFECTOS_FUNCIONALES_CAMPANA.md` sin implementar.

### L6 — Repetición post-UI, auditoría visual de 50 y micro-corrección (2026-12-13)
- Repetición de la muestra con la UI nueva detenida por decisión del usuario en 172 vídeos jugables ejecutados (de 215 planificados; el baseline v2 sí completó los 215). Comparación sobre los 172 comunes: **0 divergencias de veredicto** (TP98 FP5 FN12 TN57 en ambas pasadas), «POSIBLE CAÍDA» residual = 0, duplicados ≥2 idénticos (14 y 14).
- Auditoría visual directa en Playwright (padre, 50 aleatorios semilla 777, captura por vídeo): mapeo de colores correcto en todos los niveles (tumbado en verde sin caída, candidata en amarillo, confirmada en rojo, desconocida en gris). Residuales de presentación hallados: panel «Último aviso pendiente» pegado entre vídeos (causa raíz: `display:flex` en las tarjetas anulaba `[hidden]`), HUD quemado con «HORIZONTAL DETECTADO», caja verde con postura estabilizada UNKNOWN, y línea quemada «perfil motor_simple_v1 | objetivo…». De motor (documentados, no tocados): roja persistente con persona de pie por *rearme pendiente* (`181_cam7`) y esqueletos fantasma parciales escasos (`147`, `160`).
- Micro-corrección del escritor único (items 1–5): `[hidden]{display:none!important}` + limpieza del panel al cambiar de vídeo; HUD a «PERMANENCIA EN SUELO / en suelo» con color por nivel; precedencia UNKNOWN estabilizada → gris; fuera la línea quemada de perfil en `probar_web.py` (bloque de 11 líneas, cadencia de `62ae366` intacta, spot-checked); «(no es una caída)» solo cuando el track representativo está en NORMAL (con candidata se omite; con confirmada se muestra «con caída confirmada»). Suite 246 OK; greps residuales a cero.
- Check visual del padre repetido tras detectar un servidor anterior aún escuchando en el puerto 8809 con código viejo en memoria (primera captura inválida, rehecha): ADL con HUD nuevo, sin línea de perfil y sin panel residual; capturas `v9_*` (auditoría) y `v10b_*` (micro-fix) en `docs/entrega_academica/capturas/`.
