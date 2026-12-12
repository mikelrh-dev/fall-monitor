# Integración del contexto de superficie en el laboratorio web (S68–S70) — diseño

Estado: **solo diseño**. No se ha modificado `tools/lab/`, ni creado ninguna
web nueva, ni ejecutado inferencia de muebles. El prototipo de contrato vive
en `contexto_superficie.py` ( namespace H6, tests 8/8 ).

## 1. Qué se reutiliza del laboratorio existente (no duplicar)

Mapa verificado con CodeGraph sobre el árbol actual:

- `tools/lab/servidor.py`: `SesionLab` con perfiles y overlays por perfil,
  `RuntimeMultiPerfil` (un motor por perfil vía `motor_con_overlay` en
  `tools/lab/adaptador.py`, import diferido), consentimiento granular
  APAGADO por defecto (S69: sin alcance no hay captura persistida,
  telemetría ni exportación), `AlmacenSesiones` para persistencia, y una
  única página `web/lab.html`. La ruta de caché de la sesión ya existe
  (`ruta_cache`).
- `src/entrega_v2/app.py`: `Pipeline` (camino visor/cliente) y
  `PoseAdapter` como seam de inferencia (protocolo `predict` común).

Consecuencia: el contexto NO debe ser un perfil más del motor (no es una
configuración de reglas) ni un servidor nuevo. Debe colgar de la sesión del
laboratorio como **proveedor de covariable informativa**, con el mismo
consentimiento y almacén que el resto de telemetría.

## 2. Diseño de integración (puntos no invasivos)

### 2.1 Camino offline (replay) — primero, el evaluable

1. **Pista de contexto precalculada** (futura línea autorizada, no en H6):
   inferencia de muebles a ~1 FPS sobre los JPG temporales existentes,
   salida por evento en JSONL nuevo (`timestamp_ns, estado, muebles[]`)
   junto a la ruta de la caché de la sesión — mismo patrón que los
   manifiestos actuales de `temporal_dataset` (header/frames/complete).
2. **Carga en la sesión**: `SesionLab` acepta una ruta de contexto opcional
   junto a `ruta_cache`; si falta o está caducada por evento, la covariable
   es `SIN_COBERTURA` (abstención), nunca un error ni una suposición.
3. **Consumo en replay**: por cada frame del replay se calcula
   `relacion_hip_mueble(cadera_del_track, contexto_vigente, ts)` del
   prototipo y se adjunta a la telemetría de la sesión (con el alcance de
   consentimiento correspondiente ya existente). La decisión del motor no
   cambia: equivalencia por defecto demostrable (mismos TP/FP con y sin
   pista si el proveedor se apaga).

### 2.2 Camino online (visor/Pipeline) — después, si 2.1 aporta

- Proveedor en un hilo separado que publica `ContextoSuperficie` con TTL
  (2 s por defecto en el prototipo) a baja frecuencia (p. ej. 0,5–1 FPS
  sobre el frame ya capturado, sin segunda captura).
- Abstención obligatoria ante: confianza < umbral, proveedor caído,
  movimiento de cámara declarado (señal a definir por el laboratorio:
  desplazamiento global de escena entre muestras del proveedor), o
  contexto vencido.
- La UI muestra la covariable como distintivo informativo
  (`hip_en_bbox:bed | fuera_de_muebles | sin_cobertura`). El motor de
  reglas no recibe este objeto: la separación es contractual y testeable
  (en el prototipo, `registrar_covariable` devuelve `veto_aplicado=False`
  siempre).

### 2.3 Clases del detector candidato (verificación pendiente)

El proveedor futuro debe resolver las clases desde `model.names` del
detector concreto al construirse (`bed`, `couch`, `chair` como nombres, no
índices fijados). Discrepancia abierta a cerrar en esa línea: un barrido de
documentación no vio `bed` en el listado consultado, mientras la taxonomía
COCO-80 sí la incluye; se verifica contra el detector exacto antes de
escribir una sola línea de proveedor. Nuestro `best.pt` es solo-persona:
hará falta un segundo detector genérico (autorización e inferencia nuevas).

## 3. Protocolo de evaluación posterior (predeclarado, sin tocar reglas)

Objetivo: medir si la covariable **enriquece** los FP cotidianos (cama/sofá)
sin jamás vetar. No es un experimento de H6: requiere la pista 2.1.

1. **Datos**: eventos train existentes (670) con pista de contexto generada
   en línea autorizada; mismos eventos emparejados con/sin pista.
2. **Cobertura primero**: % de frames/eventos con contexto vigente,
   % de abstenciones por motivo (caducidad, baja confianza, cámara), por
   dataset/cámara. Si la cobertura es baja, el resto no interpreta.
3. **Asociación, no decisión**: con la decisión congelada (C2), tabular
   TP/FP por estrato de covariable en el instante de confirmación
   (`hip_en_bbox:bed/couch`, `fuera_de_muebles`, `sin_cobertura`) y en los
   4 casos cotidianos de referencia. Enriquecimiento = tasa de FP en el
   estrato cama/sofá frente a fuera, con IC95% agrupado por actor/grupo.
4. **Criterio de interés** (a fijar antes de ver la pista): p. ej.
   enriquecimiento ≥2× con IC que excluye 1 y cobertura ≥70 % en cama/sofá.
   Si no se cumple, el contexto se archiva como informativo sin más.
5. **Coste**: latencia/throughput del proveedor a 0,5–1 FPS y memoria;
   nunca en el camino crítico del motor (hilo separado, latest-wins).
6. **Invariantes**: equivalencia por defecto (sin pista ⇒ decisiones
   idénticas), cero vetos (test de contrato en el laboratorio), consentimiento
   S69 para persistir/exportar contexto, y ninguna calibración manual.

## 4. Protocolo operativo paso a paso (sobre el lab existente, sin duplicar)

Alcances del lab verificados en `tools/lab/servidor.py:29`:
`ALCANCES = ("capturas", "telemetria", "exportar")`, todos apagados por
defecto (S69). La pista de contexto se trata como telemetría derivada:

1. **Preparación (línea futura autorizada, no H6):** generar la pista de
   contexto por evento (JSONL `timestamp_ns/estado/muebles`) a ~1 FPS desde
   los JPG temporales ya existentes, con el detector de muebles candidato
   tras verificar sus clases reales en `model.names` (nombres, no índices).
   Guardarla junto a la ruta de caché de la sesión; sin tocar cachés
   originales (directorio nuevo por evento, con manifiesto y hashes).
2. **Consentimiento:** la pista solo se persiste/exporta con el alcance
   `telemetria` otorgado; la ejecución en memoria para una sesión sin ese
   alcance no escribe nada (mismo criterio que el resto de telemetría S69).
   Exportar un análisis exige además `exportar`.
3. **Replay en el lab:** la sesión carga la pista si existe; por frame se
   adjunta `covariable_superficie` (del prototipo) a la telemetría de la
   sesión. Sin pista o caducada: `SIN_COBERTURA`. Decisión del motor
   idéntica con/sin pista (test de equivalencia previo a cualquier análisis).
4. **Análisis:** exportar sesión con telemetría + covariable; tabular por
   estrato (§3) con IC agrupado. Nada de esto crea endpoint ni página nueva:
   se reutilizan la sesión, el almacén y la exportación existentes.
5. **Criterio de parada:** si la cobertura en eventos cama/sofá es baja o el
   enriquecimiento no supera el criterio predeclarado, se archiva el
   prototipo como covariable visualizada sin uso posterior.

## 5. Riesgos y límites honestos

- Solapamiento 2D cadera-en-bbox **no** es contacto ni garantiza reposo
  seguro: una caída sobre la cama también puntúa `hip_en_bbox:bed`.
- Muebles fuera de cuadro, cajas imprecisas y cámaras distintas degradan la
  asociación; por eso la abstención es un resultado de primera clase.
- La pista offline no valida el camino online: cada uno necesita su
  medición (el online añade coste/latencia de un segundo detector).
