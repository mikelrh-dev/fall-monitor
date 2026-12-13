# Plan de corrección arquitectónica (desde hallazgos S1–S9 demostrados)

Base: `AUDITORIA_ARQUITECTURA_REGLAS.md` (L19) + auditoría H6.6 (L10/L11) +
variantes medidas (L13). Estado: **preparado, no ejecutado**. Sin tocar
código activo, C2, visor, producción, pesos ni cachés. TensorRT aparcado.

## Principios no negociables

1. **Opt-in y equivalencia por defecto**: cada componente nace apagado; con
   todo apagado, las decisiones sobre el ancla (C2@e66d 352/47 y suite con
   solo los 4 RED conocidos) deben ser idénticas. Test de equivalencia por
   componente antes de cualquier activación.
2. **Backup verificable antes de la fase** (nuevo, con el procedimiento de
   L8) y **rollback por componente**: apagar el flag devuelve al
   comportamiento actual sin reescribir; si un componente tocó código,
   su commit es revertible aisladamente.
3. **Sin imponer C2 en producción ni cambiar defaults**: la resolución de
   perfiles declara procedencia; cambiar qué perfil usa una superficie es
   decisión humana separada y registrada.
4. **Los 4 RED cotidianos originales no se modifican** (tests/test_regresion
   _cama_36b117d.py intacto); todo test nuevo vive primero en el namespace
   H6 y solo se promueve a tests/ con autorización.
5. **No repetir variantes refutadas**: sin barridos de umbrales ya medidos
   (S29 OFAT, ratio/lying aislados en stage1, overlays H6.5, V1–V3 de
   sincronía): cada componente nuevo se justifica por un defecto de
   estructura, no por búsqueda de óptimo.

## Componentes (mapeo hallazgo → corrección)

### C1 — Resolución explícita de perfiles (S2)
Nuevo módulo de resolución (primero en namespace, luego `src/`):
`resolver_perfil(superficie, explicito=None) -> PerfilResuelto{settings,
superficie, fuente}` donde `fuente` es la ruta/origen declarado.
Superficies y puntos de inyección no invasivos (mapa explore):
- `app.Pipeline` (app.py:123-138,151) + CLI (cli.py:320-366): parámetro
  opcional de settings; sin valor explícito se resuelve el perfil
  `app` **declarado** (hoy: defaults de código, pero ahora con procedencia
  visible y tests; no se impone C2).
- Visor (`scripts/motor_prueba.py:13-45`): ya resuelve por allowlist;
  se adapta a devolver `PerfilResuelto` con la misma allowlist.
- Lab (`motor_con_overlay`, traz_ar_cache_tracks.py:90-133): base+overlay
  se conserva; la resolución registra base y overlay por separado.
- S37: reutilizar su parámetro `perfil` y allowlist como referencia.
Contrato: ningún motor se construye sin procedencia; campos ausentes en
JSON heredan defaults **declarados en la procedencia** (el loader actual
ya falla con desconocidos/inválidos — conservar).
Aceptación: tests API-RED (`test_correccion_api_red_h6.ResolverPerfilTest`)
+ equivalencia: settings resueltos para visor/lab idénticos a los actuales.

### C2 — Incertidumbre separada de continuidad (S5, S8)
Problema: UNKNOWN conserva el candidato (tolerancia 2,5 s en C2) reseteando
solo `lying_since`; la continuidad física se acredita a trozos.
Corrección opt-in: `candidate_unknown_expiry_ns` (0 = apagado, hoy): si la
ausencia de pose fiable supera el umbral, el candidato **caduca** (no solo
resetea el reloj de LYING) y cualquier confirmación posterior exige
activación nueva con evidencia completa dentro de la ventana de movimiento.
Invariante: ningún span de continuidad acreditada cruza un hueco >
umbral sin observaciones (test RED S5). Aceptación: con el flag apagado,
replay ancla idéntico; encendido, solo cambian eventos con huecos largos
(identificados en el RED).

### C3 — Duraciones reales, no conteos (S4)
- `multi_track_min_hits` → par opt-in `multi_track_min_age_ns`: un track es
  adulto por edad temporal (≥X ms desde su primera observación fiable), no
  por conteo de frames. Equivalencia a una tasa de referencia declarada
  (p. ej. 250 ms ≈ 2 hits @8fps) y comportamiento invariante a 8/15/30.
- `transition_sequence`: o se retira del camino futuro o se redefine por
  span + cobertura (muestras con gaps ≤250 ms cubriendo el span), nunca por
  conteo bruto; su acumulación actual sobrevive a resets de continuidad
  (evento_caida.py:524-528) — esa suma entre interrupciones se elimina o se
  documenta como evidencia distinta con tests propios.
RED: S4 (confirmación @30 = 363 ms vs @8 = 1000 ms en modo conteo; la
invariante deseada es |Δ| ≤200 ms).

### C4 — Representación geométrica corporal compartida (S6)
`geometria_compartida.caracteristicas_cuerpo(detection)` devuelve UNA
representación (ángulos de tronco/cadera/rodilla/muslo por lado, longitudes
de torso, aspect, fracción de keypoints fiables) consumida por adaptadores
de `classify_posture` (caídas) y `GeometryEvaluator` (permanencia), que
conservan sus umbrales y decisiones independientes. Hoy `rasgos_pose.py`
ya calcula gran parte de esa geometría para un camino: el trabajo es
unificar la extracción sin unificar los criterios.
Aceptación: igualdad de decisiones de ambos consumidores sobre el ancla
(mismos TP/FP cola de caídas y mismas alertas de permanencia con los
umbrales actuales migrados tal cual); después, las divergencias residuales
serán de umbral (medibles), no de código paralelo. RED API:
`test_correccion_api_red_h6.GeometriaCompartidaTest`.

### C5 — Primaria por calidad de pose y continuidad simétrica (S3, S7, S8)
- Selección de primaria opt-in `primary_selection="pose_quality"`: tras
  `_FALL_RANK`, desempata la calidad (fracción de keypoints fiables +
  lados visibles de la mejor detección del track), no el área. RED S3.
  La elegibilidad por pose existente se evalúa como componente separado
  (no se activa en C2 sin medición en replay multipersona).
- Huecos simétricos: una única política declarada de conservación de
  contexto ante ausencia (tiempo de gracia con snapshot) para single y
  multi, sin transferir identidad: si el tracker expira el ID, el contexto
  nuevo nace limpio (honesto), pero la **política de gracia es la misma**
  para ambos modos y está testeada a 8/15/30.
- Fragmentación: se documenta como límite del tracker actual (sin
  re-identificación visual); la corrección aquí es solo medirla (episodios
  por evento y por gap) y no empeorarla con la simetría nueva.

### C6 — Sincronía cruda/estabilizada (S1) — el último, con evidencia previa
Diseño: `MotionSample` gana un campo aditivo opcional
`stabilized_posture` (None por defecto = equivalencia exacta); el detector
opt-in `require_stabilized_lying=True` corre su reloj de confirmación
sobre la señal estabilizada (misma señal que fija el estado).
Ya medido como contrafactual (V2): @max −6 TP/−1 FP con latencia mediana
+133 ms; @8 −5/−3. **No se adopta por defecto**: la fase de corrección lo
implementa como mecanismo opt-in con su RED (S1: hoy confirma a 231 ms
frente a 253,5 ms exigidos) y decide con replay completo + latencia si
alguna superficie lo activa. Sin exigir LYING estabilizada globalmente
fuera de este flag.

### C7 — Superficie de configuración podada/documentada (S12, S5)
Inventario campo a campo con dueño/estado (activo C2 / opt-in medido /
experimental archivado); alineación de tolerancias (unknown/pose-gap/
timeout vs ventana de movimiento) solo como propuesta medida en replay,
nunca como ajuste silencioso. Tests de equivalencia por defecto para
transition_sequence y lying_score (hueco del inventario de tests).

## Tests RED preparados (namespace, sin tocar tests/)

- `test_correccion_red_h6.py` (comportamentales, contra código actual):
  S1 (confirma a 231 ms < 253,5 ms exigidos), S3 (primaria = bbox grande),
  S4 (Δ confirmación 637 ms entre tasas), S5 (confirma tras 1,5 s UNKNOWN).
  Los 4 fallan hoy = rojos de regresión para la fase.
- `test_correccion_api_red_h6.py` (contratos de componentes nuevos):
  resolución de perfiles con procedencia (sin imponer C2 en app) y
  geometría compartida. Rojos por ausencia del módulo (fase 2).

## Matriz de impacto (resumen)

| Comp. | Superficies | Invariante clave | Aceptación | Rollback |
|---|---|---|---|---|
| C1 perfiles | app/visor/lab/S37 | procedencia explícita siempre | tests API + equivalencia settings visor/lab | flag: resolver = loader actual |
| C2 unknown | detector | sin continuidad cruzando hueco > umbral | RED S5 + ancla idéntica con flag off | flag off |
| C3 conteos→tiempo | tracking/detector | confirmación invariante a tasa ±200 ms | RED S4 @8/15/30 | flag off (vuelve conteo) |
| C4 geometría común | clasificador + permanencia | mismas decisiones con umbrales migrados | igualdad en ancla ambos caminos | adaptadores viejos tras flag |
| C5 primaria/gracia | motor multi/single | primaria por calidad; política de hueco única | RED S3 + episodios no peores | selección por área (default) |
| C6 sincronía | detector+motor | sin confirmar antes de estabilizada persistida | RED S1 + replay/latencia medidos | campo opcional None = actual |

## Fases incrementales propuestas

- **F0** Contratos y REDs (este plan + tests del namespace): sin código activo.
- **F1** C1 perfiles (bajo riesgo, sin cambio de valores por defecto).
- **F2** C2 incertidumbre + C3 conteos→tiempo (mecanismos temporales puros).
- **F3** C4 geometría compartida (igualdad de decisiones como puerta).
- **F4** C5 primaria/gracia (medir en replay multipersona antes de activar).
- **F5** C6 sincronía opt-in (solo si el tradeo medido se acepta por superficie).
- **F6** C7 poda documental y alineación de tolerancias (medida, no silenciosa).
Cada fase: backup verificable nuevo, tests del namespace promoviéndose a
tests/ solo con autorización, replay ancla de equivalencia y suite sin
fallos nuevos (los 4 RED cotidianos intactos).
