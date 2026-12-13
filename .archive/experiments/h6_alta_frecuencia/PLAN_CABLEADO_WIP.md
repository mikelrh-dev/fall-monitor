# Cableado de correcciones sobre el WIP existente — procedencia y plan

## Procedencia del WIP (verificado 2026-12-12 ~18:12)

| Fichero | Diff sin commitear | Contenido | Origen (ledger/Engram) | Último write |
|---|---|---|---|---|
| configuracion.py | +27 | campos/val. grouping duplicados | S55 (agrupación, fall-rule-engine-s55.md:40) | 10:51 |
| motor_sombra.py | +9 | import agrupar + gancho update | S55 | 10:51 |
| evento_caida.py | +19 | campos CandidateTrace (prior_upright/since_upright/continuity) | línea auditoría 36b117d (trace observacional) | 14:03 |
| zonas_superficie.py | +114/−24 | contexto de superficie experimental | S31 (Engram #3715) + S53–S67 | 11:02 |
| agrupacion_duplicadas.py | nuevo | módulo grouping | S55 | 10:51 |

HEAD de esos ficheros: 0e5a4bd (S27). **Sin escritores activos**
observables al auditar: últimas escrituras hace 4–7 h, ningún proceso
escritor (solo el GRU de esta sesión y un kernel Jupyter inactivo), y los
subagentes de esta sesión son de solo lectura. El WIP pertenece al trabajo
histórico del agente principal (S53–S67 + S55 + S31), pendiente de
consolidar por su dueño — no se descarta ni se sobrescribe.

## Backup verificable (antes de cablear)

`C:\Users\mikel\Documents\fall-monitor-backups\pre-cableado-correccion-2026-12-12_181235\`
con ficheros copiados + `hashes.csv` (SHA256 origen=copia verificado) +
`wip_tracked.patch` (diff exacto de tracked) + HEAD/status. Restauración:
ver hashes → copiar de vuelta (o `git apply wip_tracked.patch` sobre el
HEAD registrado; `agrupacion_duplicadas.py` es untracked: copiar fichero).
Backup completo previo del proyecto: `pre-H6-reglas-2026-12-12_154706` (L8).

## Integración no destructiva ejecutada (esta sesión)

Regla aplicada: solo campos/parámetros **aditivos con default apagado** y
ramas guardadas por el flag; ninguna línea del WIP existente reescrita.

1. **C2 expiración UNKNOWN** — `candidate_unknown_expiry_ns=0` en
   FallRuleSettings (+validación) + param/asignación en FallDetector +
   guarda en la rama UNKNOWN (si expiry>0 y duración>expiry, no se
   conserva el candidato). OFF = comportamiento actual bit a bit.
   Test cableado: con expiry ON la secuencia S5 no confirma; OFF confirma.
2. **C3 edad temporal** — `multi_track_min_age_ns=0` en
   TrackingRuleSettings; `_TrackContext.first_seen_ns` aditivo;
   `_process_track` usa edad si >0 y hits si =0 (invariante: sin edad,
   nunca confirma antes de min_age+62,5 ms y confirma más tarde que por hits).
3. **C5 primaria por calidad** — `primary_selection="area"` por defecto;
   rama `pose_quality` en `_update_multi` delegando en
   `seleccion_primaria.elegir_primaria` (módulo nuevo). OFF = selección
   actual por (rango, área) intacta.
4. **C1/C4** (lote anterior): módulos nuevos + cableado solo en app/cli.

## Pendiente tras GRU (sin prisa y sin barridos)

- C6 sincronía cruda/estabilizada dentro del detector (campo aditivo
  `stabilized_posture` en MotionSample): requiere tocar la construcción de
  muestras; hacerla con su propio backup acotado y RED S1 como puerta.
- C4 cableado de consumidores a `geometria_compartida` (clasificador y
  permanencia) con igualdad de decisiones sobre el ancla como puerta.
- Evaluación en replay de cada mecanismo activado (TP/FP/latencia/
  permanencia) — diferida mientras el GRU compite por CPU; los defaults
  apagados ya garantizan equivalencia estructural (suite 859 = solo los
  4 RED conocidos tras el cableado).

## Rollback

- Por mecanismo: poner su setting a 0/"area" (sin tocar código).
- Por fichero: restaurar desde `pre-cableado-correccion-2026-12-12_181235`
  verificando hashes; el patch permite reaplicar el WIP exacto.
- Sin commits en esta línea: nada que revertir en el historial.
