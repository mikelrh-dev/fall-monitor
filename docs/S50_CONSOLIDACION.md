# S50 — Consolidación de la segunda etapa (S40–S49): inventario, camino activo y Pareto

Estado al consolidar: **C2 activo en el visor, producción intacta, ninguna candidata promovida ni cableada**. Sin commits en esta etapa (el último sigue siendo `655b32d`, cierre de la etapa anterior). Este documento no borra nada: registra qué hay, dónde vive y cómo se reproduce.

## 1. Camino activo (auditado en S50-F1)

- El visor construye el motor desde una única ruta: `scripts/motor_prueba.py:13` → `configs/visor_prueba.json` (C2: `lying_trunk_min_deg=25`), vía `crear_motor_prueba()`. `scripts/probar_web.py` lo reutiliza.
- Búsqueda en `scripts/`: **0 referencias** a candidatas (`candidata_s27/s28/s29`), zonas S31 ni adaptador S37.
- Búsqueda en `src/`: la única aparición es la definición del propio módulo experimental `src/entrega_v2/reglas/zonas_superficie.py` (S31, sin importadores en `src/`; solo lo importa su test). El adaptador S37 solo lo importa su test.
- `git diff HEAD -- src configs scripts`: **vacío** (sin cambios tracked en todo el código/configuración activa durante S40–S49).
- Conclusión: todo el trabajo de la etapa vive en `experiments/s4*/`, logbooks e informes. Nada experimental está en el camino activo; no hay nada que «retirar» — solo mantener así (S51 añadirá selector opt-in con C2 por defecto).

## 2. Inventario por variante (estado y evidencia)

| Variante / fase | Estado | Evidencia |
|---|---|---|
| C2 (visor) | **Aceptada-activa** | `configs/visor_prueba.json`; 352/47/41/212 verificado en cada control |
| BASE (histórica) | Referencia reproducida | 341/58/52/201 (payloads S25–S29) |
| c8 (S27) | Exploratoria sin promover | 357/52, falla puerta por neto (commit `0e5a4bd`) |
| c8gap (S28) | Exploratoria sin promover | 359/52, neto 7<8 |
| shift20 (S29) | Exploratoria, gate-pass in-sample | 360/52 (c8gap+`max_center_shift=2.0`) |
| trunk20 (S29) | Exploratoria, gate-pass in-sample (mejor TP) | 363/57 (fichero propio, sin cablear) |
| Zonas S31 | Mecanismo sin cablear | `src/entrega_v2/reglas/zonas_superficie.py`; ejemplo ficticio |
| Adaptador runtime S37 | Experimental opt-in | `experiments/s37/`; cotas de contextos verificadas |
| S40 auditoría | Completada-verificada | Anclas + fixture S37 resuelto; commit previo no duplicado |
| S41 diagnóstico residual | Completada (diagnóstico) | Replay 4 perfiles exacto; causas descriptivas, controles TP |
| S42 autopsia ML | Completada-verificada | 27/27; S32 corrió sobre caché provisional b2c1 (ancla corregida) |
| S43 MIL real | Ejecutada, **sin candidato** | Ranking +0,083 AUPRC; ninguna config pasa la puerta (G1/G2) |
| S44 representación | Completada (diagnóstico) | Ángulos portantes (1 semilla); exposición no es la causa de ρ |
| S45 transiciones | Medición negativa verificada | Sin cobertura nueva neta a coste bajo; nada cableado |
| S46 filtros de pose | **Negativa verificada** | Puerta de jitter FAIL (29%/22% < 30%); sin variantes |
| S47 piloto GRU/TCN | **Omitida no justificada** | Sin hipótesis concreta de orden perdido (logbook S47) |
| S48 híbrido | **Omitida no justificada** | Sin señal ML útil tras S43-F2 (logbook S48) |
| S49 robustez | Completada (medición) | sub4/burst rompen permanencia; trunk20 no más frágil; 0 créditos en huecos |

## 3. Pareto

### 3.1 Perfiles únicos deterministas (misma evaluación por evento sobre train, in-sample)

| Perfil | TP | FP | FN | TN | Nota |
|---|---:|---:|---:|---:|---|
| BASE | 341 | 58 | 52 | 201 | Dominada por C2 |
| **C2 (activa)** | **352** | **47** | **41** | **212** | Frontera Pareto |
| c8 | 357 | 52 | 36 | 207 | Dominada por shift20 |
| c8gap | 359 | 52 | 34 | 207 | Dominada por shift20 |
| shift20 | 360 | 52 | 33 | 207 | Frontera Pareto |
| trunk20 | 363 | 57 | 30 | 202 | Frontera Pareto (máx. TP) |

Frontera eficiente: **C2 → shift20 → trunk20**. Permanencia (guarda separada, perfiles de reglas): 194/217 fijas y 43 falsas sin regresión en C2/shift20/trunk20 según sus guardas S27–S29.

### 3.2 Resultados OOF anidados (NO mezclables con la tabla anterior)

| Método | TP/FP (outer, descriptivo) | Uso correcto |
|---|---|---|
| S32 cascada a umbral guardado (xgb/todas) | 363/56 | El ML solo veta 1 FP sin-ventanas; el pase es heredado de trunk20 |
| S43 mil_max indep. (tasa FP47 inner) | 346/42 | Ranking mejor que baseline; operación por debajo de C2 |
| S43 mil_max cascada (tasa FP47) | 335/33 | Veta 24 FP a costa de 28 TP (sobre trunk20) |
| S43 baseline LR indep. (tasa FP47) | 236/37 | La tasa inner no transfiere en el modelo por-ventana |
| S44 only-angulos indep. (tasa FP47) | 348/49 | Descriptivo 1 semilla; no es un perfil seleccionable |

Ningún resultado OOF se presenta como perfil desplegable: son estimaciones anidadas sobre el train con el que se entrenó el YOLO (sin validación independiente; S38 sigue reservada).

## 4. Reproducibilidad (comandos por fase, CPU 1 hilo salvo indicación)

- Replay/control de perfiles: `experiments/s41/replay_resumenes_s41.py` (39 s; controles exactos).
- Autopsia S32: `experiments/s42/autopsia_s42.py` (~29 s; 27/27).
- MIL S43: `experiments/s43/mil_s43.py --stage benchmark|train|g2` (features e66d en `salidas/features_e66d.npz`, regenerables).
- Ablación S44: `experiments/s44/ablacion_s44.py` (150 s; referencia = scores S43).
- Medición S45: `experiments/s45/medicion_transiciones_s45.py` (18 s).
- Jitter S46: `experiments/s46/diagnostico_jitter_s46.py` (2 s).
- Robustez S49: `experiments/s49/robustez_s49.py` (199 s).
- Suite del repo (sin cambios en esta etapa): `PYTHONPATH=src`, `CUDA_VISIBLE_DEVICES=''`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `pia-gpu python -B -m unittest discover -s tests -q` → 739 OK en S40 (a reconfirmar en S52).

Las carpetas `experiments/*/salidas/` son regenerables con estos scripts y permanecen sin trackear por el precedente de etapas anteriores.

## 5. Inventario de limpieza recomendado (NO ejecutado en S50)

- Conservar: scripts de experimentos S40–S49, payloads de resumen pequeños (clasificaciones, autopsia), logbooks `odd/tasks/fall-rule-engine-s4*.md`, este documento, PROGRESO_S40_S52 e INFORME actualizado.
- Candidatos a excluir de un futuro commit (mismo criterio que etapas previas): `experiments/*/salidas/` grandes/regenerables (p.ej. `features_e66d.npz` 8,6 MB, payloads S41/S43 de varios MB), `__pycache__`, y el fichero ajeno `GOAL.txt` (no tocar sin decisión del usuario).
- Nada de lo experimental necesita borrado de código: está aislado en `experiments/` y no es importado por el camino activo. El módulo de zonas S31 en `src/` es código propio sin cablear; retirarlo exigiría decisión expresa (conserva su test y el ejemplo ficticio).

## 6. Riesgos y rollback

- Riesgo residual: que una futura fase cablee por error una candidata o el módulo de zonas sin calibración. Mitigación actual: visor fijo a C2 por ruta única, candidatas como JSON propios no referenciados, zonas apagadas por defecto.
- Rollback de la etapa: el árbol tracked no ha cambiado en `src/configs/scripts`; borrar los directorios no trackeados de S40+ restaura el estado de `655b32d` salvo los documentos de planificación de la propia etapa.
