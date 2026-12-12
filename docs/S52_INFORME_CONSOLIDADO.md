# Informe consolidado — segunda etapa S40–S52 (cierre)

Estado al cierre: **C2 sigue activo por defecto** en el visor (`configs/visor_prueba.json`, idéntico a HEAD), producción (`src/`) sin cambios tracked durante toda la etapa, checkpoint `models/best.pt` intacto (SHA256 `62bb56ea4d5c3d2969bb4418ccfb99cb705412f8b87eff5b1fa260e8494e855d`), caché definitiva train `e66d211f…a1213` con 670 eventos. La etapa se cierra con **el único commit selectivo autorizado por el usuario** (este documento forma parte de él; HEAD anterior `655b32da7d610d5ecac4cad6bff2e51a12038d61`, sin push). Suite fresca final: **756 tests OK** (739 previos + 17 del selector S51), verificada por el padre y por el auditor independiente en el repo real (entorno `pia-gpu`, 1 hilo). S36 (webcam física) y S38 (validación reservada) **no ejecutadas**.

## Resultado por fase

| Fase | Estado | Resultado en una línea |
|---|---|---|
| S40 | ✅ Completada-verificada | Anclas reproducidas; el commit de cierre previo ya existía (no duplicado); fixture S37 = copia scratch incompleta |
| S41 | ✅ Diagnóstico verificado | FN dominado por `candidato_en_curso` (12–14) y `sin_candidato_geometria` (7–12); sin_deteccion=0; causas descriptivas (controles TP) |
| S42 | ✅ Autopsia verificada | S32: supervisión débil por ventana (hecho), agregador max, umbral inner correcto; **S32 corrió sobre la caché provisional b2c1** (ancla corregida); G1 limpio (38), G2 solapa (31) |
| S43 | ✅ Ejecutada, **sin candidato** | MIL por bolsa mejora el ranking (+0,083 AUPRC descriptivo, 1 semilla) pero ninguna config pasa la puerta en G1/G2 |
| S44 | ✅ Diagnóstico verificado | Señal en ángulos (only-angulos 0,9242 > full 0,9019, 1 semilla); la ρ-exposición no viene de las features de exposición |
| S45 | ✅ Medición negativa verificada | Mitad de en_curso muere por resets; propuestas P1–P3 sin cobertura nueva neta a coste bajo; nada cableado |
| S46 | ✅ Negativa verificada | Puerta de jitter FAIL (EMA 29%, One Euro 22% < 30%); sin variantes en el motor |
| S47 | ⏭ Omitida (condición no cumplida) | Sin hipótesis concreta de orden temporal perdido que un GRU/TCN debiera capturar |
| S48 | ⏭ Omitida (condición no cumplida) | Sin señal ML útil a punto de operación tras S43-F2 |
| S49 | ✅ Medición verificada | sub4/burst rompen persistencia y la guarda de permanencia; trunk20 no más frágil al submuestreo; 0 créditos en huecos |
| S50 | ✅ Consolidación | Camino activo auditado (solo C2); Pareto separada de OOF; `docs/S50_CONSOLIDACION.md` |
| S51 | ✅ Selector opt-in verificado | `--perfil {c2,c8,c8gap,shift20,trunk20}`, default C2, error visible sin fallback; web cacheada OK (Playwright) |
| S52 | ✅ Esta auditoría | Auditor independiente CONFIRMED en todo; este informe |

## Métricas que importan (train, in-sample salvo OOF etiquetado)

Perfiles únicos deterministas (frontera Pareto: **C2 → shift20 → trunk20**): C2 352/47/41/212 (activo), shift20 360/52/33/207, trunk20 363/57/30/202 (experimentales, gate-pass solo in-sample en S29, **sin promover**). Permanencia: 194/217 fijas y 43 falsas en condiciones nominales; bajo submuestreo 4 FPS o ráfagas la guarda cae (191 y 163 fijas). ML anidado (OOF, nunca mezclado con lo anterior): mejor ranking MIL-max AUPRC 0,9019 vs baseline por-ventana 0,8192; a FP≈47 inner, MIL independiente 346/42 (por debajo de C2) y cascada con vetos ~1:1 FP:TP. La única ganancia ML atribuible limpia sigue siendo el veto trivial de S32 (−1 FP/0 TP por evento sin ventanas).

## Qué cambió en el árbol (incluido en el commit de cierre)

- Tracked modificados por S51 (revisión del usuario pendiente): `scripts/motor_prueba.py`, `scripts/probar_web.py`, `experiments/s37/adaptador_runtime_s37.py`, `docs/INFORME_PROGRESO.md` (punto de reanudación).
- Nuevos sin trackear: `configs/candidata_s29_shift20_experimental.json` (**requerido por el selector: incluirlo si se commitea S51**), `tests/test_selector_perfiles_s51.py`, documentos de planificación S40–S52, este informe y `S50_CONSOLIDACION`, `experiments/s41,s42,s43,s44,s45,s46,s49/` (scripts + payloads; salidas regenerables), logbooks `odd/tasks/fall-rule-engine-s40..s52.md`, y el preexistente `GOAL.txt` (ajeno, no tocar).
- `src/` y `configs/visor_prueba.json`: **sin cambios** (diff vacío verificado por padre y auditor).

## Limitaciones (lo que esta etapa NO demuestra)

- Todo es in-sample sobre el train con el que se entrenó el YOLO definitivo; los gate-pass de S29 y cualquier Δ son comparaciones de lógica, no generalización. La validación agrupada G1/G2 no valida el YOLO.
- Ningún acceso a `val/test/holdout/test_real` (verificado por grep del auditor en s41–s49), ninguna etiqueta manual nueva, ninguna cámara física, ninguna caché YOLO nueva. S36/S38 siguen reservadas.
- ML con 1 semilla: los AUPRC y deltas de familias son descriptivos sin intervalos; ninguna familia ni pooling se declara estable.
- Robustez medida sobre observaciones cacheadas con perturbaciones declaradas: no es el comportamiento de una cámara real (sin E2E físico; la inferencia medida es la de S35).

## Anexo A — Webcam segura (S36, NO ejecutada: requiere tu presencia)

1. Sesión supervisada por ti, sin caídas reales ni maniobras de riesgo; grabar solo si lo autorizas expresamente (por defecto: no grabar, motor en sombra local).
2. Calibrar zonas por cámara con el módulo S31 (ejemplo ficticio actual no sirve: hacen falta medidas reales de tu sala) antes de activar ninguna abstención por superficie.
3. Probar primero los perfiles por el selector S51 (`--perfil c2` por defecto) y comparar solo cualitativamente modos de fallo; ningún umbral se ajusta con esas imágenes.

## Anexo B — Protocolo para S38 (congelado aquí, NO ejecutado: requiere tu autorización expresa)

1. Candidata y umbrales **congelados por escrito antes** de abrir cualquier conjunto reservado (sugerencia según evidencia: una única candidata fija —p.ej. trunk20 o shift20— o ninguna, con C2 como control).
2. Evaluación por evento con la misma separación caídas/ADL/mixtos y guarda de permanencia que en train; prohibido re-seleccionar umbrales mirando reservados (eso lo convertiría en train).
3. Reporte separado: métricas train (ya conocidas), agrupadas y reservadas, con intervalos por grupos; si la candidata no supera a C2 en reservados, queda descartada sin reintentos adaptativos.

## Reanudación

1. Leer este informe, `docs/PROGRESO_S40_S52.md` (punto de reanudación) y el logbook del último bloque; Engram: `odd/fall-rule-engine-s52/tasks`.
2. Comprobar `git log --oneline -3` (HEAD = commit único de cierre de esta etapa, sobre `655b32d`) y la suite (756 OK esperados en `pia-gpu`, 1 hilo; el `.venv` del repo no tiene dependencias y no sirve para la suite completa).
3. Decisiones que necesitan tu autorización: commit de la etapa (incluir el JSON de shift20 si entra el selector; excluir `salidas/` regenerables y `__pycache__`), destino de las candidatas experimentales, y las fases reservadas S36/S38 con sus anexos.
