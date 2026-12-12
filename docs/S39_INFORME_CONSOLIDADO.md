# Informe consolidado — sesión nocturna S27–S39 (preparación documental)

Estado al cierre de esta sesión: proyecto funcional en **C2 activo** (`configs/visor_prueba.json`, byte-idéntico en tracked a HEAD), defaults de producción intactos, checkpoint definitivo intacto. **HEAD: `0e5a4bde781953c88f8eba0e42eb52af4fb24c06`** (cierre S27); S28–S39 no han hecho ningún commit (instrucción de sesión). El único cambio en `src/` posterior a S27 es el módulo nuevo y **sin cablear** `src/entrega_v2/reglas/zonas_superficie.py` (S31, sin trackear). Todo lo demás de S28+ vive en `experiments/s2*`, `tests/test_*_s3*.py`, logbooks e informes (sin trackear).

## Fases: estado final

| Fase | Estado | Resultado en una línea |
|---|---|---|
| S27 | ✅ Completada y verificada (commit `0e5a4bd`) | 31 configs: ninguna pasa G1+G2; c8 experimental (357/52) sin promover. Suite 569. |
| S28 | ✅ Verificada (sin `src/`) | Huecos mismo-ID: +2 TP sobre c8 sin FP nuevos; cross-ID abstenido. Suite 607. |
| S29 | ✅ Verificada (sin `src/`) | **trunk20/hits1/shift20 superan G1+G2 in-sample** sobre c8gap; candidata c8gap+trunk20 (363/57) experimental. Suite 613. |
| S30 | ✅ No resuelta verificada | Combo O3 reproducido; `combo∧det_conf` descriptivo no implementado (n=3, control inmóvil n=1). Suite 645. |
| S31 | ✅ Verificada (módulo nuevo sin cablear) | Evaluador de zonas por cámara con abstenciones; ejemplo ficticio; equivalencia sin config. Suite 680. |
| S32 | ✅ Negativa verificada | ML independiente/cae por FP≈250; cascada hereda el pase de reglas (veto = evento sin ventanas). Suite 697. |
| S33 | ⏭ Omitida (no justificada) | El fallo S32 es de supervisión débil, no de capacidad; registrado en PLAN_MAESTRO. |
| S34 | ⏭ Omitida (no justificada) | Sin ganancia ML genuina que hibridar (mismo registro). |
| S35 | ✅ Verificada en dos pasadas | Decisión p99 0,14 ms e inferencia CUDA p99 33,6 ms, ≪125 ms; cámara ya latest-wins. Suite 714. |
| S36 | 🔒 Reservada — no ejecutada | Calibración física supervisada: requiere presencia/autorización del usuario. |
| S37 | ✅ Verificada (adaptador experimental) | Runtime opt-in sobre fuentes simuladas: cotas de contextos respetadas (200 tracks → máx. 6 vivos). Suite 739. |
| S38 | 🔒 Reservada — no ejecutada | Validación independiente sobre conjuntos reservados: requiere autorización expresa y protocolo congelado previo. |
| S39 | ✅ Esta preparación | Este informe + checklist/logbooks actualizados. |

Cada fase siguió el protocolo: plan previo registrado antes de ejecutar, flags/experimentos desactivados por defecto, verificación independiente read-only con recomputación propia, y registro en logbook + INFORME + Engram. Los payloads de resultados viven en `experiments/s*/salidas/` (no versionados, precedente S25/S26) y se regeneran con los scripts citados en cada logbook.

## Métricas clave (caché definitiva train, in-sample)

| Config | TP/FP/FN/TN | Estado |
|---|---:|---|
| BASE (histórica) | 341/58/52/201 | Referencia histórica |
| C2 (activa en visor) | 352/47/41/212 | Activa; producción intacta |
| c8 (S27) | 357/52/36/207 | Experimental; falla puerta por neto 5<8 |
| c8gap (S28) | 359/52/34/207 | Experimental; neto 7<8 |
| c8gap+trunk20 (S29) | 363/57/30/202 | Experimental; **supera G1+G2 in-sample** (no promovida) |

Permanencia en todas las guardas ejecutadas: **194/217 alertas fijas y 43 falsas, sin regresión**. Latencia (S35): decisión de motor p99 ≈0,14 ms y inferencia batch-1 1280 en CUDA p99 ≈33,6 ms por frame, ambos ≪125 ms de presupuesto a 8 FPS (la inferencia se midió tras corregir la omisión inicial del worker, que no había comprobado el entorno `pia-gpu`).

## Inventario y reproducibilidad

- Commits de la rama: `9986753` (S25) → `31993be` (cierre S26) → `0e5a4bd` (cierre S27). Desde ahí, **cero commits** por instrucción de sesión nocturna.
- Sin trackear pero conservado en el árbol: `experiments/s28–s37` (scripts + salidas regenerables), `tests/test_*_s28…s37`, logbooks `odd/tasks/fall-rule-engine-s28…s39`, este informe, los 4 documentos de planificación del usuario (`PLAN_MAESTRO`, `PLAN_NOCTURNO`, `PROTOCOLO_EJECUCION`, `INFORME_PROGRESO`), candidatas (`configs/candidata_s28_*`, `candidata_s29_*`) y el módulo S31. Un commit futuro autorizado debería incluirlos selectivamente (excluyendo `salidas/` por precedente y cualquier scratch).
- Suite: `PYTHONPATH=src`, `CUDA_VISIBLE_DEVICES=''`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `C:\Users\mikel\anaconda3\envs\pia-gpu\python.exe -B -m unittest discover -s tests -q` → **739 tests OK** en la última verificación del padre (el verificador S37 no pudo reconfirmarla en su copia scratch por un fixture ausente; 738/739 verdes allí).
- Entornos ya presentes, sin instalaciones en toda la sesión: `pia-gpu` (torch 2.14.1+cu132, ultralytics 8.4.218, sklearn 1.9.1, xgboost 3.4.1, numpy 2.5.2); lightgbm ausente y no usado. Sin dependencias nuevas que licenciar.

## Limitaciones (lo que este trabajo NO demuestra)

- Todo es **in-sample sobre el train** con el que se entrenó el YOLO definitivo: los gate-pass de S29 y cualquier Δ son comparaciones de lógica, no generalización ni rendimiento de campo. La validación agrupada G1/G2 no valida el YOLO.
- Ningún acceso a `val/test/holdout/test_real`; ninguna etiqueta nueva; ninguna cámara física (S36) ni calibración de zonas real (S31 es mecanismo + sintéticos; el ejemplo es ficticio).
- Escenario solo disponible por join al diagnóstico S26 (181 eventos); G2 solapa actores entre folds G1 en S32 (declarado); la latencia E2E real (captura+inferencia+decisión con cámara) no está medida — la suma por capas es una estimación etiquetada.
- Las candidatas c8/c8gap/c8gap+trunk20 están **sin promover** por decisión explícita: promover cualquiera requiere autorización separada y, para S29, idealmente evidencia fuera de este train.

## Riesgos y rollback

- Riesgo residual: cablear por error el wrapper de zonas o una candidata sin calibración — mitigado porque el visor sigue en C2 por defecto, `motor_prueba` no se tocó y las candidatas son ficheros propios no referenciados por ningún camino activo.
- Rollback completo a S27: borrar los untracked de S28+ (experimentos, tests, logbooks, candidatas, `zonas_superficie.py`) restaura exactamente el árbol de `0e5a4bd` (diff tracked vacío verificado en cada cierre de fase).

## Reanudación tras esta sesión

1. Leer `AGENTS.md`, los 4 documentos de planificación, `docs/INFORME_PROGRESO.md` (punto de reanudación) y el último logbook; recuperar Engram (`odd/fall-rule-engine-s39/tasks`).
2. Comprobar `git log --oneline -3` (HEAD debe ser `0e5a4bd`) y la suite (739 OK esperados).
3. Si el Goal pausó por límite de 50 rondas durante la ausencia: `/goal resume` (el contador de rondas se reinicia a 1 conservando el máximo).
4. Siguientes pasos legítimos, todos con autorización del usuario: commit de cierre de la sesión nocturna (incluir código/tests/docs; excluir `salidas/`), decisión sobre candidatas, S36 con presencia física, y solo después protocolo congelado para S38.
