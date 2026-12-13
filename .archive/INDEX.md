# .archive — contenido histórico fuera de la entrega activa

Este directorio guarda contenido histórico que no hace falta para ejecutar,
probar ni reproducir el motor actual. Nada se elimina: todo lo archivado
sigue en el repositorio, bajo `.archive/` espejando su ruta original, y puede
restaurarse en cualquier momento.

## Procedimiento de restauración

Parcial (un fichero):

```powershell
git mv .archive/<ruta-original> <ruta-original>
```

Completa (un lote entero): revertir el commit del lote, o mover cada fila de
su tabla de vuelta con el mismo comando. Tras restaurar, ejecutar la suite
(`python -m unittest discover -s tests`) para confirmar.

## Criterio de archivado (Fase 1)

Un bloque solo se mueve si el censo de referencias demuestra **cero
referencias de ejecución** desde fuera del bloque en todo el repo
(`.py/.bat/.json/.toml/.txt/.ps1/.html`, incluidos tests, lanzadores y
`src/`), además de cero referencias desde las superficies core
(lanzadores, scripts runtime, tests, docs raíz). Las menciones en
documentación histórica (`.md`) no bloquean, pero quedan registradas.
Los elementos dudosos se quedan en su sitio y se anotan abajo.

## Lote 1 — calibraciones provisionales por etapas (2026-12-13)

Perfiles `provisional_train_calibration*`: calibraciones intermedias del
modelo provisional por etapas (2–13). Superadas por el perfil definitivo y
por `motor_simple_v1`; ningún código, test, lanzador ni config activa los
referencia (verificado: 0 referencias de ejecución en todo el repo; única
mención narrativa en `odd/tasks/fall-rule-engine.md`). Restauración:
`git mv .archive/configs/<fichero> configs/<fichero>`.

| Original | Destino en .archive | Motivo |
|---|---|---|
| `configs/provisional_train_calibration.json` | `.archive/configs/provisional_train_calibration.json` | Etapa base provisional superada; sin referencias de ejecución |
| `configs/provisional_train_calibration_stage2.json` | `.archive/configs/provisional_train_calibration_stage2.json` | Idem, etapa 2 |
| `configs/provisional_train_calibration_stage3.json` | `.archive/configs/provisional_train_calibration_stage3.json` | Idem, etapa 3 |
| `configs/provisional_train_calibration_stage4.json` | `.archive/configs/provisional_train_calibration_stage4.json` | Idem, etapa 4 |
| `configs/provisional_train_calibration_stage5.json` | `.archive/configs/provisional_train_calibration_stage5.json` | Idem, etapa 5 |
| `configs/provisional_train_calibration_stage6.json` | `.archive/configs/provisional_train_calibration_stage6.json` | Idem, etapa 6 |
| `configs/provisional_train_calibration_stage7.json` | `.archive/configs/provisional_train_calibration_stage7.json` | Idem, etapa 7 |
| `configs/provisional_train_calibration_stage8.json` | `.archive/configs/provisional_train_calibration_stage8.json` | Idem, etapa 8 |
| `configs/provisional_train_calibration_stage9.json` | `.archive/configs/provisional_train_calibration_stage9.json` | Idem, etapa 9 |
| `configs/provisional_train_calibration_stage10.json` | `.archive/configs/provisional_train_calibration_stage10.json` | Idem, etapa 10 |
| `configs/provisional_train_calibration_stage11.json` | `.archive/configs/provisional_train_calibration_stage11.json` | Idem, etapa 11 |
| `configs/provisional_train_calibration_stage12.json` | `.archive/configs/provisional_train_calibration_stage12.json` | Idem, etapa 12 |
| `configs/provisional_train_calibration_stage13_frontier.json` | `.archive/configs/provisional_train_calibration_stage13_frontier.json` | Idem, etapa 13 frontier |
| `configs/provisional_train_calibration_stage13_timing.json` | `.archive/configs/provisional_train_calibration_stage13_timing.json` | Idem, etapa 13 timing |
| `configs/provisional_train_calibration_stage13b_frontier.json` | `.archive/configs/provisional_train_calibration_stage13b_frontier.json` | Idem, etapa 13b frontier |

## Explícitamente NO archivado en el lote 1 (dudoso)

- `experiments/motor_simplificado/` (62): scripts internos con referencias
  cruzadas y generadores de perfiles (`make_perfil_simple_v1.py`) que sostienen
  la reproducibilidad de la evaluación expansion120. Se revisa en un lote
  posterior con análisis de referencias salientes.
- Cadena `experiments/s41…s49`: referencias cruzadas entre grupos y desde
  `experiments/h6_alta_frecuencia/permanencia_h6.py` (s41) — solo el
  subgrupo completo tendría sentido, pendiente de leer cabeceras.
- `docs/entrega_academica/ESTADO_FASE0.md` y el logbook vigente en
  `odd/tasks/`: son documentación actual de la entrega (el censo los marcó
  por falta de referencias entrantes, que no es criterio de archivado).
- `configs/provisional_train_multitrack_real_2026-12-11.json`: sin
  verificación whole-repo en este lote; queda en su sitio hasta comprobarla.
