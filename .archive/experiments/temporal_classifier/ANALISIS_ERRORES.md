# Análisis de errores — aggr2 multi-track (min_hits=2)

Replay de solo lectura sobre la caché `train` existente, CPU, con la
configuración congelada `configs/visor_prueba.json`. Las causas son
heurísticas multi-etiqueta calculadas desde señales observables por
evento; no son etiquetas humanas por fotograma ni causas verificadas.
Los eventos `mixed` se excluyen de la métrica binaria.

## Métricas por evento

| Métrica | Valor |
|---|---|
| TP / FP / FN / TN | 352 / 60 / 41 / 199 |
| Precisión | 0.8544 |
| Recall | 0.8957 |
| Especificidad | 0.7683 |
| F1 / F2 / F3 | 0.8745 / 0.8871 / 0.8914 |
| Eventos puntuados | 652 de 670 (18 mixed excluidos) |

## Por dataset

| Dataset | TP | FP | FN | TN | Mixed | Recall | Precisión |
|---|---:|---:|---:|---:|---:|---:|---:|
| GMDCSA24 | 34 | 16 | 3 | 22 | 0 | 0.919 | 0.680 |
| edf | 6 | 0 | 0 | 0 | 0 | 1.000 | 1.000 |
| fallvision | 134 | 16 | 28 | 143 | 0 | 0.827 | 0.893 |
| le2i | 60 | 17 | 8 | 22 | 0 | 0.882 | 0.779 |
| mcfd | 118 | 0 | 2 | 0 | 0 | 0.983 | 1.000 |
| urfall | 0 | 11 | 0 | 12 | 18 | 0.000 | 0.000 |

### Falsos negativos (causas probables)

| Causa probable | Eventos |
|---|---:|
| `candidato_sin_confirmacion` | 27 |
| `geometria_o_keypoints_no_concluyentes` | 22 |
| `nunca_clasificado_tumbado` | 14 |
| `multiples_detecciones_frecuentes` | 11 |
| `tumbado_sin_llegar_a_candidato` | 11 |
| `rasgos_de_movimiento_no_disponibles` | 9 |
| `sin_deteccion_dominante` | 4 |

### Falsos positivos (causas probables)

| Causa probable | Eventos |
|---|---:|
| `tumbado_persistente_en_no_caida` | 24 |
| `baja_calidad_o_keypoints_ambiguos` | 13 |
| `multiples_tracks` | 11 |
| `activacion_recumbente_probable` | 4 |

## Motivos internos más frecuentes en los errores

- FN: `('pose_no_fiable', 507)`
- FP: `('pose_no_fiable', 956)`

El detalle por evento (101 errores) y los resúmenes completos de los
670 eventos están en el JSON generado junto a este análisis.
