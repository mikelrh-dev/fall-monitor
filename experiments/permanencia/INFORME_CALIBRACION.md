# Calibración offline de la geometría de permanencia (train)

Experimento aislado: no modifica la configuración funcional. Todas las variantes
comparten el mismo replay sombra congelado y la misma permanencia multi-track
con persistencia de 3 s (demo de los visores). «Evaluable» = TP de la sombra con
span `LYING` (proxy) ≥ 3 s; sin tiempo observable suficiente no hay alerta posible.
Escenarios solo donde el `group` de la caché los codifica (FallVision b/c/s, MCFD chute);
el resto figura como `sin_etiqueta_superficie`.

## Resumen por variante

| Variante | Alertas TP evaluables | Tasa | Alertas TP todos | Falsas alertas (no-caída) | Tasa FA | Mediana t-alerta proxy |
|---|---:|---:|---:|---:|---:|---:|
| `actual_60_1.1` | 129/217 | 0.594 | 129/352 | 30/259 | 0.116 | 3.24 s |
| `intermedia_45_0.8` | 166/217 | 0.765 | 166/352 | 34/259 | 0.131 | 3.133 s |
| `intermedia_40_0.6` | 180/217 | 0.829 | 180/352 | 37/259 | 0.143 | 3.104 s |
| `sombra_media_35_0.4` | 185/217 | 0.853 | 186/352 | 38/259 | 0.147 | 3.015 s |
| `bilateral_sombra_35_0.4` | 197/217 | 0.908 | 199/352 | 45/259 | 0.174 | 3.0 s |
| `bilateral_intermedia_45_0.8` | 174/217 | 0.802 | 174/352 | 37/259 | 0.143 | 3.12 s |
| `multivia_aspecto` | 142/217 | 0.654 | 142/352 | 30/259 | 0.116 | 3.24 s |
| `multivia_completa` | 171/217 | 0.788 | 171/352 | 37/259 | 0.143 | 3.133 s |

## TP evaluables con alerta por dataset

- `actual_60_1.1` — GMDCSA24: 12/23 · edf: 6/6 · fallvision: 9/20 · le2i: 31/55 · mcfd: 71/113
- `intermedia_45_0.8` — GMDCSA24: 14/23 · edf: 6/6 · fallvision: 14/20 · le2i: 41/55 · mcfd: 91/113
- `sombra_media_35_0.4` — GMDCSA24: 18/23 · edf: 6/6 · fallvision: 14/20 · le2i: 45/55 · mcfd: 102/113
- `bilateral_sombra_35_0.4` — GMDCSA24: 19/23 · edf: 6/6 · fallvision: 16/20 · le2i: 48/55 · mcfd: 108/113
- `multivia_completa` — GMDCSA24: 15/23 · edf: 6/6 · fallvision: 12/20 · le2i: 44/55 · mcfd: 94/113

## TP evaluables con alerta por escenario (solo donde hay etiqueta)

- `actual_60_1.1` — caida_de_pie: 0/1 · caida_desde_cama: 1/2 · caida_desde_silla: 8/17 · mcfd_colchoneta: 71/113
- `intermedia_45_0.8` — caida_de_pie: 0/1 · caida_desde_cama: 2/2 · caida_desde_silla: 12/17 · mcfd_colchoneta: 91/113
- `sombra_media_35_0.4` — caida_de_pie: 0/1 · caida_desde_cama: 2/2 · caida_desde_silla: 12/17 · mcfd_colchoneta: 102/113
- `bilateral_sombra_35_0.4` — caida_de_pie: 0/1 · caida_desde_cama: 2/2 · caida_desde_silla: 14/17 · mcfd_colchoneta: 108/113
- `multivia_completa` — caida_de_pie: 0/1 · caida_desde_cama: 2/2 · caida_desde_silla: 10/17 · mcfd_colchoneta: 94/113

Detalle por evento y variante en el JSON de `salidas/`.
Las métricas de la sombra reproducidas en este replay están en el mismo JSON
(`metricas_sombra_congeladas`) y deben coincidir con TP352/FP60/FN41/TN199.
