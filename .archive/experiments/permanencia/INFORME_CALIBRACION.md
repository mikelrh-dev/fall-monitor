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
| `actual_60_1.1` | 122/217 | 0.562 | 122/352 | 29/259 | 0.112 | 3.267 s |
| `intermedia_45_0.8` | 160/217 | 0.737 | 160/352 | 34/259 | 0.131 | 3.133 s |
| `intermedia_40_0.6` | 170/217 | 0.783 | 170/352 | 37/259 | 0.143 | 3.12 s |
| `sombra_media_35_0.4` | 178/217 | 0.820 | 178/352 | 38/259 | 0.147 | 3.024 s |
| `bilateral_sombra_35_0.4` | 193/217 | 0.889 | 193/352 | 44/259 | 0.170 | 3.0 s |
| `bilateral_intermedia_45_0.8` | 171/217 | 0.788 | 171/352 | 36/259 | 0.139 | 3.133 s |
| `multivia_aspecto` | 137/217 | 0.631 | 137/352 | 29/259 | 0.112 | 3.267 s |
| `multivia_completa` | 165/217 | 0.760 | 165/352 | 36/259 | 0.139 | 3.133 s |

## TP evaluables con alerta por dataset

- `actual_60_1.1` — GMDCSA24: 11/23 · edf: 5/6 · fallvision: 8/20 · le2i: 28/55 · mcfd: 70/113
- `intermedia_45_0.8` — GMDCSA24: 14/23 · edf: 6/6 · fallvision: 10/20 · le2i: 39/55 · mcfd: 91/113
- `sombra_media_35_0.4` — GMDCSA24: 17/23 · edf: 6/6 · fallvision: 10/20 · le2i: 43/55 · mcfd: 102/113
- `bilateral_sombra_35_0.4` — GMDCSA24: 18/23 · edf: 6/6 · fallvision: 15/20 · le2i: 48/55 · mcfd: 106/113
- `multivia_completa` — GMDCSA24: 14/23 · edf: 6/6 · fallvision: 10/20 · le2i: 43/55 · mcfd: 92/113

## TP evaluables con alerta por escenario (solo donde hay etiqueta)

- `actual_60_1.1` — caida_de_pie: 0/1 · caida_desde_cama: 0/2 · caida_desde_silla: 8/17 · mcfd_colchoneta: 70/113
- `intermedia_45_0.8` — caida_de_pie: 0/1 · caida_desde_cama: 1/2 · caida_desde_silla: 9/17 · mcfd_colchoneta: 91/113
- `sombra_media_35_0.4` — caida_de_pie: 0/1 · caida_desde_cama: 1/2 · caida_desde_silla: 9/17 · mcfd_colchoneta: 102/113
- `bilateral_sombra_35_0.4` — caida_de_pie: 0/1 · caida_desde_cama: 1/2 · caida_desde_silla: 14/17 · mcfd_colchoneta: 106/113
- `multivia_completa` — caida_de_pie: 0/1 · caida_desde_cama: 1/2 · caida_desde_silla: 9/17 · mcfd_colchoneta: 92/113

Detalle por evento y variante en el JSON de `salidas/`.
Las métricas de la sombra reproducidas en este replay están en el mismo JSON
(`metricas_sombra_congeladas`) y deben coincidir con TP352/FP60/FN41/TN199.
