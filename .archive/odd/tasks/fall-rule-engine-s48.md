# S48 — Híbrido y políticas de decisión (condicional) — OMITIDA con justificación

## Log
### L1 — Evaluación de la condición de activación (tras S43 con F2) y decisión de omisión
- Condición del plan (PLAN_MAESTRO S48): solo si hay señal ML útil; comparar verificador/complemento/fusión midiendo ganancia atribuible al ML frente a las mejores reglas a igual soporte; si no hay ganancia, cerrar sin integrar ML.
- Evidencia: S43-F2 verificada — ninguna config MIL (ni independiente ni cascada, G1 ni G2, ningún criterio inner) pasa la puerta FP≤60 ∧ neto≥8 vs C2; la cascada a tasa FP47 veta FP con coste TP ~1:1 (mil_max 24 FP/28 TP); el único veto ML sin coste TP sigue siendo el trivial de S32 a umbral guardado (−1 FP por evento sin ventanas, 0 TP), que no es clasificación aprendida. S44 no aporta señal operativa adicional (diagnóstico de familias, 1 semilla). S45 no produce señal ML (medición de propuestas geométricas sin cobertura neta).
- Decisión: **omitir S48**. No hay señal ML útil que hibridar según la condición pre-registrada; ejecutar la comparación repetiría las tablas de cascada ya verificadas en S43 (con atribución completa de vetados) sin hipótesis nueva. La integración ML queda cerrada en esta etapa; reabrir requeriría una señal operativa nueva (p.ej. multi-semilla + calibración que supere a trunk20 a FP fijo, con plan propio).
- Risk: none (sin ejecución). Estado: omitida/no justificada, registrada en PROGRESO_S40_S52.
