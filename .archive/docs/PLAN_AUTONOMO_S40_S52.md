# Alcance autorizado — segunda sesión autónoma

Activar este alcance mediante el Goal del usuario. Complementa el plan anterior: S27–S39 no se repiten; S36 y S38 siguen reservadas. Si hay contradicción con instrucciones superiores del proyecto o permisos explícitos, detener la operación afectada. Leer los tres documentos de esta etapa y PROGRESO_S40_S52.md, AGENTS.md, documentos anteriores y logbooks.

## Orden y dependencias
- S40 primero: verificar Git y suite, reproducir referencias, auditar cierre anterior. Autoriza un único commit selectivo de cierre S28–S39 tras revisión; si ya existe no duplicarlo. Ningún commit posterior sin permiso. Excluir pesos, cachés, datasets, salidas regenerables, scratch, secretos, cambios ajenos.
- S41 y S42 pueden ir en paralelo read-only sobre snapshot estable; son prioritarias. S49 diagnóstico también puede adelantarse si no compite por recursos ni lee módulos en edición.
- S43 tras S42; S44/S45 tras diagnóstico y contrato de features; coordinar superficies de escritura. S46 independiente si evidencia suficiente. S47 piloto condicionado a hipótesis concreta; S48 condicionado a señal ML útil. No repetir experimentos fallidos sin cambiar hipótesis.
- S49 completar antes de S50/S51. S50 consolidación; S51 selector e integración opt-in; S52 cierre. Si falla una hipótesis, documentar y seguir con fases independientes; si falla integridad/equivalencia crítica, parar las dependientes. No forzar ejecución de todas las fases.

## Restricciones
- Solo train y caché definitiva existente. Prohibido leer val/test/holdout/test_real o sus predicciones, nuevos datasets, etiquetas manuales, reentrenar/modificar YOLO, nueva caché de predicciones YOLO. Se permiten features, scores ML, trazas y modelos ML experimentales separados, derivados de train. Pruebas de inferencia de rendimiento con train autorizado o sintéticos sin persistir predicciones nuevas.
- C2 activo por defecto, producción intacta, flags nuevos off. No promoción automática. Mantener separación fall/permanencia, no acreditar huecos, no transferir identidad/estado sin evidencia y no confirmar por ausencia.
- No instalar dependencias, activar plugins, tocar configuración global, binario o BD de OpenCode, cámaras físicas, grabaciones, subir datos/código privado, operaciones externas irreversibles o borrados destructivos. Consultas públicas de documentación/literatura permitidas sin datos privados.
- Máximo 4 workers totales y 1 hilo numérico por worker inicialmente; reducir ante presión RAM/temperatura. ML CPU, GPU solo benchmark autorizado y sin concurrencia GPU. Benchmark antes de escalar. Presupuesto por fase predefinido, inicialmente 25 min por bloque ML y hasta 6 variantes razonadas (incluye baseline; ampliar solo dentro del presupuesto global con justificación previa). Hasta 2 reintentos por error repetido. No grids ilimitadas. Estas son cotas operativas, no tiempos prometidos.
- Objetivo de ausencia: aprovechar unas horas, sin obligación de consumirlas. Mantener límite original de 50 rondas de Goal; agrupar trabajo coherente en cada turno sin sacrificar checkpoints ni verificaciones. No watchdog de reanudación, no eludir protecciones. Si Goal pausa, persistir punto exacto; usuario podrá reanudar si procede.

## Puertas
Reproducir G1/G2 originales: FP≤60, ganancia neta ≥8 TP discordantes vs C2, límite inferior IC95 bootstrap agrupado Δrecall>0; guarda histórica de permanencia y guarda estricta de esta sesión fija 194/217 y ≤43 ADL. Confirmar definición exacta desde S25, no cambiar post hoc. Reportar comparación incremental vs C2 y mejor regla (shift20/trunk20). Para nuevas mejoras sobre una candidata que ya pasa, no atribuir pase heredado a la mejora: medir Δ propio, incertidumbre, Pareto y regresiones. No exigir +8 nuevos TP a cambios exclusivamente diagnósticos/robustez; definir criterios antes. Si no pasa puerta, no promover; conservar exploratorias justificadas sin presentarlas como validadas.

## Parada
Integridad dudosa, referencias irreproducibles, regresiones inexplicables flags-off, permisos faltantes, límites técnicos/recursos, ausencia de progreso razonable o final del alcance. No continuar solo para llenar horas. Actualizar PROGRESO_S40_S52.md, INFORME_PROGRESO.md (sin borrar historial), logbook y Engram antes de parar. Cierre S52 con informe consolidado y punto de reanudación correcto; S36/S38 pendientes de usuario.
