# S46 — Calidad de pose y filtros temporales (diagnóstico con puerta, F1 sin variantes en motor)

Objetivo: decidir con medición si filtrar keypoints (EMA / One Euro / Kalman) merece variantes en el motor. F1 = diagnóstico offline: jitter de keypoints en eventos reales, reducción de jitter y retardo inducido por filtros candidatos aplicados fuera del motor. Las variantes EN el camino del motor (máx. 4) solo se planificarán en F1b si la puerta pre-registrada se supera.

## Specs
- S1 (PLAN_MAESTRO S46): EMA adaptativa, One Euro (referencia original), Kalman solo con evidencia; comparar raw vs filtrado, peso por confianza, outliers anatómicos; resets por track/sesión, dt irregular, no rellenar ausentes como observadas; medir retraso de confirmación, cambios de velocidad, caídas rápidas, FP/FN y latencia; predicción solo para asociación si se justifica, sin transferir permanencia entre IDs; no filtrar inmovilidad por sí sola (fantasmas n=3 no justifican filtro general); máx. 4 variantes iniciales.

## Tasks
- T210 (F1) Diagnóstico de jitter + filtros offline (EMA α fija, One Euro) con métricas jitter/retardo y puerta — S1 — worker experiments/s46.
- T211 (F1b, condicional) Variantes en arnés de motor con replay — solo si la puerta de T210 se supera (plan previo propio) — pending.

## Log
### L1 — Plan previo registrado antes de ejecutar (protocolo §2–§3)
- Hipótesis falsable: existe jitter de keypoints medible y discriminante (mayor en eventos con fallos de pose de S41 que en controles TP limpios); si el jitter no discrimina o los filtros reducen jitter solo a costa de retardo >2 frames, NO se implementa ninguna variante (negativo verificado).
- Evidencia previa: S41 (FN pose_no_fiable_dominante 3–6/perfil; condición TP con/enriquecimiento débil), S30 (fantasmas n=3: evidencia insuficiente para filtro general, se respeta).
- Fuente primaria verificada: Casiez, Roussel & Vogel, «1€ filter: a simple speed-based low-pass filter for noisy input in interactive systems», CHI 2012 — https://dl.acm.org/doi/abs/10.1145/2207676.2208639 (vía búsqueda TinyFish research_paper; hallazgo: low-pass de primer orden con cutoff adaptativo por velocidad — a baja velocidad estabiliza (menos jitter), a alta velocidad sube el cutoff (menos retardo); 2 parámetros). Aplicabilidad: la idea velocidad→cutoff es trasladable a keypoints por track; diferencia: su dominio es input de puntero 2D a alta frecuencia, aquí pose a 8 FPS con dt irregular y ausencias — por eso F1 mide retardo en frames reales y trata ausencias como no-observadas (filtro se mantiene sin rellenar; al reaparecer, reset o reacondicionamiento declarado).
- Diseño F1 (offline, sin tocar el motor):
  - Muestra: eventos trunk20 con failures de pose (FN pose_no_fiable_dominante de S41: 3) + TP con gaps (muestra determinista hasta 20) + TP limpios emparejados por dataset (hasta 20); keypoints desde la caché e66d (track primario del arnés S41, solo lectura).
  - Jitter: desplazamiento frame-a-frame de cadera/hombros normalizado por longitud de torso×frame (mediana y p90), y varianza de la velocidad; separado por confianza del keypoint (alta/baja) para la variante «peso por confianza» como dato, no como filtro aún.
  - Filtros offline: EMA α=0,3 y One Euro (min_cutoff=1,0, beta=0,05, d_cutoff=1,0 — declarados; es de UNA familia en F1, no búsqueda). Métricas: reducción de jitter (%) y retardo inducido: aplicar a la señal real y medir desplazamiento temporal por correlación cruzada de la velocidad filtrada vs cruda (frames), más respuesta a un escalón sintético inyectado en la MISMA señal (retardo en frames hasta 90%).
  - Puerta pre-registrada para F1b: reducción de jitter ≥30% con retardo ≤2 frames en la mediana de eventos Y jitter discriminante (FN-pose/Tp-con-gap > TP-limpios en mediana). Sin puerta ⇒ S46 se cierra negativa sin variantes en motor.
  - Ausencias: frames sin detección NO se rellenan; el filtro se evalúa solo sobre tramos observados y el retardo tras hueco se reporta aparte.
- Herramientas/skills/agentes: shell pia-gpu CPU 1 hilo; skills computer-vision-scientist/systematic-debugging/verification (ya cargadas); worker F1 solo `experiments/s46/**`; F2 ligero (recomputar 1 evento) dentro del cierre si hay medición que sostenga decisión.
- Presupuesto: ≤10 min CPU; sin GPU; reintentos ≤2.
- Riesgos: filtrar la señal de la caída rápida (retardo en descenso) — medido vía retardo en tramos de alta velocidad, no solo reposo; optimismo de umbral único (declarado). Kalman/EMA adaptativa quedan fuera de F1 por la puerta (solo con evidencia).
- Risk: none en F1 (offline). F1b, si existiera, tocaría el camino de observaciones: plan previo propio con tests RED→GREEN y equivalencia flags-off.

### L2 — F1 ejecutada: puerta NO superada (verificación ligera del padre) y CIERRE negativo de S46
- Ejecución (worker, 2,1 s): muestras G1=3 (FN pose trunk20), G2=20 (TP con gaps, stride determinista sobre pool 96), G3=18 (TP limpios emparejados; 2 de edf sin pareja en el pool). Control interno: regla de track primario replicada = traza del motor en 41/41. Determinismo: 2ª corrida idéntica salvo tiempos.
- Puerta (aritmética recomprobada por el padre desde el payload): C1 reducción EMA **28,98% < 30% FAIL**; One Euro **22,23% FAIL**; C2 lag por correlación (0,5 / 0,0 frames) PASS; C3 discriminación agregada PASS (0,08069 vs 0,068208) pero NO sostenida por G1 (mediana G1 0,06295 < G3 0,068208; la aporta G2). Veredicto por filtro: EMA False, One Euro False.
- Evidencia adversa adicional (no altera la puerta, la refuerza): respuesta a escalón sintético con EMA = 6 frames (0,75 s a 8 FPS) en G1/G2 — filtrar así retrasaría descensos rápidos; One Euro escalón = 1–2 frames pero su reducción (22%) no alcanza la puerta.
- Limitaciones: n=3 en G1 (sin IC), One Euro en píxeles sin barrido de escala, EMA sin compensación de dt, 20 escalones censurados en eventos cortos. Ninguna rescata la puerta: haría falta evidencia nueva y plan propio.
- Decisión: **S46 cerrada negativa verificada (diagnóstico)**; F1b (variantes en motor) NO se planifica. Kalman/EMA adaptativa quedan fuera por la misma falta de evidencia discriminante. Sin cambios en src/.
- Risk: none. Siguiente acción exacta: adjudicar S45-F1 cuando vuelva; S47/S48 se decidirán tras S45 (condicionales).
