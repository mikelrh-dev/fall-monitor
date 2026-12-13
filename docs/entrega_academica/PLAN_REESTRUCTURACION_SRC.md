# Plan de reestructuración: `entrega_v2` → `fallmonitor` (ejecutado en `feature/reestructura-src`, validación F2 en verde el 2026-12-13)

Decisión cerrada (2026-12-13): **renombrar el paquete a `fallmonitor`
dentro de `src/`**, manteniendo el layout `src/` y el subpaquete `reglas/`
en esta fase. Shim de compatibilidad permanente hasta que los experimentos
históricos se archiven o se actualicen. Aplanar `src/` queda descartado.
Mover el pipeline desde `scripts/` y cambiar `PERFIL_POR_DEFECTO` son fases
opcionales posteriores, cada una con su commit y su validación.

Pregunta: ¿merece la pena salir de `src/entrega_v2/` hacia una estructura
más profesional, y a qué riesgo? Respuesta corta: sí, soy capaz de hacerlo
sin romper el proyecto, pero **por fases y con shim de compatibilidad**.
La opción recomendada es renombrar el paquete a `fallmonitor` manteniendo
el layout `src/`, y dejar para después (o nunca) aplanar el layout y mover
el pipeline desde `scripts/`.

## Estado actual medido

- Paquete: `src/entrega_v2/` (35 ficheros), nombre de distribución
  `entrega-v2`, CLI `entrega-v2 = entrega_v2.cli:main`. Hereda el nombre de
  hito del TFG, no el del proyecto.
- Censo AST de imports `entrega_v2.*`: superficie de entrega —
  `src/` 25 ficheros/64 sentencias, `scripts/` 9/33, `tests/` 45/126 —
  frente a histórico: `experiments/` 96/201 y `.archive/` 3/5.
- CodeGraph (índice creado en esta tarea: 286 ficheros, 6620 nodos):
  `load_shadow_rule_settings` 162 llamadores, `Detection` 82,
  `SimpleRuleEngine` 40, `PoseAdapter` 28. `Procesador` vive en
  `scripts/visor_comun.py` con solo 4 llamadores (probar_camara/probar_web).
- 35 ficheros de scripts/tests insertan literalmente la ruta `src` en
  `sys.path`. Ningún BAT menciona `entrega_v2`. El único import dinámico
  del paquete es `importlib.metadata` (versiones), sin carga por nombre.
- `PERFIL_POR_DEFECTO = "c2"` en `scripts/motor_prueba.py:44`: quien llama
  a la factoría sin perfil sigue recibiendo el acumulativo.

## Opciones

| Opción | Qué cambia | Riesgo | Veredicto |
|---|---|---:|---|
| O0 Quedarse | Nada | Nulo | Deuda de nombre permanente |
| O1 Renombrar paquete con shim (recomendada) | `entrega_v2` → `fallmonitor`, imports de la superficie de entrega, pyproject y CLI; shim `entrega_v2` que aliasa módulos para experimentos/.archive | **Bajo-medio** | Ejecutable en 1–2 h con validación completa |
| O2 Renombrar sin shim, sed también en experimentos | Como O1 pero tocando 96 ficheros históricos | Medio | Misma funcionalidad, diff enorme e histórico reescrito: no aporta |
| O3 Aplanar `src/` a la raíz | Paquete en raíz del repo | Medio-alto | Rompe los 35 inserts de ruta y supuestos de tooling; no aporta sobre O1 |
| O4 Mover `Procesador`/`visor_comun` a `src/` | Pipeline dentro del paquete | Medio | Correcto a largo plazo, pero es otra fase independiente |

## Plan recomendado (O1 en fases reversibles)

**F0 — Preparación (esta rama, local).** Rama `feature/reestructura-src`
desde HEAD, tag `checkpoint-pre-reestructura`, censo de imports congelado
en este documento. Nada se pushea hasta validar.

**F1 — Renombre mecánico del paquete.**
1. `git mv src/entrega_v2 src/fallmonitor`.
2. Sed de imports `entrega_v2.` → `fallmonitor.` solo en la superficie de
   entrega: `src/`, `scripts/`, `tests/` (jamás en `experiments/` ni
   `.archive/`, que son historia).
3. `pyproject.toml`: nombre `fallmonitor`, entry points
   `fallmonitor = fallmonitor.cli:main` y alias `entrega-v2` al mismo
   destino durante la transición.
4. Shim `src/entrega_v2/__init__.py`: importa los submódulos de
   `fallmonitor` y registra alias en `sys.modules`
   (`entrega_v2.X` ≡ `fallmonitor.X`, mismo objeto módulo). Así los
   experimentos históricos siguen funcionando sin tocarlos y sin duplicar
   clases (identidad de tipos preservada).
5. `__main__.py` y docstrings de la superficie renamed; README/TFG docs
   vigentes actualizados en nombre de CLI donde aparezcan. La
   documentación histórica (`.archive/`, logbooks cerrados) no se reescribe.

**F2 — Validación obligatoria (criterios de aceptación).**
- Suite completa: mismos 834 tests, mismos 4 fallos conocidos.
- Replay670 idéntico: TP352/FP32, episodios 479, gold 124→12.
- `python -m fallmonitor --help` y alias `entrega-v2` (si se instala) OK;
  `grabar_replay`/`reproducir_replay` roundtrip.
- Playwright web ordinaria (mismo comando que T2/T3): caída y ADL con el
  mismo resultado, perfil visible en overlay.
- Censo post-renombre: cero imports `entrega_v2` en src/scripts/tests
  fuera del shim; los de experiments/.archive resuelven vía shim.

**F3 — Deudas opcionales, en commits separados y solo con su validación:**
cambiar `PERFIL_POR_DEFECTO` a `motor_simple_v1` tras auditar tests que
dependen del default `c2`, y mover `Procesador` de `scripts/visor_comun.py`
a `fallmonitor/pipeline.py` dejando los scripts como entrypoints finos.

**Rollback en cualquier fase:** rama local desechable + un commit por fase;
con shim, volver es revertir el commit de renombre y recuperar el paquete
por `git mv` inverso. Sin push hasta F2 en verde.

## Riesgos concretos y mitigación

| Riesgo | Prob. | Mitigación |
|---|---|---|
| Referencia dinámica perdida (`importlib`, strings con el nombre) | Baja (censo: solo `importlib.metadata`) | Grep post-renombre de `entrega_v2` en la superficie; tests de CLI |
| Doble identidad de clases si conviven ambos nombres | Media sin shim | Shim con alias de módulos (mismo objeto), nunca copia |
| Experimentos históricos rotos | Alta sin shim | Shim permanente o hasta archivarlos; no tocar su código |
| CLI renombrado rompe hábitos/documentación | Media | Alias `entrega-v2` mantenido; README actualizado en la misma entrega |
| Cuadernos/herramientas externas con el nombre viejo | Desconocida | Fuera del repo no se toca nada; el shim cubre imports estándar |

## Decisión que necesito del usuario

1. Nombre del paquete: propongo **`fallmonitor`** (alternativas:
   `fall_monitor`, o mantener `entrega_v2` como nombre de hito del TFG).
2. Shim: permanente (recomendado) o temporal hasta archivar experimentos.
3. Alcance: solo F0–F2 (renombre), o incluir F3 (pipeline dentro del
   paquete y default de la factoría) en la misma feature.
