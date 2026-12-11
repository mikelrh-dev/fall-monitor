"""Classical-model factories, event metrics and leakage guards.

Nothing in this module trains a model. It only builds the estimators and
pipelines that a future, explicitly authorized training phase will fit:

* ``logistica`` — interpretable baseline (median imputation + scaling +
  balanced logistic regression), fitted inside a ``Pipeline`` so every
  preprocessing step is refit per cross-validation fold.
* ``random_forest`` — tree ensemble without scaling, single job by default
  to respect the low-resource constraint of this workspace.
* ``xgboost`` — gradient boosting via a lazy import; if the library is not
  installed it raises a clear error instead of installing anything.
* ``tcn`` / ``gru`` — deep temporal alternatives are only *specified*
  (:func:`especificacion_red_temporal`): they need per-frame sequences (not
  aggregated rows) and a later authorization to train them.

Event-level evaluation is the contract: a fall detector for residences is
judged per event (did it alert on this fall? did it false-alarm on this
non-fall?), with recall prioritized through F2/F3 alongside precision and
specificity. Cascading a verifier after the rule engine can only veto
alerts; it can never recover falls the rules never proposed.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence


def crear_modelo(nombre: str, *, semilla: int = 42, n_jobs: int = 1):
    """Build (but do not fit) a classifier pipeline by name."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    clave = nombre.strip().lower()
    imputador = SimpleImputer(strategy="median")
    if clave == "logistica":
        return Pipeline(
            [
                ("imputador", imputador),
                ("escalador", StandardScaler()),
                (
                    "clasificador",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=semilla,
                    ),
                ),
            ]
        )
    if clave == "random_forest":
        return Pipeline(
            [
                ("imputador", imputador),
                (
                    "clasificador",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_features="sqrt",
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        random_state=semilla,
                        n_jobs=n_jobs,
                    ),
                ),
            ]
        )
    if clave == "xgboost":
        try:
            from xgboost import XGBClassifier
        except ImportError as error:
            raise ImportError(
                "xgboost no está instalado; no se instala nada sin "
                "autorización expresa (ver README.md)"
            ) from error
        return Pipeline(
            [
                ("imputador", imputador),
                (
                    "clasificador",
                    XGBClassifier(
                        n_estimators=300,
                        max_depth=4,
                        learning_rate=0.05,
                        subsample=0.9,
                        colsample_bytree=0.9,
                        reg_lambda=1.0,
                        tree_method="hist",
                        eval_metric="logloss",
                        random_state=semilla,
                        n_jobs=n_jobs,
                    ),
                ),
            ]
        )
    if clave in ("tcn", "gru"):
        raise NotImplementedError(
            f"«{clave}» está solo especificado (ver especificacion_red_temporal); "
            "entrenar redes temporales requiere autorización expresa y secuencias "
            "por fotograma, no filas agregadas"
        )
    raise ValueError(
        f"modelo desconocido: {nombre!r} (opciones: logistica, random_forest, xgboost, tcn, gru)"
    )


def especificacion_red_temporal(nombre: str) -> dict:
    """Future deep-temporal architecture spec (not trained in this phase)."""
    clave = nombre.strip().lower()
    if clave == "tcn":
        return {
            "modelo": "tcn",
            "entrada": "secuencia por fotograma (n_fotogramas x n_canales)",
            "canales": [32, 64],
            "kernel_size": 3,
            "dilaciones": [1, 2, 4],
            "dropout": 0.2,
            "agregacion_evento": "max_sobre_ventanas_del_track_y_max_entre_tracks",
            "notas": "Requiere historiales por fotograma causales; causal padding para no ver el futuro",
        }
    if clave == "gru":
        return {
            "modelo": "gru",
            "entrada": "secuencia por fotograma (n_fotogramas x n_canales)",
            "hidden_size": 64,
            "num_layers": 1,
            "dropout": 0.2,
            "agregacion_evento": "max_sobre_ventanas_del_track_y_max_entre_tracks",
            "notas": "Alternativa recurrente a la TCN; comparar latencia en CPU antes de preferirla",
        }
    raise ValueError(f"sin especificación temporal para: {nombre!r}")


def metricas_evento(y_real, y_prediccion) -> dict:
    """Binary event-level confusion and metrics (recall-prioritized)."""
    real = [int(v) for v in y_real]
    pred = [int(v) for v in y_prediccion]
    if len(real) != len(pred):
        raise ValueError("y_real e y_prediccion deben tener la misma longitud")
    if any(v not in (0, 1) for v in real) or any(v not in (0, 1) for v in pred):
        raise ValueError("las etiquetas binarias deben ser 0 o 1")

    tp = sum(r == 1 and p == 1 for r, p in zip(real, pred))
    fp = sum(r == 0 and p == 1 for r, p in zip(real, pred))
    fn = sum(r == 1 and p == 0 for r, p in zip(real, pred))
    tn = sum(r == 0 and p == 0 for r, p in zip(real, pred))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    especificidad = tn / (tn + fp) if tn + fp else 0.0

    def f_beta(beta: float) -> float:
        denominador = (beta**2) * precision + recall
        return (1 + beta**2) * precision * recall / denominador if denominador else 0.0

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "especificidad": especificidad,
        "f1": f_beta(1.0),
        "f2": f_beta(2.0),
        "f3": f_beta(3.0),
    }


def agregar_puntuaciones_evento(
    puntuaciones_por_evento: dict[str, Sequence[float]],
    *,
    metodo: str = "max",
    k: int = 3,
) -> dict[str, float]:
    """Aggregate window/track scores into one score per event.

    ``max`` matches "alert if any track/window alerts" (the rule engine's
    current event semantics) but maximizes false-alarm exposure;
    ``media_topk`` averages the ``k`` highest scores as a calmer hybrid.
    This trade-off is exactly what the future hybrid experiment must
    measure — it is not decided here.
    """
    salida: dict[str, float] = {}
    for evento, puntuaciones in puntuaciones_por_evento.items():
        valores = sorted((float(p) for p in puntuaciones), reverse=True)
        if not valores:
            salida[evento] = 0.0
        elif metodo == "max":
            salida[evento] = valores[0]
        elif metodo == "media":
            salida[evento] = sum(valores) / len(valores)
        elif metodo == "media_topk":
            salida[evento] = sum(valores[: max(1, k)]) / len(valores[: max(1, k)])
        else:
            raise ValueError(f"método de agregación desconocido: {metodo!r}")
    return salida


def comprobar_sin_fugas(grupos_entrenamiento: Iterable[str], grupos_evaluacion: Iterable[str]) -> None:
    """Raise if any group (subject/sequence lineage) appears on both sides."""
    solape = set(grupos_entrenamiento) & set(grupos_evaluacion)
    if solape:
        ejemplos = ", ".join(sorted(solape)[:5])
        raise ValueError(
            f"fuga entre entrenamiento y evaluación: grupos compartidos ({ejemplos})"
        )


def divisor_grupos(n_splits: int = 5):
    """Group-aware CV splitter factory (groups = subject/sequence lineage)."""
    from sklearn.model_selection import GroupKFold

    if n_splits < 2:
        raise ValueError("n_splits debe ser >= 2")
    return GroupKFold(n_splits=n_splits)
