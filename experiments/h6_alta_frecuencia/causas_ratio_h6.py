"""Causas concretas (trazas) de TP perdidos / FP eliminados por config @15.

Configs: ratio0.6@125ms, ratio0.6@62.5ms, ratio0.3@62.5ms vs C2@15
(ratio0.1@62.5ms). Para los eventos discordantes se replaya a 15 FPS con C2
registrando la primera confirmación (fuente de activación, descent_ratio de
la traza) y se cruza con la predicción de cada config (stage1). Diagnóstico
del mecanismo, sin barridos ni cambios de motor.
"""

import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", ROOT / "experiments/regresion_36b", HERE):
    sys.path.insert(0, str(p))

import ablacion as ab  # noqa: E402
import replay_h6 as rh  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402
import json as _json

SALIDA = HERE / "salidas/causas_ratio_h6.json"
CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"
CONFIGS = ["ratio0.6_lying125ms", "ratio0.6_lying62.5ms", "ratio0.3_lying62.5ms"]


def primera_traza(evento, settings):
    engine = ShadowRuleEngine(settings=settings)
    for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
        update = engine.update(dets, event_ns=ts, session_id=evento["event_id"])
        for track in update.tracks:
            if track.fall.event is not None and track.fall.candidate_trace is not None:
                tr = track.fall.candidate_trace
                return {"fuente": tr.activation_source,
                        "descent_ratio": tr.descent_ratio,
                        "confirm_ts": track.fall.event.event_ns}
    return None


def main() -> int:
    stage1 = _json.loads((HERE / "salidas/busqueda_stage1_h6.json").read_text(encoding="utf-8"))
    por_config = {n: {f["event_id"]: f for f in filas}
                  for n, filas in stage1["filas_por_config"].items()}
    base = por_config["ratio0.1_lying62.5ms"]
    discordantes = {}
    ids_union = set()
    for nombre in CONFIGS:
        cfg = por_config[nombre]
        perdidos_tp = [e for e in base if base[e]["label"] == "fall"
                       and base[e]["predicted_any"] and not cfg[e]["predicted_any"]]
        ganados_tp = [e for e in base if base[e]["label"] == "fall"
                      and not base[e]["predicted_any"] and cfg[e]["predicted_any"]]
        fp_eliminados = [e for e in base if base[e]["label"] == "not_fallen"
                         and base[e]["predicted_any"] and not cfg[e]["predicted_any"]]
        fp_nuevos = [e for e in base if base[e]["label"] == "not_fallen"
                     and not base[e]["predicted_any"] and cfg[e]["predicted_any"]]
        discordantes[nombre] = {"TP_perdidos": perdidos_tp, "TP_ganados": ganados_tp,
                                "FP_eliminados": fp_eliminados, "FP_nuevos": fp_nuevos}
        ids_union.update(perdidos_tp + ganados_tp + fp_eliminados + fp_nuevos)
        print(f"{nombre}: TP-{len(perdidos_tp)} TP+{len(ganados_tp)} "
              f"FP-{len(fp_eliminados)} FP+{len(fp_nuevos)}", flush=True)

    fuentes = rh.cargar(HERE / "cache15" / CACHE15_ID / "train", CACHE15_ID, ids_union)
    settings_c2 = ab.variantes()["aggr2_visor"]
    trazas = {}
    for eid in sorted(ids_union):
        header, frames = fuentes[eid]
        evento = rh.preparar(header, frames, None, 0.0)
        trazas[eid] = {"label": evento["label"], "dataset": evento["dataset"],
                       "primera_confirmacion_c2": primera_traza(evento, settings_c2)}
    resumen = {}
    for nombre, grupos in discordantes.items():
        resumen[nombre] = {}
        for grupo, lista in grupos.items():
            cuentas = Counter()
            ratios = []
            for eid in lista:
                tr = trazas[eid]["primera_confirmacion_c2"]
                cuentas[tr["fuente"] if tr else "sin_confirmacion_c2"] += 1
                if tr and tr["descent_ratio"] is not None:
                    ratios.append(tr["descent_ratio"])
            resumen[nombre][grupo] = {
                "n": len(lista), "por_fuente_c2": dict(cuentas),
                "descent_ratio_mediana": round(sorted(ratios)[len(ratios) // 2], 4) if ratios else None,
                "descent_ratio_rango": [round(min(ratios), 3), round(max(ratios), 3)] if ratios else None,
                "eventos": lista}
    informe = {"resumen_por_config": resumen, "trazas_c2": trazas}
    SALIDA.write_text(_json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    for nombre in CONFIGS:
        print(nombre, _json.dumps(resumen[nombre], ensure_ascii=False)[:600], flush=True)
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
