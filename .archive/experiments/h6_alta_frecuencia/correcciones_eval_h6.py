"""Evaluación individual de correcciones cableadas sobre base equilibrada @15.

Base: ratio0,3@62,5ms (equilibrado). Variantes de una en una (nunca juntas):
- +expiry500ms (candidate_unknown_expiry_ns)
- +edad250ms (multi_track_min_age_ns)
- +pose_quality (primary_selection; se mide predicted_any y frames donde
  la primaria difiere de la del motor por área, sobre tracks reales)
Más permanencia por arnés de la variante expiry. Sin inferencia nueva.
"""

import csv
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT, ROOT / "src", ROOT / "scripts", ROOT / "experiments/regresion_36b", HERE):
    sys.path.insert(0, str(p))

import ablacion as ab  # noqa: E402
import replay_h6 as rh  # noqa: E402
from entrega_v2.reglas.configuracion import load_shadow_rule_settings  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402
from entrega_v2.reglas.seleccion_primaria import elegir_primaria  # noqa: E402

SALIDA = HERE / "salidas/correcciones_eval_h6.json"
CACHE15_ID = "f2d423dc8e375529cba9dfe7b392ac10b193b988973daee55611b670a592333a"


def metricas(filas):
    tp = sum(1 for f in filas if f["label"] == "fall" and f["predicted_any"])
    fn = sum(1 for f in filas if f["label"] == "fall" and not f["predicted_any"])
    fp = sum(1 for f in filas if f["label"] == "not_fallen" and f["predicted_any"])
    tn = sum(1 for f in filas if f["label"] == "not_fallen" and not f["predicted_any"])
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn,
            "episodios": sum(f.get("n_eventos_any", 0) for f in filas)}


def main() -> int:
    inicio = time.perf_counter()
    with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
        ids = [f["event_id"] for f in csv.DictReader(fh)]
    fuentes = rh.cargar(HERE / "cache15" / CACHE15_ID / "train", CACHE15_ID, set(ids))
    visor = load_shadow_rule_settings(ROOT / "configs/visor_prueba.json")
    base_eq = replace(visor, fall=replace(visor.fall, recumbent_min_descent_ratio=0.3))
    variantes = {
        "base_equilibrado": base_eq,
        "eq+expiry500": replace(base_eq, fall=replace(
            base_eq.fall, candidate_unknown_expiry_ns=500_000_000)),
        "eq+edad250": replace(base_eq, tracking=replace(
            base_eq.tracking, multi_track_min_age_ns=250_000_000)),
        "eq+pose_quality": replace(base_eq, tracking=replace(
            base_eq.tracking, primary_selection="pose_quality")),
    }
    from experiments.s25_motor import permanencia_o6
    conjunto, _h = permanencia_o6._cargar_conjunto_fijo()
    conjunto = set(conjunto)

    informe = {"variantes": {}}
    eventos = []
    for eid in ids:
        header, frames = fuentes[eid]
        eventos.append(rh.preparar(header, frames, None, 0.0))
    for nombre, settings in variantes.items():
        filas = []
        for evento in eventos:
            r = ab.reproducir(evento, settings)
            filas.append({"event_id": evento["event_id"], "label": evento["label"],
                          "predicted_any": bool(r["predicted_any"]),
                          "n_eventos_any": r.get("n_eventos_any", 0)})
        por_id = {f["event_id"]: f for f in filas}
        m = metricas(filas)
        m["fijo217"] = sum(1 for e in conjunto if por_id.get(e, {}).get("predicted_any"))
        informe["variantes"][nombre] = {"metricas": m, "filas": filas}
        print(f"{nombre}: {m} ({time.perf_counter() - inicio:.0f}s)", flush=True)

    # Primaria: frames donde pose_quality difiere de la primaria del motor.
    settings_q = variantes["eq+pose_quality"]
    difieren = 0
    total_frames = 0
    for evento in eventos:
        engine = ShadowRuleEngine(settings=settings_q)
        for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
            update = engine.update(dets, event_ns=ts, session_id=evento["event_id"])
            if len(update.tracks) > 1:
                total_frames += 1
                idx_q = elegir_primaria(list(update.tracks), modo="pose_quality")
                idx_a = elegir_primaria(list(update.tracks), modo="area")
                if idx_q != idx_a:
                    difieren += 1
    informe["primaria_frames_multitrack_difieren"] = difieren
    informe["frames_multitrack"] = total_frames
    print(f"primaria difiere en {difieren}/{total_frames} frames multitrack", flush=True)

    # Permanencia (arnes) de la variante expiry sobre equilibrado.
    permanencia_o6.CACHE_ROOT = HERE / "cache15"
    permanencia_o6.CACHE_DEFINITIVA_ID = CACHE15_ID
    payload = {"nombre": "eq_expiry500_15",
               "overlay": {"fall": {"recumbent_min_descent_ratio": 0.3,
                                     "candidate_unknown_expiry_ns": 500_000_000}},
               "conjunto_fijo": list(conjunto), "incluir_variantes": False}
    resultado = permanencia_o6._evaluar_configuracion(payload)
    resumen = resultado.get("resumen") or resultado
    informe["permanencia_eq_expiry500"] = {
        "detector": resumen.get("detector"),
        "falsas_total": (resumen.get("falsas_alertas") or {}).get("total"),
        "fijo_alertas": (resumen.get("conjunto_fijo") or {}).get("alertas"),
    }
    print("permanencia expiry:", informe["permanencia_eq_expiry500"], flush=True)
    informe["segundos"] = round(time.perf_counter() - inicio, 1)
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"escrito {SALIDA}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
