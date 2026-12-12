"""H6.6-b: evaluación de 3 variantes acotadas de sincronía temporal (opt-in).

Sobre cachés existentes (corregida 8_c010 y max_c010), motor C2 intacto:
- V1_condicional: settings reales conditional_confirmation (+250 ms si no
  hubo muestra erecta previa en la ventana del candidato), replay de motor.
- V2_puerta_estabilizada: wrapper offline — la confirmación solo cuenta si
  la postura estabilizada persistió LYING >=62,5 ms (sincronia_h6); se
  acepta en la primera muestra que lo cumple (<=+1 s). Latencia medida.
- V3_supresion_recuperacion: se suprime la confirmación si hay recuperación
  erecta sostenida observable <1 s tras confirmar (definición v2: evidencia
  positiva, cobertura, sin acreditar UNKNOWN ni huecos).
Métricas: TP/FP/FN/TN, episodios, predicción en los 4 casos RED cotidianos,
alertas sobre el conjunto fijo de permanencia (217 ids) y latencias.
Sin nuevas inferencias ni barridos; contrafactuales de replay declarados.
"""

import csv
import json
import statistics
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
from sincronia_h6 import aceptada_por_estabilizada, recuperacion_erecta_sostenida  # noqa: E402
from entrega_v2.reglas.motor_sombra import ShadowRuleEngine  # noqa: E402

SALIDA = HERE / "salidas/variantes_sincronia_h6.json"
RED_IDS = [
    "fallvision__nf_raw_b_1__B_N_121_resized",
    "fallvision__nf_raw_b_1__B_N_141_resized",
    "gmdcsa24__Subject_1_ADL_04",
    "fallvision__nf_raw_c_1__C_D_0025",
]


def replay_registrar(evento, settings):
    engine = ShadowRuleEngine(settings=settings)
    historiales = {}
    confirmaciones = []
    for ts, dets in zip(evento["timestamps"], evento["detecciones"]):
        update = engine.update(dets, event_ns=ts, session_id=evento["event_id"])
        for track in update.tracks:
            hist = historiales.get(track.track_id)
            if hist is None:
                hist = {"posturas": []}
                historiales[track.track_id] = hist
            if track.fall.event is not None and track.fall.candidate_trace is not None:
                confirmaciones.append({
                    "cts": track.fall.event.event_ns,
                    "fuente": track.fall.candidate_trace.activation_source,
                    "hist": hist})
            hist["posturas"].append((ts, track.stabilized_posture.posture.value))
    return confirmaciones


def confusion(filas):
    tp = sum(1 for f in filas if f["label"] == "fall" and f["predicted_any"])
    fn = sum(1 for f in filas if f["label"] == "fall" and not f["predicted_any"])
    fp = sum(1 for f in filas if f["label"] == "not_fallen" and f["predicted_any"])
    tn = sum(1 for f in filas if f["label"] == "not_fallen" and not f["predicted_any"])
    return {"TP": tp, "FP": fp, "FN": fn, "TN": tn}


def pct(vals, p):
    if not vals:
        return None
    vals = sorted(vals)
    return round(vals[min(len(vals) - 1, int(p * len(vals)))], 1)


def main() -> int:
    inicio = time.perf_counter()
    with (HERE / "manifest_train670.csv").open(encoding="utf-8") as fh:
        ids = [f["event_id"] for f in csv.DictReader(fh)]
    fuentes = rh.cargar(rh.DERIVED_DIR, rh.DERIVED_ID, set(ids))
    base = ab.variantes()["aggr2_visor"]
    settings_v1 = replace(base, fall=replace(
        base.fall,
        conditional_confirmation_enabled=True,
        conditional_confirmation_on_no_prior_upright=True,
        conditional_confirmation_extra_ns=250_000_000))

    from experiments.s25_motor import permanencia_o6
    conjunto_fijo, _hash = permanencia_o6._cargar_conjunto_fijo()
    conjunto = set(conjunto_fijo)

    informe = {"variantes": {}}
    for nombre_cond, fps_obj in (("8_c010", 8.0), ("max_c010", None)):
        # Replay base registrando confirmaciones + series por track.
        por_evento = {}
        for eid in ids:
            header, frames = fuentes[eid]
            evento = rh.preparar(header, frames, fps_obj, 0.0)
            confs = replay_registrar(evento, base)
            por_evento[eid] = {"label": evento["label"], "dataset": evento["dataset"],
                               "confs": confs}
        def filas_desde(predicador):
            filas, episodios, latencias = [], 0, []
            for eid in ids:
                info = por_evento[eid]
                aceptadas = []
                for c in info["confs"]:
                    ok, lat = predicador(c)
                    if ok:
                        aceptadas.append(c)
                        if lat is not None:
                            latencias.append(lat)
                episodios += len(aceptadas)
                filas.append({"event_id": eid, "label": info["label"],
                              "dataset": info["dataset"],
                              "predicted_any": len(aceptadas) > 0})
            return filas, episodios, latencias

        def pred_v2(c):
            ok, t = aceptada_por_estabilizada(c["hist"]["posturas"], c["cts"])
            return ok, ((t - c["cts"]) / 1e6 if ok and t is not None else None)

        def pred_v3(c):
            return (not recuperacion_erecta_sostenida(c["hist"]["posturas"], c["cts"])), None

        def pred_base(c):
            return True, None

        resultados = {}
        for nombre_var, pred in (("base_c2", pred_base), ("V2_puerta_estabilizada", pred_v2),
                                 ("V3_supresion_recuperacion", pred_v3)):
            filas, episodios, latencias = filas_desde(pred)
            por_id = {f["event_id"]: f for f in filas}
            resultados[nombre_var] = {
                "confusion": confusion(filas), "episodios": episodios,
                "alertas_conjunto_fijo_217": sum(
                    1 for eid in conjunto if por_id.get(eid, {}).get("predicted_any")),
                "RED_cotidianas_predichas_como_caida": {
                    rid: bool(por_id[rid]["predicted_any"]) for rid in RED_IDS},
                "latencia_anadida_ms": {"p50": pct(latencias, .5), "p95": pct(latencias, .95),
                                        "n": len(latencias)},
            }
        # V1: replay real del motor con settings condicionales.
        filas_v1 = []
        for eid in ids:
            header, frames = fuentes[eid]
            evento = rh.preparar(header, frames, fps_obj, 0.0)
            r = ab.reproducir(evento, settings_v1)
            filas_v1.append({"event_id": eid, "label": evento["label"],
                             "dataset": evento["dataset"],
                             "predicted_any": bool(r["predicted_any"]),
                             "n_eventos_any": r.get("n_eventos_any", 0)})
        por_id_v1 = {f["event_id"]: f for f in filas_v1}
        resultados["V1_condicional_no_erecta_previa"] = {
            "confusion": confusion(filas_v1),
            "episodios": sum(f["n_eventos_any"] for f in filas_v1),
            "alertas_conjunto_fijo_217": sum(
                1 for eid in conjunto if por_id_v1.get(eid, {}).get("predicted_any")),
            "RED_cotidianas_predichas_como_caida": {
                rid: bool(por_id_v1[rid]["predicted_any"]) for rid in RED_IDS},
            "latencia_anadida_ms": {"nota": "+250 ms solo en candidatas sin erecta previa (settings); no medida por evento en este replay"},
        }
        informe["variantes"][nombre_cond] = resultados
        for nombre_var, res in resultados.items():
            print(f"{nombre_cond} {nombre_var}: {res['confusion']} episodios={res['episodios']} "
                  f"fijo217={res['alertas_conjunto_fijo_217']} RED={res['RED_cotidianas_predichas_como_caida']} "
                  f"lat={res['latencia_anadida_ms']}", flush=True)
    informe["segundos"] = round(time.perf_counter() - inicio, 1)
    SALIDA.write_text(json.dumps(informe, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"escrito {SALIDA} en {informe['segundos']}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
