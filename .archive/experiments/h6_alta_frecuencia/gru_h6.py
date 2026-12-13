"""H6.7: GRU temporal 8 FPS vs máxima (≤30) con protocolo R2 corregido.

Protocolo (predeclarado antes de entrenar): canales v2 (65) de secuencias_h6;
ventanas CAUSALES de 4,0 s de duración real con extremos cada 1,0 s de tiempo
de segmento (misma duración real en ambas frecuencias; difieren los pasos);
score de evento = sigmoid(max logit de ventana); normalización por fold solo
con train (canales continuos); early stopping inner GroupKFold(3) por grupo;
refit con mediana de épocas inner; folds externos PERSISTIDOS (folds_h6.csv);
umbrales fp47/fp39 ajustados solo en inner (tasa sobre negativos inner).

Puerta de ampliación (plan §9, fijada antes de ver resultados): señal en el
piloto (1 semilla) = +0,01 AUPRC en G1 y G2 o +5 TP a igual FP en ambos, sin
deterioro grave P0. Si pasa: 3 semillas y solo entonces 15 FPS. TCN/LSTM
quedan fuera salvo nueva hipótesis (instrucción de simplificación).

Uso: python gru_h6.py [--semillas 0 | 0,1,2]   (checkpoint incremental)
"""

import argparse
import csv
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for p in (ROOT / "src", ROOT / "scripts", ROOT / "experiments/s43", HERE):
    sys.path.insert(0, str(p))

import mil_s43  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import average_precision_score  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

torch.set_num_threads(1)

HIDDEN = 48
MAX_EPOCHS = 8
PATIENCE = 2
INNER_K = 3
BATCH_EVENTOS = 32
CONTINUOS = list(range(0, 16)) + list(range(24, 44)) + list(range(52, 64))
VENTANA_S = 4.0
STRIDE_S = 1.0
MIN_PASOS = 8
SALIDAS = HERE / "salidas"
PAYLOAD = SALIDAS / "gru_h6.json"


class RedGRU(torch.nn.Module):
    def __init__(self, n_canales, hidden=HIDDEN):
        super().__init__()
        self.gru = torch.nn.GRU(n_canales, hidden, num_layers=1, batch_first=True)
        self.cabeza = torch.nn.Linear(hidden, 1)

    def forward(self, x, longitudes):
        empaquetado = torch.nn.utils.rnn.pack_padded_sequence(
            x, longitudes.cpu(), batch_first=True, enforce_sorted=False)
        _salida, oculto = self.gru(empaquetado)
        return self.cabeza(oculto[-1]).squeeze(-1)


def ventanas_tiempo(datos, permutar, semilla_perm):
    """Ventanas causales de VENTANA_S con extremos cada STRIDE_S (tiempo real)."""
    X = datos["X"]
    ts = datos["pasos_ts"]
    offsets = datos["seg_offsets"]
    seg_evento = datos["seg_evento"]
    rng = np.random.default_rng(semilla_perm)
    bloques, ventana_evento, longitudes = [], [], []
    maxlen = 0
    for s in range(len(seg_evento)):
        ini, fin = int(offsets[s]), int(offsets[s + 1])
        n = fin - ini
        if n < MIN_PASOS:
            continue
        ts_seg = ts[ini:fin]
        extremos = []
        previo = None
        for i in range(n):
            if ts_seg[i] - ts_seg[0] >= int(STRIDE_S * 1e9) and (
                    previo is None or ts_seg[i] - previo >= int(STRIDE_S * 1e9)):
                extremos.append(i)
                previo = int(ts_seg[i])
        for end in extremos:
            desde = int(ts_seg[end] - VENTANA_S * 1e9)
            ini_v = ini + int(np.searchsorted(ts_seg, desde, side="right"))
            bloque = X[ini_v: ini + end + 1]
            if len(bloque) < MIN_PASOS:
                continue
            if permutar and len(bloque) > 1:
                bloque = bloque[rng.permutation(len(bloque))]
            bloques.append(bloque)
            ventana_evento.append(int(seg_evento[s]))
            longitudes.append(len(bloque))
            maxlen = max(maxlen, len(bloque))
    tensor = np.zeros((len(bloques), max(maxlen, 1), X.shape[1]), dtype=np.float32)
    for i, b in enumerate(bloques):
        tensor[i, : len(b)] = b
    return (tensor, np.array(ventana_evento, dtype=np.int32),
            np.array(longitudes, dtype=np.int64))


def _ajustar_norm(tensor_v, ventana_evento, train_idx):
    filas = np.flatnonzero(np.isin(ventana_evento, list(train_idx)))
    bloque = tensor_v[filas][:, :, CONTINUOS].reshape(-1, len(CONTINUOS))
    mediana = np.median(bloque, axis=0)
    escala = np.std(bloque, axis=0)
    escala = np.where(escala > 1e-6, escala, 1.0)
    return mediana, escala


def _aplicar_norm(tensor_v, mediana, escala):
    salida = tensor_v.copy()
    salida[:, :, CONTINUOS] = (salida[:, :, CONTINUOS] - mediana) / escala
    return salida


def _scores_evento(modelo, tensor_v, ventana_evento, longitudes, eventos):
    modelo.eval()
    logits_por_evento = {}
    with torch.no_grad():
        for inicio in range(0, len(tensor_v), 256):
            lote = torch.from_numpy(tensor_v[inicio: inicio + 256])
            logits = modelo(lote, torch.from_numpy(
                longitudes[inicio: inicio + 256])).numpy()
            for j, logit in enumerate(logits):
                ev = int(ventana_evento[inicio + j])
                if ev not in logits_por_evento or logit > logits_por_evento[ev]:
                    logits_por_evento[ev] = float(logit)
    return {eventos[ev]: float(1.0 / (1.0 + np.exp(-logit)))
            for ev, logit in logits_por_evento.items()}


def _entrenar(tensor_v, ventana_evento, longitudes, ids_train, ids_val, y, eventos,
              semilla, max_epocas=MAX_EPOCHS, epocas_fijas=None):
    nombre_a_idx = {e: i for i, e in enumerate(eventos)}
    idx_por_evento = defaultdict(list)
    for w, ev in enumerate(ventana_evento):
        idx_por_evento[int(ev)].append(w)
    train_eventos = [nombre_a_idx[e] for e in ids_train if idx_por_evento.get(nombre_a_idx[e])]
    val_eventos = [nombre_a_idx[e] for e in ids_val if idx_por_evento.get(nombre_a_idx[e])]
    mediana, escala = _ajustar_norm(tensor_v, ventana_evento, train_eventos)
    tensor_n = _aplicar_norm(tensor_v, mediana, escala)
    y_por_idx = {i: int(y[eventos[i]]) for i in range(len(eventos))}
    n_pos = sum(y_por_idx[i] for i in train_eventos)
    n_neg = len(train_eventos) - n_pos
    pos_weight = torch.tensor(float(n_neg / max(n_pos, 1)))
    torch.manual_seed(semilla)
    modelo = RedGRU(tensor_v.shape[2])
    optimizador = torch.optim.Adam(modelo.parameters(), lr=1e-3, weight_decay=1e-4)
    rng = np.random.default_rng(semilla)
    mejor = {"auprc": -1.0, "epoca": 0, "estado": None}
    sin_mejora = 0
    objetivo = epocas_fijas if epocas_fijas is not None else max_epocas
    for epoca in range(1, objetivo + 1):
        modelo.train()
        orden = rng.permutation(train_eventos)
        for inicio in range(0, len(orden), BATCH_EVENTOS):
            lote_eventos = orden[inicio: inicio + BATCH_EVENTOS]
            filas = np.concatenate([idx_por_evento[int(ev)] for ev in lote_eventos])
            x = torch.from_numpy(tensor_n[filas])
            logits_sub = modelo(x, torch.from_numpy(longitudes[filas]))
            logits_evento, cursor = [], 0
            for ev in lote_eventos:
                k = len(idx_por_evento[int(ev)])
                logits_evento.append(logits_sub[cursor: cursor + k].max())
                cursor += k
            logits_evento = torch.stack(logits_evento)
            objetivo_y = torch.tensor([float(y_por_idx[int(ev)]) for ev in lote_eventos])
            pesos = torch.where(objetivo_y > 0.5, pos_weight, torch.tensor(1.0))
            perdida = torch.nn.functional.binary_cross_entropy_with_logits(
                logits_evento, objetivo_y, pos_weight=pesos)
            optimizador.zero_grad()
            perdida.backward()
            optimizador.step()
        if epocas_fijas is not None:
            continue
        if val_eventos:
            idx_val = np.concatenate([idx_por_evento[i] for i in val_eventos])
            scores_val = _scores_evento(modelo, tensor_n[idx_val], ventana_evento[idx_val],
                                        longitudes[idx_val], eventos)
            ids_val_n = sorted(scores_val)
            if len(ids_val_n) >= 2 and len({y_por_idx[nombre_a_idx[e]] for e in ids_val_n}) == 2:
                auprc = average_precision_score(
                    [y_por_idx[nombre_a_idx[e]] for e in ids_val_n],
                    [scores_val[e] for e in ids_val_n])
            else:
                auprc = 0.0
        else:
            auprc = 0.0
        if auprc > mejor["auprc"] + 1e-6:
            mejor = {"auprc": float(auprc), "epoca": epoca,
                     "estado": {k: v.clone() for k, v in modelo.state_dict().items()}}
            sin_mejora = 0
        else:
            sin_mejora += 1
            if sin_mejora >= PATIENCE:
                break
    if epocas_fijas is None and mejor["estado"] is not None:
        modelo.load_state_dict(mejor["estado"])
    return modelo, mejor, (mediana, escala)


def _evaluar_nivel(tensor_v, ventana_evento, longitudes, grupo_map, outer_map, y, eventos, semilla):
    scores_outer = {e: None for e in eventos}
    n_folds = max(outer_map.values()) + 1
    registro = []
    for fold in range(n_folds):
        test_ids = [e for e in eventos if outer_map[e] == fold]
        train_ids = [e for e in eventos if outer_map[e] != fold]
        gkf = GroupKFold(n_splits=INNER_K)
        y_train_arr = np.array([y[e] for e in train_ids])
        g_train = [grupo_map[e] for e in train_ids]
        inner_scores, epocas_inner = {}, []
        for tr_idx, val_idx in gkf.split(np.zeros(len(train_ids)), y_train_arr, g_train):
            inner_tr = [train_ids[i] for i in tr_idx]
            inner_val = [train_ids[i] for i in val_idx]
            modelo_in, mejor_in, (med_i, esc_i) = _entrenar(
                tensor_v, ventana_evento, longitudes, inner_tr, inner_val, y, eventos, semilla)
            epocas_inner.append(max(mejor_in["epoca"], 1))
            tensor_val = _aplicar_norm(tensor_v, med_i, esc_i)
            idx_val = np.concatenate([np.flatnonzero(ventana_evento == eventos.index(e))
                                      for e in inner_val])
            inner_scores.update(_scores_evento(
                modelo_in, tensor_val[idx_val], ventana_evento[idx_val], longitudes[idx_val], eventos))
        epocas_refit = int(np.median(epocas_inner)) if epocas_inner else 3
        modelo_refit, _m, (med_r, esc_r) = _entrenar(
            tensor_v, ventana_evento, longitudes, train_ids, [], y, eventos, semilla,
            epocas_fijas=max(epocas_refit, 1))
        tensor_test = _aplicar_norm(tensor_v, med_r, esc_r)
        idx_test = np.concatenate([np.flatnonzero(ventana_evento == eventos.index(e))
                                   for e in test_ids])
        scores_outer.update(_scores_evento(
            modelo_refit, tensor_test[idx_test], ventana_evento[idx_test], longitudes[idx_test], eventos))
        reg = {"fold": fold, "epocas_inner": epocas_inner, "n_inner_scores": len(inner_scores)}
        y_inner = {e: y[e] for e in inner_scores}
        n_neg_inner = sum(1 for e in inner_scores if y[e] == 0)
        for nombre_umbral, n_fp in (("fp47", 47), ("fp39", 39)):
            tasa = n_fp / 259.0
            umb = mil_s43._umbral_tasa_fp(inner_scores, y_inner, tasa, "presupuesto")
            reg[f"umbral_{nombre_umbral}"] = umb["umbral"]
        registro.append(reg)
    puntuados = [e for e in eventos if scores_outer.get(e) is not None]
    auprc = float(average_precision_score([y[e] for e in puntuados],
                                          [scores_outer[e] for e in puntuados])) \
        if len({y[e] for e in puntuados}) == 2 else None
    # TP/FP externos usando el umbral inner de cada fold (presupuesto fp47/fp39).
    conteos = {}
    for nombre_umbral in ("fp47", "fp39"):
        tp = fp = 0
        for reg in registro:
            umb = reg[f"umbral_{nombre_umbral}"]
            for e in eventos:
                if outer_map[e] == reg["fold"] and scores_outer.get(e) is not None \
                        and scores_outer[e] >= umb:
                    if y[e] == 1:
                        tp += 1
                    else:
                        fp += 1
        conteos[nombre_umbral] = {"TP": tp, "FP": fp}
    return {"auprc_outer": auprc, "scores_outer": scores_outer,
            "n_puntuados": len(puntuados), "n_abstenciones": len(eventos) - len(puntuados),
            "folds": registro, "conteos_umbral_inner": conteos}


def cargar_folds():
    g1, g2, grupo1, grupo2, y = {}, {}, {}, {}, {}
    with (HERE / "folds_h6.csv").open(encoding="utf-8") as fh:
        for fila in csv.DictReader(fh):
            e = fila["event_id"]
            g1[e] = int(fila["fold_g1"]); g2[e] = int(fila["fold_g2"])
            grupo1[e] = fila["group_g1"]; grupo2[e] = fila["group_g2"]
            y[e] = 1 if fila["label"] == "fall" else 0
    return g1, g2, grupo1, grupo2, y


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--semillas", default="0")
    parser.add_argument("--frecuencias", default="8,max")
    args = parser.parse_args()
    semillas = [int(s) for s in args.semillas.split(",") if s.strip()]
    frecuencias = [f for f in args.frecuencias.split(",") if f.strip()]
    fold_g1, fold_g2, grupo_g1, grupo_g2, y = cargar_folds()

    payload = {"metadata": {"experimento": "H6.7 GRU 8 vs max, ventanas 4s/stride1s",
                            "hidden": HIDDEN, "max_epocas": MAX_EPOCHS, "paciencia": PATIENCE,
                            "inner_k": INNER_K, "ventana_s": VENTANA_S, "stride_s": STRIDE_S,
                            "folds": "experiments/h6_alta_frecuencia/folds_h6.csv"}, "runs": {}}
    if PAYLOAD.is_file():
        payload["runs"] = json.loads(PAYLOAD.read_text(encoding="utf-8")).get("runs", {})

    for freq in frecuencias:
        ruta = HERE / "salidas" / f"secuencias_h6_{freq}.npz"
        datos = dict(np.load(ruta, allow_pickle=True))
        eventos = [str(e) for e in datos["eventos"]]
        assert all(e in y for e in eventos)
        for nombre_var, permutar, semilla_perm in (("orden", False, 0), ("sin_orden", True, 777)):
            tensor_v, ventana_evento, longitudes = ventanas_tiempo(datos, permutar, semilla_perm)
            print(f"f={freq} {nombre_var}: ventanas={len(tensor_v)} shape={tensor_v.shape}", flush=True)
            for nivel in ("g1", "g2"):
                outer_map = fold_g1 if nivel == "g1" else fold_g2
                grupo_map = grupo_g1 if nivel == "g1" else grupo_g2
                for semilla in semillas:
                    clave = f"f{freq}|{nombre_var}|s{semilla}|{nivel}"
                    if clave in payload["runs"]:
                        print(f"  {clave}: ya existe, se conserva", flush=True)
                        continue
                    t0 = time.perf_counter()
                    res = _evaluar_nivel(tensor_v, ventana_evento, longitudes, grupo_map,
                                         outer_map, y, eventos, semilla)
                    res["tiempo_s"] = round(time.perf_counter() - t0, 1)
                    payload["runs"][clave] = res
                    SALIDAS.mkdir(parents=True, exist_ok=True)
                    PAYLOAD.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
                    print(f"  {clave}: AUPRC={res['auprc_outer']} conteos={res['conteos_umbral_inner']} "
                          f"t={res['tiempo_s']}s", flush=True)
    print("OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
