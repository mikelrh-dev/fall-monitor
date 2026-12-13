import json
from pathlib import Path

j = json.loads(Path("experiments/h6_alta_frecuencia/salidas/medicion_flexion_h6.json").read_text(encoding="utf-8"))
print("claves:", list(j))
print("office23 muestras:", len(j["office23_muestras"]))
for m in j["office23_muestras"][-6:]:
    print(m)
print("office23 en eventos flexion:", j["eventos_con_lying_flexionado"].get("le2i__Office_video_23", 0))
