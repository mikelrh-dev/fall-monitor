import sys
sys.path.insert(0, "tests")
sys.path.insert(0, "src")
from test_motor_simple import DT, de_pie, settings, tumbado
from entrega_v2.reglas.motor_simple import SimpleRuleEngine

engine = SimpleRuleEngine(settings=settings())
seq = [de_pie()] * 10 + [tumbado(140)] * 25
for i, det in enumerate(seq):
    upd = engine.update([det], event_ns=i * DT, session_id="clip")
    desc = []
    for tr in upd.tracks:
        desc.append(f"T{tr.track_id} raw={tr.raw_posture.posture.value if tr.raw_posture else None} "
                    f"est={tr.stabilized_posture.posture.value} {tr.fall.status.value} "
                    f"ev={tr.fall.event is not None} razon={tr.fall.reason} hits={tr.hits}")
    ctx = engine._contexts.get(1)
    extra = ""
    if ctx is not None:
        extra = f" estado={ctx.state} up={ctx.upright_ref} lying={ctx.lying_ref} desde={ctx.lying_since_ns}"
    print(i, round(i * DT / 1e9, 2), " | ".join(desc) or "(sin tracks)", extra)
