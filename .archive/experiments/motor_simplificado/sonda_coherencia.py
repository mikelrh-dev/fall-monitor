import sys
sys.path.insert(0, "tests")
sys.path.insert(0, "src")
from test_motor_simple import DT, desconocida, de_pie, settings, tumbado
from entrega_v2.reglas.motor_simple import SimpleRuleEngine

engine = SimpleRuleEngine(settings=settings())
secuencia = [de_pie()] * 10 + [tumbado(140)] * 2 + [desconocida()] * 10 + [tumbado(140)] * 3
for i, det in enumerate(secuencia):
    upd = engine.update([det], event_ns=i * DT, session_id="clip")
    ctx = engine._contexts.get(1)
    desc = []
    for tr in upd.tracks:
        desc.append(f"{tr.fall.status.value} raw={tr.raw_posture.posture.value if tr.raw_posture else None} "
                    f"est={tr.stabilized_posture.posture.value} ev={tr.fall.event is not None}")
    estado = ctx.state if ctx else "-"
    accum = ctx.lying_accum_ns if ctx else "-"
    print(i, round(i * DT / 1e9, 2), " | ".join(desc) or "(sin tracks)", f"motor={estado} accum={accum}")
