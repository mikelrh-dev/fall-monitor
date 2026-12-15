# Genera presentacion/index.html (20 slides, HTML autocontenido con assets locales).
# Ejecutar desde la raíz del repo:  python presentacion/generar_presentacion.py
# Fuentes: memoria/Fall-Monitor-memoria-storytelling-ampliada.pdf (estructura y cifras),
# capturas y GIF del visor en docs/entrega_academica/, gráficos en memoria/assets-storytelling/.
import html
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "presentacion"
ASSETS = OUT / "assets"
ASSETS.mkdir(parents=True, exist_ok=True)

COPIAS = {
    "visor_caida_fall03.gif": ROOT / "docs/entrega_academica/capturas/visor_caida_fall03.gif",
    "captura_fall05.png": ROOT / "docs/entrega_academica/capturas/manifest_caida_gmdcsa3_fall05_1280.png",
    "captura_adl01.png": ROOT / "docs/entrega_academica/capturas/manifest_adl_gmdcsa1_adl01_1280.png",
    "captura_fall07.png": ROOT / "docs/entrega_academica/capturas/manifest_caso_fall07_inicio_1280.png",
    "chart_mejora.png": ROOT / "memoria/assets-storytelling/mejora.png",
    "chart_cadencia.png": ROOT / "memoria/assets-storytelling/cadencia.png",
    "entrenamiento_results.gif": ROOT / "docs/readme-assets/entrenamiento_results.gif",
}
for nombre, origen in COPIAS.items():
    if not origen.exists():
        raise SystemExit(f"falta el asset {origen}")
    shutil.copy2(origen, ASSETS / nombre)

CSS_BASE = """
html,body{width:100%;height:100%;margin:0;overflow:hidden;background:var(--stage-bg,#000)}
.deck-viewport{position:fixed;inset:0;overflow:hidden;background:var(--stage-bg,#000)}
.deck-stage{position:absolute;left:0;top:0;width:1920px;height:1080px;overflow:hidden;transform-origin:0 0;background:var(--slide-bg,#fff)}
.slide{position:absolute;inset:0;width:1920px;height:1080px;overflow:hidden;display:block;visibility:hidden;opacity:0;pointer-events:none;background:var(--slide-bg,#fff)}
.slide.active,.slide.visible{visibility:visible;opacity:1;pointer-events:auto;z-index:1}
img,video,canvas,svg{max-width:100%;max-height:100%}
.deck-controls{position:fixed;left:50%;bottom:22px;transform:translateX(-50%);z-index:1000}
@media print{html,body{width:1920px;height:auto;overflow:visible;background:#fff}.deck-viewport{position:static;overflow:visible;background:#fff}.deck-stage{position:static;width:auto;height:auto;transform:none!important;background:none}.slide{position:relative;display:block!important;visibility:visible!important;opacity:1!important;pointer-events:auto!important;width:1920px;height:1080px;break-after:page;page-break-after:always}.slide:last-child{break-after:auto;page-break-after:auto}.deck-controls{display:none!important}}
@media (prefers-reduced-motion: reduce){*,*::before,*::after{animation-duration:0.01ms!important;transition-duration:0.2s!important}}
"""

CSS = """
:root{
  --stage-bg:#0e1626; --slide-bg:#f7f5f0; --navy:#1b2a4a; --navy2:#24365e;
  --teal:#1f8a70; --teal-dark:#14614e; --ink:#22304d; --muted:#5d6a82;
  --paper:#f7f5f0; --card:#ffffff; --line:#d8d2c4; --amber:#b07814; --red:#c0392b;
}
*{box-sizing:border-box}
body{font-family:"Archivo",system-ui,sans-serif;color:var(--ink)}
h1,h2{font-family:"Fraunces",Georgia,serif;color:var(--navy);line-height:1.06;margin:0}
h1{font-size:92px;font-weight:600}
h2{font-size:62px;font-weight:600;letter-spacing:-0.01em}
.pad{position:absolute;inset:0;padding:78px 96px 64px;display:flex;flex-direction:column}
.kicker{font-family:"IBM Plex Mono",monospace;font-size:21px;letter-spacing:.22em;color:var(--teal-dark);text-transform:uppercase;margin-bottom:20px}
.lead{font-size:31px;line-height:1.42;color:var(--ink);margin:26px 0 0;max-width:1500px}
.small{font-size:21px;color:var(--muted);line-height:1.45}
.tiny{font-size:18px;color:var(--muted);line-height:1.45}
ul.dots{list-style:none;padding:0;margin:30px 0 0;max-width:820px}
ul.dots li{font-size:27px;line-height:1.38;margin:0 0 20px;padding-left:34px;position:relative}
ul.dots li::before{content:"";position:absolute;left:0;top:14px;width:14px;height:14px;border-radius:50%;background:var(--teal)}
ul.dots li b{color:var(--navy)}
.cols{display:grid;grid-template-columns:1.02fr .98fr;gap:72px;align-items:center;flex:1;min-height:0}
.cols.wide{grid-template-columns:1.15fr .85fr}
.media img,.media video{width:100%;border-radius:18px;box-shadow:0 18px 50px rgba(27,42,74,.22);display:block}
.caption{font-size:20px;color:var(--muted);margin-top:16px;line-height:1.4}
.caption b{color:var(--navy)}
.flow{display:flex;gap:18px;align-items:stretch;margin-top:54px}
.flow .box{flex:1;background:var(--card);border:2px solid var(--line);border-radius:16px;padding:28px 22px;text-align:center}
.flow .box .t{font-family:"Fraunces",serif;font-size:27px;color:var(--navy);line-height:1.15}
.flow .box .s{font-size:20px;color:var(--muted);margin-top:10px;line-height:1.35}
.flow .arr{align-self:center;font-size:38px;color:var(--teal);font-weight:700}
.grid3{display:grid;grid-template-columns:1fr 1fr 1fr;gap:28px;margin-top:44px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:28px;margin-top:44px}
.card{background:var(--card);border:2px solid var(--line);border-radius:18px;padding:34px 32px}
.card h3{font-family:"Fraunces",serif;font-size:31px;color:var(--navy);margin:0 0 14px;line-height:1.15}
.card p{font-size:23px;line-height:1.42;color:var(--ink);margin:0}
.card p+p{margin-top:14px}
.card .big{font-family:"IBM Plex Mono",monospace;font-size:44px;color:var(--teal-dark);display:block;margin-bottom:8px}
.stats{display:grid;grid-template-columns:1fr 1fr 1fr;gap:28px;margin-top:48px}
.stat{background:var(--navy);color:#fff;border-radius:18px;padding:36px 32px}
.stat .n{font-family:"Fraunces",serif;font-size:66px;line-height:1;color:#fff}
.stat .l{font-size:22px;color:#c7d2e4;margin-top:12px;line-height:1.35}
table{border-collapse:collapse;width:100%;font-size:25px;margin-top:36px;background:var(--card)}
th,td{border:2px solid var(--line);padding:16px 20px;text-align:left;line-height:1.3}
th{background:var(--navy);color:#fff;font-family:"IBM Plex Mono",monospace;font-size:22px;letter-spacing:.04em}
td b{color:var(--navy)}
.callout{margin-top:36px;border-left:8px solid var(--teal);background:#e8f2ec;border-radius:0 16px 16px 0;padding:26px 32px;font-size:26px;line-height:1.4;color:var(--ink)}
.callout.warn{border-color:var(--amber);background:#f7ecd4}
.foot{position:absolute;left:96px;right:96px;bottom:30px;display:flex;justify-content:space-between;font-family:"IBM Plex Mono",monospace;font-size:17px;color:#8a93a8;letter-spacing:.08em}
.cover{background:radial-gradient(1100px 700px at 85% 30%, #2a4a7d 0%, var(--navy) 55%, #131f38 100%);color:#fff}
.cover h1{color:#fff;font-size:118px}
.cover .lead{color:#d7e0ef}
.cover .kicker{color:#7fd1b8}
.cover .cols{align-items:center}
.chips{display:flex;gap:14px;flex-wrap:wrap;margin-top:34px}
.chip{font-family:"IBM Plex Mono",monospace;font-size:20px;border:2px solid var(--line);border-radius:999px;padding:10px 20px;background:var(--card);color:var(--navy)}
.chip.bad{border-color:var(--red);color:var(--red);background:#fbeae8}
.chip.good{border-color:var(--teal);color:var(--teal-dark);background:#e8f2ec}
.timeline{display:flex;align-items:center;gap:14px;margin-top:44px}
.timeline .st{flex:1;border-radius:16px;padding:26px 18px;text-align:center;font-family:"Fraunces",serif;font-size:28px;color:#fff;background:var(--navy2)}
.timeline .st.mid{background:var(--amber)}
.timeline .st.hit{background:var(--red)}
.mini{font-size:22px;color:var(--muted);text-align:center;margin-top:12px;line-height:1.35}
.twoimg{display:grid;grid-template-columns:1fr 1fr;gap:26px}
.twoimg figure{margin:0}
.twoimg img{width:100%;border-radius:16px;box-shadow:0 14px 40px rgba(27,42,74,.18)}
figcaption{font-size:20px;color:var(--muted);margin-top:12px;line-height:1.4}
figcaption b{color:var(--navy)}
.reveal{opacity:0;transform:translateY(26px);transition:opacity .6s ease,transform .6s ease}
.slide.active .reveal{opacity:1;transform:none}
.slide.active .reveal:nth-child(2){transition-delay:.08s}
.deck-controls{display:flex;align-items:center;gap:18px;background:rgba(14,22,38,.82);border-radius:999px;padding:10px 22px;color:#fff;font-family:"IBM Plex Mono",monospace;font-size:16px}
.deck-controls button{background:none;border:0;color:#fff;font-size:22px;cursor:pointer;padding:2px 8px}
src,href{font-family:inherit}
"""

JS = """
const stage=document.querySelector('.deck-stage');
function fit(){const s=Math.min(innerWidth/1920,innerHeight/1080);stage.style.transform=`translate(${(innerWidth-1920*s)/2}px,${(innerHeight-1080*s)/2}px) scale(${s})`;}
addEventListener('resize',fit);fit();
const slides=[...document.querySelectorAll('.slide')];
const counter=document.getElementById('counter');
const bar=document.getElementById('bar');
function show(n){
  n=Math.max(0,Math.min(slides.length-1,n));
  slides.forEach((s,i)=>s.classList.toggle('active',i===n));
  counter.textContent=(n+1)+' / '+slides.length;
  bar.style.width=((n+1)/slides.length*100)+'%';
  history.replaceState(null,'','#'+(n+1));
  return n;
}
let cur=show(parseInt(location.hash.slice(1))-1||0);
addEventListener('hashchange',()=>{cur=show(parseInt(location.hash.slice(1))-1||0);});
addEventListener('keydown',e=>{
  if(['ArrowRight','PageDown',' '].includes(e.key))cur=show(cur+1);
  if(['ArrowLeft','PageUp'].includes(e.key))cur=show(cur-1);
  if(e.key==='Home')cur=show(0);
  if(e.key==='End')cur=show(slides.length-1);
});
document.getElementById('prev').onclick=()=>cur=show(cur-1);
document.getElementById('next').onclick=()=>cur=show(cur+1);
document.querySelector('.deck-viewport').addEventListener('click',e=>{if(e.clientX>innerWidth*0.7)cur=show(cur+1);else if(e.clientX<innerWidth*0.3)cur=show(cur-1);});
"""

def esc(s):
    return html.escape(s, quote=False)

def pie(n, total=20):
    return f'<div class="foot"><span>FALL MONITOR · DEFENSA</span><span>{n:02d} / {total}</span></div>'

def cabecera(kicker, titulo, lead=None):
    h = f'<div class="kicker">{esc(kicker)}</div><h2>{titulo}</h2>'
    if lead:
        h += f'<p class="lead">{lead}</p>'
    return h

def lista(items):
    return '<ul class="dots">' + "".join(
        f'<li class="reveal">{it}</li>' for it in items) + "</ul>"

def media(src, caption=None):
    h = f'<div class="media reveal"><img src="{src}" alt="">'
    if caption:
        h += f'<p class="caption">{caption}</p>'
    return h + "</div>"

SLIDES = []

def slide(inner, clase=""):
    SLIDES.append(f'<section class="slide {clase}">{inner}</section>')

# 1 Portada
slide(f"""
<div class="pad cover" style="position:absolute;inset:0">
 <div class="cols">
  <div>
   <div class="kicker">Fall Monitor · Defensa</div>
   <h1>De ver a<br>comprender</h1>
   <p class="lead">Cómo construí un detector de caídas que interpreta el movimiento, no solo una imagen.</p>
   <p class="small" style="color:#9fb2cf;margin-top:34px">Una caída confirmada y una persona descansando pueden parecerse en la última imagen. La diferencia está en la historia que la precede.</p>
  </div>
  <div class="media"><img src="assets/visor_caida_fall03.gif" alt="Visor real reproduciendo una caída"></div>
 </div>
 {pie(1)}
</div>""", "dark")

# 2 El reto
slide(f"""
<div class="pad">
 {cabecera("01 · El reto", "Una caída no cabe en una foto", "Una persona tumbada en una esterilla puede haberse caído, estar haciendo ejercicio o estar descansando. La última imagen es la misma en los tres casos.")}
 <div class="cols" style="margin-top:30px">
  <div>{lista([
    "Estar <b>tumbado</b> es un estado. <b>Caerse</b> es una transición.",
    "Un detector que mira solo la última imagen no tiene información para distinguirlos.",
    "Por eso separé dos trabajos: ver el cuerpo con una red neuronal e interpretar su recorrido con reglas temporales.",
    "Y el sistema puede abstenerse: avisar de permanencia en horizontal sin afirmar que hubo una caída.",
  ])}</div>
  <div class="twoimg">
   <figure><img src="assets/captura_fall05.png" alt=""><figcaption><b>Caída.</b> El cuerpo llega al suelo desde de pie.</figcaption></figure>
   <figure><img src="assets/captura_adl01.png" alt=""><figcaption><b>Descanso.</b> Tumbado en una cama, sin transición de caída.</figcaption></figure>
  </div>
 </div>
 {pie(2)}
</div>""")

# 3 Mapa del sistema
slide(f"""
<div class="pad">
 {cabecera("01 · El reto", "El mapa del sistema", "Cada pieza responde a una pregunta distinta. YOLO describe el cuerpo; quien decide la caída es el motor temporal.")}
 <div class="flow">
  <div class="box reveal"><div class="t">Entrada</div><div class="s">Vídeo o webcam<br>imagen + tiempo</div></div><div class="arr">→</div>
  <div class="box reveal"><div class="t">YOLO Pose</div><div class="s">caja + 17 puntos<br>por persona</div></div><div class="arr">→</div>
  <div class="box reveal"><div class="t">Geometría</div><div class="s">postura cruda<br>por observación</div></div><div class="arr">→</div>
  <div class="box reveal"><div class="t">Seguimiento</div><div class="s">identidad, historial<br>y estabilización</div></div><div class="arr">→</div>
  <div class="box reveal"><div class="t">Motor de caída</div><div class="s">busca el movimiento<br>y confirma el evento</div></div>
 </div>
 <div class="callout reveal">La <b>permanencia</b> corre por otro carril: acredita cuánto tiempo lleva cada persona en horizontal. Un aviso no demuestra el otro.</div>
 {pie(3)}
</div>""")

# 4 Datos
slide(f"""
<div class="pad">
 {cabecera("02 · Los datos", "Antes de entrenar, separar bien", "El manifiesto reúne ocho fuentes con caídas y actividades cotidianas. La separación se hizo por evento completo, para que dos cámaras del mismo suceso no crucen de partición.")}
 <div class="stats">
  <div class="stat reveal"><div class="n">2.463</div><div class="l">eventos en el manifiesto completo</div></div>
  <div class="stat reveal"><div class="n">670</div><div class="l">eventos en el replay con caché (652 binarios)</div></div>
  <div class="stat reveal"><div class="n">8</div><div class="l">fuentes: FallVision, MCFD, Le2i, GMDCSA24, URFall, EDF…</div></div>
 </div>
 <div class="callout warn reveal">Esa separación por evento se combina, según el dataset, con separación por sujeto (GMDCSA24, EDF), por sala (Le2i) o por fold (URFall), y en MCFD el chute entero nunca se reparte. <b>Train y val sirven para desarrollar; test, holdout y test_real quedan reservados</b> y no se usaron para ajustar nada. El replay es sobre train: mide comportamiento en datos conocidos, no generalización. Excepción declarada: URFall comparte grupos entre train y val porque solo tiene dos escenarios.</div>
 <div class="flow" style="margin-top:40px">
  <div class="box reveal"><div class="t">Cam 1</div><div class="s">misma caída, mismo segundo</div></div><div class="arr">+</div>
  <div class="box reveal"><div class="t">Cam 2</div><div class="s">otro ángulo del mismo suceso</div></div><div class="arr">→</div>
  <div class="box reveal"><div class="t">Un solo split</div><div class="s">train o val, nunca los dos</div></div>
 </div>
 {pie(4)}
</div>""")

# 5 Profesor -> alumno
slide(f"""
<div class="pad">
 {cabecera("02 · Los datos", "Un profesor grande, un alumno pequeño", "Especialicé un modelo ligero sin anotar a mano todas las articulaciones.")}
 <div class="flow">
  <div class="box reveal"><div class="t">Vídeos</div><div class="s">frames de train</div></div><div class="arr">→</div>
  <div class="box reveal"><div class="t">Profesor L</div><div class="s">YOLO26l-pose genera<br>etiquetas (caja + 17 puntos)</div></div><div class="arr">→</div>
  <div class="box reveal"><div class="t">Alumno N</div><div class="s">YOLO26n-pose se ajusta<br>contra esas etiquetas</div></div><div class="arr">→</div>
  <div class="box reveal"><div class="t">best.pt</div><div class="s">el peso que corre<br>en directo</div></div>
 </div>
 {lista([
   "El profesor no se ejecuta en producción: en directo corre el alumno.",
   "Seamos precisos: la pérdida oficial de destilación quedó apagada. Lo que transfirió conocimiento fueron las etiquetas, así que el resultado es ajuste a pseudoetiquetas y al dominio, no validación contra anotación humana.",
 ])}
 {pie(5)}
</div>""")

# 6 Entrenamiento
slide(f"""
<div class="pad">
 {cabecera("02 · Aprender a ver", "Entrenar también fue experimentar", "La primera corrida perdió calidad de pose en sus tres primeras épocas. La reinicié desde el preentrenado con otra receta (lr0=0,001, MuSGD, warmup de sesgo a 0) en vez de insistir.")}
 <div class="cols wide" style="margin-top:26px">
  <div>
   <div class="stat reveal" style="margin-bottom:20px"><div class="n">27<span style="font-size:34px"> / 35</span></div><div class="l">mejor época y parada anticipada (40 previstas, paciencia 8)</div></div>
   <div class="stat reveal" style="margin-bottom:20px"><div class="n">0,7762</div><div class="l">mAP50-95 de pose máximo registrado, en la época 27</div></div>
   <div class="stat reveal"><div class="n">1280</div><div class="l">tamaño de entrada, con la proporción conservada</div></div>
  </div>
  <div class="media reveal"><img src="assets/entrenamiento_results.gif" alt="Animación por bloques del results.png de la corrida: primero la imagen completa, luego las pérdidas y al final las métricas ampliadas"><p class="caption">La corrida completa, por bloques: primero la imagen entera, después las pérdidas (train y val) y al final precisión/recall y mAP ampliados.</p></div>
 </div>
 <div class="callout reveal">En Windows subí los workers y el entrenamiento se quedaba sin memoria. Batch 5 y workers 0 lo hicieron viable. Y se guardó <b>best.pt</b>, el checkpoint elegido por validación, no necesariamente el último.</div>
 {pie(6)}
</div>""")

# 7 ¿Sirvió entrenar? pose
slide(f"""
<div class="pad">
 {cabecera("02 · Aprender a ver", "¿Sirvió de algo entrenar?", "La misma validación de 6.789 imágenes, a 1280, para el Nano original y para el especializado. Esto mide pose, todavía no caídas.")}
 <div class="cols wide" style="margin-top:20px">
  <div class="media reveal"><img src="assets/chart_mejora.png" alt="Comparativa de métricas de pose base frente a especializado"></div>
  <div>{lista([
    "mAP50-95: <b>55,28 % → 77,63 %</b> (+22,35 puntos).",
    "Recall de pose: del 70,8 % al 90,5 %.",
    "La mejora es contra pseudoetiquetas del profesor. No prueba el mismo salto contra puntos anotados por personas.",
  ])}
  <p class="tiny" style="margin-top:10px">mAP resume la calidad de detección de puntos a distintos umbrales de similitud; el rango 50–95 es el exigente.</p></div>
 </div>
 {pie(7)}
</div>""")

# 8 Detector fase 5
slide(f"""
<div class="pad">
 {cabecera("02 · Aprender a ver", "¿Y al detectar caídas?", "Otro experimento: cambiar solo los pesos y mantener el motor congelado, sobre los 670 eventos de train a 8 FPS con inferencia a 1280.")}
 <table class="reveal">
  <tr><th>Modelo</th><th>TP</th><th>FP</th><th>FN</th><th>F1</th></tr>
  <tr><td>Original</td><td>305</td><td>78</td><td>88</td><td>78,6 %</td></tr>
  <tr><td>Provisional</td><td><b>352</b></td><td>60</td><td><b>41</b></td><td><b>87,5 %</b></td></tr>
  <tr><td>Definitivo (canónico)</td><td>341</td><td><b>58</b></td><td>52</td><td>86,1 %</td></tr>
 </table>
 <div class="callout warn reveal">El provisional encontró más caídas que el definitivo. Lo cuento tal cual: el definitivo quedó como canónico porque es el checkpoint de la corrida declarada a 1280, y este ensayo es a 8 FPS con un motor anterior. No mezclo su F1 con el perfil activo a 15 FPS.</div>
 {pie(8)}
</div>""")

# 9 Una vuelta del motor
slide(f"""
<div class="pad">
 {cabecera("03 · Interpretar / 1", "Ahora toca entender el movimiento", "El motor recibe detecciones y tiempo, nunca imágenes. Por eso el mismo código corre sobre vídeo, webcam o caché.")}
 <div class="flow">
  <div class="box reveal"><div class="t">Agrupar</div><div class="s">quita duplicadas plausibles</div></div><div class="arr">→</div>
  <div class="box reveal"><div class="t">Asociar</div><div class="s">da una pista a cada persona</div></div><div class="arr">→</div>
  <div class="box reveal"><div class="t">Filtrar</div><div class="s">admite o sospecha de objetos</div></div><div class="arr">→</div>
  <div class="box reveal"><div class="t">Geometría</div><div class="s">postura cruda y estable</div></div><div class="arr">→</div>
  <div class="box reveal"><div class="t">Decidir</div><div class="s">_step, veto y permanencia</div></div>
 </div>
 {lista([
   "Cada pista conserva su propio contexto: una persona puede estar en candidata mientras otra sigue de pie.",
   "Como el motor no ve imágenes, puedo repetir el mismo experimento desde la caché sin volver a ejecutar YOLO.",
 ])}
 {pie(9)}
</div>""")

# 10 Geometría
slide(f"""
<div class="pad">
 {cabecera("03 · Interpretar / 2", "Leer un cuerpo en dos dimensiones", "El clasificador no mira la ropa, la cama ni el fondo. Usa hombro, cadera, rodilla y tobillo, y solo cuando sus puntos son fiables.")}
 <div class="grid3" style="grid-template-columns:1fr 1fr 1fr 1fr">
  <div class="card reveal"><h3>De pie</h3><p>Tronco casi vertical y piernas extendidas (cadera y rodilla ≥150°).</p></div>
  <div class="card reveal"><h3>Sentado</h3><p>Tronco hasta 45° y flexión de cadera y rodilla (rodilla en 65–135°).</p></div>
  <div class="card reveal"><h3>Tumbado</h3><p>Tronco ≥25° desde la vertical y caja ancha (aspecto ≥0,8). Significa «compatible con tumbado», no contacto con el suelo.</p></div>
  <div class="card reveal"><h3>UNKNOWN</h3><p>Puntos insuficientes o lados que discrepan. El sistema se abstiene en vez de forzar una etiqueta.</p></div>
 </div>
 <div class="callout reveal">Cada lado del cuerpo se comprueba por separado y la puerta de tumbado va primero. Ojo con la trampa: todo es proyección 2D. Un cuerpo tumbado hacia la cámara se ve estrecho; por eso el aspecto de la caja complementa, pero no sustituye, a los ángulos.</div>
 {pie(10)}
</div>""")

# 11 Tracking y estabilización
slide(f"""
<div class="pad">
 {cabecera("03 · Interpretar / 3", "La historia pertenece a una persona", "Si una caída empieza con el ID 1 y termina con el ID 2, la referencia inicial se pierde. El seguimiento compara a cada persona consigo misma, no con cualquier caja.")}
 <div class="grid2">
  <div class="card reveal"><h3>Asociar detecciones</h3><p><b>IoU</b> entre cajas y <b>distancia entre centros</b> respecto a la altura de la persona. Es un algoritmo codicioso: un salto grande o una oclusión larga rompe la asociación, y ahí lo documentamos en vez de disimularlo.</p></div>
  <div class="card reveal"><h3>Dos versiones de la postura</h3><p>La <b>cruda</b> aporta evidencia nueva; la <b>estabilizada</b> exige sostener el cambio antes de promocionarlo. Un UNKNOWN breve conserva la estable sin crear evidencia nueva, y una sola lectura erguida no demuestra recuperación.</p></div>
 </div>
 <div class="callout reveal">Sin esta memoria, la interfaz oscilaría entre etiquetas en cada fotograma y el motor confirmaría caídas que nadie vio completas.</div>
 {pie(11)}
</div>""")

# 12 Fantasmas
slide(f"""
<div class="pad">
 {cabecera("03 · Interpretar / 4", "Cuando una caja no es una persona", "Aparecieron tres errores distintos y cada uno pidió una defensa distinta.")}
 <div class="cols" style="margin-top:16px">
  <div>{lista([
    "<b>Duplicadas:</b> dos cajas sobre el mismo cuerpo solo se agrupan si coinciden solapamiento y puntos. Se conserva la más confiable; no se fusionan historiales.",
    "<b>Fantasmas:</b> una silla originaba detecciones en Fall_07. El filtro combina edad, centro casi fijo y confianza media-baja, y es reversible: si la evidencia cambia, la pista vuelve.",
    "<b>Cambio de ID:</b> el contexto reciente se hereda al nuevo ID si hay proximidad, altura comparable y poco tiempo de ausencia (15 s documentados). Se puede equivocar en cruces; no es identidad real.",
  ])}</div>
  {media("assets/captura_fall07.png", "Fall_07: a la izquierda, la silla que antes se dibujaba como persona. Con el filtro queda sin caja ni esqueleto (captura del visor).")}
 </div>
 {pie(12)}
</div>""")

# 13 Activación y veto
slide(f"""
<div class="pad">
 {cabecera("03 · Interpretar / 5", "Tres maneras de abrir una candidatura", "Activar no es confirmar: es sospechar. Y la misma señal significa cosas distintas según la postura de partida.")}
 <div class="grid3">
  <div class="card reveal"><h3>Desde de pie</h3><p><span class="big">O</span>Descenso de cadera <b>o</b> velocidad de hombro. Basta una de las dos señales, contra referencias recientes normalizadas por el tamaño del cuerpo.</p></div>
  <div class="card reveal"><h3>Desde sentado</h3><p><span class="big">Y</span>Reclinarse baja el hombro sin bajar la cadera. Exigir ambas señales intenta no confundir tumbarse con rodar al suelo.</p></div>
  <div class="card reveal"><h3>Vía recumbente</h3><p>Si nunca hubo transición vertical válida, una lectura tumbada con descenso sobre referencias ya tumbadas también abre la candidatura.</p></div>
 </div>
 <div class="callout warn reveal">Las señales van normalizadas por el tamaño aparente del cuerpo: si la cadera baja 60 px sobre una referencia de 400 px, el descenso relativo es <b>0,15</b>; si el hombro baja 120 px en 0,5 s, su velocidad relativa es <b>0,60/s</b>. Esos son los umbrales de activación del perfil activo. Después hay una segunda puerta, el veto de 1 s, que retiene la emisión si la rodilla sigue flexionada como al sentarse.</div>
 {pie(13)}
</div>""")

# 14 Confirmación
slide(f"""
<div class="pad">
 {cabecera("03 · Interpretar / 6", "Confirmar es acreditar tiempo", "La confirmación necesita 125 ms de evidencia tumbada: intervalos respaldados por dos observaciones LYING consecutivas, con el reloj causal del vídeo.")}
 <div class="timeline">
  <div class="st reveal">0 ms<br><span style="font-family:Archivo;font-size:20px">LYING · candidata</span></div><div class="arr" style="font-size:34px;color:var(--teal)">→</div>
  <div class="st mid reveal">67 ms<br><span style="font-family:Archivo;font-size:20px">UNKNOWN · sin crédito</span></div><div class="arr" style="font-size:34px;color:var(--teal)">→</div>
  <div class="st reveal">134 ms<br><span style="font-family:Archivo;font-size:20px">LYING · reinicia</span></div><div class="arr" style="font-size:34px;color:var(--teal)">→</div>
  <div class="st reveal">201 ms<br><span style="font-family:Archivo;font-size:20px">LYING · 67 ms</span></div><div class="arr" style="font-size:34px;color:var(--teal)">→</div>
  <div class="st hit reveal">268 ms<br><span style="font-family:Archivo;font-size:20px">LYING · 134 ms ✔</span></div>
 </div>
 <div class="grid2">
  <div class="card reveal"><h3>La máquina de estados</h3><p>NORMAL guarda referencias utilizables; CANDIDATE evalúa hasta caducar a los 4 s o recuperarse; CONFIRMED se rearma tras acuerdo erguido sostenido (2 s documentados).</p></div>
  <div class="card reveal"><h3>Huecos y recuperación</h3><p>Un UNKNOWN breve pausa sin borrar la candidatura (tolerancias de 750 a 1000 ms). A 15 FPS, 125 ms son dos intervalos, no dos imágenes.</p></div>
 </div>
 {pie(14)}
</div>""")

# 15 Permanencia != caída
slide(f"""
<div class="pad">
 {cabecera("03 · Interpretar / 7", "Dos avisos, dos significados", "La permanencia acredita horizontalidad prolongada por pista, con su propio temporizador. El visor usa 3 s como demostración; no es un umbral asistencial.")}
 <div class="twoimg" style="margin-top:30px">
  <figure><img src="assets/captura_fall05.png" alt=""><figcaption><b>Caída confirmada.</b> El motor encontró la transición y la acreditó: el aviso salta en rojo.</figcaption></figure>
  <figure><img src="assets/captura_adl01.png" alt=""><figcaption><b>Permanencia sin caída.</b> Tumbado en una cama: el temporizador cuenta, el motor no confirma ninguna caída.</figcaption></figure>
 </div>
 <div class="callout reveal">Ni la permanencia identifica la superficie (cama o suelo) ni la pose 2D conoce la intención. Por eso la interfaz los dibuja como avisos separados y deja juzgar al operador.</div>
 {pie(15)}
</div>""")

# 16 Replay y cadencia
slide(f"""
<div class="pad">
 {cabecera("04 · El laboratorio", "Probar cien ideas sin repetir cien inferencias", "Guardé las detecciones una vez (caché JSONL por evento, con sus tiempos) y desde entonces cada variante de reglas se compara sobre exactamente la misma entrada.")}
 <div class="cols wide" style="margin-top:16px">
  <div class="media reveal"><img src="assets/chart_cadencia.png" alt="TP por cadencia en el replay"></div>
  <div>{lista([
    "La caché guarda, por evento, las detecciones de YOLO con su tiempo (JSONL), vinculada por ID a los pesos y ajustes que la generaron. Cada variante de reglas se ejecuta sobre esa misma entrada, sin volver a inferir.",
    "Un evento cuenta como predicho si cualquier track emite una caída en algún fotograma. Sobre 670 eventos hay 652 binarios y 18 mixtos que se informan aparte.",
    "Conservar los tiempos y entregar menos observaciones: a 7,5 FPS caen 12 TP; quitando el segundo central de cada evento, <b>89 TP</b>. Un hueco de un segundo supera las tolerancias de tracking y estabilización: el daño depende de <b>dónde</b> falta el frame, no solo de cuántos faltan.",
    "Esto explica parte de la brecha entre vídeo y cámara, y obligó a dar a ambos la misma rejilla temporal de selección.",
  ])}</div>
 </div>
 {pie(16)}
</div>""")

# 17 Experimentos descartados
slide(f"""
<div class="pad">
 {cabecera("04 · Aprender de los errores", "Tres ideas que probé y no me quedé", "Reducir falsas alarmas no sirve si también se pierden caídas. Cada descarte aquí fue una decisión medida, no una impresión.")}
 <div class="grid3">
  <div class="card reveal"><h3>Confirmar durante más tiempo</h3><p><span class="big">125 → 400 ms</span>El perfil pasó de 330 TP/20 FP a 303 TP/16 FP. Cuatro falsas alarmas menos a cambio de 27 caídas perdidas. Descartado.</p></div>
  <div class="card reveal"><h3>Aprender la decisión (MIL y GRU)</h3><p><span class="big">332 / 32</span>La mejor mediana MIL a 15 FPS quedó en 332 TP con 32 FP, por debajo del motor de entonces en FP. No concluyo que el ML sea peor en general: concluyo que estos ensayos no justificaban sustituir unas reglas inspeccionables.</p></div>
  <div class="card reveal"><h3>Exigir más desde sentado</h3><p><span class="big">−6 FP · −7 TP</span>La excepción AND eliminó falsas alarmas de acostarse en cama y perdió caídas frontales donde la cadera apenas baja en imagen. Se mantiene por su efecto visible en webcam, con su precio a la vista.</p></div>
 </div>
 {pie(17)}
</div>""")

# 18 Webcam
slide(f"""
<div class="pad">
 {cabecera("05 · Salir del laboratorio", "Los vídeos funcionaban. La webcam, no tanto.", "El problema también estaba en cómo llegaban las imágenes: negociación a 480p, cola de 60 frames sin cota de edad e inferencia atada a las peticiones del navegador.")}
 <div class="grid2">
  <div class="card reveal"><h3>Antes</h3><p>480p negociado. Cola larga con frames viejos. La inferencia solo avanzaba si el navegador pedía el stream, y cada sumidero de la cadena marcaba su propio ritmo.</p></div>
  <div class="card reveal"><h3>Después</h3><p><b>720p @ 30</b> nativo, muestreo a la misma rejilla de 15 FPS que el vídeo, cota de edad inicial de 200 ms y <b>worker único</b> que infiere sin clientes conectados. En la sesión documentada en la memoria (logs del visor): intervalo p50 de 63 ms entre observaciones.</p></div>
 </div>
 <div class="callout reveal">La webcam mejoró de forma visible, pero siguieron apareciendo observaciones incompletas: más resolución no garantiza una pose fiable si el encuadre o la oclusión no acompañan. Vídeo y directo no son equivalentes por defecto; hubo que igualarlos.</div>
 {pie(18)}
</div>""")

# 19 Resultados y límites
slide(f"""
<div class="pad">
 {cabecera("06 · Evidencia", "Qué detecta y qué se le escapa", "Perfil activo sobre 652 eventos binarios de train, con las mismas detecciones cacheadas. Es in-sample: las reglas se ajustaron sobre este replay.")}
 <div class="stats" style="margin-top:36px">
  <div class="stat reveal"><div class="n">94,3 %</div><div class="l">precisión — 330 de 350 avisos eran caída etiquetada</div></div>
  <div class="stat reveal"><div class="n">84,0 %</div><div class="l">recall — 330 de 393 caídas detectadas</div></div>
  <div class="stat reveal"><div class="n">88,8 %</div><div class="l">F1 — el equilibrio entre ambas</div></div>
 </div>
 <div class="grid2">
  <div class="card reveal"><h3>Matriz del replay</h3><p>TP 330 · FP 20 · FN 63 · TN 239. Cada evento cuenta una vez, según haya o no predicción de caída. La permanencia no cuenta como caída. Los 18 mixtos de URFall van aparte.</p></div>
  <div class="card reveal"><h3>Los fallos, con nombre</h3><p>En los 40 del diagnóstico medidos hoy queda <b>un FN</b> (`fallvision B_D_0001`, caída en cama que no se activa) y <b>un FP</b> (`urfall adl-23`). Una caída frontal hacia la cámara apenas mueve la cadera en 2D, y tumbarse voluntario muy rápido se solapa con caer: ahí sigue abierto el problema.</p></div>
 </div>
 {pie(19)}
</div>""")

# 20 Cierre
slide(f"""
<div class="pad">
 {cabecera("Cierre", "Lo que me llevo del proyecto", "El modelo ve el cuerpo. El motor interpreta la secuencia. Los experimentos explican por qué elegí cada decisión.")}
 <div class="cols" style="margin-top:16px">
  <div>{lista([
    "Separé ver de decidir, y luego guardé las observaciones para poder discrepar con mis propias reglas sin repetir la inferencia.",
    "Aprendí a sospechar primero de mi tabla de resultados y después del detector: varios «plateaus» eran pérdidas de representación, no del modelo.",
    "El resultado es un prototipo reproducible (doble clic a la aplicación, peso en la Release, cuaderno de replay ejecutado, 271 tests), con limitaciones declaradas y sin validación de campo.",
    "El siguiente paso no es otro umbral sobre un clip: es evaluar sesiones reservadas y reales etiquetadas.",
  ])}
  <p class="lead" style="font-size:34px;margin-top:10px">Gracias. Quedo a sus preguntas.</p></div>
  <div class="media reveal"><img src="assets/visor_caida_fall03.gif" alt="El visor confirmando una caída"></div>
 </div>
 {pie(20)}
</div>""")

html_doc = f"""<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="icon" href="data:,">
<title>Fall Monitor — De ver a comprender (defensa)</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,600&family=Archivo:wght@400;500;600&family=IBM+Plex+Mono:wght@400;600&display=swap" rel="stylesheet">
<style>
{CSS_BASE}
{CSS}
</style>
</head>
<body>
<div class="deck-viewport">
 <div class="deck-stage">
{chr(10).join(SLIDES)}
 </div>
</div>
<div style="position:fixed;top:0;left:0;height:5px;width:100%;background:rgba(255,255,255,.15);z-index:1001"><div id="bar" style="height:100%;width:5%;background:#1f8a70;transition:width .3s"></div></div>
<div class="deck-controls"><button id="prev" aria-label="Anterior">‹</button><span id="counter">1 / 20</span><button id="next" aria-label="Siguiente">›</button></div>
<script>
{JS}
</script>
</body>
</html>
"""

(OUT / "index.html").write_text(html_doc, encoding="utf-8")
print(f"presentacion generada: {OUT / 'index.html'} ({len(SLIDES)} slides)")
