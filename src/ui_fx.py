"""Visual layer of the Streamlit app: dark neon theme, glass cards, 3D effects and animations.

Purely presentational. Nothing here touches the model or the explanations.
* CSS  : dark animated background, glass cards, neumorphic inputs, 3D flip card, 3D ring gauge, reveal animations.
* JS   : (injected with st.html(..., unsafe_allow_javascript=True)) Three.js hero scene loaded from a CDN, 3D tilt +
         cursor spotlight, magnetic button, scroll reveal + parallax, text-scramble headings, count-up numbers,
         typewriter summary and a particle burst. Every effect degrades gracefully: if JS or the CDN fails, the
         page is still fully readable, and users who ask for reduced motion get static content.
"""
from __future__ import annotations

FX_VERSION = "1"
THREE_URL = "https://cdn.jsdelivr.net/npm/three@0.170.0/build/three.module.js"

CSS = r"""
<style>
:root {
  --bg: #060a16; --ink: #e6edf7; --muted: #94a3b8; --cyan: #22d3ee; --violet: #a855f7; --pink: #ff0051;
  --blue: #008bfb; --green: #22c55e; --amber: #f59e0b; --glass: rgba(255,255,255,.055);
  --edge: rgba(255,255,255,.13); --scroll: 0;
}
@property --pv { syntax: '<number>'; inherits: true; initial-value: 0; }

/* ---------- animated background ---------- */
.stApp {
  background:
    radial-gradient(1200px 700px at 10% -10%, rgba(168,85,247,.22), transparent 60%),
    radial-gradient(1000px 600px at 110% 10%, rgba(34,211,238,.18), transparent 60%),
    radial-gradient(900px 700px at 50% 120%, rgba(255,0,81,.12), transparent 60%),
    var(--bg) !important;
  background-size: 160% 160%, 160% 160%, 160% 160%, auto !important;
  animation: bgshift 22s ease-in-out infinite alternate;
}
@keyframes bgshift { 0% {background-position: 0% 0%, 100% 0%, 50% 100%, 0 0;}
                     100% {background-position: 30% 20%, 70% 30%, 40% 70%, 0 0;} }
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stMain"], .stMain { background: transparent !important; position: relative; z-index: 1; }
.block-container { padding-top: 1.6rem; max-width: 1280px; }
[data-testid="stSidebar"] { background: rgba(10,16,34,.78) !important; backdrop-filter: blur(18px);
  border-right: 1px solid var(--edge); }

/* ---------- morphing 3D blobs + cursor spotlight (elements added by JS) ---------- */
#fx-blobs { position: fixed; inset: 0; pointer-events: none; z-index: 0; overflow: hidden;
  transform: translateY(calc(var(--scroll) * -0.15px)); }
#fx-blobs .blob { position: absolute; width: 420px; height: 420px; filter: blur(46px); opacity: .5;
  mix-blend-mode: screen; animation: morph 18s ease-in-out infinite, drift 26s ease-in-out infinite alternate; }
#fx-blobs .b1 { left: -80px; top: 18%; background: radial-gradient(circle at 30% 30%, #c084fc, #7c3aed 55%, transparent 70%); }
#fx-blobs .b2 { right: -100px; top: 45%; animation-delay: -6s, -9s;
  background: radial-gradient(circle at 30% 30%, #67e8f9, #0891b2 55%, transparent 70%); }
#fx-blobs .b3 { left: 35%; bottom: -160px; animation-delay: -12s, -4s;
  background: radial-gradient(circle at 30% 30%, #fb7185, #be123c 55%, transparent 70%); }
@keyframes morph {
  0%,100% { border-radius: 42% 58% 70% 30% / 45% 45% 55% 55%; }
  33% { border-radius: 70% 30% 46% 54% / 30% 39% 61% 70%; }
  66% { border-radius: 28% 72% 35% 65% / 64% 28% 72% 36%; } }
@keyframes drift { 0% { transform: translate(0,0) rotate(0) scale(1); }
                   100% { transform: translate(60px,-50px) rotate(160deg) scale(1.15); } }
#fx-spot { position: fixed; left: 0; top: 0; width: 600px; height: 600px; border-radius: 50%; pointer-events: none;
  z-index: 0; background: radial-gradient(circle, rgba(34,211,238,.10), rgba(168,85,247,.06) 40%, transparent 70%);
  transform: translate(-999px,-999px); transition: transform .12s linear; }

/* ---------- typography ---------- */
h1, h2, h3 { letter-spacing: -.01em; }
[data-testid="stMain"] h2 { background: linear-gradient(90deg, #fff, #a5f3fc 45%, #d8b4fe);
  -webkit-background-clip: text; background-clip: text; color: transparent !important; }

/* ---------- hero with Three.js canvas ---------- */
.hero { position: relative; overflow: hidden; border-radius: 22px; padding: 2.1rem 2.2rem; margin-bottom: 1.3rem;
  min-height: 230px; border: 1px solid var(--edge);
  background: linear-gradient(120deg, rgba(76,29,149,.55), rgba(8,47,73,.55));
  box-shadow: 0 0 0 1px rgba(34,211,238,.15), 0 30px 80px -20px rgba(34,211,238,.35),
              inset 0 1px 0 rgba(255,255,255,.15); }
.hero canvas#fx-hero3d { position: absolute; inset: 0; width: 100%; height: 100%; z-index: 0; }
.hero .hero-inner { position: relative; z-index: 1; max-width: 600px;
  transform: translateY(calc(var(--scroll) * 0.12px)); }
.hero h1 { color: #fff !important; font-size: 2.3rem; margin: 0 0 .5rem 0; padding: 0;
  text-shadow: 0 0 24px rgba(34,211,238,.55); }
.hero p { color: #dbeafe; font-size: 1.05rem; margin: 0; }
.steps { display: flex; gap: .6rem; margin-top: 1rem; flex-wrap: wrap; }
.step { background: rgba(255,255,255,.08); border: 1px solid var(--edge); border-radius: 999px;
  padding: .3rem .9rem; font-size: .88rem; color: #e0f2fe; backdrop-filter: blur(8px); }

/* ---------- glass cards + tilt + spotlight ---------- */
.card, .fx-glass, [data-testid="stForm"], [data-testid="stMetric"], [data-testid="stExpander"] {
  background: var(--glass) !important; border: 1px solid var(--edge) !important; border-radius: 18px !important;
  backdrop-filter: blur(16px) saturate(140%); -webkit-backdrop-filter: blur(16px) saturate(140%);
  box-shadow: 0 20px 50px -25px rgba(0,0,0,.8), inset 0 1px 0 rgba(255,255,255,.08); }
.card { padding: 1.3rem 1.5rem; margin-bottom: 1rem; position: relative; }
[data-testid="stMetric"] { padding: .7rem .8rem; transition: transform .25s, box-shadow .25s; }
[data-testid="stMetricValue"] > div { font-size: 1.75rem !important; }
[data-testid="stSidebar"] [data-testid="stMetricValue"] > div { font-size: 1.35rem !important; }
[data-testid="stSidebar"] [data-testid="stMetric"] { padding: .55rem .65rem; }
[data-testid="stMetric"]:hover { box-shadow: 0 0 0 1px rgba(34,211,238,.45), 0 18px 40px -12px rgba(34,211,238,.45); }
[data-testid="stMetricValue"] { color: #fff; text-shadow: 0 0 18px rgba(34,211,238,.45); }
.fx-tilt { transform-style: preserve-3d; transition: transform .18s ease-out, box-shadow .3s; will-change: transform; }
.fx-tilt::after { content: ""; position: absolute; inset: 0; border-radius: inherit; pointer-events: none;
  background: radial-gradient(420px circle at var(--mx, 50%) var(--my, 50%), rgba(255,255,255,.14), transparent 45%);
  opacity: 0; transition: opacity .3s; }
.fx-tilt:hover::after { opacity: 1; }
.fx-tilt:hover { box-shadow: 0 0 0 1px rgba(34,211,238,.35), 0 40px 80px -30px rgba(34,211,238,.45) !important; }
.depth { transform: translateZ(40px); }

/* ---------- neumorphic inputs ---------- */
[data-baseweb="input"], [data-baseweb="select"] > div, [data-testid="stNumberInputContainer"] {
  background: #0d1426 !important; border: 1px solid rgba(255,255,255,.06) !important; border-radius: 12px !important;
  box-shadow: inset 4px 4px 10px rgba(0,0,0,.55), inset -3px -3px 8px rgba(255,255,255,.04) !important;
  transition: box-shadow .25s; }
[data-baseweb="input"]:focus-within, [data-baseweb="select"] > div:focus-within {
  box-shadow: inset 4px 4px 10px rgba(0,0,0,.55), 0 0 0 2px rgba(34,211,238,.55), 0 0 22px rgba(34,211,238,.35) !important; }
[data-testid="stNumberInputContainer"] input, [data-baseweb="input"] input { background: transparent !important; }
[data-testid="stNumberInputStepDown"], [data-testid="stNumberInputStepUp"] { background: transparent !important; }

/* ---------- buttons ---------- */
[data-testid="stFormSubmitButton"] button, .stButton button {
  background: linear-gradient(100deg, #06b6d4, #8b5cf6 50%, #ec4899) !important; background-size: 200% 100% !important;
  border: 0 !important; border-radius: 14px !important; color: #fff !important; font-weight: 700 !important;
  letter-spacing: .02em; padding: .75rem 1rem !important;
  box-shadow: 0 10px 30px -8px rgba(139,92,246,.8), inset 0 1px 0 rgba(255,255,255,.35) !important;
  transition: transform .15s ease-out, background-position .6s, box-shadow .3s !important;
  animation: btnflow 6s linear infinite; }
@keyframes btnflow { 0% {background-position: 0% 0;} 100% {background-position: 200% 0;} }
[data-testid="stFormSubmitButton"] button:hover { box-shadow: 0 18px 45px -8px rgba(236,72,153,.85),
  0 0 30px rgba(34,211,238,.5) !important; }
[data-testid="stFormSubmitButton"] button:active { transform: scale(.97) !important; }

/* ---------- tabs ---------- */
[data-baseweb="tab-list"] { gap: .4rem; }
[data-baseweb="tab"] { border-radius: 12px 12px 0 0 !important; padding: .45rem .9rem !important;
  transition: background .3s, color .3s, transform .2s; }
[data-baseweb="tab"]:hover { background: rgba(34,211,238,.08) !important; transform: translateY(-2px); }
[data-baseweb="tab"][aria-selected="true"] { background: rgba(34,211,238,.12) !important;
  box-shadow: 0 -2px 18px -6px rgba(34,211,238,.6); }
[data-baseweb="tab-highlight"] { background: linear-gradient(90deg, var(--cyan), var(--violet)) !important;
  height: 3px !important; box-shadow: 0 0 12px var(--cyan); }
[data-baseweb="tab-panel"] { animation: tabin .55s cubic-bezier(.2,.8,.2,1); }
@keyframes tabin { from { opacity: 0; transform: translateY(18px) rotateX(6deg); } to { opacity: 1; transform: none; } }

/* ---------- scroll reveal (class added by JS) ---------- */
.fx-r { opacity: 0; transform: perspective(900px) translateY(42px) rotateX(10deg) scale(.98);
  transition: opacity .8s cubic-bezier(.2,.8,.2,1), transform .9s cubic-bezier(.2,.8,.2,1); }
.fx-r.fx-in { opacity: 1; transform: none; }

/* ---------- 3D flip verdict card ---------- */
.flip { perspective: 1600px; }
.flip-inner { position: relative; transform-style: preserve-3d;
  animation: flipin 1.25s cubic-bezier(.25,.9,.25,1) .25s both; }
@keyframes flipin { 0% { transform: rotateY(180deg) scale(.92); } 60% { transform: rotateY(-12deg) scale(1.02); }
                    100% { transform: rotateY(0) scale(1); } }
.flip-front, .flip-back { backface-visibility: hidden; -webkit-backface-visibility: hidden; }
.flip-front { position: absolute; inset: 0; transform: rotateY(180deg); display: flex; flex-direction: column;
  align-items: center; justify-content: center; gap: .8rem; color: var(--cyan); font-weight: 700; letter-spacing: .2em; }
.scanbar { width: 70%; height: 4px; border-radius: 2px; background: linear-gradient(90deg, transparent, var(--cyan), transparent);
  animation: scan 1s linear infinite; }
@keyframes scan { 0% { transform: translateX(-40%); } 100% { transform: translateX(40%); } }
.verdict { font-size: 1.75rem; font-weight: 800; margin: 0; line-height: 1.2; }
.verdict-sub { color: var(--muted); margin: .25rem 0 .4rem 0; }
.vrow { display: flex; align-items: center; gap: 1.6rem; flex-wrap: wrap; }

/* ---------- 3D ring gauge ---------- */
.ring3d { position: relative; width: 210px; height: 210px; flex: 0 0 auto; transform: perspective(700px) rotateX(16deg);
  animation: floaty 5s ease-in-out infinite; filter: drop-shadow(0 0 22px var(--c)); }
@keyframes floaty { 0%,100% { transform: perspective(700px) rotateX(16deg) translateY(0); }
                    50% { transform: perspective(700px) rotateX(16deg) translateY(-8px); } }
.ring { position: absolute; inset: 0; border-radius: 50%;
  background: conic-gradient(from 0deg, var(--c) calc(var(--pv) * 1%), rgba(255,255,255,.07) 0);
  -webkit-mask: radial-gradient(farthest-side, transparent calc(100% - 20px), #000 calc(100% - 19px));
  mask: radial-gradient(farthest-side, transparent calc(100% - 20px), #000 calc(100% - 19px));
  animation: ringfill 1.8s cubic-bezier(.2,.8,.2,1) 1.1s both; }
@keyframes ringfill { from { --pv: 0; } to { --pv: var(--p); } }
.ring-orbit { position: absolute; inset: -16px; border-radius: 50%; border: 2px dashed rgba(34,211,238,.45);
  animation: orbit 14s linear infinite; }
.ring-orbit.o2 { inset: -30px; border: 1px solid rgba(168,85,247,.35); border-top-color: transparent;
  animation-duration: 9s; animation-direction: reverse; }
@keyframes orbit { to { transform: rotate(360deg); } }
.ring-thr { position: absolute; left: 50%; top: 0; width: 3px; height: 50%; margin-left: -1.5px;
  transform-origin: 50% 100%; }
.ring-thr::before { content: ""; position: absolute; top: -6px; left: -2px; width: 7px; height: 32px; border-radius: 3px;
  background: #fff; box-shadow: 0 0 12px #fff; }
.ring-center { position: absolute; inset: 0; display: flex; flex-direction: column; align-items: center;
  justify-content: center; transform: translateZ(30px); }
.ring-val { font-size: 2.6rem; font-weight: 800; color: #fff; text-shadow: 0 0 20px var(--c); line-height: 1; }
.ring-lbl { font-size: .78rem; color: var(--muted); margin-top: .3rem; text-transform: uppercase; letter-spacing: .12em; }

/* ---------- factor rows ---------- */
.factor { position: relative; overflow: hidden; display: flex; justify-content: space-between; align-items: center;
  border-radius: 12px; padding: .55rem .85rem; margin-bottom: .45rem; font-size: .95rem;
  background: rgba(255,255,255,.04); border: 1px solid rgba(255,255,255,.07);
  transition: transform .25s, box-shadow .25s; animation: slidein .7s cubic-bezier(.2,.8,.2,1) both; }
.factor:hover { transform: translateX(6px) scale(1.02); }
.factor .bar { position: absolute; left: 0; top: 0; bottom: 0; z-index: 0; transform-origin: left;
  animation: growx 1.2s cubic-bezier(.2,.8,.2,1) both; }
.factor > span { position: relative; z-index: 1; }
.factor.up .bar { background: linear-gradient(90deg, rgba(255,0,81,.45), rgba(255,0,81,.05)); }
.factor.down .bar { background: linear-gradient(90deg, rgba(0,139,251,.45), rgba(0,139,251,.05)); }
.factor.up { border-left: 4px solid var(--pink); } .factor.down { border-left: 4px solid var(--blue); }
.factor.up:hover { box-shadow: 0 0 22px -4px var(--pink); } .factor.down:hover { box-shadow: 0 0 22px -4px var(--blue); }
.factor .val { color: var(--muted); }
@keyframes growx { from { transform: scaleX(0); } to { transform: scaleX(1); } }
@keyframes slidein { from { opacity: 0; transform: translateX(-30px); } to { opacity: 1; transform: none; } }
.pill { display: inline-block; border-radius: 999px; padding: .25rem .8rem; font-size: .84rem; font-weight: 600;
  margin: .2rem .3rem .2rem 0; border: 1px solid currentColor; background: rgba(255,255,255,.04);
  box-shadow: 0 0 14px -4px currentColor; }

/* ---------- plotly bars grow in ---------- */
.stPlotlyChart { border-radius: 16px; transition: box-shadow .3s; }
.stPlotlyChart:hover { box-shadow: 0 0 0 1px rgba(34,211,238,.25), 0 20px 50px -25px rgba(34,211,238,.5); }
.stPlotlyChart .trace.bars .point path { transform-box: fill-box; transform-origin: center;
  animation: barin .9s cubic-bezier(.2,.8,.2,1) both; }
.stPlotlyChart .trace.bars .point:nth-child(2) path { animation-delay: .05s; }
.stPlotlyChart .trace.bars .point:nth-child(3) path { animation-delay: .1s; }
.stPlotlyChart .trace.bars .point:nth-child(4) path { animation-delay: .15s; }
.stPlotlyChart .trace.bars .point:nth-child(5) path { animation-delay: .2s; }
.stPlotlyChart .trace.bars .point:nth-child(n+6) path { animation-delay: .25s; }
@keyframes barin { from { transform: scaleX(0); opacity: 0; } to { transform: scaleX(1); opacity: 1; } }

[data-testid="stDataFrame"] { border-radius: 14px; overflow: hidden; border: 1px solid var(--edge); }

@media (prefers-reduced-motion: reduce) {
  *, *::before, *::after { animation: none !important; transition: none !important; }
  .fx-r { opacity: 1 !important; transform: none !important; }
  .ring { --pv: var(--p); }
}
</style>
"""

# The hero: a Three.js canvas behind the title (falls back to the CSS gradient if the CDN is unreachable).
HERO = """
<div class="hero">
  <canvas id="fx-hero3d"></canvas>
  <div class="hero-inner">
    <h1>🏦 Will this client subscribe to a term deposit?</h1>
    <p>Enter a client's details and the economic situation at the time of the call. The app predicts the chance
    that the client subscribes and explains <b>why</b>, using two explanation methods (LIME and SHAP) and showing
    how far each explanation can be trusted.</p>
    <div class="steps"><span class="step">① Pick an example or enter a client</span>
    <span class="step">② Press <b>Predict and explain</b></span>
    <span class="step">③ Read the verdict and the reasons</span></div>
  </div>
</div>
"""

# NOTE: st.html sanitises with DOMPurify, which drops a <script> whose text contains "<" followed by a letter,
# "/" or "!". Keep such sequences out of the script below (build elements with createElement instead).
JS = r"""
<script>
(function () {
  const VERSION = "__FX_VERSION__";
  const W = window, D = document;
  if (W.__fx && W.__fx.v === VERSION) { W.__fx.scan && W.__fx.scan(); return; }
  const fx = W.__fx = { v: VERSION, lastBurst: null };
  const reduce = W.matchMedia && W.matchMedia('(prefers-reduced-motion: reduce)').matches;

  // ---------- background layers: morphing blobs + cursor spotlight ----------
  if (!D.getElementById('fx-blobs')) {
    const b = D.createElement('div'); b.id = 'fx-blobs';
    ['b1', 'b2', 'b3'].forEach(k => { const d = D.createElement('div'); d.className = 'blob ' + k; b.appendChild(d); });
    D.body.prepend(b);
    const s = D.createElement('div'); s.id = 'fx-spot'; D.body.prepend(s);
  }
  const spot = D.getElementById('fx-spot');

  // ---------- 3D tilt + shine, magnetic button ----------
  let tilted = null;
  function untilt(el) { if (el) { el.style.transform = ''; } }
  D.addEventListener('pointermove', (e) => {
    if (spot) spot.style.transform = `translate(${e.clientX - 300}px, ${e.clientY - 300}px)`;
    if (reduce) return;
    const el = e.target.closest && e.target.closest('.fx-tilt');
    if (tilted && tilted !== el) { untilt(tilted); tilted = null; }
    if (el) {
      const r = el.getBoundingClientRect();
      const px = (e.clientX - r.left) / r.width, py = (e.clientY - r.top) / r.height;
      const k = el.dataset.tilt ? parseFloat(el.dataset.tilt) : 10;
      el.style.transform = `perspective(1000px) rotateX(${(0.5 - py) * k}deg) rotateY(${(px - 0.5) * k * 1.3}deg) translateZ(8px)`;
      el.style.setProperty('--mx', (px * 100) + '%'); el.style.setProperty('--my', (py * 100) + '%');
      tilted = el;
    }
    const btn = D.querySelector('[data-testid="stFormSubmitButton"] button');
    if (btn) {
      const r = btn.getBoundingClientRect();
      const cx = r.left + r.width / 2, cy = r.top + r.height / 2;
      const dx = e.clientX - cx, dy = e.clientY - cy;
      const near = Math.abs(dy) < r.height * 1.6 && Math.abs(dx) < r.width / 2 + 60;
      btn.style.transform = near ? `translate(${dx * 0.04}px, ${dy * 0.25}px)` : '';
    }
  }, { passive: true });

  // ---------- scroll parallax ----------
  D.addEventListener('scroll', (e) => {
    const t = e.target && e.target.scrollTop !== undefined ? e.target : D.scrollingElement;
    D.documentElement.style.setProperty('--scroll', (t.scrollTop || 0));
  }, { passive: true, capture: true });

  // ---------- text scramble ----------
  const GLYPHS = '!<>-_\\/[]{}=+*^?#01ABCDEFXYZ';
  function scramble(el) {
    if (el.dataset.fxs) return; el.dataset.fxs = '1';
    if (reduce) return;
    const walker = D.createTreeWalker(el, NodeFilter.SHOW_TEXT);
    let n; while ((n = walker.nextNode())) { if (n.nodeValue.trim().length > 1) break; }
    if (!n) return;
    const target = n.nodeValue, total = 26; let f = 0;
    (function tick() {
      const upto = Math.floor(target.length * f / total); let out = '';
      for (let i = 0; i < target.length; i++) {
        const ch = target[i];
        out += (i < upto || ch === ' ') ? ch : GLYPHS[(Math.random() * GLYPHS.length) | 0];
      }
      n.nodeValue = out;
      if (f++ < total) requestAnimationFrame(tick); else n.nodeValue = target;
    })();
  }

  // ---------- count-up ----------
  function countUp(el) {
    if (el.dataset.fxc) return; el.dataset.fxc = '1';
    const to = parseFloat(el.dataset.to), dec = parseInt(el.dataset.dec || '0'), delay = parseFloat(el.dataset.delay || '0');
    if (reduce || isNaN(to)) { el.textContent = to.toFixed(dec); return; }
    const t0 = performance.now() + delay, dur = 1600;
    (function tick(now) {
      const p = Math.min(1, Math.max(0, (now - t0) / dur)), e = 1 - Math.pow(1 - p, 3);
      el.textContent = (to * e).toFixed(dec);
      if (p < 1) requestAnimationFrame(tick);
    })(performance.now());
  }

  // ---------- typewriter for the plain-language summary ----------
  function typewrite(root) {
    if (root.dataset.fxt) return; root.dataset.fxt = '1';
    if (reduce) return;
    const nodes = []; const walker = D.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    let n; while ((n = walker.nextNode())) { nodes.push([n, n.nodeValue]); n.nodeValue = ''; }
    let i = 0, j = 0; const speed = 6;
    (function tick() {
      let budget = speed;
      while (budget > 0 && i < nodes.length) {
        const [node, full] = nodes[i];
        const take = Math.min(budget, full.length - j);
        j += take; budget -= take; node.nodeValue = full.slice(0, j);
        if (j >= full.length) { i++; j = 0; }
      }
      if (i < nodes.length) requestAnimationFrame(tick);
    })();
  }

  // ---------- particle burst ----------
  function burst(el) {
    if (reduce) return;
    const r = el.getBoundingClientRect(), cx = r.left + r.width / 2, cy = r.top + r.height / 2;
    const c = D.createElement('canvas'); c.width = W.innerWidth; c.height = W.innerHeight;
    Object.assign(c.style, { position: 'fixed', inset: '0', pointerEvents: 'none', zIndex: 9999 });
    D.body.appendChild(c); const g = c.getContext('2d');
    const cols = ['#22d3ee', '#a855f7', '#ec4899', '#22c55e', '#facc15', '#ffffff'];
    const P = Array.from({ length: 220 }, () => {
      const a = Math.random() * Math.PI * 2, s = 4 + Math.random() * 11;
      return { x: cx, y: cy, vx: Math.cos(a) * s, vy: Math.sin(a) * s - 4, r: 2 + Math.random() * 4,
               c: cols[(Math.random() * cols.length) | 0], rot: Math.random() * 6, vr: (Math.random() - .5) * .4, sq: Math.random() < .5 };
    });
    const t0 = performance.now();
    (function frame(now) {
      const t = (now - t0) / 1000; g.clearRect(0, 0, c.width, c.height);
      P.forEach(p => { p.vy += 0.28; p.vx *= 0.985; p.x += p.vx; p.y += p.vy; p.rot += p.vr;
        g.save(); g.globalAlpha = Math.max(0, 1 - t / 2.6); g.translate(p.x, p.y); g.rotate(p.rot);
        g.fillStyle = p.c; g.shadowBlur = 12; g.shadowColor = p.c;
        if (p.sq) g.fillRect(-p.r, -p.r / 2, p.r * 2, p.r); else { g.beginPath(); g.arc(0, 0, p.r, 0, 7); g.fill(); }
        g.restore(); });
      if (t < 2.7) requestAnimationFrame(frame); else c.remove();
    })(t0);
  }

  // ---------- Three.js hero ----------
  async function hero(canvas) {
    if (canvas.dataset.fxh) return; canvas.dataset.fxh = '1';
    let THREE;
    try { THREE = await import('__THREE_URL__'); } catch (err) { return; }  // CSS gradient stays as fallback
    const renderer = new THREE.WebGLRenderer({ canvas, alpha: true, antialias: true });
    renderer.setPixelRatio(Math.min(W.devicePixelRatio || 1, 2));
    const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(50, 2, 0.1, 100);
    cam.position.set(0, 0, 9);
    const grp = new THREE.Group(); scene.add(grp);
    const ico = new THREE.Mesh(new THREE.IcosahedronGeometry(2.0, 1),
      new THREE.MeshBasicMaterial({ color: 0x22d3ee, wireframe: true, transparent: true, opacity: .55 }));
    const knot = new THREE.Mesh(new THREE.TorusKnotGeometry(1.0, .28, 160, 16),
      new THREE.MeshBasicMaterial({ color: 0xa855f7, wireframe: true, transparent: true, opacity: .45 }));
    const ringG = new THREE.Mesh(new THREE.TorusGeometry(3.0, .02, 8, 160),
      new THREE.MeshBasicMaterial({ color: 0xec4899, transparent: true, opacity: .7 }));
    ringG.rotation.x = 1.25; grp.add(ico, knot, ringG);
    const N = 1400, pos = new Float32Array(N * 3);
    for (let i = 0; i < N; i++) { pos[i * 3] = (Math.random() - .5) * 26; pos[i * 3 + 1] = (Math.random() - .5) * 10; pos[i * 3 + 2] = (Math.random() - .5) * 12; }
    const pg = new THREE.BufferGeometry(); pg.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    const stars = new THREE.Points(pg, new THREE.PointsMaterial({ color: 0xbae6fd, size: .045, transparent: true, opacity: .8 }));
    scene.add(stars);
    let mx = 0, my = 0;
    D.addEventListener('pointermove', e => { mx = e.clientX / W.innerWidth - .5; my = e.clientY / W.innerHeight - .5; }, { passive: true });
    function resize() {
      const w = canvas.clientWidth, h = canvas.clientHeight; if (!w || !h) return;
      renderer.setSize(w, h, false); cam.aspect = w / h; cam.updateProjectionMatrix();
      const halfW = Math.tan(25 * Math.PI / 180) * 9 * cam.aspect;
      grp.position.x = w < 800 ? 0 : halfW * 0.62; grp.scale.setScalar(w < 800 ? 0.8 : 0.85);
    }
    resize(); new ResizeObserver(resize).observe(canvas);
    const t0 = performance.now();
    (function loop(now) {
      if (!canvas.isConnected) { renderer.dispose(); return; }
      const t = (now - t0) / 1000;
      ico.rotation.x = t * .25; ico.rotation.y = t * .35;
      knot.rotation.x = -t * .5; knot.rotation.z = t * .3; knot.scale.setScalar(1 + Math.sin(t * 2) * .06);
      ringG.rotation.z = t * .4; stars.rotation.y = t * .02;
      grp.rotation.y += ((mx * .9) - grp.rotation.y) * .05; grp.rotation.x += ((my * .6) - grp.rotation.x) * .05;
      renderer.render(scene, cam); requestAnimationFrame(loop);
    })(t0);
  }

  // ---------- scanner: wires effects onto new Streamlit elements ----------
  const io = new IntersectionObserver((entries) => {
    entries.forEach(en => {
      if (!en.isIntersecting) return;
      const el = en.target; el.classList.add('fx-in'); io.unobserve(el);
      el.querySelectorAll('h1, h2, h3').forEach(scramble);
      el.querySelectorAll('.fx-count').forEach(countUp);
      if (el.closest('.st-key-fx_type')) el.querySelectorAll('[data-testid="stMarkdownContainer"]').forEach(typewrite);
    });
  }, { threshold: 0.08 });

  fx.scan = function () {
    const main = D.querySelector('[data-testid="stMain"]') || D.body;
    let k = 0;
    main.querySelectorAll('[data-testid="stElementContainer"]:not(.fx-r)').forEach(el => {
      el.classList.add('fx-r'); el.style.transitionDelay = ((k++ % 6) * 70) + 'ms'; io.observe(el);
    });
    main.querySelectorAll('[data-testid="stMetric"]:not(.fx-tilt)').forEach(m => { m.classList.add('fx-tilt'); m.dataset.tilt = '14'; });
    const cv = D.getElementById('fx-hero3d'); if (cv) hero(cv);
    D.querySelectorAll('.fx-burst').forEach(b => {
      if (b.dataset.id && b.dataset.id !== fx.lastBurst) { fx.lastBurst = b.dataset.id; setTimeout(() => burst(b), 1500); }
    });
  };
  let pending = false;
  new MutationObserver(() => { if (pending) return; pending = true;
    requestAnimationFrame(() => { pending = false; fx.scan(); }); }).observe(D.body, { childList: true, subtree: true });
  fx.scan();
})();
</script>
"""


def css() -> str:
    return CSS


def js() -> str:
    return JS.replace("__FX_VERSION__", FX_VERSION).replace("__THREE_URL__", THREE_URL)
