"""Lip reading web app (Auto-AVSR), "silent reading room" edition.

Upload a short video of one person speaking -> the lips are read and the words
appear on a title card. No audio is used.

  python app.py            # http://localhost:7860
  SHARE=1 python app.py    # temporary public link (Colab / Kaggle)

Optional: simulate blur on the input to see how robust the model is.
"""
import base64
import datetime
import html
import os
import random
import time

import cv2
import gradio as gr
import numpy as np
import torch

from bavsr.blur import KINDS, MAX_SEVERITY, degrade_clip
from bavsr.data import TextTransform, normalise
from bavsr.model import build_model, get_beam_search, transcribe
from bavsr.sharpness import laplacian_variance
from download_weights import ensure_weights

try:  # Hugging Face ZeroGPU: GPU is attached only inside functions decorated with @spaces.GPU
    import spaces
    gpu = spaces.GPU(duration=60)
except ImportError:
    gpu = lambda f: f

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MAX_SECONDS = float(os.environ.get("MAX_SECONDS", 12))
BEAM = int(os.environ.get("BEAM", 10 if DEV == "cuda" else 5))  # smaller beam = faster on CPU
CKPTS = ensure_weights()
TEXT = TextTransform()
_loaded = {}


# ---------------------------------------------------------------- model
def get_model(name):
    if name not in _loaded:
        model, _ = build_model(CKPTS[name], DEV)
        model.eval()
        bs = get_beam_search(model, TEXT.token_list, BEAM)
        bs.to(DEV)
        _loaded[name] = (model, bs)
    return _loaded[name]


@gpu
def read_clip(clip, model_name, kind, severity):
    """clip: (T,88,88) float [0,1] -> dict with transcript, the frames the model saw, and stats."""
    t0 = time.time()
    shown = degrade_clip(clip, kind, int(severity), random.Random(0)) if severity else clip
    x = normalise(shown[None], torch.tensor([len(shown)]))[0]
    model, bs = get_model(model_name)
    text = transcribe(model, TEXT, bs, x).lower().strip()
    return {
        "text": text, "clip": clip, "shown": shown, "blurred": bool(severity),
        "sharp_before": float(laplacian_variance(clip)),
        "sharp_after": float(laplacian_variance(shown)) if severity else None,
        "sec": time.time() - t0,
    }


def read_lips(video):
    """Video file -> (88x88 mouth clip, None) or (None, error message)."""
    try:
        from bavsr.mouth import mouth_crops
        frames = mouth_crops(video, MAX_SECONDS)
    except (ImportError, RuntimeError) as e:  # e.g. OpenCV face-detector file missing
        return None, str(e)
    if frames is None or len(frames) < 8:
        return None, "No face found (or the clip is too short). Use a clear, front-facing, well-lit face."
    return torch.from_numpy(frames[:, 4:92, 4:92].copy()).float() / 255.0, None


# ---------------------------------------------------------------- helpers
def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def to_u8(frame):
    return (np.clip(frame.numpy() if hasattr(frame, "numpy") else frame, 0, 1) * 255).astype(np.uint8)


def sepia_uri(g):
    g = g.astype(np.float32)
    lo, hi = np.percentile(g, (1, 99))
    g = np.clip((g - lo) / (hi - lo + 1e-5), 0, 1)
    g = cv2.resize(g, (g.shape[1] * 2, g.shape[0] * 2), interpolation=cv2.INTER_CUBIC)
    bgr = (np.clip(np.stack([g * 0.55, g * 0.80, g], -1), 0, 1) * 255).astype(np.uint8)
    ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, 88])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def frame_sharpness(clip):
    return np.array([cv2.Laplacian(to_u8(f).astype(np.float32) / 255.0, cv2.CV_32F).var() for f in clip])


# ---------------------------------------------------------------- HTML builders
def screen_off(msg="The screen is dark. Load a reel and press Roll the reel."):
    return f'<div class="cardwrap"><div class="screenoff"><div class="nosig">No signal</div><p>{html.escape(msg)}</p></div></div>'


def card_html(text, truth, blurred):
    ws = text.split()
    if ws:
        body = "".join(f'<span class="w" style="animation-delay:{0.22 * i:.2f}s">{html.escape(w)}</span> ' for i, w in enumerate(ws))
    else:
        body = '<span class="w dim">The lips said nothing the model could read.</span>'
    extra = ""
    if truth.strip():
        ref = " ".join(truth.lower().split())
        w_ = edit_distance(ref.split(), text.split()) / max(1, len(ref.split()))
        c_ = edit_distance(list(ref), list(text)) / max(1, len(ref))
        extra = (f'<div class="script">The script said: “{html.escape(ref)}”'
                 f'<div class="chips"><span class="chip">word error <b>{w_ * 100:.0f}%</b></span>'
                 f'<span class="chip">letter error <b>{c_ * 100:.0f}%</b></span></div></div>')
    sub = "read from a blurred silent reel" if blurred else "read from the silent reel"
    return (f'<div class="cardwrap"><div class="intertitle"><div class="orn">❦ ❦ ❦</div><div class="it-text">{body}</div>'
            f'<div class="orn sm">{sub}</div>{extra}</div></div>')


def chips_html(items):
    return '<div class="chips">' + "".join(f'<span class="chip">{k} <b>{html.escape(str(v))}</b></span>' for k, v in items) + "</div>"


def strip_html(shown, blurred):
    idx = np.linspace(0, len(shown) - 1, min(10, len(shown))).astype(int)
    figs = "".join(f'<figure><img src="{sepia_uri(to_u8(shown[i]))}" alt="mouth crop, frame {i}"/><figcaption>frame {i}</figcaption></figure>' for i in idx)
    title = "Film strip: the blurred mouth the model saw" if blurred else "Film strip: the mouth the model sees"
    return (f'<div class="ptitle">{title}</div>'
            f'<div class="strip"><div class="holes"></div><div class="frames">{figs}</div><div class="holes"></div></div>')


def tape_html(clip, shown, blurred):
    """Ticker tape: sharpness of each frame (bars), with the original as a faint outline when blur is applied."""
    after = frame_sharpness(shown)
    before = frame_sharpness(clip) if blurred else after
    n = min(60, len(after))
    groups = np.array_split(np.arange(len(after)), n)
    a = np.array([after[g].mean() for g in groups])
    b = np.array([before[g].mean() for g in groups])
    top = max(float(b.max()), 1e-9)
    cw, H = 12, 70
    bars, ghosts = "", ""
    for i in range(n):
        h = max(2.0, a[i] / top * H)
        bars += f'<rect x="{10 + i * cw}" y="{100 - h:.1f}" width="{cw - 3}" height="{h:.1f}" rx="2" fill="url(#brass)"/>'
        if blurred:
            hb = max(2.0, b[i] / top * H)
            ghosts += f'<rect x="{10 + i * cw}" y="{100 - hb:.1f}" width="{cw - 3}" height="{hb:.1f}" rx="2" fill="none" stroke="#c9a24a" stroke-width="1" stroke-dasharray="3 2" opacity=".6"/>'
    W = n * cw + 20
    ticks = "".join(f'<text x="{10 + i * cw}" y="120" class="tn">{int(groups[i][0])}</text>' for i in range(0, n, 5))
    cap = "Ticker tape: how sharp each frame was (dashed = before blur)" if blurred else "Ticker tape: how sharp each frame was"
    return (f'<div class="ptitle">{cap}</div>'
            f'<div class="tape"><svg viewBox="0 0 {W} 128" style="width:100%;height:auto" role="img" aria-label="Per-frame sharpness">'
            '<defs><linearGradient id="brass" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#f0cf7a"/><stop offset="1" stop-color="#8d6a22"/></linearGradient></defs>'
            f'<line x1="6" x2="{W - 6}" y1="101" y2="101" stroke="#7a5d28" stroke-width="1"/>{ghosts}{bars}{ticks}</svg></div>')


def ledger_html(log):
    if not log:
        return '<p class="ledger-empty">No reels rolled yet.</p>'
    return '<ol class="ledger">' + "".join(
        f'<li><span class="lt">{html.escape(t)}</span> “{html.escape(x or "(nothing)")}” <em>{html.escape(m)}</em></li>'
        for t, x, m in log[::-1]) + "</ol>"


# ---------------------------------------------------------------- the click handler
def roll_reel(video, model_name, kind, severity, truth, log):
    log = list(log or [])
    blank = ("", "", "")
    if not CKPTS:
        return (screen_off("No model weights on this server. See the README (download_weights.py)."), *blank, ledger_html(log), log)
    if video is None:
        return (screen_off("No reel loaded. Upload a short silent clip or record yourself."), *blank, ledger_html(log), log)
    clip, err = read_lips(video)
    if err:
        return (screen_off(f"The projector jammed: {err}"), *blank, ledger_html(log), log)
    try:
        r = read_clip(clip, model_name, kind, severity)
    except Exception as e:
        return (screen_off(f"The projector jammed: {e}"), *blank, ledger_html(log), log)
    sharp = f"{r['sharp_before']:.5f}" + (f" → {r['sharp_after']:.5f}" if r["blurred"] else "")
    chips = chips_html([("frames", f"{len(clip)} (~{len(clip) / 25:.1f}s)"), ("sharpness", sharp),
                        ("blur", f"{kind} {int(severity)}" if r["blurred"] else "none"),
                        ("model", model_name), ("device", DEV), ("time", f"{r['sec']:.1f}s")])
    label = model_name + (f", {kind} blur {int(severity)}" if r["blurred"] else "")
    log.append((datetime.datetime.now().strftime("%H:%M:%S"), r["text"], label))
    log = log[-8:]
    return (card_html(r["text"], truth or "", r["blurred"]), chips, strip_html(r["shown"], r["blurred"]),
            tape_html(r["clip"], r["shown"], r["blurred"]), ledger_html(log), log)


# ---------------------------------------------------------------- look and feel
HEAD = ('<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
        '<link href="https://fonts.googleapis.com/css2?family=Limelight&family=Special+Elite&display=swap" rel="stylesheet">')

CSS = """
:root{--velvet:#2b0b10;--velvet-deep:#160508;--brass:#c9a24a;--brass-hi:#f0cf7a;--paper:#efe3c2;--ink:#21170a;--beam:#fff1c9;--rust:#9c2f22;--line:#5a4420}
html,body{background:#160508!important}
.gradio-container{max-width:1180px!important;margin:0 auto;font-family:'Special Elite','Courier New',monospace!important;color:var(--paper);
  background:radial-gradient(880px 460px at 50% 0,rgba(255,241,201,.22),transparent 70%),
  repeating-linear-gradient(90deg,#2b0b10 0 34px,#3a1119 34px 58px,#230a0e 58px 96px)!important}
.gradio-container::before{content:"";position:fixed;inset:-10%;z-index:0;pointer-events:none;opacity:.08;mix-blend-mode:screen;
  background-image:url("data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='160' height='160'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='.9' numOctaves='2' stitchTiles='stitch'/></filter><rect width='100%' height='100%' filter='url(%23n)'/></svg>");
  animation:grain .9s steps(5) infinite}
.gradio-container::after{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;background:radial-gradient(ellipse at 50% 40%,transparent 50%,rgba(0,0,0,.6) 100%)}
.gradio-container>*{position:relative;z-index:1}
@keyframes grain{0%{transform:translate(0,0)}25%{transform:translate(-3%,2%)}50%{transform:translate(2%,-3%)}75%{transform:translate(-2%,-2%)}100%{transform:translate(0,0)}}
footer{display:none!important}
.hero{text-align:center;padding:34px 12px 10px}
.hero h1{font-family:'Limelight',serif!important;font-weight:400;font-size:clamp(48px,10vw,112px);line-height:1;margin:0;color:var(--paper);
  text-shadow:0 0 22px rgba(255,241,201,.5),0 0 70px rgba(201,162,74,.35),4px 4px 0 var(--rust)}
.hero p{margin:14px auto 0;max-width:560px;font-size:17px;line-height:1.55;color:#dccb9d}
.ptitle{font-size:18px;color:var(--brass-hi);border-bottom:1px solid var(--line);padding:2px 0 8px;margin:6px 0 12px}
.block,.form{background:rgba(22,5,8,.72)!important;border-color:var(--line)!important}
label span,.block-label{font-family:'Special Elite',monospace!important;color:var(--brass-hi)!important}
#roll{font-family:'Limelight',serif!important;font-size:22px!important;letter-spacing:.04em;color:var(--ink)!important;
  background:linear-gradient(180deg,#ffe29a,#c9892a)!important;border:0!important;box-shadow:0 0 0 2px var(--velvet-deep),0 0 0 4px var(--brass),0 12px 30px rgba(201,137,42,.35);transition:transform .12s}
#roll:hover{transform:translateY(-1px)} #roll:active{transform:translateY(1px)}
.cardwrap{padding:10px 8px 14px}
.intertitle{background:var(--paper);color:var(--ink);text-align:center;padding:34px 26px 26px;border:3px solid var(--ink);
  box-shadow:0 0 0 7px var(--paper),0 0 0 9px var(--ink),0 28px 60px rgba(0,0,0,.65);animation:flick 3.2s ease-in-out infinite}
.it-text{font-family:'Limelight',serif!important;font-size:clamp(26px,4.4vw,48px);line-height:1.3;margin:14px 0 12px;color:var(--ink)!important}
.it-text .w{display:inline-block;color:var(--ink)!important;animation:wordin .55s ease both}
.it-text .dim{font-size:.5em;font-family:'Special Elite',monospace!important;opacity:.7}
@keyframes wordin{from{opacity:0;transform:translateY(10px)}to{opacity:1;transform:none}}
@keyframes flick{0%,100%{filter:brightness(1)}47%{filter:brightness(.97)}50%{filter:brightness(1.04)}}
.orn{letter-spacing:.5em;font-size:15px;color:var(--rust)} .orn.sm{letter-spacing:.02em;font-size:13px;color:#5b4524;margin-top:6px}
.script{margin-top:16px;padding-top:12px;border-top:1px solid #a58d57;font-size:14px;color:#3b2c12}
.screenoff{background:#0a0405;border:3px solid var(--line);padding:56px 20px;text-align:center;
  background-image:repeating-linear-gradient(0deg,rgba(255,255,255,.03) 0 1px,transparent 1px 4px)}
.nosig{font-family:'Limelight',serif;font-size:34px;color:#4a3a1e} .screenoff p{color:#9a8658;margin:10px 0 0}
.chips{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0 4px;justify-content:center}
.chip{border:1px dashed #7a5d28;color:#e8d7aa;padding:4px 10px;font-size:12.5px;background:rgba(201,162,74,.08)} .chip b{color:var(--brass-hi);font-weight:400}
.script .chip{color:#3b2c12;border-color:#8b7239} .script .chip b{color:var(--rust)}
.strip{background:#0b0506;border:1px solid var(--line);overflow-x:auto;padding:2px 0}
.holes{height:10px;margin:6px 0;min-width:max-content;width:100%;background:repeating-linear-gradient(90deg,transparent 0 10px,#d8c89c 10px 22px,transparent 22px 32px);opacity:.85}
.frames{display:flex;gap:6px;padding:0 8px;width:max-content}
.frames figure{margin:0}.frames img{display:block;height:92px;border:2px solid #1c1208}
.frames figcaption{font-size:11px;color:var(--brass);text-align:center;padding:3px 0}
.tape{background:#0b0506;border:1px solid var(--line);padding:10px 8px 4px}
.tn{font-size:9px;fill:#8d7338;font-family:'Special Elite',monospace}
.ledger{margin:0;padding-left:20px;color:#dccb9d;line-height:1.9} .ledger em{color:#9a8658;font-size:12px} .lt{color:var(--brass);font-size:12px}
.ledger-empty{color:#9a8658}
.foot{text-align:center;color:#a99768;font-size:13px;line-height:1.6;max-width:760px;margin:22px auto 30px}
@media (prefers-reduced-motion:reduce){.gradio-container::before,.intertitle,.it-text .w{animation:none!important}}
"""

HERO = ('<div class="hero"><h1>Lip Reader</h1>'
        '<p>The silent reading room. Show it a video with the sound off and it reads the lips, then writes the words on a title card.</p></div>')
FOOT = ('<div class="foot">Lip reading is ambiguous: many sounds look identical on the lips, so every reading is a best guess. '
        'English only, and best on clear, well-lit, front-facing faces. The app processes faces, so get consent before using anyone else\'s video, '
        'and do not rely on it for anything critical. It supports captions and interpreters; it never replaces them.</div>')
WARN = '' if CKPTS else '<div class="foot" style="color:#e08a7a">Model weights are missing on this server. See the README (download_weights.py).</div>'


def make_theme():
    return gr.themes.Base(primary_hue=gr.themes.colors.amber, neutral_hue=gr.themes.colors.stone).set(
        body_background_fill="#160508", body_background_fill_dark="#160508",
        body_text_color="#efe3c2", body_text_color_dark="#efe3c2",
        block_background_fill="#160508", block_background_fill_dark="#160508",
        block_border_color="#5a4420", block_border_color_dark="#5a4420",
        input_background_fill="#0f0305", input_background_fill_dark="#0f0305",
        button_primary_background_fill="#c9892a", button_primary_background_fill_dark="#c9892a",
        button_primary_text_color="#21170a", button_primary_text_color_dark="#21170a")


# Gradio 6 moved theme/css/head from Blocks() to launch(); older versions take them in Blocks().
GRADIO_MAJOR = int(gr.__version__.split(".")[0])
STYLE = dict(theme=make_theme(), css=CSS, head=HEAD)


def build_app():
    names = list(CKPTS) or ["pretrained"]
    kw = {} if GRADIO_MAJOR >= 6 else STYLE
    with gr.Blocks(title="Lip Reader: The Silent Reading Room", **kw) as demo:
        gr.HTML(HERO + WARN)
        log_state = gr.State([])
        with gr.Row(equal_height=False):
            with gr.Column(scale=5):
                gr.HTML('<div class="ptitle">Projection booth</div>')
                video = gr.Video(label="Silent reel", sources=["upload", "webcam"], height=300)
                model = gr.Dropdown(names, value=names[0], label="Model")
                with gr.Accordion("Simulate blur (robustness demo)", open=False):
                    kind = gr.Dropdown(list(KINDS), value="gaussian", label="Blur type")
                    sev = gr.Slider(0, MAX_SEVERITY, value=0, step=1, label="Severity (0 = none)")
                truth = gr.Textbox(label="Script (optional)", placeholder="what was really said",
                                   info="Add the true words to get word and letter error rates.")
                go = gr.Button("Roll the reel", variant="primary", elem_id="roll")
            with gr.Column(scale=7):
                gr.HTML('<div class="ptitle">The screen</div>')
                card = gr.HTML(screen_off())
                stats = gr.HTML()
                strip = gr.HTML()
                tape = gr.HTML()
        with gr.Accordion("Reel log", open=False):
            ledger = gr.HTML(ledger_html([]))
        gr.HTML(FOOT)
        go.click(roll_reel, [video, model, kind, sev, truth, log_state], [card, stats, strip, tape, ledger, log_state])
    return demo


if __name__ == "__main__":
    launch_kw = STYLE if GRADIO_MAJOR >= 6 else {}
    build_app().queue(max_size=8).launch(server_name="0.0.0.0", server_port=int(os.environ.get("PORT", 7860)),
                                         share=os.environ.get("SHARE") == "1", **launch_kw)