# -*- coding: utf-8 -*-
r"""svg_live v2: windowed loop breaker, adaptive preview refresh, batched playback.

v2 changes vs the upstream baseline:
  * detect_repeated_loop searches ONLY the trailing FUSE_WINDOW (4096) chars — O(1) per check.
  * adaptive_refresh_interval() maps stream size -> yield delay (0.6/1.2/2.0s).
  * interactive viewer batches playback when nodes > 500 (fixed tick count).
  * postprocess_svg accepts pad_info=None (llama.cpp / vtracer outputs keep native viewBox).
"""
import html
import json
import re
from xml.etree import ElementTree as ET

SVG_NS = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NS)

VISIBLE_TAGS = ("path", "rect", "circle", "ellipse", "polygon", "polyline", "line", "text")
VOID_TAGS = ("br", "img", "input", "meta", "link", "hr")
_NON_DRAWABLE = ("stop", "lineargradient", "radialgradient", "filter", "pattern",
                 "marker", "clippath", "mask", "symbol")

FUSE_WINDOW = 4096          # loop detection only inspects this trailing window
BATCH_THRESHOLD = 500       # playback batches when visible nodes exceed this
BATCH_TICKS = 480           # ~target number of playback ticks for huge drawings


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _strip_incomplete_tail(fragment: str) -> str:
    return re.sub(r"<[^>]*$", "", fragment)


_PATH_CMD_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]")


def _truncate_unclosed_path(fragment: str) -> str:
    opens = list(re.finditer(r"<path\b[^>]*$", fragment, re.IGNORECASE))
    if not opens:
        return fragment
    start = opens[-1].start()
    tail = fragment[start:]
    dm = re.search(r'\bd="([^"]*)$', tail)
    if dm is None:
        return fragment
    d = dm.group(1)
    cmds = list(_PATH_CMD_RE.finditer(d))
    if len(cmds) < 2:
        return fragment
    safe_d = d[: cmds[-1].start()]
    if not safe_d.strip():
        return fragment
    rebuilt = tail[: dm.start(1)] + safe_d + '"/>'
    return fragment[:start] + rebuilt


def extract_stream_stage(raw_text: str) -> str:
    if not raw_text:
        return "等待模型输出..."
    m = re.search(r"<svg\b[^>]*>", raw_text, re.IGNORECASE)
    if not m:
        return "正在生成 <svg> 头部..."
    frag = raw_text[m.start():]
    for block in ("defs", "style"):
        opens = len(re.findall(r"<" + block + r"\b", frag, re.IGNORECASE))
        closes = len(re.findall(r"</" + block + r"\s*>", frag, re.IGNORECASE))
        if opens > closes:
            return f"正在生成 <{block}> 样式定义..."
    done_paths = len(re.findall(r"<path\b[^>]*?/?>", frag, re.IGNORECASE))
    pm = re.search(r'<path\b[^>]*d="([^"]*)$', frag, re.IGNORECASE)
    if pm:
        return f"正在绘制第 {done_paths + 1} 条路径（当前 path 已写 {len(pm.group(1))} 字符）..."
    if not _strip_incomplete_tail(frag).rstrip().lower().endswith("</svg>"):
        return "正在输出图形结构..."
    return "收尾中..."


def stream_tail(raw_text: str, n: int = 90) -> str:
    if not raw_text:
        return ""
    return raw_text[-n:].replace("\n", " ")


def adaptive_refresh_interval(stream_bytes: int) -> float:
    """Volume-adaptive live preview refresh delay in seconds."""
    if stream_bytes < 10 * 1024:
        return 0.6
    if stream_bytes <= 25 * 1024:
        return 1.2
    return 2.0


def _truncate_unclosed_block(fragment: str, tag: str) -> str:
    opens = list(re.finditer(r"<" + tag + r"\b[^>]*>", fragment, re.IGNORECASE))
    closes = list(re.finditer(r"</" + tag + r"\s*>", fragment, re.IGNORECASE))
    if len(opens) > len(closes):
        return fragment[: opens[-1].start()]
    return fragment


def build_live_preview_svg(raw_text: str):
    """Return (valid_svg_or_None, visible_element_count)."""
    if not raw_text:
        return None, 0
    m = re.search(r"<svg\b[^>]*>", raw_text, re.IGNORECASE | re.DOTALL)
    if not m:
        return None, 0
    fragment = raw_text[m.start():]
    close = re.search(r"</svg\s*>", fragment, re.IGNORECASE)
    if close:
        fragment = fragment[: close.end()]
    else:
        fragment = _truncate_unclosed_path(fragment)
        fragment = _strip_incomplete_tail(fragment)
        for block in ("defs", "style"):
            fragment = _truncate_unclosed_block(fragment, block)
    stack = []
    for token in re.findall(r"<[^>]+>", fragment):
        if token.startswith("</"):
            tag = _local_tag(re.match(r"</\s*([A-Za-z0-9:_-]+)", token).group(1))
            if stack and stack[-1] == tag:
                stack.pop()
            elif tag in stack:
                while stack and stack[-1] != tag:
                    stack.pop()
                if stack:
                    stack.pop()
        elif token.startswith("<!") or token.startswith("<?"):
            continue
        else:
            tag = _local_tag(re.match(r"<\s*([A-Za-z0-9:_-]+)", token).group(1))
            if token.rstrip().endswith("/>") or tag.lower() in VOID_TAGS:
                continue
            stack.append(tag)
    if not fragment.lower().rstrip().endswith("</svg>"):
        fragment += "".join("</" + t + ">" for t in reversed(stack) if t.lower() not in VOID_TAGS)
    if not fragment.lower().rstrip().endswith("</svg>"):
        fragment += "</svg>"
    try:
        ET.fromstring(fragment)
    except Exception:
        return None, 0
    count = count_visible_elements(fragment)
    return fragment, count


def build_live_html(svg_code, elem_count: int, tail: str = "") -> str:
    if not svg_code:
        return ""
    monitor = ""
    if tail:
        monitor = (
            '<div style="font:12px/1.6 Consolas,monospace;color:#555;background:#fff;'
            'border:1px dashed #ccc;border-radius:6px;padding:6px 9px;margin-top:8px;'
            'white-space:pre-wrap;word-break:break-all;overflow:hidden">'
            "▏" + html.escape(tail) + "</div>"
        )
    return (
        '<style>'
        '.live-wrap{position:relative;width:100%;min-height:420px;background:#f8f9fa;border:1px solid #ddd;'
        'border-radius:10px;padding:14px;overflow:auto;box-sizing:border-box}'
        '.live-badge{position:absolute;top:10px;left:12px;background:#111;color:#fff;font:12px/1.5 sans-serif;'
        'padding:5px 9px;border-radius:999px;z-index:2;opacity:.9}'
        '.live-svg{display:flex;align-items:center;justify-content:center;min-height:380px}'
        '.live-svg svg{width:100%;height:auto;max-height:560px;display:block;margin:auto}'
        '</style>'
        '<div class="live-wrap"><div class="live-badge">实时绘制中 · 已生成 ' + str(elem_count) + ' 笔</div>'
        '<div class="live-svg">' + svg_code + '</div>' + monitor + '</div>'
    )


def _float_or_zero(value, default=0.0):
    try:
        return float(str(value).strip())
    except Exception:
        return default


def _is_gray_fill(fill: str) -> bool:
    f = (fill or "").strip().lower().replace(" ", "")
    return f in ("#7f7f7f", "#808080", "rgb(127,127,127)", "rgb(128,128,128)",
                 "gray", "grey", "#7e7e7e", "#818181")


def _remove_full_gray_rect(root, ref_size: float):
    """Remove full-canvas gray pad rects. ref_size should be the CURRENT
    viewBox extent (model grid), not the pixel input size."""
    vb_raw = root.attrib.get("viewBox") or root.attrib.get("viewbox") or ""
    parts = [p for p in re.split(r"[\s,]+", vb_raw.strip()) if p]
    try:
        vb_w, vb_h = float(parts[2]), float(parts[3])
    except Exception:
        vb_w = vb_h = float(ref_size)
    base = min(vb_w, vb_h)
    removed = 0
    for parent in list(root.iter()):
        for child in list(parent):
            if _local_tag(child.tag) != "rect":
                continue
            attrs = child.attrib
            fill = attrs.get("fill", "")
            style = attrs.get("style", "")
            if "fill:" in style:
                fill = style.split("fill:", 1)[1].split(";", 1)[0]
            if not _is_gray_fill(fill):
                continue
            x = _float_or_zero(attrs.get("x", 0))
            y = _float_or_zero(attrs.get("y", 0))
            w = _float_or_zero(attrs.get("width", 0))
            h = _float_or_zero(attrs.get("height", 0))
            if x <= base * 0.02 and y <= base * 0.02 and w >= base * 0.95 and h >= base * 0.95:
                parent.remove(child)
                removed += 1
    return removed


def _slim_svg_text(text: str) -> str:
    def fix_number(match):
        value = float(match.group(1))
        return ("%.2f" % value).rstrip("0").rstrip(".")
    text = re.sub(r"(?<![\w#])(-?\d+\.\d{3,})(?![\w])", fix_number, text)
    text = re.sub(r"<g\b[^>]*>\s*</g>", "", text, flags=re.IGNORECASE)
    return text


def postprocess_svg(svg_code: str, pad_info=None, img_size: int = 2048,
                    remove_gray: bool = True, slim: bool = True):
    """Return (processed_svg, before_bytes, after_bytes, removed_gray_count, width, height).

    pad_info=None keeps the native viewBox (llama.cpp / vtracer outputs);
    pad_info=(pad_x, pad_y, content_w, content_h) crops proportionally as the
    PyTorch pipeline does, with ratios taken against img_size."""
    before_bytes = len(svg_code.encode("utf-8"))
    try:
        root = ET.fromstring(svg_code)
    except Exception:
        return svg_code, before_bytes, before_bytes, 0, img_size, img_size

    removed = _remove_full_gray_rect(root, img_size) if remove_gray else 0
    vb_raw = root.attrib.get("viewBox") or root.attrib.get("viewbox")
    vw = vh = float(img_size)
    vx = vy = 0.0
    if vb_raw:
        parts = [p for p in re.split(r"[\s,]+", vb_raw.strip()) if p]
        if len(parts) == 4:
            vx, vy, vw, vh = [float(p) for p in parts]

    if pad_info is not None:
        pad_x, pad_y, content_w, content_h = pad_info
        new_vb = (
            vx + (pad_x / img_size) * vw,
            vy + (pad_y / img_size) * vh,
            max(0.01, (content_w / img_size) * vw),
            max(0.01, (content_h / img_size) * vh),
        )
        root.set("viewBox", "%.2f %.2f %.2f %.2f" % new_vb)
        root.set("width", "%.2f" % content_w)
        root.set("height", "%.2f" % content_h)
        out_w, out_h = content_w, content_h
    else:
        out_w, out_h = vw, vh

    try:
        text = ET.tostring(root, encoding="unicode")
        if "ns0:" in text or len(text.encode("utf-8")) > before_bytes:
            text = svg_code
    except Exception:
        text = svg_code
    if slim:
        try:
            slimmed = _slim_svg_text(text)
            if len(slimmed.encode("utf-8")) < len(text.encode("utf-8")):
                ET.fromstring(slimmed)
                text = slimmed
        except Exception:
            pass
    try:
        ET.fromstring(text)
    except Exception:
        text = svg_code
    after_bytes = len(text.encode("utf-8"))
    return text, before_bytes, after_bytes, removed, out_w, out_h


def count_visible_elements(svg: str) -> int:
    if not svg:
        return 0
    return len(re.findall(r"<(?:" + "|".join(VISIBLE_TAGS) + r")\b", svg, re.IGNORECASE))


def detect_repeated_loop(text: str) -> bool:
    """v2 windowed loop breaker — every rule inspects ONLY the trailing
    FUSE_WINDOW (4096) characters, so cost is O(window) per call regardless
    of total stream length. Rules:
      1. identical >=240-char block repeated >=6 times within the window;
      2. >=12 consecutive identical closed drawable primitives (tail only);
      3. id-normalized </g>-chunk repetition >=4 consecutive (>=150 chars each)."""
    if not text:
        return False
    w = text[-FUSE_WINDOW:]
    if len(w) >= 240:
        block = w[-240:]
        if w.count(block) >= 6:
            return True
    raw_tags = re.findall(r"<(?:" + "|".join(VISIBLE_TAGS) + r")\b[^<]*?/?>", w, re.IGNORECASE)
    tags = [t for t in raw_tags if not any(n in t.lower() for n in _NON_DRAWABLE)]
    run = 1
    for i in range(1, len(tags)):
        if tags[i] == tags[i - 1]:
            run += 1
            if run >= 12:
                return True
        else:
            run = 1
    norm = re.sub(r'\sid="[^"]*"', "", w)
    norm = re.sub(r"\s+", " ", norm)
    chunks = [c for c in norm.split("</g>") if len(c) >= 150]
    run = 1
    for i in range(1, len(chunks)):
        if chunks[i] == chunks[i - 1]:
            run += 1
            if run >= 4:
                return True
        else:
            run = 1
    return False


def trim_loop_tail(text: str) -> str:
    w = text[-FUSE_WINDOW:]
    off = len(text) - len(w)
    tags = re.findall(r"<(?:" + "|".join(VISIBLE_TAGS) + r")\b[^>]*>", w, re.IGNORECASE)
    if len(tags) >= 8 and len(set(tags[-8:])) == 1:
        last = tags[-1]
        positions = [m.start() + off for m in re.finditer(re.escape(last), text)]
        if len(positions) >= 8:
            text = text[: positions[-8]]
    if len(text) >= 120:
        tail = text[-120:]
        if len(tail) >= 60 and text.count(tail) >= 5:
            while text.endswith(tail):
                text = text[:-len(tail)]
    return text


def _viewbox_from_svg(svg_code: str, fallback: int = 1024):
    try:
        root = ET.fromstring(svg_code)
        vb = root.attrib.get("viewBox") or root.attrib.get("viewbox")
        if vb:
            p = [float(x) for x in re.split(r"[\s,]+", vb.strip()) if x]
            if len(p) == 4 and p[2] > 0 and p[3] > 0:
                return p
    except Exception:
        pass
    return [0.0, 0.0, float(fallback), float(fallback)]


def build_interactive_html(svg_code: str, image_data_uri: str = "", canvas_size: int = 1024) -> str:
    vb = _viewbox_from_svg(svg_code, canvas_size)
    svg_json = json.dumps(svg_code)
    image_json = json.dumps(image_data_uri)
    vb_json = json.dumps(vb)
    doc = """<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<style>
*{box-sizing:border-box} html,body{margin:0;height:100%;font:13px -apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#202124;color:#e8eaed}
#app{display:flex;flex-direction:column;height:100%;min-height:680px}
.toolbar{display:flex;flex-wrap:wrap;gap:8px;align-items:center;padding:8px 10px;background:#2b2c2f;border-bottom:1px solid #444}
.toolbar button,.toolbar select,.toolbar input[type=range]{font:12px inherit}
.toolbar button{background:#3c4043;color:#eee;border:1px solid #555;border-radius:6px;padding:5px 9px;cursor:pointer}
.toolbar button:hover{background:#4a4d51}
.toolbar button.active{background:#8ab4f8;color:#111}
.toolbar .spacer{flex:1}
#viewport{position:relative;flex:1;overflow:hidden;background:#fff;touch-action:none;min-height:460px}
#viewport.checker{background-color:#eee;background-image:linear-gradient(45deg,#ccc 25%,transparent 25%),linear-gradient(-45deg,#ccc 25%,transparent 25%),linear-gradient(45deg,transparent 75%,#ccc 75%),linear-gradient(-45deg,transparent 75%,#ccc 75%);background-size:24px 24px;background-position:0 0,0 12px,12px -12px,-12px 0}
#viewport.dark{background:#333}
#transform{position:absolute;left:0;top:0;width:100%;height:100%;transform-origin:0 0;will-change:transform}
#svg-host,#orig{position:absolute;left:0;top:0;width:100%;height:100%}
#svg-host svg{width:100%;height:100%;display:block}
#orig{object-fit:fill;opacity:0;pointer-events:none;transition:opacity .08s}
#hint{position:absolute;right:10px;bottom:10px;background:rgba(0,0,0,.65);padding:5px 8px;border-radius:6px;color:#fff;font-size:11px}
.bottom{display:flex;flex-wrap:wrap;gap:10px;align-items:center;padding:8px 10px;background:#2b2c2f;border-top:1px solid #444}
.bottom input[type=range]{min-width:160px}
#stepLabel{min-width:110px;text-align:center;font-variant-numeric:tabular-nums}
#compareWrap{display:flex;gap:8px;align-items:center}
</style></head><body>
<div id="app">
  <div class="toolbar">
    <button id="btnPlay">▶ 播放</button>
    <button id="btnReset">重置视图</button>
    <span>背景</span>
    <button class="bgBtn active" data-bg="white">白底</button>
    <button class="bgBtn" data-bg="checker">棋盘格</button>
    <button class="bgBtn" data-bg="dark">深灰</button>
    <span class="spacer"></span>
    <button id="btnPng">导出 PNG (2x)</button>
  </div>
  <div id="viewport" class="white">
    <div id="transform"><div id="svg-host"></div><img id="orig" alt="original"></div>
    <div id="hint">滚轮缩放 · 左键拖拽 · 双击重置</div>
  </div>
  <div class="bottom">
    <span>绘制进度</span><input id="step" type="range" min="0" max="1" value="1"><span id="stepLabel">第 1 / 1 笔</span>
    <span>倍速</span><select id="speed"><option value="1">1x</option><option value="3">3x</option><option value="10">10x</option></select>
    <div id="compareWrap"><span>原图</span><input id="opacity" type="range" min="0" max="100" value="0"><button id="btnHold">按住对比原图</button></div>
  </div>
</div>
<script>
const svgCode = __SVG__;
const imageData = __IMAGE__;
const viewBox = __VIEWBOX__;
const host = document.getElementById('svg-host');
const orig = document.getElementById('orig');
host.innerHTML = svgCode;
const svg = host.querySelector('svg');
if (imageData) { orig.src = imageData; } else { document.getElementById('compareWrap').style.display = 'none'; }
const all = Array.from(svg.querySelectorAll('path,rect,circle,ellipse,polygon,polyline,line,text'));
const nodes = all.filter(n => !(n.closest && n.closest('defs')));
const BATCH = nodes.length > __BATCH_THRESHOLD__ ? Math.max(1, Math.ceil(nodes.length / __BATCH_TICKS__)) : 1;
let step = nodes.length;
const slider = document.getElementById('step');
slider.max = String(Math.max(1,nodes.length));
slider.value = String(step);
function setStep(k){
  step = Math.max(0, Math.min(nodes.length, Number(k)));
  nodes.forEach((n,i)=> { n.style.display = i < step ? '' : 'none'; });
  slider.value = String(step);
  document.getElementById('stepLabel').textContent = '第 ' + step + ' / ' + nodes.length + ' 笔' + (BATCH>1 ? '（批量 '+BATCH+'）' : '');
}
setStep(step);
slider.addEventListener('input', e => setStep(e.target.value));
let timer = null;
function play(){
  if (timer) return;
  if (step >= nodes.length) setStep(0);
  document.getElementById('btnPlay').textContent = '⏸ 暂停';
  const speed = Number(document.getElementById('speed').value || 1);
  timer = setInterval(()=> { if (step >= nodes.length) { pause(); return; } setStep(Math.min(nodes.length, step + BATCH)); }, 1000/speed);
}
function pause(){ if(timer){clearInterval(timer);timer=null;} document.getElementById('btnPlay').textContent='▶ 播放'; }
document.getElementById('btnPlay').addEventListener('click', ()=> timer ? pause() : play());
document.getElementById('speed').addEventListener('change', ()=> { if(timer){pause();play();} });
let scale=1, tx=0, ty=0;
const view = document.getElementById('viewport');
const trans = document.getElementById('transform');
function apply(){ trans.style.transform = 'translate(' + tx + 'px,' + ty + 'px) scale(' + scale + ')'; }
view.addEventListener('wheel', e=> {
  e.preventDefault();
  const rect=view.getBoundingClientRect();
  const mx=e.clientX-rect.left, my=e.clientY-rect.top;
  const old=scale; scale=Math.max(.2, Math.min(20, scale * (e.deltaY<0?1.12:1/1.12)));
  tx = mx - (mx-tx)*(scale/old); ty = my - (my-ty)*(scale/old); apply();
}, {passive:false});
let dragging=false, lx=0, ly=0;
view.addEventListener('pointerdown', e=> { if(e.button!==0) return; dragging=true; lx=e.clientX; ly=e.clientY; view.setPointerCapture(e.pointerId); });
view.addEventListener('pointermove', e=> { if(!dragging) return; tx += e.clientX-lx; ty += e.clientY-ly; lx=e.clientX; ly=e.clientY; apply(); });
view.addEventListener('pointerup', ()=> dragging=false);
view.addEventListener('pointercancel', ()=> dragging=false);
view.addEventListener('dblclick', ()=> { scale=1;tx=0;ty=0;apply(); });
document.getElementById('btnReset').addEventListener('click', ()=> {scale=1;tx=0;ty=0;apply();});
document.querySelectorAll('.bgBtn').forEach(b=> b.addEventListener('click', ()=> {
  document.querySelectorAll('.bgBtn').forEach(x=>x.classList.remove('active')); b.classList.add('active');
  view.className = b.dataset.bg;
}));
const opacity = document.getElementById('opacity');
opacity.addEventListener('input', ()=> { orig.style.opacity = String(Number(opacity.value)/100); });
const hold = document.getElementById('btnHold');
hold.addEventListener('pointerdown', ()=> { orig.style.opacity='1'; });
hold.addEventListener('pointerup', ()=> { orig.style.opacity=String(Number(opacity.value)/100); });
hold.addEventListener('pointerleave', ()=> { orig.style.opacity=String(Number(opacity.value)/100); });
document.getElementById('btnPng').addEventListener('click', ()=> {
  const clone = svg.cloneNode(true);
  const w = (viewBox[2] || 1024), h = (viewBox[3] || 1024);
  clone.setAttribute('width', String(w)); clone.setAttribute('height', String(h));
  const xml = new XMLSerializer().serializeToString(clone);
  const blob = new Blob([xml], {type:'image/svg+xml;charset=utf-8'});
  const url = URL.createObjectURL(blob);
  const img = new Image();
  img.onload = ()=> {
    const canvas=document.createElement('canvas'); canvas.width=Math.round(w*2); canvas.height=Math.round(h*2);
    const ctx=canvas.getContext('2d'); ctx.drawImage(img,0,0,canvas.width,canvas.height);
    canvas.toBlob(b=> { const a=document.createElement('a'); a.href=URL.createObjectURL(b); a.download='unlimited-svg-2x.png'; a.click(); URL.revokeObjectURL(a.href); }, 'image/png');
    URL.revokeObjectURL(url);
  };
  img.src=url;
});
</script></body></html>"""
    doc = (doc.replace("__SVG__", svg_json)
              .replace("__IMAGE__", image_json)
              .replace("__VIEWBOX__", vb_json)
              .replace("__BATCH_THRESHOLD__", str(BATCH_THRESHOLD))
              .replace("__BATCH_TICKS__", str(BATCH_TICKS)))
    return '<iframe style="width:100%;height:700px;border:1px solid #ddd;border-radius:10px;background:#202124" sandbox="allow-scripts allow-downloads" srcdoc="' + html.escape(doc, quote=True) + '"></iframe>'
