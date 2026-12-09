"""Tiny local GUI for generating 2:1 equirectangular 360 images.

Setup: setup.bat (once). Run: start.bat (or .venv\\Scripts\\python.exe app.py), then use the browser tab that opens.
Backends: local GPU (free, see local_gen.py) or Replicate (paid; needs REPLICATE_API_TOKEN
or a token pasted into the page).
"""
import base64
import json
import logging
import traceback
import os
import struct
import time
import zlib
import urllib.parse
import urllib.request
import webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE / "outputs"
OUT.mkdir(exist_ok=True)
PORT = 8360
API = "https://api.replicate.com/v1"

# Everything is logged to app.log (and the console window) so failures can be checked later.
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(HERE / "app.log", encoding="utf-8"), logging.StreamHandler()])
log = logging.getLogger("app")


def replicate_run(token, model, inputs):
    """Create a prediction on an official model and wait for it to finish."""
    req = urllib.request.Request(
        f"{API}/models/{model}/predictions",
        data=json.dumps({"input": inputs}).encode(),
        headers={"Authorization": f"Bearer {token}",
                 "Content-Type": "application/json",
                 "Prefer": "wait=60"},
        method="POST")
    pred = _call(req)
    while pred.get("status") not in ("succeeded", "failed", "canceled"):
        time.sleep(2)
        pred = _call(urllib.request.Request(
            pred["urls"]["get"], headers={"Authorization": f"Bearer {token}"}))
    if pred["status"] != "succeeded":
        raise RuntimeError(f"{model}: {pred.get('error') or pred['status']}")
    out = pred["output"]
    return out[0] if isinstance(out, list) else out


UA = "pano-gen/1.0 (+https://replicate.com)"  # Cloudflare blocks the default Python-urllib agent (error 1010)


def _call(req):
    req.add_header("User-Agent", UA)
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")
            if e.code == 429 and attempt < 5:
                try:
                    wait = float(json.loads(body).get("retry_after", 10))
                except Exception:
                    wait = 10
                log.info("Replicate throttled, retrying in %.0fs", wait + 1)
                time.sleep(wait + 1)
                continue
            raise RuntimeError(f"HTTP {e.code}: {body}")


def blank_canvas_png(w=2048, h=1024):
    """A plain grey 2:1 PNG as a data URI: used as a reference image so a model
    with 'match_input_image' produces 2:1 output even if it has no 2:1 option."""
    row = b"\x00" + b"\x80" * (w * 3)
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(row * h, 9)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def image_size(path):
    """(width, height) of a PNG or JPEG, without extra libraries; None if unknown."""
    data = path.read_bytes()
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return struct.unpack(">II", data[16:24])
    if data[:2] == b"\xff\xd8":
        i = 2
        while i < len(data) - 9:
            marker, length = data[i + 1], struct.unpack(">H", data[i + 2:i + 4])[0]
            if marker in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack(">HH", data[i + 5:i + 9])
                return w, h
            i += 2 + length
    return None


def force_2to1(path):
    """If an image isn't 2:1, save a copy resampled to 2:1 (the model already draws the
    full 360x180 view, just squeezed into the wrong frame). Returns the new path or None."""
    from PIL import Image
    with Image.open(path) as im:
        w, h = im.size
        if abs(w / h - 2) < 0.01:
            return None
        out = path.with_name(path.stem + "_2x1.png")
        im.resize((w, w // 2), Image.LANCZOS).save(out)
    return out


def free_upscale(path, stem, width=8192):
    """Free upscale on the local GPU: Real-ESRGAN 4x (seam-aware), then resized to
    width x width/2. Returns the new file's path."""
    import local_gen  # loads PyTorch on first use
    from PIL import Image
    with Image.open(path) as im:
        im = im.convert("RGB")
        if im.width * 4 < width:  # small input: 4x isn't enough, enlarge first
            im = im.resize((width // 4, width // 8), Image.LANCZOS)
        big = local_gen._upscale(im)
    out = OUT / f"{stem}_{width // 1024}k.png"
    big.resize((width, width // 2), Image.LANCZOS).save(out)
    return out


CANVAS_HINT = (" The attached image is only a blank canvas defining the output frame:"
               " ignore its content and fill the entire frame with the scene.")


def download(url, stem):
    ext = os.path.splitext(url.split("?")[0])[1] or ".png"
    path = OUT / f"{stem}{ext}"
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=300) as r:
        path.write_bytes(r.read())
    return path


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/":
            return self._send(200, PAGE.replace(
                "__HAS_TOKEN__", "true" if os.environ.get("REPLICATE_API_TOKEN") else "false"),
                "text/html; charset=utf-8")
        if self.path == "/progress":
            import sys
            lg = sys.modules.get("local_gen")
            return self._send(200, json.dumps(lg.progress if lg else {"stage": "Loading PyTorch…"}))
        if self.path == "/list":
            files = sorted((p for p in OUT.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")),
                           key=lambda p: p.stat().st_mtime, reverse=True)
            return self._send(200, json.dumps([p.name for p in files]))
        if self.path.startswith("/outputs/"):
            f = OUT / Path(urllib.parse.unquote(self.path)).name
            if f.is_file():
                ctype = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
                         "webp": "image/webp"}.get(f.suffix[1:].lower(), "application/octet-stream")
                return self._send(200, f.read_bytes(), ctype)
        self._send(404, "not found", "text/plain")

    def do_POST(self):
        if self.path != "/generate":
            return self._send(404, "{}")
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        stem = datetime.now().strftime("pano_%Y%m%d_%H%M%S")
        t0 = time.time()
        log.info("generate %s: %s", stem, {k: v for k, v in body.items() if k != "token"})
        try:
            files, notes = (self._local if body.get("backend") == "local" else self._replicate)(body, stem)
            for f in files:
                size = image_size(f)
                if size:
                    w, h = size
                    notes.append(f"{f.name}: {w}×{h} (ratio {w / h:.3f}:1)"
                                 + ("" if abs(w / h - 2) < 0.01 else "  ⚠ not 2:1, will look distorted in 360"))
            log.info("done %s in %.0fs: %s", stem, time.time() - t0, notes)
            self._send(200, json.dumps({"files": [f.name for f in files], "notes": notes}))
        except Exception as e:
            log.error("FAILED %s after %.0fs:\n%s", stem, time.time() - t0, traceback.format_exc())
            self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}))

    def _local(self, body, stem):
        import local_gen  # imported on first use: loads PyTorch
        w, h = (int(v) for v in body.get("size", "1408x704").split("x"))
        seed = int(body["seed"]) if str(body.get("seed", "")).strip() else None
        images = local_gen.generate(body["prompt"], w, h, steps=int(body.get("steps", 28)),
                                    guidance=float(body.get("guidance", 2.5)), seed=seed,
                                    upscale=bool(body.get("upscale")))
        files = []
        for img, suffix in zip(images, ["", "_upscaled"]):
            path = OUT / f"{stem}{suffix}.png"
            img.save(path)
            files.append(path)
        return files, []

    def _replicate(self, body, stem):
        token = body.get("token") or os.environ.get("REPLICATE_API_TOKEN", "")
        if not token:
            raise RuntimeError("No Replicate API token.")
        inputs = {"prompt": body["prompt"],
                  "aspect_ratio": body.get("aspect_ratio", "2:1"),
                  "resolution": body.get("resolution", "4K"),
                  "output_format": "png"}
        notes = []
        try:
            url = replicate_run(token, body["model"], inputs)
        except RuntimeError as e:
            # 422 = input rejected before running (not billed). If the model has
            # no 2:1 option, steer it with a blank 2:1 reference image instead.
            if "HTTP 422" not in str(e) or inputs["aspect_ratio"] != "2:1":
                raise
            inputs.update(aspect_ratio="match_input_image", image_input=[blank_canvas_png()],
                          prompt=inputs["prompt"] + CANVAS_HINT)
            notes.append("Model has no 2:1 option; used a blank 2:1 reference image instead.")
            url = replicate_run(token, body["model"], inputs)
        files = [download(url, stem)]
        fixed = force_2to1(files[0])
        if fixed:
            files.append(fixed)
            notes.append(f"Model returned the wrong shape; saved a 2:1 copy as {fixed.name} (use that one in 360 viewers).")
        if body.get("free_upscale"):
            try:
                files.append(free_upscale(files[-1], stem, int(body.get("free_width", 8192))))
            except ImportError:
                notes.append("Free upscale skipped: GPU packages not installed (run setup.bat and choose the GPU option).")
        if body.get("upscale"):
            up = replicate_run(token, body["upscale_model"], {"image": url})
            files.append(download(up, stem + "_upscaled"))
        return files, notes


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>VR 360 Panorama Generator</title>
<style>
 body{font-family:system-ui,sans-serif;max-width:1000px;margin:2rem auto;padding:0 1rem;background:#111;color:#eee}
 select{width:auto!important}
 textarea,input,select{width:100%;box-sizing:border-box;background:#222;color:#eee;border:1px solid #444;border-radius:6px;padding:.5rem;font:inherit}
 textarea{height:7rem}
 label{display:block;margin:.8rem 0 .3rem;font-size:.9rem;color:#aaa}
 .row{display:flex;gap:1rem}.row>div{flex:1}
 button{margin-top:1rem;padding:.7rem 1.5rem;font-size:1rem;border:0;border-radius:6px;background:#4a7dff;color:#fff;cursor:pointer}
 button:disabled{opacity:.5;cursor:wait}
 details{margin-top:1rem;color:#aaa}
 #status{margin-top:1rem;white-space:pre-wrap}
 #wrap{position:relative;margin-top:1rem;display:none}
 #view{display:block;width:100%;aspect-ratio:16/9;background:#000;border-radius:6px;cursor:grab;touch-action:none}
 #view:active{cursor:grabbing}
 #wrap:fullscreen #view{aspect-ratio:auto;height:100%;border-radius:0}
 #fs{position:absolute;top:.5rem;right:.5rem;margin:0;padding:.3rem .7rem;font-size:.85rem;background:#000a}
 #hint{position:absolute;bottom:.5rem;left:.7rem;font-size:.8rem;color:#ccc;text-shadow:0 0 3px #000;pointer-events:none}
 #links a,#gallery a{color:#8ab4ff;margin-right:1rem;cursor:pointer}
 #gallery{margin-top:1.5rem;font-size:.9rem;color:#aaa;line-height:1.8}
 .chk{display:flex;align-items:center;gap:.5rem;margin-top:.8rem}.chk input{width:auto}
</style></head><body>
<h1>VR 360° Panorama Generator</h1>
<label>Prompt</label>
<textarea id="prompt">Equirectangular 360 degree panorama of a sunlit NYC loft interior, exposed brick, large industrial windows, seamless left-right edges, photorealistic</textarea>
<label>Generator</label>
<select id="backend">
 <option value="local" selected>Local GPU: FLUX + 360 LoRA (free)</option>
 <option value="replicate">Replicate: Nano Banana 3 (paid, ~$0.03–0.34/image)</option>
</select>

<div id="localopts">
 <label>Size</label>
 <select id="size">
  <option value="1024x512">1024×512 (fastest)</option>
  <option value="1408x704" selected>1408×704 (best for the 360 LoRA)</option>
  <option value="2048x1024">2048×1024 (slower)</option>
 </select>
 <div class="chk"><input type="checkbox" id="lupscale" checked><span>Upscale 4× with Real-ESRGAN (free, e.g. 1408×704 → 5632×2816, 2048×1024 → 8192×4096)</span></div>
 <details><summary>Advanced</summary>
  <div class="row">
   <div><label>Steps</label><input id="steps" value="28"></div>
   <div><label>Guidance</label><input id="guidance" value="2.5"></div>
   <div><label>Seed (blank = random)</label><input id="seed" value=""></div>
  </div>
 </details>
</div>

<div id="repopts" style="display:none">
 <label>Resolution</label>
 <select id="res"><option>1K</option><option>2K</option><option selected>4K</option><option>8K</option></select>
 <div class="chk"><input type="checkbox" id="freeup" checked><span>Free upscale on your GPU with Real-ESRGAN to
  <select id="freew"><option value="8192" selected>8192×4096 (8K)</option><option value="12288">12288×6144 (12K)</option><option value="16384">16384×8192 (16K)</option></select></span></div>
 <div class="chk"><input type="checkbox" id="upscale"><span>Also upscale 2× with Recraft Crisp Upscale (extra cost)</span></div>
 <div id="tokenbox"><label>Replicate API token (or set REPLICATE_API_TOKEN before launching)</label>
 <input id="token" type="password" placeholder="r8_..."></div>
 <details><summary>Advanced</summary>
  <div class="row">
   <div><label>Model</label><input id="model" value="google/nano-banana-3"></div>
   <div><label>Aspect ratio</label><input id="aspect" value="2:1"></div>
  </div>
  <label>Upscale model</label><input id="upmodel" value="recraft-ai/recraft-crisp-upscale">
 </details>
</div>
<button id="go">Generate</button>
<div id="status"></div>
<div id="wrap">
 <canvas id="view"></canvas>
 <button id="fs">⛶ Fullscreen</button>
 <div id="hint">Drag to look around · scroll to zoom</div>
</div>
<div id="links"></div>
<div id="gallery"></div>
<script>
const $ = id => document.getElementById(id);
if (__HAS_TOKEN__) $('tokenbox').style.display = 'none';
$('token').value = localStorage.getItem('rtoken') || '';
$('backend').value = localStorage.getItem('backend') || 'local';
const syncBackend = () => {
  const local = $('backend').value === 'local';
  $('localopts').style.display = local ? '' : 'none';
  $('repopts').style.display = local ? 'none' : '';
  localStorage.setItem('backend', $('backend').value);
};
$('backend').onchange = syncBackend; syncBackend();

// ---- 360 equirectangular viewer (plain WebGL, no libraries) ----
const cv = $('view'), gl = cv.getContext('webgl');
const sh = (type, src) => { const s = gl.createShader(type); gl.shaderSource(s, src); gl.compileShader(s); return s; };
const prog = gl.createProgram();
gl.attachShader(prog, sh(gl.VERTEX_SHADER,
  'attribute vec2 p; varying vec2 q; void main(){ q = p; gl_Position = vec4(p, 0.0, 1.0); }'));
gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, `
  precision highp float; varying vec2 q; uniform sampler2D tex;
  uniform float yaw, pitch, f, aspect;
  void main(){
    vec3 d = normalize(vec3(q.x * aspect * f, q.y * f, -1.0));
    float cp = cos(pitch), sp = sin(pitch), cy = cos(yaw), sy = sin(yaw);
    d = vec3(d.x, d.y * cp - d.z * sp, d.y * sp + d.z * cp);   // look up/down
    d = vec3(d.x * cy - d.z * sy, d.y, d.x * sy + d.z * cy);   // look left/right
    float u = atan(d.x, -d.z) / 6.2831853 + 0.5;
    float v = acos(clamp(d.y, -1.0, 1.0)) / 3.1415927;
    gl_FragColor = texture2D(tex, vec2(u, v));
  }`));
gl.linkProgram(prog); gl.useProgram(prog);
gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
const U = n => gl.getUniformLocation(prog, n);
gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
for (const [k, val] of [[gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE],
                        [gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR]])
  gl.texParameteri(gl.TEXTURE_2D, k, val);

let yaw = 0, pitch = 0, fov = 90, loaded = false, queued = false;
function draw() {
  queued = false;
  const dpr = devicePixelRatio || 1, w = Math.round(cv.clientWidth * dpr), h = Math.round(cv.clientHeight * dpr);
  if (cv.width !== w || cv.height !== h) { cv.width = w; cv.height = h; }
  gl.viewport(0, 0, w, h);
  if (!loaded) return;
  gl.uniform1f(U('yaw'), yaw); gl.uniform1f(U('pitch'), pitch);
  gl.uniform1f(U('f'), Math.tan(fov * Math.PI / 360)); gl.uniform1f(U('aspect'), w / h);
  gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
}
const redraw = () => { if (!queued) { queued = true; requestAnimationFrame(draw); } };
new ResizeObserver(redraw).observe(cv);

function showPano(file) {
  $('wrap').style.display = 'block';
  const img = new Image();
  img.onload = () => {
    // GPUs cap texture size (often 8192 or 16384): shrink oversized images to fit
    const max = gl.getParameter(gl.MAX_TEXTURE_SIZE);
    let src = img;
    if (img.width > max || img.height > max) {
      const s = Math.min(max / img.width, max / img.height), c = document.createElement('canvas');
      c.width = Math.floor(img.width * s); c.height = Math.floor(img.height * s);
      c.getContext('2d').drawImage(img, 0, 0, c.width, c.height); src = c;
    }
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, src);
    loaded = true; yaw = 0; pitch = 0; fov = 90; redraw();
  };
  img.src = '/outputs/' + encodeURIComponent(file);
}

let drag = null;
cv.onpointerdown = e => { drag = [e.clientX, e.clientY]; cv.setPointerCapture(e.pointerId); };
cv.onpointerup = cv.onpointercancel = () => drag = null;
cv.onpointermove = e => {
  if (!drag) return;
  const k = (fov * Math.PI / 180) / cv.clientHeight;   // radians per pixel
  yaw -= (e.clientX - drag[0]) * k;
  pitch = Math.max(-1.55, Math.min(1.55, pitch + (e.clientY - drag[1]) * k));
  drag = [e.clientX, e.clientY]; redraw();
};
cv.onwheel = e => { e.preventDefault(); fov = Math.max(30, Math.min(110, fov * Math.exp(e.deltaY * 0.001))); redraw(); };
$('fs').onclick = () => document.fullscreenElement ? document.exitFullscreen() : $('wrap').requestFullscreen();

// ---- past images ----
async function loadGallery() {
  const files = await (await fetch('/list')).json();
  $('gallery').innerHTML = files.length ? 'Previous images: ' +
    files.map(f => `<a data-f="${f}">${f}</a>`).join('') : '';
}
$('gallery').onclick = $('links').onclick = e => {
  if (e.target.dataset.f) { e.preventDefault(); showPano(e.target.dataset.f); $('wrap').scrollIntoView({behavior: 'smooth'}); }
};
loadGallery();
if (location.hash.length > 1) showPano(decodeURIComponent(location.hash.slice(1)));

$('go').onclick = async () => {
  const t0 = Date.now();
  if ($('token').value) localStorage.setItem('rtoken', $('token').value);
  $('go').disabled = true; $('links').innerHTML = '';
  const local = $('backend').value === 'local';
  const secs = () => Math.round((Date.now() - t0) / 1000);
  const tick = setInterval(async () => {
    let msg = `Generating… ${secs()}s`;
    if (local) {
      try {
        const p = await (await fetch('/progress')).json();
        if (p.stage && p.stage !== 'idle') msg = `${p.stage} ${p.total ? `step ${p.step}/${p.total}` : ''}  (${secs()}s)`;
      } catch {}
    }
    $('status').textContent = msg;
  }, 1000);
  try {
    const r = await fetch('/generate', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify(local
        ? {backend: 'local', prompt: $('prompt').value, size: $('size').value, upscale: $('lupscale').checked,
           steps: $('steps').value, guidance: $('guidance').value, seed: $('seed').value}
        : {backend: 'replicate', prompt: $('prompt').value, token: $('token').value, model: $('model').value,
           aspect_ratio: $('aspect').value, resolution: $('res').value,
           free_upscale: $('freeup').checked, free_width: $('freew').value,
           upscale: $('upscale').checked, upscale_model: $('upmodel').value})});
    const j = await r.json();
    if (!r.ok) throw new Error(j.error);
    const last = j.files[j.files.length - 1];
    showPano(last);
    $('links').innerHTML = 'View: ' + j.files.map(f => `<a data-f="${f}">${f}</a>`).join('') +
      j.files.map(f => `<a href="/outputs/${f}" target="_blank">open ${f} ↗</a>`).join('');
    loadGallery();
    $('status').textContent = `Done in ${Math.round((Date.now() - t0) / 1000)}s. Saved to the outputs folder.\n` +
      (j.notes || []).join('\n');
  } catch (e) { $('status').textContent = 'Error: ' + e.message; }
  clearInterval(tick); $('go').disabled = false;
};
</script></body></html>"""

if __name__ == "__main__":
    print(f"360 generator running at http://localhost:{PORT}  (Ctrl+C to stop)")
    webbrowser.open(f"http://localhost:{PORT}")
    ThreadingHTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
