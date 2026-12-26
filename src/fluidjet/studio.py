"""Zero-dependency dark-mode local web studio for fluidjet."""

from __future__ import annotations

import io
import json
import math
import threading
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from fluidjet.presets import PRESET_ORDER, get_preset, list_presets
from fluidjet.renderer import compose_panel
from fluidjet.sim import FIELD_MODES, simulate

_CACHE: OrderedDict[tuple, object] = OrderedDict()
_LOCK = threading.Lock()


def _num(qs: dict, key: str, cast, lo, hi):
    if key not in qs or qs[key][0] == "":
        return None
    try:
        v = float(qs[key][0])
    except (ValueError, OverflowError):
        raise ValueError(f"Invalid number for {key}") from None
    if not math.isfinite(v) or not lo <= v <= hi or (cast is int and not v.is_integer()):
        raise ValueError(f"Use {key} in [{lo}, {hi}]" + (" (whole steps)" if cast is int else ""))
    return cast(v)


def parse_params(qs: dict) -> dict:
    preset = qs.get("preset", ["karman-cylinder"])[0]
    if preset not in PRESET_ORDER:
        preset = "karman-cylinder"
    mode = qs.get("mode", [""])[0] or None
    if mode not in FIELD_MODES:
        mode = None
    return {
        "preset_id": preset,
        "re": _num(qs, "re", float, 10.0, 10000.0),
        "steps": _num(qs, "steps", int, 100, 20000),
        "aoa_deg": _num(qs, "aoa", float, -25.0, 30.0),
        "mode": mode,
    }


def get_result(p: dict):
    spec = get_preset(p["preset_id"])
    re = p["re"] if p["re"] is not None else spec.re
    steps = p["steps"] if p["steps"] is not None else spec.steps
    angle = p["aoa_deg"] if spec.shape == "airfoil" and p["aoa_deg"] is not None else spec.aoa_deg
    key = (spec.preset_id, re, steps, angle)
    # Render and telemetry requests arrive together. In this local Studio,
    # allow one CPU solve at a time and share the result across field modes.
    with _LOCK:
        if key not in _CACHE:
            res, _ = simulate(spec.preset_id, re=re, steps=steps, aoa_deg=angle)
            _CACHE[key] = res
            while len(_CACHE) > 8:
                _CACHE.popitem(last=False)
        _CACHE.move_to_end(key)
        return _CACHE[key]


def build_studio_html() -> str:
    options = "\n".join(
        f'<option value="{s.preset_id}">{s.title} ({s.preset_id})</option>' for s in list_presets()
    )
    defaults = {
        s.preset_id: {
            "re": s.re,
            "steps": s.steps,
            "aoa": s.aoa_deg,
            "mode": s.field_mode,
        }
        for s in list_presets()
    }
    return (
        """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>fluidjet studio</title>
<style>
 :root { --bg:#04050a; --panel:#090b12; --border:#282e42; --text:#e8eefa; --muted:#828ea8; --accent:#3ce6ff; --amber:#ffaa46; }
 * { box-sizing:border-box; }
 body { margin:0; font-family: ui-monospace, Menlo, monospace; background:var(--bg); color:var(--text); }
 header { padding:14px 22px; border-bottom:1px solid var(--border); display:flex; justify-content:space-between; align-items:center; }
 header h1 { margin:0; font-size:16px; letter-spacing:.1em; } header span { color:var(--accent); font-size:12px; }
 main { display:grid; grid-template-columns:300px 1fr; gap:16px; padding:16px 22px; max-width:1460px; margin:0 auto; }
 .panel { background:var(--panel); border:1px solid var(--border); border-radius:10px; padding:16px; }
 label { display:flex; justify-content:space-between; font-size:12px; color:var(--muted); margin-top:14px; }
 label strong { color:var(--accent); }
 select, input[type=range] { width:100%; margin-top:6px; }
 select { background:#06070d; color:var(--text); border:1px solid var(--border); border-radius:6px; padding:7px; }
 input[type=range] { accent-color: var(--amber); }
 .row { display:flex; gap:8px; }
 button, a.btn { margin-top:14px; flex:1; text-align:center; padding:9px; background:#10162a; color:var(--accent); border:1px solid var(--accent); border-radius:6px; cursor:pointer; font-family:inherit; font-weight:bold; text-decoration:none; font-size:12px; }
 .preview img { width:100%; border-radius:8px; border:1px solid var(--border); display:block; background:#000; }
 #status { font-size:11px; color:var(--muted); margin-top:10px; }
 pre { font-size:11px; color:var(--muted); white-space:pre-wrap; max-height:220px; overflow:auto; }

@media (max-width: 920px) {
  header { flex-wrap: wrap; gap: 8px; padding: 14px; }
  main { grid-template-columns: minmax(0, 1fr); padding: 12px; gap: 12px; }
  main > *, label, input, select { min-width: 0; }
  .row { flex-wrap: wrap; }
  pre { overflow-wrap: anywhere; }
}

:root { color-scheme: dark; }
select {
  -webkit-appearance: none;
  appearance: none;
  min-width: 0;
  max-width: 100%;
  padding-right: 30px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
  background-image: linear-gradient(45deg, transparent 50%, currentColor 51%),
                    linear-gradient(135deg, currentColor 50%, transparent 51%);
  background-position: right 15px center, right 10px center;
  background-size: 5px 5px;
  background-repeat: no-repeat;
}
@media (forced-colors: active) {
  select { appearance: auto; background-image: none; padding-right: 0; }
}
</style></head><body>
<header><h1>FLUIDJET STUDIO</h1><span>D2Q9 Lattice-Boltzmann &middot; Vorticity &middot; Vortex Shedding &middot; CD / CL</span></header>
<main>
 <section class="panel">
  <label for="preset">Preset</label>
  <select id="preset">"""
        + options
        + """</select>
  <label for="re">Reynolds Number (Re) <strong id="v_re"></strong></label>
  <input id="re" type="range" min="10" max="10000" step="10"/>
  <label for="steps">Steps <strong id="v_steps"></strong></label>
  <input id="steps" type="range" min="200" max="12000" step="100"/>
  <label for="mode">Field Mode</label>
  <select id="mode"><option value="vorticity">Vorticity</option><option value="speed">Speed</option><option value="pressure">Pressure</option></select>
  <label for="aoa">Angle of Attack (deg) <strong id="v_aoa"></strong></label>
  <input id="aoa" type="range" min="-10" max="30" step="1"/>
  <div class="row"><button id="run">Simulate</button></div>
  <div class="row"><a class="btn" id="png">Export PNG</a><a class="btn" id="json">Export JSON</a></div>
  <div id="status">Ready.</div>
  <pre id="tele"></pre>
 </section>
 <section class="panel preview"><img id="view" alt="fluidjet preview"/></section>
</main>
<script>
const D = """
        + json.dumps(defaults)
        + """;
const $ = (id) => document.getElementById(id);
function sync() { for (const k of ["re","steps","aoa"]) $("v_"+k).textContent = $(k).value; }
function query() { const p = new URLSearchParams({preset:$("preset").value, re:$("re").value, steps:$("steps").value, aoa:$("aoa").value, mode:$("mode").value}); return p.toString(); }
function loadDefaults() { const d = D[$("preset").value]; $("re").value = d.re; $("steps").value = d.steps; $("aoa").value = d.aoa; $("mode").value = d.mode; sync(); }
let generation = 0;
async function run() {
  const current = ++generation;
  $("tele").textContent = "";
  $("png").removeAttribute("href");
  $("json").removeAttribute("href");
  $("status").textContent = "Simulating on CPU...";
  const q = query(); const t0 = performance.now();
  try {
    const response = await fetch("/api/telemetry?" + q);
    const data = await response.json();
    if (!response.ok) throw new Error(data.error);
    if (current !== generation) return;
    const img = new Image();
    img.src = "/api/render?" + q;
    await img.decode();
    if (current !== generation) return;
    $("view").src = img.src;
    delete data.history;
    $("tele").textContent = JSON.stringify(data, null, 1);
    $("png").href = "/api/render?download=1&" + q;
    $("json").href = "/api/telemetry?" + q;
    $("status").textContent = "Done in " + ((performance.now()-t0)/1000).toFixed(1) + " s";
  } catch (error) {
    if (current === generation) $("status").textContent = "Simulation failed. " + error.message;
  }
}
$("preset").onchange = () => { loadDefaults(); run(); };
for (const k of ["re","steps","aoa"]) $(k).oninput = sync;
$("mode").onchange = run;
$("run").onclick = run;
loadDefaults(); run();
</script></body></html>"""
    )


def make_handler():
    html_bytes = build_studio_html().encode("utf-8")

    class StudioHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args) -> None:  # quiet
            pass

        def _send(self, body: bytes, ctype: str, filename: str | None = None, status=HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            qs = parse_qs(parsed.query)
            if parsed.path in ("/", "/index.html"):
                self._send(html_bytes, "text/html; charset=utf-8")
                return
            if parsed.path in ("/api/render", "/api/telemetry", "/api/analyze"):
                try:
                    p = parse_params(qs)
                    res = get_result(p)
                except ValueError as exc:
                    body = json.dumps({"error": str(exc)}).encode("utf-8")
                    self._send(body, "application/json", status=HTTPStatus.BAD_REQUEST)
                    return
                if parsed.path == "/api/render":
                    img = compose_panel(res, 960, 540, mode=p["mode"])
                    buf = io.BytesIO()
                    img.save(buf, format="PNG")
                    name = f"fluidjet-{p['preset_id']}.png" if "download" in qs else None
                    self._send(buf.getvalue(), "image/png", name)
                    return
                body = json.dumps(res.telemetry(), indent=2).encode("utf-8")
                name = (
                    f"fluidjet-{p['preset_id']}.json" if parsed.path == "/api/telemetry" else None
                )
                self._send(body, "application/json", name)
                return
            if parsed.path == "/api/presets":
                self._send(json.dumps(list(PRESET_ORDER)).encode(), "application/json")
                return
            self.send_error(HTTPStatus.NOT_FOUND)

    return StudioHandler


def serve_studio(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = ThreadingHTTPServer((host, port), make_handler())
    print(f"fluidjet studio listening on http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


__all__ = [
    "build_studio_html",
    "get_preset",
    "make_handler",
    "parse_params",
    "serve_studio",
]
