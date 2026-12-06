"""Animated dispatch replay: an ambulance driving a real road-graph route (deck.gl).

The page passes the precomputed routes from models/layers/routes.json. Nothing here is
live: the replay plays back one simulated call on fixed free-flow speeds, with the time axis
compressed so a call of about an hour plays in roughly 15 seconds.
"""

from __future__ import annotations

import json
import math

DECK_JS = "https://unpkg.com/deck.gl@9.1.14/dist.min.js"
# OpenStreetMap's standard raster tiles, drawn by deck.gl and tinted dark to match the
# dashboard. (Carto's raster tiles now need an API key; a vector-tile map library does not
# load its tiles inside Streamlit's component iframe.)
TILES = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"


def _km(a: list[float], b: list[float]) -> float:
    lat = math.radians((a[1] + b[1]) / 2)
    dx = (b[0] - a[0]) * 111.32 * math.cos(lat)
    dy = (b[1] - a[1]) * 110.57
    return math.hypot(dx, dy)


def timed(route: list[list[float]], start: float, minutes: float) -> list[float]:
    """Timestamps along a route, spreading the drive time in proportion to distance."""
    if len(route) < 2:
        return [start] * len(route)
    cum = [0.0]
    for a, b in zip(route[:-1], route[1:], strict=True):
        cum.append(cum[-1] + _km(a, b))
    total = cum[-1] or 1.0
    return [round(start + minutes * c / total, 4) for c in cum]


def build_timeline(scene: dict, plan: dict, hospital: dict, *, dispatch_min: float,
                   on_scene_min: float, speed: float) -> dict:
    """Phases of one call in simulated minutes, from the call to hospital arrival."""
    to_scene = plan["minutes"] / speed
    to_hosp = hospital["minutes"] / speed
    t1 = dispatch_min
    t2 = t1 + to_scene
    t3 = t2 + on_scene_min
    t4 = t3 + to_hosp
    route1 = plan["route"] if len(plan["route"]) > 1 else [plan["route"][0]] * 2
    route2 = hospital["route"] if len(hospital["route"]) > 1 else [hospital["route"][0]] * 2
    return {"t": [0, t1, t2, t3, t4], "leg1": {"path": route1, "ts": timed(route1, t1, to_scene)},
            "leg2": {"path": route2, "ts": timed(route2, t3, to_hosp)}}


def map_label(name: str, fallback: str) -> str:
    """deck.gl's text layer cannot shape Arabic script, so such names get a plain label on
    the map (the page shows the full name beside it)."""
    return name if name and name.isascii() else fallback


def replay_html(scene: dict, plan: dict, hospital: dict, *, compare: dict | None = None,
                dispatch_min: float = 2.0, on_scene_min: float = 15.0, speed: float = 1.0,
                height: int = 560, base_label: str = "Base") -> str:
    tl = build_timeline(scene, plan, hospital, dispatch_min=dispatch_min,
                        on_scene_min=on_scene_min, speed=speed)
    data = {"scene": [scene["lon"], scene["lat"]], "sceneName": f"Crash place, {scene['caza']}",
            "base": [plan["base"]["lon"], plan["base"]["lat"]],
            "baseName": map_label(base_label, "Base"),
            "hosp": [hospital["lon"], hospital["lat"]],
            "hospName": map_label(hospital["name"], "Hospital"),
            "compare": compare["route"] if compare and len(compare["route"]) > 1 else None,
            **tl}
    return (TEMPLATE.replace("__DATA__", json.dumps(data, ensure_ascii=False))
            .replace("__HEIGHT__", str(height)).replace("__DECK__", DECK_JS)
            .replace("__TILES__", TILES))


TEMPLATE = """<!DOCTYPE html><html><head><meta charset="utf-8">
<script src="__DECK__"></script>
<style>
html,body{margin:0;height:100%;background:#0B1220;font-family:"Source Sans Pro",
 "Segoe UI",sans-serif;color:#E6EAF0}
#map{position:absolute;inset:0;height:__HEIGHT__px;border-radius:12px;overflow:hidden}
.hud{position:absolute;top:12px;left:12px;background:rgba(19,28,46,.92);
 border:1px solid #22304A;border-radius:12px;padding:12px 14px;min-width:230px;z-index:5}
.hud .ph{font-size:11px;letter-spacing:.08em;text-transform:uppercase;color:#93A1B5}
.hud .st{font-size:18px;font-weight:700;margin:2px 0 6px}
.hud .row{display:flex;justify-content:space-between;font-size:13px;margin:3px 0;gap:14px}
.hud .row span:first-child{color:#93A1B5}
.bar{height:5px;background:#1B2740;border-radius:3px;margin-top:8px}
.bar div{height:5px;border-radius:3px;background:linear-gradient(90deg,#3D8BFD,#00B894)}
.ctl{position:absolute;bottom:14px;left:12px;z-index:5;display:flex;gap:6px}
.ctl button{background:#131C2E;color:#E6EAF0;border:1px solid #22304A;border-radius:8px;
 padding:5px 12px;font-size:13px;cursor:pointer}
.leg{position:absolute;bottom:14px;right:12px;z-index:5;background:rgba(19,28,46,.9);
 border:1px solid #22304A;border-radius:10px;padding:8px 10px;font-size:12px;line-height:1.7}
.dot{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:6px}
.att{position:absolute;top:8px;right:10px;z-index:5;font-size:10px;color:#93A1B5;
 background:rgba(11,18,32,.7);padding:1px 6px;border-radius:4px}
.err{position:absolute;inset:0;display:none;align-items:center;justify-content:center;
 color:#93A1B5;font-size:14px;text-align:center;padding:30px}
</style></head><body>
<div id="map"></div>
<div class="hud"><div class="ph">Simulated call · replay</div>
<div class="st" id="st">Call received</div>
<div class="row"><span>Clock</span><span id="clk">T+00:00</span></div>
<div class="row"><span>ETA to scene</span><span id="eta1">-</span></div>
<div class="row"><span>ETA to hospital</span><span id="eta2">-</span></div>
<div class="bar"><div id="prog" style="width:0%"></div></div></div>
<div class="ctl"><button id="pp">Pause</button><button id="rs">Replay</button></div>
<div class="leg"><div><span class="dot" style="background:#3D8BFD"></span>Base to scene</div>
<div><span class="dot" style="background:#00B894"></span>Scene to hospital</div>
<div id="lgc" style="display:none"><span class="dot" style="background:#7B8794"></span>
Current base route</div>
<div><span class="dot" style="background:#F4623A"></span>Crash place</div></div>
<div class="att">Map data &copy; OpenStreetMap contributors</div>
<div class="err" id="err">The map needs internet access to load its base map and deck.gl.
The timings beside it do not.</div>
<script>
const D = __DATA__;
const T = D.t, END = T[4], PLAY_S = 15;
const fmt = m => { m = Math.max(0, m); const s = Math.round(m*60);
  return String(Math.floor(s/60)).padStart(2,'0')+':'+String(s%60).padStart(2,'0'); };
// Base and scene closer than ~300 m share one label.
const near = (a, b) => Math.abs(a[0]-b[0]) < 0.003 && Math.abs(a[1]-b[1]) < 0.003;
function pos(leg, t){ const p = leg.path, ts = leg.ts;
  if (t <= ts[0]) return p[0]; if (t >= ts[ts.length-1]) return p[p.length-1];
  let i = 1; while (ts[i] < t) i++;
  const f = (t - ts[i-1]) / ((ts[i] - ts[i-1]) || 1);
  return [p[i-1][0] + f*(p[i][0]-p[i-1][0]), p[i-1][1] + f*(p[i][1]-p[i-1][1])]; }
try {
  const all = [...D.leg1.path, ...D.leg2.path, ...(D.compare || [])];
  const lons = all.map(p=>p[0]), lats = all.map(p=>p[1]);
  const el = document.getElementById('map');
  const fit = new deck.WebMercatorViewport({width: el.clientWidth, height: el.clientHeight})
    .fitBounds([[Math.min(...lons), Math.min(...lats)], [Math.max(...lons), Math.max(...lats)]],
               {padding: {top: 80, bottom: 130, left: 290, right: 170}});
  const view = {longitude: fit.longitude, latitude: fit.latitude,
                zoom: Math.min(fit.zoom, 15), pitch: 0, bearing: 0};
  const basemap = new deck.TileLayer({id: 'tiles', data: '__TILES__'.replace('{s}', 'a'),
    minZoom: 0, maxZoom: 19, tileSize: 256,
    renderSubLayers: props => { const b = props.tile.boundingBox;
      return new deck.BitmapLayer(props, {data: null, image: props.data,
        bounds: [b[0][0], b[0][1], b[1][0], b[1][1]], desaturate: 1,
        tintColor: [62, 72, 96]}); }});
  const overlay = new deck.Deck({parent: el, initialViewState: view, controller: true,
    layers: [basemap]});
  if (D.compare) document.getElementById('lgc').style.display='block';
  let t0 = performance.now(), paused = false, pauseAt = 0;
  document.getElementById('pp').onclick = e => { paused = !paused;
    if (paused) pauseAt = performance.now(); else t0 += performance.now() - pauseAt;
    e.target.textContent = paused ? 'Play' : 'Pause'; };
  document.getElementById('rs').onclick = () => { t0 = performance.now(); paused = false;
    document.getElementById('pp').textContent = 'Pause'; };
  function frame(){
    const now = paused ? pauseAt : performance.now();
    const real = ((now - t0) / 1000) % (PLAY_S + 2.5);
    const t = Math.min(END, real / PLAY_S * END);
    let amb, st;
    if (t < T[1]) { amb = D.base; st = 'Dispatching unit'; }
    else if (t < T[2]) { amb = pos(D.leg1, t); st = 'En route to scene'; }
    else if (t < T[3]) { amb = D.scene; st = 'On scene'; }
    else if (t < T[4]) { amb = pos(D.leg2, t); st = 'Transporting to hospital'; }
    else { amb = D.hosp; st = 'Arrived at hospital'; }
    document.getElementById('st').textContent = st;
    document.getElementById('clk').textContent = 'T+' + fmt(t);
    document.getElementById('eta1').textContent = t < T[2] ? fmt(T[2]-t) + ' min' : 'arrived';
    document.getElementById('eta2').textContent = t < T[4] ? fmt(T[4]-t) + ' min' : 'arrived';
    document.getElementById('prog').style.width = (100*t/END).toFixed(1) + '%';
    const pulse = 1 + 0.35*Math.sin(now/180);
    const layers = [];
    if (D.compare) layers.push(new deck.PathLayer({id:'cmp', data:[{path:D.compare}],
      getPath:d=>d.path, getColor:[123,135,148,150], widthMinPixels:3, getDashArray:[3,2]}));
    layers.push(
      new deck.PathLayer({id:'r1', data:[{path:D.leg1.path}], getPath:d=>d.path,
        getColor:[61,139,253,70], widthMinPixels:5, capRounded:true, jointRounded:true}),
      new deck.PathLayer({id:'r2', data:[{path:D.leg2.path}], getPath:d=>d.path,
        getColor:[0,184,148,70], widthMinPixels:5, capRounded:true, jointRounded:true}),
      new deck.TripsLayer({id:'t1', data:[D.leg1], getPath:d=>d.path, getTimestamps:d=>d.ts,
        getColor:[61,139,253], widthMinPixels:5, trailLength:END, currentTime:t,
        capRounded:true, jointRounded:true}),
      new deck.TripsLayer({id:'t2', data:[D.leg2], getPath:d=>d.path, getTimestamps:d=>d.ts,
        getColor:[0,184,148], widthMinPixels:5, trailLength:END, currentTime:t,
        capRounded:true, jointRounded:true}),
      new deck.ScatterplotLayer({id:'pts', data:[
          {p:D.scene, c:[244,98,58,90], r:22*pulse}, {p:D.scene, c:[244,98,58], r:8},
          {p:D.base, c:[61,139,253], r:8}, {p:D.hosp, c:[0,184,148], r:8}],
        getPosition:d=>d.p, getFillColor:d=>d.c, getRadius:d=>d.r, radiusUnits:'pixels',
        stroked:true, getLineColor:[11,18,32], lineWidthMinPixels:1,
        updateTriggers:{getRadius:[pulse]}}),
      new deck.ScatterplotLayer({id:'amb', data:[{p:amb}], getPosition:d=>d.p,
        getFillColor:[255,255,255], getRadius:7, radiusUnits:'pixels', stroked:true,
        getLineColor:[244,98,58], lineWidthMinPixels:3}),
      new deck.TextLayer({id:'lbl', data:[
          ...(near(D.base, D.scene) ? [] : [{p:D.base,t:D.baseName}]),
          {p:D.hosp,t:D.hospName}, {p:D.scene,t:D.sceneName}],
        getPosition:d=>d.p, getText:d=>d.t, getSize:13, getColor:[230,234,240],
        getPixelOffset:[0,-20], fontFamily:'Segoe UI, sans-serif', characterSet:'auto',
        outlineWidth:3, outlineColor:[11,18,32], fontSettings:{sdf:true}}));
    overlay.setProps({layers: [basemap, ...layers]});
    requestAnimationFrame(frame);
  }
  requestAnimationFrame(frame);
} catch (e) { const el = document.getElementById('err'); el.style.display = 'flex';
  el.textContent += ' (' + e + ')'; }
</script></body></html>"""
