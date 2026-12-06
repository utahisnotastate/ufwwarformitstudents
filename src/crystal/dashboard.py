
#!/usr/bin/env python3
"""
CRYSTAL-23 LOCAL APEX DASHBOARD (100% Air-Gapped / Zero Cloud / Zero CDN)
Run: uvicorn dashboard:app --host 127.0.0.1 --port 8023
# (from src/crystal/) or: uvicorn crystal.dashboard:app with PYTHONPATH=src
"""

import csv
import io
import os
import sqlite3
from typing import Any, Dict, List

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, PlainTextResponse

DB_PATH = os.environ.get("CRYSTAL_DB", "crystal_apex.sqlite")
app = FastAPI(title="CRYSTAL-23 Apex Bench")


def query_db(sql: str, params: tuple = ()) -> List[Dict[str, Any]]:
    if not os.path.exists(DB_PATH):
        return []
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
    except sqlite3.OperationalError:
        return []
    finally:
        conn.close()


@app.get("/api/telemetry")
def get_telemetry(limit: int = 80) -> Dict[str, Any]:
    sweeps = query_db(
        "SELECT id, ts, sweep_id, fs_hz, fp_hz, q_factor, rm_ohm, lm_mh, cm_ff, c0_pf, "
        "cusum_stat, anomaly FROM crystal_sweeps ORDER BY id DESC LIMIT ?",
        (limit,),
    )
    sweeps.reverse()
    pierce = query_db(
        "SELECT id, ts, pierce_hz, trng_hex FROM pierce_entropy ORDER BY id DESC LIMIT 12"
    )
    return {
        "latest": sweeps[-1] if sweeps else None,
        "history": sweeps,
        "pierce": pierce,
    }


@app.get("/api/export.csv", response_class=PlainTextResponse)
def export_csv() -> str:
    rows = query_db("SELECT * FROM crystal_sweeps ORDER BY id ASC")
    buf = io.StringIO()
    if not rows:
        return "id,ts,sweep_id,fs_hz,fp_hz,q_factor,rm_ohm,lm_mh,cm_ff,c0_pf,cusum_stat,anomaly\n"
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>CRYSTAL-23 // APEX WORLD-A BENCH</title>
<style>
  :root { --bg:#0b0f12; --card:#131a20; --line:#1f2c36; --fg:#d8e6ee; --accent:#2ee6a6; --warn:#ff4d5a; --dim:#7f96a6; }
  * { box-sizing:border-box; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  body { margin:0; padding:18px; background:var(--bg); color:var(--fg); }
  header { display:flex; justify-content:space-between; align-items:center; border-bottom:1px solid var(--line); padding-bottom:10px; margin-bottom:16px; }
  h1 { margin:0; font-size:18px; color:var(--accent); letter-spacing:1px; }
  .badge { padding:4px 10px; border-radius:4px; font-size:12px; font-weight:700; }
  .ok { background:#0d3b2c; color:var(--accent); border:1px solid var(--accent); }
  .alarm { background:#441017; color:var(--warn); border:1px solid var(--warn); }
  .grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:10px; margin-bottom:16px; }
  .card { background:var(--card); border:1px solid var(--line); border-radius:6px; padding:12px; }
  .lbl { font-size:11px; color:var(--dim); text-transform:uppercase; }
  .val { font-size:20px; font-weight:700; margin-top:4px; color:#fff; }
  .panel { background:var(--card); border:1px solid var(--line); border-radius:6px; padding:14px; margin-bottom:14px; }
  svg { width:100%; height:220px; background:#080b0e; border:1px solid var(--line); border-radius:4px; }
  table { width:100%; border-collapse:collapse; font-size:12px; }
  th, td { text-align:left; padding:6px 8px; border-bottom:1px solid var(--line); }
  th { color:var(--dim); }
  a.btn { color:var(--bg); background:var(--accent); text-decoration:none; padding:6px 12px; border-radius:4px; font-weight:700; font-size:12px; }
</style>
</head>
<body>
<header>
  <h1>CRYSTAL-23 APEX VNA // UTAH-OMEGA-23</h1>
  <div>
    <span id="gate" class="badge ok">CUSUM GATE: WAITING</span>
    <a class="btn" href="/api/export.csv" style="margin-left:10px;">EXPORT CSV</a>
  </div>
</header>

<div class="grid">
  <div class="card"><div class="lbl">Series f_s (Hz)</div><div class="val" id="fs">--</div></div>
  <div class="card"><div class="lbl">Parallel f_p (Hz)</div><div class="val" id="fp">--</div></div>
  <div class="card"><div class="lbl">Quality Factor Q</div><div class="val" id="qf">--</div></div>
  <div class="card"><div class="lbl">Motional R_m (Ohm)</div><div class="val" id="rm">--</div></div>
  <div class="card"><div class="lbl">Motional L_m (mH)</div><div class="val" id="lm">--</div></div>
  <div class="card"><div class="lbl">Motional C_m (fF)</div><div class="val" id="cm">--</div></div>
  <div class="card"><div class="lbl">Shunt C_0 (pF)</div><div class="val" id="c0">--</div></div>
  <div class="card"><div class="lbl">Page CUSUM Stat</div><div class="val" id="cs">--</div></div>
</div>

<div class="panel">
  <div class="lbl" style="margin-bottom:8px;">Live Series Resonance Drift &Delta;f_s (Hz relative to baseline)</div>
  <svg id="chart" viewBox="0 0 800 220" preserveAspectRatio="none"></svg>
</div>

<div class="panel">
  <div class="lbl" style="margin-bottom:8px;">Pierce Crystal Oscillator &amp; Whitened Hardware TRNG Feed</div>
  <table>
    <thead><tr><th>Timestamp</th><th>Pierce Freq (Hz)</th><th>Whitened TRNG (64-bit Hex)</th></tr></thead>
    <tbody id="pierce-body"></tbody>
  </table>
</div>

<script>
async function poll() {
  try {
    const r = await fetch('/api/telemetry');
    const d = await r.json();
    if (d.latest) {
      const L = d.latest;
      document.getElementById('fs').textContent = L.fs_hz.toFixed(1);
      document.getElementById('fp').textContent = L.fp_hz.toFixed(1);
      document.getElementById('qf').textContent = Math.round(L.q_factor).toLocaleString();
      document.getElementById('rm').textContent = L.rm_ohm.toFixed(2);
      document.getElementById('lm').textContent = L.lm_mh.toFixed(3);
      document.getElementById('cm').textContent = L.cm_ff.toFixed(2);
      document.getElementById('c0').textContent = L.c0_pf.toFixed(2);
      document.getElementById('cs').textContent = L.cusum_stat.toFixed(2);
      const gate = document.getElementById('gate');
      if (L.anomaly) {
        gate.textContent = 'CUSUM GATE: SHIFT DETECTED';
        gate.className = 'badge alarm';
      } else {
        gate.textContent = 'CUSUM GATE: COHERENT';
        gate.className = 'badge ok';
      }
    }
    const H = d.history || [];
    const svg = document.getElementById('chart');
    if (H.length >= 2) {
      const f0 = H[0].fs_hz;
      const ys = H.map(p => p.fs_hz - f0);
      const ymin = Math.min(...ys, -5), ymax = Math.max(...ys, 5);
      const span = Math.max(ymax - ymin, 1);
      const pts = ys.map((v, i) => {
        const x = (i / (ys.length - 1)) * 780 + 10;
        const y = 205 - ((v - ymin) / span) * 190;
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      }).join(' ');
      const yZero = 205 - ((0 - ymin) / span) * 190;
      svg.innerHTML =
        `<line x1="0" y1="${yZero.toFixed(1)}" x2="800" y2="${yZero.toFixed(1)}" stroke="#263846" stroke-dasharray="4 4"/>` +
        `<polyline fill="none" stroke="#2ee6a6" stroke-width="2" points="${pts}"/>` +
        `<text x="12" y="18" fill="#7f96a6" font-size="11">+${ymax.toFixed(1)} Hz</text>` +
        `<text x="12" y="214" fill="#7f96a6" font-size="11">${ymin.toFixed(1)} Hz</text>`;
    }
    const tbody = document.getElementById('pierce-body');
    tbody.innerHTML = (d.pierce || []).map(p =>
      `<tr><td>${new Date(p.ts * 1000).toLocaleTimeString()}</td>` +
      `<td>${p.pierce_hz.toFixed(2)}</td><td style="color:#2ee6a6">${p.trng_hex}</td></tr>`
    ).join('');
  } catch (e) {}
}
setInterval(poll, 600);
poll();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return HTML_PAGE

