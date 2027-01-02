"""Lightweight read-only live GPU & TMLR training dashboard hosted directly inside the RunPod container."""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

START_TS = time.time()
RATE_HR = float(os.environ.get("PWTP_RATE_HR", "0.22"))
POD_ID = os.environ.get("RUNPOD_POD_ID", "kirqcip3r52h5n")


def clean_logs(path: str = "/workspace/run_all.log", limit: int = 200) -> list[str]:
    p = Path(path)
    if not p.exists():
        return []
    raw = p.read_text(encoding="utf-8", errors="ignore").replace("\r", "\n").splitlines()
    out: list[str] = []
    for ln in raw:
        s = ln.strip()
        if not s:
            continue
        if re.match(r"^[0-9.,]+([kMG]?B|it)\s*\[", s):
            continue
        if re.match(r"^\d+%\|", s):
            continue
        out.append(ln)
    return out[-limit:]


def get_status() -> dict:
    gpu = {"name": "NVIDIA GeForce RTX 3090", "util": 0, "vram_used": 0, "vram_total": 24576, "temp": 0, "power": 0.0}
    try:
        o = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw", "--format=csv,noheader,nounits"],
            text=True, timeout=5,
        ).strip().splitlines()[0].split(",")
        gpu = {
            "name": o[0].strip(), "util": int(float(o[1])), "vram_used": int(float(o[2])),
            "vram_total": int(float(o[3])), "temp": int(float(o[4])), "power": round(float(o[5]), 1),
        }
    except Exception:
        pass
    procs: list[str] = []
    try:
        ps = subprocess.check_output(["bash", "-lc", "ps -eo pid,pcpu,etime,args | grep -E 'tmlr_exp|run_tmlr_suite' | grep -v grep"], text=True, timeout=5)
        procs = [x.strip() for x in ps.splitlines() if x.strip()]
    except Exception:
        pass
    out_files = []
    root = Path("/workspace/out/tmlr_v100")
    if root.exists():
        for f in sorted(root.rglob("*")):
            if f.is_file():
                out_files.append({"name": str(f.relative_to(root)), "mb": round(f.stat().st_size / (1024 * 1024), 2)})
    dl = ""
    p = Path("/workspace/run_all.log")
    if p.exists():
        tail = p.read_text(encoding="utf-8", errors="ignore").replace("\r", "\n").splitlines()[-5:]
        for ln in reversed(tail):
            if "it [" in ln or "MB [" in ln:
                dl = ln.strip()
                break
    try:
        up_min = max(0.0, (time.time() - Path("/proc/1/stat").stat().st_ctime) / 60.0)
    except Exception:
        up_min = (time.time() - START_TS) / 60.0
    return {
        "ok": True, "pod_id": POD_ID, "gpu": gpu, "uptime_min": round(up_min, 1),
        "cost_usd": round(up_min / 60.0 * RATE_HR, 3), "rate_hr": RATE_HR,
        "procs": procs, "files": out_files, "download_status": dl,
        "logs": "\n".join(clean_logs()),
        "ts": time.strftime("%H:%M:%S UTC", time.gmtime()),
    }


HTML = """<!doctype html><html lang="es"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PWTP TMLR v1.0.0 · Dashboard GPU en Vivo (RunPod)</title>
<style>
body{margin:0;background:#0b1120;color:#e2e8f0;font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;padding:18px}
.wrap{max-width:1280px;margin:0 auto}
.top{display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:12px;margin-bottom:16px}
.title{font-size:20px;font-weight:700;color:#f8fafc;display:flex;align-items:center;gap:10px}
.dot{width:11px;height:11px;border-radius:50%;background:#10b981;box-shadow:0 0 10px #10b981}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin-bottom:16px}
.card{background:#111827;border:1px solid #1f2937;border-radius:12px;padding:14px}
.lbl{font-size:11px;text-transform:uppercase;letter-spacing:.06em;color:#94a3b8}
.val{font-size:26px;font-weight:700;margin-top:4px;color:#f8fafc}
.sub{font-size:12px;color:#94a3b8;margin-top:2px}
.bar{height:6px;background:#1f2937;border-radius:99px;margin-top:8px;overflow:hidden}
.fill{height:100%;background:#10b981;transition:width .4s}
.green{color:#34d399}
.panel{background:#111827;border:1px solid #1f2937;border-radius:12px;padding:14px;margin-bottom:14px}
pre{background:#020617;border:1px solid #1e293b;border-radius:8px;padding:12px;overflow:auto;max-height:480px;font-size:12.5px;line-height:1.45;color:#cbd5e1;margin:8px 0 0}
.pill{display:inline-block;background:#0f172a;border:1px solid #334155;border-radius:8px;padding:6px 10px;font-size:12px;margin:4px 6px 0 0;color:#93c5fd}
.dl{font-family:monospace;font-size:12px;color:#fbbf24;margin-top:6px}
</style></head><body><div class="wrap">
<div class="top">
  <div class="title"><span class="dot" id="dot"></span>PWTP · TMLR v1.0.0 Hardening Suite (RunPod Live)</div>
  <div class="sub" id="meta">Conectando...</div>
</div>
<div class="grid">
  <div class="card"><div class="lbl">GPU Activa</div><div class="val" id="gutil">--%</div><div class="sub" id="gname">RTX 3090</div><div class="bar"><div class="fill" id="gbar" style="width:0%"></div></div></div>
  <div class="card"><div class="lbl">VRAM Asignada</div><div class="val" id="vram">-- MiB</div><div class="sub" id="vsub">/ 24,576 MiB</div><div class="bar"><div class="fill" id="vbar" style="width:0%;background:#38bdf8"></div></div></div>
  <div class="card"><div class="lbl">Temperatura / Potencia</div><div class="val" id="pwr">-- W</div><div class="sub" id="tmp">-- °C</div></div>
  <div class="card"><div class="lbl">Costo Vivo ($0.22/h)</div><div class="val green" id="cost">$0.000</div><div class="sub" id="up">-- min</div></div>
</div>
<div class="panel">
  <div class="lbl">Proceso Activo & Artefactos (/workspace/out/tmlr_v100)</div>
  <div id="procs" style="font-family:monospace;font-size:12px;margin-top:6px;color:#a7f3d0">Cargando...</div>
  <div id="dl" class="dl"></div>
  <div id="files" style="margin-top:6px"></div>
</div>
<div class="panel">
  <div class="lbl">Logs Limpios en Vivo (Exp A: 3-Seed MedContinual+PASS &rarr; Exp B: MeZO/FA &rarr; Exp C: 124M FineWeb-Edu Largo)</div>
  <pre id="logs">Esperando logs...</pre>
</div>
</div>
<script>
async function tick(){
  try{
    const r = await fetch('/api/status'); const d = await r.json();
    document.getElementById('dot').style.background='#10b981';
    document.getElementById('meta').textContent = 'Actualizado ' + d.ts + ' · refresco cada 4s';
    document.getElementById('gutil').textContent = d.gpu.util + '%';
    document.getElementById('gname').textContent = d.gpu.name;
    document.getElementById('gbar').style.width = d.gpu.util + '%';
    const vp = Math.round(100 * d.gpu.vram_used / Math.max(1, d.gpu.vram_total));
    document.getElementById('vram').textContent = d.gpu.vram_used.toLocaleString() + ' MiB';
    document.getElementById('vsub').textContent = '/ ' + d.gpu.vram_total.toLocaleString() + ' MiB (' + vp + '%)';
    document.getElementById('vbar').style.width = vp + '%';
    document.getElementById('pwr').textContent = d.gpu.power + ' W';
    document.getElementById('tmp').textContent = d.gpu.temp + ' °C';
    document.getElementById('cost').textContent = '$' + d.cost_usd.toFixed(3);
    document.getElementById('up').textContent = d.uptime_min + ' min · pod ' + d.pod_id;
    document.getElementById('procs').textContent = d.procs.length ? d.procs.join(' | ') : 'IDLE / descargando';
    document.getElementById('dl').textContent = d.download_status ? ('Descarga activa: ' + d.download_status) : '';
    document.getElementById('files').innerHTML = d.files.length ? d.files.map(f=>`<span class="pill">${f.name} (${f.mb} MB)</span>`).join('') : '<span class="sub">Esperando primeros JSONs/checkpoints...</span>';
    const pre = document.getElementById('logs');
    const atBottom = (pre.scrollTop + pre.clientHeight >= pre.scrollHeight - 40);
    pre.textContent = d.logs || 'Iniciando...';
    if(atBottom) pre.scrollTop = pre.scrollHeight;
  }catch(e){ document.getElementById('dot').style.background='#ef4444'; }
}
tick(); setInterval(tick, 4000);
</script></body></html>"""


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.startswith("/api/status"):
            b = json.dumps(get_status()).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        else:
            b = HTML.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)


if __name__ == "__main__":
    print("POD_DASH_LISTENING_8888", flush=True)
    ThreadingHTTPServer(("0.0.0.0", 8888), H).serve_forever()
