"""Serve Aurea training metrics for a single run on localhost."""
import argparse
import json
import os
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


BRAND = Path(__file__).resolve().parent.parent / "brand"


PAGE = """<!doctype html><html lang="en-US"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Aurea | Training</title>
<link rel="icon" href="favicon.svg" type="image/svg+xml">
<link rel="stylesheet" href="tokens.css">
<style>
*{box-sizing:border-box}body{margin:0;background:var(--obsidian);color:var(--ivory);font:16px var(--functional)}
main{max-width:1050px;margin:auto;padding:clamp(22px,5vw,64px)}
header,section{border-bottom:1px solid var(--graphite);padding:0 0 24px;margin-bottom:24px}
header{display:flex;justify-content:space-between;gap:16px;align-items:center}
.brand{width:124px;height:auto;display:block}
h1{font-family:var(--editorial);font-weight:400;font-size:clamp(38px,8vw,76px);letter-spacing:-.045em;margin:0 0 16px;line-height:1}
h2{font-size:20px;margin-top:0}.muted,small{color:var(--stone)}
strong{font-family:var(--computational);color:var(--aureate)}
progress{display:block;width:100%;height:9px;border:0;appearance:none;background:var(--graphite);margin:18px 0}
progress::-webkit-progress-bar{background:var(--graphite)}progress::-webkit-progress-value{background:var(--aureate)}
progress::-moz-progress-bar{background:var(--aureate)}.stats{display:flex;gap:12px 32px;flex-wrap:wrap}
canvas{display:block;width:100%;height:200px}table{width:100%;border-collapse:collapse}
th,td{text-align:left;padding:8px;border-bottom:1px solid var(--graphite);overflow-wrap:anywhere}
</style>
<main><header><img class="brand" src="aurea.svg" width="124" height="26" alt="Aurea"><small id="connection" role="status">Connecting…</small></header>
<section><p class="muted" id="model"></p><h1>Training</h1><strong id="steps"></strong>
<progress id="progress" aria-label="Training progress"></progress>
<div class="stats" id="stats"></div></section>
<section><h2>Training loss</h2><p id="loss" class="muted"></p>
<canvas id="chart" role="img" aria-label="Training loss by step"></canvas></section>
<section><h2>Validation benchmark</h2><p id="benchmark" class="muted"></p>
<table id="results" hidden><thead><tr><th>Metric</th><th>Base</th><th>Fine tuned</th></tr></thead><tbody></tbody></table></section>
</main>
<script>
const byId = id => document.getElementById(id);
const theme = getComputedStyle(document.documentElement);
const format = value => Number.isFinite(value) ? new Intl.NumberFormat('en-US',{maximumFractionDigits:4}).format(value) : '—';
function plot(points){
 const canvas=byId('chart'), scale=devicePixelRatio, w=canvas.clientWidth,h=canvas.clientHeight;
 if(!w)return;
 canvas.width=w*scale;canvas.height=h*scale;
 const ctx=canvas.getContext('2d');ctx.scale(scale,scale);
 if(!points.length)return;
 const start=points[0][0], end=points.at(-1)[0], values=points.map(p=>p[1]);
 const lo=Math.min(...values),hi=Math.max(...values);
 ctx.font='12px monospace';ctx.fillStyle=theme.getPropertyValue('--stone').trim();
 for(const fraction of [0,.5,1]){
   const y=14+fraction*(h-42);ctx.fillText(format(hi-fraction*(hi-lo)),0,y+4);
   ctx.strokeStyle=theme.getPropertyValue('--graphite').trim();ctx.beginPath();ctx.moveTo(68,y);ctx.lineTo(w-8,y);ctx.stroke();
 }
 ctx.fillText(String(start),68,h-8);if(end!==start){ctx.textAlign='right';ctx.fillText(String(end),w-8,h-8);}
 ctx.strokeStyle=theme.getPropertyValue('--aureate').trim();ctx.fillStyle=theme.getPropertyValue('--aureate').trim();ctx.lineWidth=2;ctx.beginPath();
 points.forEach(([step,loss],i)=>{
   const x=68+(step-start)/Math.max(1,end-start)*(w-76);
   const y=14+(hi-loss)/(hi-lo||1)*(h-42);
   if(points.length===1)ctx.fillRect(x-2,y-2,4,4);else if(i)ctx.lineTo(x,y);else ctx.moveTo(x,y);
 });ctx.stroke();
}
async function update(){
 try{
  const response=await fetch('data',{cache:'no-store',signal:AbortSignal.timeout(8000)});
  if(!response.ok)throw Error(response.status);
  const d=await response.json(), cfg=d.config, last=d.last, step=d.completed.step??last.step??0;
  byId('connection').textContent='Updated at '+new Date().toLocaleTimeString('en-US');
  byId('model').textContent=[cfg.model,d.name].filter(Boolean).join(' / ');
  byId('steps').textContent=format(step)+' / '+format(cfg.max_steps)+' steps';
  byId('progress').max=cfg.max_steps||1;byId('progress').value=step;
  const stepsThisSession=step-d.session_start_step;
  const eta=stepsThisSession>0&&last.elapsed_seconds&&cfg.max_steps>step?(cfg.max_steps-step)*last.elapsed_seconds/stepsThisSession/60:null;
  byId('stats').textContent=[
   'Batch '+format(cfg.batch_size),
   'Peak VRAM '+format((d.completed.cuda_peak_allocated_bytes??last.cuda_peak_bytes)/1073741824)+' GiB',
   ...(eta?['~'+format(Math.round(eta))+' min remaining']:[]),
   ...(d.completed.step?['Training complete']:[])
  ].join('   ·   ');
  byId('loss').textContent=d.loss.length?'Latest value: '+format(d.loss.at(-1)[1]):'Waiting for the first record.';
  plot(d.loss);
  const {base,adapter}=d.evaluation;
  byId('benchmark').textContent=base&&adapter?format(base.count)+' validation samples':'Waiting for benchmark results.';
  if(base&&adapter){
   const metrics=[['Exact match',100*(base.means.exact_match??0),100*(adapter.means.exact_match??0),'%'],
   ['Mean latency',base.means.latency_seconds,adapter.means.latency_seconds,' s'],
   ['Tokens per second',base.tokens_per_engine_second,adapter.tokens_per_engine_second,'']];
   byId('results').tBodies[0].replaceChildren(...metrics.map(([label,a,b,unit])=>{
    const row=document.createElement('tr');
    for(const value of [label,format(a)+unit,format(b)+unit])row.insertCell().textContent=value;
    return row;
   }));byId('results').hidden=false;
  }
 }catch{byId('connection').textContent='Disconnected. Retrying…';}
 finally{setTimeout(update,5000);}
}
update();
</script></html>"""


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def snapshot(run):
    loss = {}
    last = {}
    session_start_step = 0
    try:
        with (run / "telemetry.jsonl").open() as stream:
            for line in stream:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if event["event"] == "optimizer_step":
                    if event.get("elapsed_seconds", 0) < last.get("elapsed_seconds", 0):
                        session_start_step = event["step"] - 1
                    last = event
                value = event.get("metrics", {}).get("loss")
                if isinstance(value, (int, float)):
                    loss[event["step"]] = value
    except FileNotFoundError:
        pass
    return {
        "name": run.name,
        "config": read_json(run / "training-config.json"),
        "completed": read_json(run / "completed.json"),
        "evaluation": read_json(run / "evaluation.json"),
        "last": last,
        "session_start_step": session_start_step,
        "loss": sorted(loss.items())[-500:],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--active-run-file", type=Path)
    args = parser.parse_args()
    if not args.run.is_dir():
        parser.error("run directory does not exist")
    route = "/" + (os.environ.get("LACUNA_DASHBOARD_KEY") or secrets.token_urlsafe(24)) + "/"

    assets = {
        route + "tokens.css": (BRAND / "tokens.css", "text/css; charset=utf-8"),
        route + "aurea.svg": (BRAND / "assets/logos/horizontal-negative.svg", "image/svg+xml"),
        route + "favicon.svg": (BRAND / "assets/logos/favicon.svg", "image/svg+xml"),
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == route:
                body, kind = PAGE, "text/html; charset=utf-8"
            elif self.path in assets:
                asset, kind = assets[self.path]
                body = asset.read_text()
            elif self.path == route + "data":
                run = args.run
                if args.active_run_file:
                    active = read_json(args.active_run_file).get("run")
                    if isinstance(active, str) and active not in {".", ".."} and Path(active).name == active:
                        candidate = run.parent / active
                        if candidate.is_dir():
                            run = candidate
                body = json.dumps(snapshot(run))
                kind = "application/json"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body.encode())

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(json.dumps({"port": server.server_port, "route": route}), flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
