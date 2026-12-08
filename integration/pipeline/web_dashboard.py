"""
pipeline/web_dashboard.py -- OPTIONAL live monitoring web page (enabled with --web; nothing imports this otherwise).

Standard library only (http.server), no extra packages. Serves, from the machine that runs the pipeline:

  /                 the dashboard page (responsive: PC or phone)
  /video.mjpg       live annotated video (MJPEG)  - only encoded while somebody is watching
  /events           Server-Sent Events: the newest fusion event (state, fused/smoothed score, DL/AST/ML scores,
                    weights, score age, lag, alert counters), ~3 updates per second
  /api/history      last 60 s of the smoothed score + alert times (so a page reload keeps its chart)
  /api/alerts       last 50 alerts (time, scores)      /alert/<id>.jpg   snapshot taken when the alert fired

Everything is read from the same DisplayState that the --display window uses; the dashboard never touches the
models, the fusion or the scheduler.

Access control: a random token is generated at start (or use --web-token). Open  http://<pc-ip>:<port>/?token=<token>
once; the browser keeps it in a cookie. This is plain HTTP, so it is meant for a trusted LAN only - anyone who can
sniff the network could read the token. For anything wider, put it behind a VPN or an HTTPS reverse proxy.
"""

import hmac
import http.server
import json
import os
import secrets
import socket
import socketserver
import threading
import time
import urllib.parse
from http.cookies import SimpleCookie

import cv2

import config
from pipeline.live_display import LiveDisplay

PAGE = r'''<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Violence Detection Monitor</title>
<style>
:root{
  --bg:#f4f4f2; --card:#ffffff; --ink:#0b0b0b; --ink2:#52514e; --line:#dddcd7; --track:#e6e5e0;
  --fused:#2a78d6; --dl:#eb6834; --ast:#1baf7a; --ml:#eda100;
  --s-mon:#2e9b4e; --s-watch:#eda100; --s-warn:#e8742a; --s-danger:#d93636;
}
@media (prefers-color-scheme: dark){
  :root:not([data-theme="light"]){ --bg:#111111; --card:#1b1b1a; --ink:#f2f2ef; --ink2:#a7a69f; --line:#2f2f2c; --track:#2c2c2a; }
}
:root[data-theme="dark"]{ --bg:#111111; --card:#1b1b1a; --ink:#f2f2ef; --ink2:#a7a69f; --line:#2f2f2c; --track:#2c2c2a; }
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.4 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
header{display:flex;align-items:center;gap:12px;padding:12px 16px;border-bottom:1px solid var(--line);background:var(--card);position:sticky;top:0;z-index:5}
header h1{font-size:16px;margin:0;font-weight:650;flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.pill{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:600;background:var(--track);color:var(--ink2)}
.dot{width:8px;height:8px;border-radius:50%;background:var(--ink2)}
.pill.ok .dot{background:var(--s-mon)} .pill.bad .dot{background:var(--s-danger)}
main{max-width:1280px;margin:0 auto;padding:16px;display:grid;gap:16px;grid-template-columns:minmax(0,1.6fr) minmax(0,1fr)}
@media (max-width:900px){ main{grid-template-columns:minmax(0,1fr)} }
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px}
.card h2{margin:0 0 10px;font-size:12px;letter-spacing:.06em;text-transform:uppercase;color:var(--ink2);font-weight:650}
#videoWrap{position:relative;border-radius:12px;overflow:hidden;background:#000;border:4px solid var(--s-mon);transition:border-color .2s}
#videoWrap img{display:block;width:100%;height:auto;min-height:180px;object-fit:contain}
#alertBanner{position:absolute;left:0;right:0;bottom:0;padding:10px 14px;background:var(--s-danger);color:#fff;font-weight:700;text-align:center;display:none;letter-spacing:.03em}
#alertBanner.on{display:block;animation:blink 1s steps(2,start) infinite}
@keyframes blink{50%{opacity:.55}}
.state{display:flex;align-items:center;justify-content:space-between;gap:12px;border-radius:10px;padding:12px 16px;color:#fff;background:var(--s-mon);transition:background .2s}
.state b{font-size:24px;letter-spacing:.02em}
.state span{font-size:13px;opacity:.95}
.row{margin-top:14px}
.rowhead{display:flex;justify-content:space-between;align-items:baseline;gap:8px;font-size:14px}
.rowhead b{font-variant-numeric:tabular-nums;font-size:15px}
.rowhead .nm{display:flex;align-items:center;gap:8px;font-weight:600}
.sw{width:10px;height:10px;border-radius:3px;display:inline-block}
.bar{position:relative;height:14px;border-radius:7px;background:var(--track);margin-top:6px;overflow:visible}
.bar>i{position:absolute;left:0;top:0;bottom:0;border-radius:7px;width:0;transition:width .25s}
.bar>u{position:absolute;top:-3px;bottom:-3px;width:2px;background:var(--ink);opacity:.55;text-decoration:none}
.bar.big{height:20px;border-radius:10px}.bar.big>i{border-radius:10px}
.meta{font-size:12px;color:var(--ink2);margin-top:5px;min-height:16px}
.meta .warn{color:var(--s-warn);font-weight:600}
.scale{position:relative;height:14px;font-size:11px;color:var(--ink2)}
.scale span{position:absolute;transform:translateX(-50%)}
canvas{width:100%;height:170px;display:block}
.stats{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}
.stat{background:var(--bg);border-radius:8px;padding:8px 10px}
.stat small{display:block;color:var(--ink2);font-size:11px;text-transform:uppercase;letter-spacing:.05em}
.stat b{font-size:18px;font-variant-numeric:tabular-nums}
#alerts{list-style:none;margin:0;padding:0;display:grid;gap:10px;max-height:420px;overflow:auto}
#alerts li{display:grid;grid-template-columns:96px 1fr;gap:10px;align-items:center;border:1px solid var(--line);border-radius:10px;padding:8px}
#alerts img{width:96px;height:54px;object-fit:cover;border-radius:6px;background:#000}
#alerts .t{font-weight:650}
#alerts .d{font-size:12px;color:var(--ink2)}
.empty{color:var(--ink2);font-size:13px;padding:6px 0}
label.opt{display:flex;align-items:center;gap:8px;font-size:13px;color:var(--ink2);cursor:pointer}
.legend{display:flex;gap:14px;flex-wrap:wrap;margin-top:8px;font-size:12px;color:var(--ink2)}
.legend i{display:inline-block;width:14px;height:3px;border-radius:2px;vertical-align:middle;margin-right:5px}
</style>
</head>
<body>
<header>
  <h1>Violence Detection Monitor</h1>
  <span class="pill" id="conn"><span class="dot"></span><span id="connTxt">connecting…</span></span>
</header>
<main>
  <section style="display:grid;gap:16px;align-content:start">
    <div id="videoWrap"><img id="video" alt="live video" src="/video.mjpg"><div id="alertBanner">ALERT — VIOLENCE DETECTED</div></div>
    <div class="card">
      <h2>Smoothed fused score — last 60 s</h2>
      <canvas id="chart"></canvas>
      <div class="legend"><span><i style="background:var(--fused)"></i>fused (smoothed)</span><span><i style="background:var(--ink2);height:1px"></i>0.35 / alert threshold</span><span>▼ alert</span></div>
    </div>
  </section>
  <section style="display:grid;gap:16px;align-content:start">
    <div class="card">
      <div class="state" id="state"><b id="stateName">STARTING</b><span id="stateSub">waiting for first score</span></div>
      <div class="row">
        <div class="rowhead"><span class="nm"><i class="sw" style="background:var(--fused)"></i>Fused (smoothed)</span><b id="fusedV">--</b></div>
        <div class="bar big"><i id="fusedB" style="background:var(--fused)"></i><u id="t1"></u><u id="t2"></u></div>
        <div class="scale"><span id="s1">0.35</span><span id="s2">0.55</span></div>
        <div class="meta" id="fusedM">&nbsp;</div>
      </div>
      <div class="row" data-m="dl"><div class="rowhead"><span class="nm"><i class="sw" style="background:var(--dl)"></i>DL — video (R3D-18)</span><b>--</b></div><div class="bar"><i style="background:var(--dl)"></i><u class="th"></u></div><div class="meta">&nbsp;</div></div>
      <div class="row" data-m="ast"><div class="rowhead"><span class="nm"><i class="sw" style="background:var(--ast)"></i>AST — audio</span><b>--</b></div><div class="bar"><i style="background:var(--ast)"></i><u class="th"></u></div><div class="meta">&nbsp;</div></div>
      <div class="row" data-m="ml"><div class="rowhead"><span class="nm"><i class="sw" style="background:var(--ml)"></i>ML — classical</span><b>--</b></div><div class="bar"><i style="background:var(--ml)"></i><u class="th"></u></div><div class="meta">&nbsp;</div></div>
    </div>
    <div class="card">
      <h2>System</h2>
      <div class="stats">
        <div class="stat"><small>Fusion events</small><b id="stEv">0</b></div>
        <div class="stat"><small>Score lag</small><b id="stLag">--</b></div>
        <div class="stat"><small>Alerts</small><b id="stAl">0</b></div>
        <div class="stat"><small>Uptime</small><b id="stUp">--</b></div>
      </div>
      <div style="display:grid;gap:8px;margin-top:12px">
        <label class="opt"><input type="checkbox" id="beep"> Sound an alarm on alert (this device)</label>
        <label class="opt"><input type="checkbox" id="notif"> Browser notification on alert</label>
      </div>
    </div>
    <div class="card">
      <h2>Alert log</h2>
      <ul id="alerts"></ul><div class="empty" id="noAlerts">No alerts since the system started.</div>
    </div>
  </section>
</main>
<script>
(function(){
  const COL={fused:"--fused",dl:"--dl",ast:"--ast",ml:"--ml"};
  const SC={MONITORING:"--s-mon",WATCH:"--s-watch",WARNING:"--s-warn",DANGER:"--s-danger"};
  const NAME={dl:"DL — video (R3D-18)",ast:"AST — audio",ml:"ML — classical"};
  const $=id=>document.getElementById(id);
  const css=n=>getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  let thrHi=0.55, thrLo=0.35, hist=[], marks=[], lastAlertN=null, lastEvent=-1, alertsShown=0, lastNow=Date.now()/1000;
  function fmt(v,d=3){return (v===null||v===undefined)?"--":v.toFixed(d)}
  function hms(s){s=Math.max(0,Math.floor(s));const h=Math.floor(s/3600),m=Math.floor(s%3600/60);return (h?h+"h ":"")+m+"m "+(s%60)+"s"}
  function setThr(){
    for(const [a,b] of [["t1",thrLo],["t2",thrHi]]) $(a).style.left=(b*100)+"%";
    $("s1").style.left=(thrLo*100)+"%"; $("s2").style.left=(thrHi*100)+"%"; $("s1").textContent=thrLo.toFixed(2); $("s2").textContent=thrHi.toFixed(2);
    document.querySelectorAll("[data-m] .th").forEach(u=>{u.style.left=(thrHi*100)+"%"});
  }
  function render(m){
    thrHi=m.thr_hi; thrLo=m.thr_lo; lastNow=m.now; setThr();
    const d=m.d, age=d?m.now-d.t:null, stale=d&&age>3;
    const state=d?d.state:"STARTING", c=css(SC[state]||"--ink2");
    const justAlert=m.last_alert>0&&(m.now-m.last_alert)<6;
    $("state").style.background=justAlert?css("--s-danger"):c; $("videoWrap").style.borderColor=justAlert?css("--s-danger"):c;
    $("stateName").textContent=justAlert?"ALERT":state;
    $("stateSub").textContent=justAlert?"violence detected — alert dispatched":(d?(stale?"no new scores for "+age.toFixed(0)+" s":"score "+fmt(d.smoothed,2)):"waiting for first score");
    $("alertBanner").classList.toggle("on",justAlert);
    $("fusedV").textContent=d?fmt(d.smoothed):"--"; $("fusedB").style.width=d?(Math.max(0,Math.min(1,d.smoothed))*100)+"%":"0";
    $("fusedM").textContent=d?("raw "+fmt(d.fused)+"   ·   weights used "+Object.entries(d.weights).map(([k,v])=>k.toUpperCase()+" "+v.toFixed(2)).join(", ")):" ";
    for(const k of ["dl","ast","ml"]){
      const row=document.querySelector('[data-m="'+k+'"]'), val=row.querySelector("b"), bar=row.querySelector(".bar>i"), meta=row.querySelector(".meta");
      let s=d?d.scores[k]:null, held=d&&s==null?d.held[k]:null, shown=s!=null?s:(held?held[0]:null);
      val.textContent=shown!=null?fmt(shown):"no score"; val.style.opacity=s!=null?1:.6;
      bar.style.width=shown!=null?(Math.max(0,Math.min(1,shown))*100)+"%":"0"; bar.style.opacity=s!=null?1:.45;
      let t=[];
      if(!d) t.push("waiting…");
      else if(s!=null){ const w=d.weights[k]; t.push(w?("weight "+w.toFixed(2)):"not in fused"); if(d.ages[k]!=null)t.push(Math.max(0,d.ages[k]).toFixed(1)+" s old"); if(d.anchor===k)t.push("anchor"); }
      else if(held) t.push('<span class="warn">held '+held[1].toFixed(1)+' s ago — not aligned with this event</span>');
      else if(k==="ast"&&m.audio) t.push('<span class="warn">'+m.audio+'</span>');
      else t.push("waiting for first window");
      meta.innerHTML=t.join("  ·  ");
    }
    $("stEv").textContent=d?d.event:0; $("stLag").textContent=(d&&d.lag!=null)?d.lag.toFixed(1)+" s":"--";
    $("stAl").textContent=m.n_alerts; $("stUp").textContent=hms(m.uptime);
    if(d&&d.event!==lastEvent){ lastEvent=d.event; hist.push([d.t,d.smoothed]); const cut=d.t-60; while(hist.length&&hist[0][0]<cut)hist.shift(); }
    if(lastAlertN===null) lastAlertN=m.n_alerts;
    if(m.n_alerts!==alertsShown){ loadAlerts(); }
    if(m.n_alerts>lastAlertN){ lastAlertN=m.n_alerts; onAlert(); }
    draw(m.now);
  }
  function draw(now){
    const cv=$("chart"), r=cv.getBoundingClientRect(), dpr=window.devicePixelRatio||1;
    if(cv.width!==Math.round(r.width*dpr)){cv.width=Math.round(r.width*dpr);cv.height=Math.round(r.height*dpr);}
    const g=cv.getContext("2d"); g.setTransform(dpr,0,0,dpr,0,0); g.clearRect(0,0,r.width,r.height);
    const L=34,R=8,T=8,B=18,W=r.width-L-R,H=r.height-T-B, ink2=css("--ink2"), line=css("--line");
    const X=t=>L+W-((now-t)/60)*W, Y=v=>T+H-Math.max(0,Math.min(1,v))*H;
    g.font="11px system-ui"; g.fillStyle=ink2; g.strokeStyle=line; g.lineWidth=1;
    for(const v of [0,0.25,0.5,0.75,1]){g.beginPath();g.moveTo(L,Y(v));g.lineTo(L+W,Y(v));g.stroke();g.fillText(v.toFixed(2),0,Y(v)+4);}
    g.strokeStyle=ink2; g.setLineDash([4,4]); for(const v of [thrLo,thrHi]){g.beginPath();g.moveTo(L,Y(v));g.lineTo(L+W,Y(v));g.stroke();} g.setLineDash([]);
    g.fillStyle=ink2; for(const s of [0,15,30,45,60]) g.fillText(s===0?"now":"-"+s+"s",L+W-(s/60)*W-(s===0?18:s===60?0:8),r.height-3);
    g.strokeStyle=css("--fused"); g.lineWidth=2.2; g.lineJoin="round"; g.beginPath(); let first=true;
    for(const [t,v] of hist){ if(now-t>60)continue; const x=X(t),y=Y(v); if(first){g.moveTo(x,y);first=false}else g.lineTo(x,y); } g.stroke();
    g.fillStyle=css("--s-danger"); for(const t of marks){ if(now-t>60)continue; const x=X(t); g.beginPath(); g.moveTo(x-5,T);g.lineTo(x+5,T);g.lineTo(x,T+9);g.fill(); }
  }
  async function loadAlerts(){
    try{
      const a=await (await fetch("/api/alerts")).json(); alertsShown=a.length?Math.max(...a.map(x=>x.id)):0;
      marks=a.map(x=>x.t); const ul=$("alerts"); ul.innerHTML="";
      for(const x of a){
        const li=document.createElement("li"), when=new Date(x.t*1000);
        const sc=Object.entries(x.scores).filter(([k,v])=>v!=null).map(([k,v])=>k.toUpperCase()+" "+v.toFixed(2)).join("  ");
        li.innerHTML='<img src="/alert/'+x.id+'.jpg" alt="" onerror="this.style.visibility=\'hidden\'"><div><div class="t">Alert #'+x.id+' — '+when.toLocaleTimeString()+'</div><div class="d">smoothed '+x.smoothed.toFixed(2)+'<br>'+sc+'</div></div>';
        ul.appendChild(li);
      }
      $("noAlerts").style.display=a.length?"none":"block";
    }catch(e){}
  }
  let actx=null;
  function onAlert(){
    if($("beep").checked){ try{ actx=actx||new (window.AudioContext||window.webkitAudioContext)(); for(let i=0;i<4;i++){ const o=actx.createOscillator(),gn=actx.createGain(); o.frequency.value=i%2?660:880; o.connect(gn); gn.connect(actx.destination); gn.gain.value=.15; o.start(actx.currentTime+i*.25); o.stop(actx.currentTime+i*.25+.2);} }catch(e){} }
    if($("notif").checked&&"Notification" in window&&Notification.permission==="granted"){ try{ new Notification("Violence detected",{body:"Alert #"+lastAlertN}); }catch(e){} }
  }
  $("beep").addEventListener("change",e=>{ if(e.target.checked){ try{ actx=actx||new (window.AudioContext||window.webkitAudioContext)(); actx.resume(); }catch(_){} } });
  $("notif").addEventListener("change",e=>{ if(e.target.checked&&"Notification" in window&&Notification.permission==="default") Notification.requestPermission(); });
  async function boot(){
    try{ const h=await (await fetch("/api/history")).json(); hist=h.history; marks=h.alerts; }catch(e){}
    await loadAlerts();
    const es=new EventSource("/events");
    es.onopen=()=>{ $("conn").className="pill ok"; $("connTxt").textContent="live"; };
    es.onerror=()=>{ $("conn").className="pill bad"; $("connTxt").textContent="reconnecting…"; };
    es.onmessage=ev=>{ try{ render(JSON.parse(ev.data)); }catch(e){} };
    $("video").addEventListener("error",()=>{ setTimeout(()=>{ $("video").src="/video.mjpg?"+Date.now(); },2000); });
  }
  window.addEventListener("resize",()=>draw(lastNow));
  boot();
})();
</script>
</body>
</html>
'''


def lan_ips():
    ips = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))          # no packet is sent; just selects the outgoing interface
        ips.append(s.getsockname()[0]); s.close()
    except Exception:
        pass
    try:
        for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
            if ip not in ips and not ip.startswith("127."):
                ips.append(ip)
    except Exception:
        pass
    return ips


class _Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class WebDashboard:
    def __init__(self, video_thread, state, stop_event, host="0.0.0.0", port=8080, token=None, width=800,
                 delay_s=0.0, audio_thread=None, fps=12.0, alert_dir=None):
        self.state, self.stop_event, self.host, self.port = state, stop_event, host, int(port)
        self.token = token if token is not None else secrets.token_urlsafe(9)
        self.fps = float(fps)
        self.alert_dir = alert_dir or os.path.join(config.LOG_DIR, "web_alerts")
        # reuse the display's drawing + delayed-frame logic; this object is never started as a thread
        self._lv = LiveDisplay(video_thread, state, stop_event, width=width, delay_s=delay_s, show=False,
                               audio_thread=audio_thread)
        self.t0 = time.time()
        self.cond = threading.Condition()
        self.jpeg, self.fid = None, 0
        self.clients = 0
        self.thumbs = {}                                   # alert id -> jpeg bytes
        self._httpd = None

    # ───────────── frame producer ─────────────
    def _produce(self):
        period, seen_alerts = 1.0 / self.fps, 0
        while not self.stop_event.is_set():
            t0 = time.time()
            try:
                frame = self._lv._frame_to_show()                   # keeps the (delayed) frame buffer moving
                n_alerts = self.state.alert_count
                if self.clients > 0 or n_alerts > seen_alerts:
                    d = self.state.snapshot()[0]
                    ok, buf = cv2.imencode(".jpg", self._lv._video_part(frame, d), [cv2.IMWRITE_JPEG_QUALITY, 72])
                    if ok:
                        data = buf.tobytes()
                        with self.cond:
                            self.jpeg, self.fid = data, self.fid + 1
                            self.cond.notify_all()
                        if n_alerts > seen_alerts:
                            for i in range(seen_alerts + 1, n_alerts + 1):
                                self.thumbs[i] = data
                                try:
                                    os.makedirs(self.alert_dir, exist_ok=True)
                                    with open(os.path.join(self.alert_dir, f"alert_{i:04d}.jpg"), "wb") as f:
                                        f.write(data)
                                except Exception:
                                    pass
                            for k in [k for k in self.thumbs if k <= n_alerts - 50]:
                                self.thumbs.pop(k, None)
                            seen_alerts = n_alerts
            except Exception as e:
                print(f"\n[Web] frame producer error: {type(e).__name__}: {e}")
            self.stop_event.wait(max(0.0, period - (time.time() - t0)))

    # ───────────── payloads ─────────────
    def status(self):
        d, _h, _m, n, last = self.state.snapshot()
        audio = None
        if d is None or not (d["scores"].get("ast") is not None or d["held"].get("ast")):
            audio = self._lv._why_missing("ast")
        return {"now": time.time(), "d": d, "n_alerts": n, "last_alert": last, "audio": audio,
                "uptime": time.time() - self.t0, "thr_hi": self._lv.thr_hi, "thr_lo": self._lv.thr_lo,
                "delay": round(self._lv.delay_s, 2)}

    def history(self):
        _d, hist, marks, _n, _l = self.state.snapshot()
        return {"history": [[t, v] for t, v, _s in hist], "alerts": marks}

    # ───────────── server ─────────────
    def _handler(dash):
        class H(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            server_version = "VDMonitor"

            def log_message(self, *a):
                pass

            def _authed(self):
                if not dash.token:
                    return True
                try:
                    c = SimpleCookie(self.headers.get("Cookie", ""))
                    v = c["vd_token"].value if "vd_token" in c else ""
                except Exception:
                    v = ""
                return hmac.compare_digest(v.encode(), dash.token.encode())

            def _send(self, code, body, ctype="text/plain; charset=utf-8", extra=None):
                if isinstance(body, str):
                    body = body.encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                u = urllib.parse.urlparse(self.path)
                q = urllib.parse.parse_qs(u.query)
                if dash.token and "token" in q:                       # first visit: ?token=...
                    if hmac.compare_digest(q["token"][0].encode(), dash.token.encode()):
                        self.send_response(302)
                        self.send_header("Set-Cookie", f"vd_token={dash.token}; Path=/; HttpOnly; SameSite=Lax; Max-Age=2592000")
                        self.send_header("Location", u.path or "/")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                    else:
                        self._send(401, "Wrong token.")
                    return
                if not self._authed():
                    self._send(401, "Unauthorized. Open the link printed in the pipeline console "
                                    "(http://<pc-ip>:<port>/?token=...).")
                    return
                try:
                    path = u.path
                    if path in ("/", "/index.html"):
                        self._send(200, PAGE, "text/html; charset=utf-8")
                    elif path == "/api/history":
                        self._send(200, json.dumps(dash.history()), "application/json")
                    elif path == "/api/alerts":
                        self._send(200, json.dumps(dash.state.alerts_snapshot()), "application/json")
                    elif path.startswith("/alert/") and path.endswith(".jpg"):
                        try:
                            i = int(path[len("/alert/"):-4])
                        except ValueError:
                            return self._send(404, "not found")
                        b = dash.thumbs.get(i)
                        self._send(200, b, "image/jpeg") if b else self._send(404, "not found")
                    elif path == "/api/status":
                        self._send(200, json.dumps(dash.status()), "application/json")
                    elif path == "/events":
                        self._events()
                    elif path == "/video.mjpg":
                        self._mjpeg()
                    else:
                        self._send(404, "not found")
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

            def _events(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "keep-alive")
                self.end_headers()
                try:
                    while not dash.stop_event.is_set():
                        self.wfile.write(("data: " + json.dumps(dash.status()) + "\n\n").encode())
                        self.wfile.flush()
                        dash.stop_event.wait(0.33)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass

            def _mjpeg(self):
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Connection", "close")
                self.end_headers()
                dash.clients += 1
                last = -1
                try:
                    while not dash.stop_event.is_set():
                        with dash.cond:
                            dash.cond.wait_for(lambda: dash.fid != last or dash.stop_event.is_set(), timeout=2.0)
                            data, last = dash.jpeg, dash.fid
                        if data is None:
                            continue
                        self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                                         + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                    pass
                finally:
                    dash.clients = max(0, dash.clients - 1)
        return H

    def start(self):
        try:
            self._httpd = _Server((self.host, self.port), self._handler())
        except OSError as e:
            print(f"\n[Web] cannot listen on {self.host}:{self.port} ({e}). Dashboard disabled; detection continues.")
            return False
        threading.Thread(target=self._httpd.serve_forever, daemon=True, name="web-http").start()
        threading.Thread(target=self._produce, daemon=True, name="web-frames").start()
        q = f"/?token={self.token}" if self.token else "/"
        print("\n[Web] Dashboard running.")
        if self.host in ("127.0.0.1", "localhost"):
            print(f"      this PC only:  http://localhost:{self.port}{q}")
        else:
            print(f"      this PC:       http://localhost:{self.port}{q}")
            for ip in lan_ips():
                print(f"      other devices: http://{ip}:{self.port}{q}")
            print("      (Windows may ask to allow Python through the firewall - allow on Private networks.)")
        return True

    def stop(self):
        try:
            if self._httpd is not None:
                self._httpd.shutdown()
                self._httpd.server_close()
        except Exception:
            pass