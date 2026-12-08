"""
debug_alerts.py — tests the alert chain one stage at a time.

Run from the integration root, in the integration environment:
    python debug_alerts.py              # stages 1-4, no WhatsApp message sent
    python debug_alerts.py --send       # also sends a real Twilio test message
"""
import torch  # noqa: F401  (Windows DLL order)

import os
import sys
import time
import json
import shutil
import tempfile
import subprocess

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

OK, BAD = "  [ OK ]", "  [FAIL]"
problems = []


def check(cond, good, bad):
    print((OK + " " + good) if cond else (BAD + " " + bad))
    if not cond:
        problems.append(bad)
    return cond


print("\n=== 1. Configuration ===")
import config
from pipeline.env_loader import load_env
print("  .env files read:", load_env() or "NONE FOUND (expected a file named exactly .env next to config.py)")
print("  LOG_DIR        :", config.LOG_DIR)
print("  EVENT_CLIP_DIR :", config.EVENT_CLIP_DIR)
check(os.path.isdir(config.LOG_DIR), "LOG_DIR exists", "LOG_DIR does not exist")
check(os.access(config.LOG_DIR, os.W_OK), "LOG_DIR is writable", "LOG_DIR is not writable")

for name in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN",
             "TWILIO_WHATSAPP_FROM", "TWILIO_WHATSAPP_TO"):
    v = os.getenv(name)
    check(bool(v), f"{name} is set ({v[:4]}...)" if v else "", f"{name} is NOT set in this terminal")
from pipeline.notifier_factory import selected_channel, build_notifier
channel = selected_channel()
print("  Notification channel:", channel)
if channel == "telegram":
    wu = os.getenv("WEBSITE_PUBLIC_URL", "")
    print("  WEBSITE_PUBLIC_URL :", wu or "(not set -> alerts will have NO website link)")
    if any(h in wu.lower() for h in ("localhost", "127.0.0.1")):
        print("  [note] localhost links do not open from a phone; use this PC's LAN address.")
    for name in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"):
        v = os.getenv(name)
        check(bool(v), f"{name} is set ({v[:4]}...)" if v else "", f"{name} is NOT set")
else:
    print("  TWILIO_CONTENT_SID :", os.getenv("TWILIO_CONTENT_SID") or "(not set -> free-text mode; sandbox only)")
    for name in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN",
                 "TWILIO_WHATSAPP_FROM", "TWILIO_WHATSAPP_TO"):
        v = os.getenv(name)
        check(bool(v), f"{name} is set ({v[:4]}...)" if v else "", f"{name} is NOT set in this terminal")
    fr, to = os.getenv("TWILIO_WHATSAPP_FROM", ""), os.getenv("TWILIO_WHATSAPP_TO", "")
    if fr or to:
        from pipeline.whatsapp_notifier import _wa
        print(f"  FROM will be sent as: {_wa(fr)}")
        print(f"  TO   will be sent as: {_wa(to)}")
check(shutil.which("ffmpeg") is not None, "ffmpeg found on PATH",
      "ffmpeg NOT on PATH (clips stay in mp4v and may not play in the browser)")

print("\n=== 2. Event store ===")
from pipeline.alert_event_store import AlertEventStore
tmp_logs = tempfile.mkdtemp()
store = AlertEventStore(tmp_logs)
try:
    eid = store.create_event(0.9, {"dl": 0.9, "ast": float("nan"), "ml": 0.8}, 1.0,
                             camera_id="debug", camera_name="Debug")
    check(store.update_clip(eid, "saved", "x.mp4"), "create/update_clip work", "update_clip failed")
    check(store.update_notification(eid, "sent"), "update_notification works", "update_notification failed")
    ev = json.load(open(os.path.join(tmp_logs, "alert_events.json")))[0]
    check(ev.get("camera_id") == "debug", "camera_id is stored",
          "camera_id missing -> old alert_event_store.py is still in use")
except Exception as exc:
    check(False, "", f"event store raised: {exc!r}")

real = os.path.join(config.LOG_DIR, "alert_events.json")
if os.path.exists(real):
    events = json.load(open(real, encoding="utf-8"))
    print(f"  Real file has {len(events)} events. Last 3:")
    for e in events[-3:]:
        print("   ", e.get("id", "")[:8], "| camera:", e.get("camera_id"),
              "| clip:", (e.get("clip") or {}).get("status"),
              "| notif:", (e.get("notification") or {}).get("status"),
              "| err:", ((e.get("notification") or {}).get("error") or "")[:120])
else:
    print("  No alert_events.json yet in LOG_DIR (no alert has ever been stored).")

print("\n=== 3. Clip extractor (synthetic 12 s video) ===")
from pipeline.event_clip_extractor import EventClipExtractor
clip_dir = tempfile.mkdtemp()
tstore = AlertEventStore(tempfile.mkdtemp())
eid = tstore.create_event(0.9, {"dl": 0.9, "ast": 0.5, "ml": 0.8}, 6.0)

class FakeNotifier:
    called = None
    def send_alert_async(self, *a):
        FakeNotifier.called = a
    send_alert = send_alert_async

ex = EventClipExtractor(clip_dir, pre_seconds=2, post_seconds=2, event_store=tstore,
                        whatsapp_notifier=FakeNotifier())
ex.start(); ex.set_fps(25)
ex.trigger_event(6.0, eid, {"fused_score": 0.9, "smoothed_score": 0.88,
                            "model_scores": {"dl": .9, "ast": .5, "ml": .8}})
for i in range(25 * 12):
    ex.add_frame(i, np.full((240, 320, 3), (i * 3) % 255, dtype=np.uint8))
time.sleep(0.5)
ex.stop()
st = ex.get_clip_status(eid)
print("  clip status:", st)
check(st and st["status"] == "saved", "clip saved", f"clip not saved: {st}")
path = st.get("clip_path") if st else None
check(bool(path) and os.path.isfile(path) and os.path.getsize(path) > 1000,
      f"clip file exists ({os.path.getsize(path)//1024} KB)" if path and os.path.isfile(path) else "",
      "clip file missing or empty")
if path and os.path.isfile(path) and shutil.which("ffprobe"):
    codec = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=codec_name", "-of", "csv=p=0", path],
                           capture_output=True, text=True).stdout.strip()
    check(codec == "h264", "clip is H.264 (browser playable)",
          f"clip codec is '{codec}', not h264 -> browsers will not play it")
check(FakeNotifier.called is not None, "notifier was called after the clip was saved",
      "notifier was NOT called after saving -> extractor is not the patched version")
if FakeNotifier.called:
    rec = FakeNotifier.called[1]
    check(rec.get("fused_score") is not None and rec.get("model_scores"),
          "notifier received scores", "notifier received an EMPTY record -> old extractor")
print("  store clip entry:", tstore._read()[0]["clip"])

print(f"\n=== 4. Notifier ({channel}) ===")
dstore = AlertEventStore(tempfile.mkdtemp())
did = dstore.create_event(0.9, {"dl": .9, "ast": .5, "ml": .8}, 6.0)
wn = build_notifier(dstore)
if "--send" not in sys.argv:
    print("  (dry run — add --send to send a real test message)")
else:
    sample = path if path and os.path.isfile(path) else __file__
    wn.send_alert(did, {"fused_score": 0.9, "smoothed_score": 0.88, "source_time": 6.0,
                        "model_scores": {"dl": .9, "ast": .5, "ml": .8},
                        "camera_name": "Debug camera"}, sample)
    n = dstore._read()[0]["notification"]
    print("  notification record:", n)
    check(n["status"] == "sent", "Notification accepted",
          f"Twilio rejected/failed: {n.get('error')}")
    if channel == "whatsapp":
        print("  Twilio 'accepted' only means queued; check Twilio Console -> Monitor -> Logs -> Messaging.")

print("\n=== Summary ===")
if problems:
    print(f"{len(problems)} problem(s):")
    for p in problems:
        print("  -", p)
else:
    print("All checked stages passed. If alerts still fail in the live system, the problem is in")
    print("what the live runtime does differently (see the manual checklist).")
shutil.rmtree(clip_dir, ignore_errors=True)