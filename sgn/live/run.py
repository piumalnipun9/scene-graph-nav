"""Talk to a robot that starts without a map: it explores, builds the scene graph as it goes, and walks to what you name.

  python -m sgn.live.run --robot 127.0.0.1:5601 --out outputs/live                       # type commands
  python -m sgn.live.run --out outputs/live --do "find the lamp" --do "go to the sofa"   # these, one after the other

find ..., go to ..., explore, stop, where is ..., what is on ..., what do you see, quit
"""
from __future__ import annotations

import argparse
import json
import sys
import threading
import time

ENDED = ("idle", "arrived", "failed", "not found", "done", "stopped")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--robot", default="127.0.0.1:5601")
    ap.add_argument("--config", default="configs/realtime.yaml")
    ap.add_argument("--background_device", help="GPU for names and relations, e.g. cuda:1")
    ap.add_argument("--do", action="append", help="a command; the next one follows when it has ended")
    ap.add_argument("--limit", type=float, default=600, help="seconds for each --do command")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from .session import Session
    t = time.monotonic()
    ok = True
    with Session(a.robot, a.config, a.background_device) as s:
        while not s.done and s.error is None:
            time.sleep(0.2)
        print(f"ready after {time.monotonic() - t:.0f} s", flush=True)
        stop = threading.Event()

        def show():
            n, last = 0, time.monotonic()
            while not stop.wait(0.3):
                for e in s.events[n:]:
                    print("  [%.1f s] %s: %s" % e, flush=True)
                    n += 1
                if time.monotonic() - last > 10:
                    last, st = time.monotonic(), s.status
                    print("  [%.1f s] pilot: %s %s, at (%.1f, %.1f)%s; %d frames, %d tracks, %d names" % (
                        last - s.t0, st["pilot"], st["pilot_text"], *st["pose"][:2], ", waiting for a map" if st["held"] else "",
                        st["frames"], st["tracks"], len(s.bg.names)), flush=True)
        threading.Thread(target=show, daemon=True).start()
        if a.do:
            for text in a.do:
                print(f"> {text}\n{s.do(text)}", flush=True)
                t = time.monotonic()
                while s.state not in ENDED and s.error is None and time.monotonic() - t < a.limit:
                    time.sleep(0.2)
                time.sleep(0.5)
                ok &= s.state in ("arrived", "done", "idle")
                if s.state not in ENDED:
                    print("  time limit", flush=True)
                    s.do("stop")
        else:
            for line in sys.stdin:
                if line.strip() in ("quit", "exit"):
                    break
                if line.strip():
                    print(s.do(line), flush=True)
        stop.set()
    if s.error:
        raise SystemExit(s.error)
    print(json.dumps(s.save(a.out)), flush=True)
    raise SystemExit(0 if ok else 2)


if __name__ == "__main__":
    main()
