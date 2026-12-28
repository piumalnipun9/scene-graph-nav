"""Talk to a robot that starts without a map: it explores, builds the scene graph as it goes, and walks to what you name.

  python -m sgn.live.run --robot 127.0.0.1:5601 --out outputs/live                       # type commands
  python -m sgn.live.run --out outputs/live --do "find the lamp" --do "go to the sofa"   # these, one after the other
  python -m sgn.live.run --out outputs/live --llm qwen3:8b                               # free language (scripts/llm.sh)

Without --llm: find ..., go to ..., explore, stop, where is ..., what is on ..., what do you see. "quit" ends it.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--robot", default="127.0.0.1:5601")
    ap.add_argument("--config", default="configs/realtime.yaml")
    ap.add_argument("--background_device", help="GPU for names and relations, e.g. cuda:1")
    ap.add_argument("--llm", help="language model for free commands, e.g. qwen3:8b (scripts/llm.sh); without: fixed sentences")
    ap.add_argument("--llm_url", default="http://127.0.0.1:11500")
    ap.add_argument("--do", action="append", help="a command; the next one follows when it has ended, "
                    "or, if it starts with +8, 8 seconds after the one before was given")
    ap.add_argument("--limit", type=float, default=600, help="seconds for each --do command")
    ap.add_argument("--record", help="keep the frames in this new folder (sequence recorded:<folder>)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from .session import Session
    t = time.monotonic()
    ok = True
    with Session(a.robot, a.config, a.background_device, llm=a.llm, llm_url=a.llm_url, record=a.record) as s:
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
            def wait():
                while s.busy and s.error is None and time.monotonic() - t < a.limit:
                    time.sleep(0.2)
                time.sleep(0.5)
                if s.busy:
                    print("  time limit", flush=True)
                    s.do("stop")
                return s.state in ("arrived", "done", "idle")
            t = time.monotonic()
            for i, text in enumerate(a.do):
                early = re.fullmatch(r"\+(\d+) (.+)", text)
                if early:
                    time.sleep(max(0.0, t + int(early[1]) - time.monotonic()))
                    text = early[2]
                elif i:
                    ok &= wait()
                t = time.monotonic()
                said = s.do(text)
                print(f"> {text}\n{said}   ({time.monotonic() - t:.1f} s)", flush=True)
            ok &= wait()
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
