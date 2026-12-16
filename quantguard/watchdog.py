"""A separate process that pauses a Parasail deployment if the main program dies or runs past its deadline.

It survives a stopped notebook cell or a crash. It can't survive the whole machine going away: the scale-down timer set
on Parasail's side covers that case once the deployment is online.
"""
import argparse
import os
import time
from pathlib import Path

from quantguard.parasail_api import Control


def _alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--id", required=True)
    ap.add_argument("--deadline", type=float, required=True)
    ap.add_argument("--parent", type=int, required=True)
    ap.add_argument("--done-file", required=True)
    a = ap.parse_args()
    done = Path(a.done_file)
    print(f"watching {a.id}", flush=True)
    while not done.exists() and time.time() < a.deadline and _alive(a.parent):
        time.sleep(1)
    if done.exists():
        print("stopped normally", flush=True)
        return
    print("main program is gone or late: pausing", flush=True)
    ok = Control(a.base).stop_confirmed(a.id, timeout=3 * 3600)
    print("OFFLINE confirmed" if ok else "COULD NOT PAUSE: use the dashboard", flush=True)


if __name__ == "__main__":
    main()
