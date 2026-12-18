#!/usr/bin/env python3

import argparse
import json
import signal
import time
from datetime import datetime, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
TICK_FILE = BASE_DIR / "clock_tick.json"

running = True


def handle_stop(signum, frame):
    global running
    running = False


def main():
    parser = argparse.ArgumentParser(description="Background ticker clock writer.")
    parser.add_argument("--interval", type=float, default=0.2, help="Tick interval in seconds.")
    args = parser.parse_args()

    interval = max(0.05, float(args.interval))
    signal.signal(signal.SIGTERM, handle_stop)
    signal.signal(signal.SIGINT, handle_stop)

    tick_count = 0
    tmp_file = TICK_FILE.with_suffix(".tmp")

    while running:
        tick_count += 1
        payload = {
            "tick": tick_count,
            "interval": interval,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "unix_ts": time.time(),
        }
        try:
            # Atomic write so app.py never reads a half-written JSON file
            tmp_file.write_text(json.dumps(payload), encoding="utf-8")
            tmp_file.replace(TICK_FILE)
        except OSError:
            pass

        time.sleep(interval)


if __name__ == "__main__":
    main()