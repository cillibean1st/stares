#!/usr/bin/env python3

import subprocess
import sys
import time
from datetime import datetime


def run_clock_loop(
    scripts: list[str],
    interval_seconds: float = 0.2,
    max_ticks: int | None = None,
) -> None:
    # Run each script on a repeating tick interval
    tick = 0

    try:
        while True:
            tick += 1
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            print(f"\n[Tick {tick} | {timestamp}] Starting refresh cycle...")

            for script in scripts:
                print(f"Running {script}...")
                result = subprocess.run([sys.executable, script], check=False)
                if result.returncode != 0:
                    print(f"{script} exited with status {result.returncode}.")

            if max_ticks is not None and tick >= max_ticks:
                print(f"Completed {max_ticks} ticks. Stopping clock.")
                break

            time.sleep(interval_seconds)

    except KeyboardInterrupt:
        print("\nClock stopped by user.")


if __name__ == "__main__":
    # Refresh every 0.2 seconds
    target_scripts = ["Data_Fetching.py"]
    run_clock_loop(scripts=target_scripts, interval_seconds=0.2)