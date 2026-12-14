"""Average a powermetrics log over the timed windows in a run log.

Usage:
    python power_windows.py <run_log> <power_log>

The run log holds the window_start / window_end lines that
run_embedder.py prints. The power log is the text output of:
    sudo powermetrics --samplers cpu_power,gpu_power,ane_power -i 500
"""

import re
import sys
from datetime import datetime
from statistics import mean

SAMPLE = re.compile(r"\*\*\* Sampled system activity \((.+?)\) \(")
FIELDS = {
    "cpu_mw": re.compile(r"^CPU Power:\s+(\d+)\s*mW", re.M),
    "gpu_mw": re.compile(r"^GPU Power:\s+(\d+)\s*mW", re.M),
    "ane_mw": re.compile(r"^ANE Power:\s+(\d+)\s*mW", re.M),
    "gpu_active_pct": re.compile(r"^GPU HW active residency:\s+([\d.]+)%", re.M),
}
WINDOW = re.compile(r"^window_(start|end) (\S+) prefer=(\S+)", re.M)


def samples(text):
    parts = SAMPLE.split(text)
    # parts: [head, stamp1, body1, stamp2, body2, ...]
    for stamp, body in zip(parts[1::2], parts[2::2]):
        t = datetime.strptime(stamp, "%a %b %d %H:%M:%S %Y %z")
        row = {"t": t}
        for key, rx in FIELDS.items():
            m = rx.search(body)
            row[key] = float(m.group(1)) if m else None
        yield row


def main():
    run_text = open(sys.argv[1]).read()
    rows = list(samples(open(sys.argv[2]).read()))
    if not rows:
        raise SystemExit("No powermetrics samples found.")

    starts = {}
    print(f"{'prefer':<14}{'n':>4}" + "".join(f"{k:>16}" for k in FIELDS))
    for kind, stamp, prefer in WINDOW.findall(run_text):
        t = datetime.fromisoformat(stamp)
        if kind == "start":
            starts[prefer] = t
            continue
        t0 = starts.pop(prefer)
        # Skip the first and last second of each window.
        inside = [r for r in rows
                  if (r["t"] - t0).total_seconds() >= 1
                  and (t - r["t"]).total_seconds() >= 1]
        cells = []
        for key in FIELDS:
            vals = [r[key] for r in inside if r[key] is not None]
            cells.append(f"{mean(vals):>16.1f}" if vals else f"{'-':>16}")
        print(f"{prefer:<14}{len(inside):>4}" + "".join(cells))


if __name__ == "__main__":
    main()
