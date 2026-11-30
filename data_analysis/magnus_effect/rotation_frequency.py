"""
Rotation frequency (Hz and rpm) of the cylinder from the coil voltage.

Method: count the magnet passes
-------------------------------
Every time one of the N_MAGNETS magnets passes the coil, the coil voltage
shows a short pulse. In every analysis window:

1. Find the pulses: smooth |U| over 1 ms and take every peak above
   THRESHOLD x (typical pulse height = 99th percentile, so one spike cannot
   shift the threshold). Peaks closer together than the pulse spacing at
   RPM_MAX belong to the same pulse. If the typical pulse height is not at
   least MIN_PULSE_TO_NOISE x the noise level (the quiet parts between the
   pulses), there are no pulses (motor off).
2. Time of a pass = centre of its pulse (centre of mass of the part of |U|
   above 20 % of the pulse height).
3. Count the revolutions between the first and the last pass of the same
   magnet (pass count / N_MAGNETS) and divide by the time between them:

       f_rot = revolutions / (t_last - t_first)        rpm = 60 * f_rot

Why not just "pulses in the window / window length"? A 0.5 s window contains
only ~31 pulses at 1900 rpm, so one pulse more or less is a 3 % (60 rpm)
jump. Timing first-to-last pass is just as simple and about 300x more
precise.

Robustness (nothing is ever thrown away, unusual events only print a note):
- single-sample spikes (interference) are removed by a 0.2 ms median filter
- a pulse closer than half the typical gap to the previous one cannot be a
  magnet pass (noise, duplicate), so it is ignored
- if a pulse is missed, the gap to the next one is twice as long. Gaps are
  counted in units of the typical gap, so the count stays right.

The orientation of the magnets does not matter (|U| is used).
Valid for about 1500 - 5000 rpm with two magnets (see RPM_MAX below).

Inputs
------
- a folder of PicoScope 7 CSV exports (e.g. data/rotation/test_run):
  each file is one window
- a single PicoScope CSV export
- a recording from picoscope_stream.py: it is split into windows of --window
  seconds, and every result row gets the PC clock time (same clock as the
  KERN scale log)

Do NOT average the voltages of the PicoScope 7 traces: they are separate,
untriggered captures that start at random rotation phases. Averaging them
destroys the pulses. Average the frequencies instead (this script does).

Usage
-----
    python rotation_frequency.py data/rotation/test_run
    python rotation_frequency.py data/runs/run_xyz/step_03.csv --save results

Requirements: numpy, scipy, matplotlib
"""

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import find_peaks

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------
N_MAGNETS = 2        # magnets on the cylinder = pulses per revolution
RPM_MAX = 5000       # fastest motor setting. Sets the minimum spacing between
                     # two pulses; for rotation below ~1500 rpm (two magnets)
                     # lower it, otherwise both halves of one pulse may be counted.
THRESHOLD = 0.5      # a pulse must reach this fraction of the typical pulse height
MIN_PULSE_TO_NOISE = 15  # typical pulse height must be >= 15x the noise level (quiet
                         # parts between pulses), otherwise the window counts as "no
                         # rotation". Measured: real recordings 35-87x, noise only <= 6.5x.
WINDOW_S = 0.5       # s, window length for long recordings
CHANNEL = "A"        # oscilloscope channel in PicoScope CSV exports
# ---------------------------------------------------------------------------

MIN_SPACING_S = 0.6 * 60.0 / (RPM_MAX * N_MAGNETS)   # 3.6 ms for 5000 rpm, 2 magnets


# ===========================================================================
# Loading
# ===========================================================================
def load_picoscope_csv(path: Path, channel: str = CHANNEL):
    """PicoScope 6/7 CSV export -> (t in s, U in mV). Handles ';' + decimal comma."""
    lines = path.read_text(encoding="utf-8-sig", errors="replace").splitlines()
    delim = ";" if lines[0].count(";") > lines[0].count(",") else ","
    names = [s.strip().replace(" ", "").lower() for s in lines[0].split(delim)]
    units = [s.strip().strip("()").lower() for s in lines[1].split(delim)]
    col = names.index(f"channel{channel.lower()}") if f"channel{channel.lower()}" in names else 1
    rows = [ln for ln in lines[2:] if ln.strip()]
    if delim == ";":
        rows = [ln.replace(",", ".") for ln in rows]
    rows = [ln.replace("∞", "inf") for ln in rows]          # over-range samples
    data = np.loadtxt(rows, delimiter=delim, usecols=(0, col))
    t = data[:, 0] * {"us": 1e-6, "µs": 1e-6, "ms": 1e-3, "s": 1.0}.get(units[0], 1e-3)
    v = data[:, 1] * (1e3 if units[col] == "v" else 1.0)
    finite = np.isfinite(v)                                  # over-range -> range limit
    v = np.clip(np.nan_to_num(v), v[finite].min(), v[finite].max())
    return t - t[0], v


def load_stream_csv(path: Path):
    """picoscope_stream.py recording -> (t in s, U in mV, start time or None)."""
    header = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.startswith("#"):
                break
            header.append(line)
    meta = dict(ln[1:].split(":", 1) for ln in header if ":" in ln)
    meta = {k.strip(): v.strip() for k, v in meta.items()}
    data = np.loadtxt(path, delimiter=",", skiprows=len(header) + 1)
    start = datetime.fromisoformat(meta["start_time"]) if "start_time" in meta else None
    return data[:, 0], data[:, 1], start


def load(path: Path, window_s: float):
    """Return a list of windows: (name, t, v, start_time_of_window or None)."""
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    windows = []
    for f in files:
        if f.read_text(encoding="utf-8-sig", errors="replace")[:1] == "#":
            t, v, start = load_stream_csv(f)
            n_win = max(1, int(round(t[-1] / window_s)))
            edges = np.linspace(0, len(t), n_win + 1).astype(int)
            for k in range(n_win):
                windows.append((f"{f.stem}_w{k:03d}", t[edges[k]:edges[k + 1]],
                                v[edges[k]:edges[k + 1]], start))
        else:
            t, v = load_picoscope_csv(f)
            windows.append((f.stem, t, v, None))
    return windows


# ===========================================================================
# Analysis
# ===========================================================================
def find_passes(t, v):
    """Times of the magnet passes (centre of each pulse) in one window."""
    dt = t[1] - t[0]
    v = median_filter(v, size=max(3, int(0.2e-3 / dt) | 1))      # removes 1-2 sample spikes
    a = np.abs(v - np.median(v))
    env = uniform_filter1d(a, max(1, int(round(1e-3 / dt))))     # 1 ms smoothing
    # 99th percentile instead of the maximum: one spike cannot raise the threshold
    pulse_height = np.percentile(env, 99)
    # Noise level = the quiet stretches between the pulses (10th percentile).
    # At least one ADC voltage step: with a coarse input range the quiet parts
    # can be exactly 0, which would make any noise look like pulses.
    levels = np.unique(np.round(v, 6))
    adc_step = np.median(np.diff(levels)) if len(levels) > 1 else np.inf
    noise_level = max(np.percentile(env, 10), adc_step)
    if pulse_height < MIN_PULSE_TO_NOISE * noise_level:
        return np.array([])                                       # only noise: motor off
    peaks, _ = find_peaks(env, height=THRESHOLD * pulse_height,
                          distance=max(1, int(MIN_SPACING_S / dt)))
    if len(peaks) < 2:
        return np.array([])
    half = int(0.3 * np.median(np.diff(peaks)))      # +/- 30 % of the pulse spacing
    peaks = peaks[(peaks >= half) & (peaks < len(t) - half)]   # skip cut-off pulses
    times = []
    for p in peaks:
        seg_t, seg_a = t[p - half:p + half], a[p - half:p + half]
        w = np.where(seg_a > 0.2 * seg_a.max(), seg_a, 0.0)    # the pulse, not the noise
        times.append(np.sum(seg_t * w) / np.sum(w))
    return np.array(times)


def window_frequency(tp):
    """f_rot from the pass times. Returns (f_rot, revolutions, t_mid, note)."""
    if len(tp) == 0:
        return np.nan, 0, np.nan, "no pulses (no rotation?)"
    if len(tp) < 2 * N_MAGNETS + 1:
        return np.nan, 0, np.nan, f"only {len(tp)} pulses found"
    # Two passes can never be closer than half the typical gap: ignore extras.
    typical = np.median(np.diff(tp))
    kept = [tp[0]]
    for x in tp[1:]:
        if x - kept[-1] > 0.5 * typical:
            kept.append(x)
    n_extra = len(tp) - len(kept)
    tp = np.array(kept)
    gaps = np.diff(tp)
    steps = np.maximum(1, np.rint(gaps / np.median(gaps))).astype(int)  # missed -> 2
    n = np.concatenate(([0], np.cumsum(steps)))                        # pass number
    last = np.flatnonzero(n % N_MAGNETS == 0)[-1]                      # same magnet
    revs = n[last] // N_MAGNETS
    f = revs / (tp[last] - tp[0])
    notes = []
    if steps.max() > 1:
        notes.append(f"{int(np.sum(steps - 1))} pulse(s) missed, counted anyway")
    if n_extra:
        notes.append(f"{n_extra} extra pulse(s) too close to a neighbour, ignored")
    return f, revs, 0.5 * (tp[0] + tp[last]), "; ".join(notes)


def analyse(windows):
    rows = []
    for name, t, v, start in windows:
        tp = find_passes(t, v)
        f, revs, t_mid, note = window_frequency(tp)
        stamp = ""
        if start is not None and np.isfinite(t_mid):
            stamp = (start + timedelta(seconds=float(t_mid))).isoformat(timespec="milliseconds")
        rows.append(dict(window=name, timestamp=stamp, t_mid_s=t_mid, f_rot_Hz=f,
                         rpm=60 * f, revolutions=revs, pulses=len(tp), note=note,
                         _t=t, _v=v, _tp=tp))
    return rows


# ===========================================================================
# Output
# ===========================================================================
def summary(rows):
    good = [r for r in rows if np.isfinite(r["f_rot_Hz"])]
    rpm = np.array([r["rpm"] for r in good])
    lines = [f"{len(rows)} window(s), {len(good)} with a result"]
    if len(good):
        sem = rpm.std(ddof=1) / np.sqrt(len(rpm)) if len(rpm) > 1 else np.nan
        lines += [f"  rotation speed  = {rpm.mean():8.1f} rpm  = {rpm.mean() / 60:.3f} Hz  (mean)",
                  f"  spread (std)    = {rpm.std(ddof=1) if len(rpm) > 1 else 0:8.1f} rpm",
                  f"  std. error mean = {sem:8.1f} rpm",
                  f"  min ... max     = {rpm.min():.1f} ... {rpm.max():.1f} rpm"]
    for r in rows:
        if r["note"]:
            lines.append(f"  note: {r['window']}: {r['note']}")
    return "\n".join(lines)


def save_csv(rows, path: Path):
    """Semicolon-separated like the scale log, so German Excel opens it directly."""
    cols = ["window", "timestamp", "t_mid_s", "f_rot_Hz", "rpm", "revolutions", "pulses", "note"]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(";".join(cols) + "\n")
        for r in rows:
            fh.write(";".join(f"{r[c]:.6f}" if isinstance(r[c], float) else str(r[c])
                              for c in cols) + "\n")


def plot(rows, title):
    good = [r for r in rows if np.isfinite(r["f_rot_Hz"])]
    if not good:
        return None
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.5))
    ex = good[0]
    t0 = ex["_t"][0]
    a.plot((ex["_t"] - t0) * 1e3, ex["_v"], color="#191919", lw=0.6)
    a.plot((ex["_tp"] - t0) * 1e3, np.zeros(len(ex["_tp"])), "o", color="#257de0",
           mec="white", ms=7, label="detected pass")
    a.set_xlim(0, min((ex["_t"][-1] - t0) * 1e3, 6 * 60e3 / ex["rpm"]))
    a.set(xlabel="time (ms)", ylabel="coil voltage (mV)", title=f"{ex['window']}: detected passes")
    a.legend(loc="upper right")
    x = np.arange(1, len(good) + 1)
    b.plot(x, [r["rpm"] for r in good], "o", color="#257de0", ms=5)
    b.set(xlabel="window number", ylabel="rotation speed (rpm)", title="rotation speed per window")
    for ax in (a, b):
        ax.grid(color="#e5e5e5")
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle(title)
    fig.tight_layout()
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description="Rotation speed from the coil voltage (pass counting).")
    p.add_argument("path", type=Path, help="folder of PicoScope CSVs, one CSV, or a stream recording")
    p.add_argument("--window", type=float, default=WINDOW_S, help="window length (s) for recordings")
    p.add_argument("--save", type=Path, metavar="DIR", help="write results CSV and plot to DIR")
    p.add_argument("--no-show", action="store_true", help="do not open the plot window")
    args = p.parse_args(argv)

    rows = analyse(load(args.path, args.window))
    text = summary(rows)
    print(text)
    good = [r["rpm"] for r in rows if np.isfinite(r["rpm"])]
    fig = plot(rows, f"{args.path.name}: {np.mean(good):.1f} rpm" if good else args.path.name)

    if args.save:
        args.save.mkdir(parents=True, exist_ok=True)
        stem = args.path.stem if args.path.is_file() else args.path.name
        save_csv(rows, args.save / f"{stem}_rotation.csv")
        if fig:
            fig.savefig(args.save / f"{stem}_rotation.png", dpi=130)
        print(f"Saved to {args.save.resolve()}")
    if fig and not args.no_show:
        plt.show()


if __name__ == "__main__":
    sys.exit(main())
