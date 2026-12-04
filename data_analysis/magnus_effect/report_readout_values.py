"""
Recompute the numbers quoted in the report sections "Cylinder Rotation Speed"
and "Scale Readout" from the raw data of the measurement day.

    python report_numbers.py

Input (data/runs/<run>/ for the nine runs below, as written during the measurement):
    step_XX.csv        coil voltage of one step (25 kS/s, 30 s), with a header
    step_XX_scale.csv  scale readings during that step
    scale.csv          all scale readings of the run
    summary.csv        one row per step (rpm_mean, rpm_std, weight_mean, weight_std, ...)

The first part repeats the first steps of the rpm analysis in
rotation_frequency.py (same filters and thresholds) and prints the
intermediate quantities the report refers to. It takes a few minutes.

Requirements: numpy, scipy
"""

import csv
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import find_peaks

RUNS = ["smooth_down_with_resistor", "cog_down_with_resistor", "cog_down_without_resistor",
        "cog_up_without_resistor", "cog_up_with_resistor", "golf_up_with_resistor",
        "golf_down_with_resistor", "golf_down_without_resistor", "golf_up_without_resistor"]
DATA = Path(__file__).parent / "data" / "runs"

WINDOW_S = 0.5           # analysis window
MEDIAN_SAMPLES = 5       # spike filter (0.2 ms at 40 us)
SMOOTH_SAMPLES = 25      # moving average (1 ms)
MIN_DISTANCE = 89        # 3.6 ms in samples (0.6 x pass spacing at 5000 rpm, 2 magnets)


def read_summary(run):
    with open(DATA / run / "summary.csv", encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter=";"))


def read_scale(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh, delimiter=";"))


def load_coil(path):
    """Coil recording -> (time in s, voltage in mV).
    The file starts with '#' header lines, then the column names 'time_s,voltage_mV'."""
    with open(path, encoding="utf-8") as fh:
        n_header = sum(1 for line in fh if line.startswith("#"))
    data = np.loadtxt(path, delimiter=",", skiprows=n_header + 1)
    return data[:, 0], data[:, 1]


def envelope(v):
    """Spike filter, subtract the median (baseline offset), absolute value, 1 ms average."""
    v = median_filter(v, size=MEDIAN_SAMPLES)
    return v, uniform_filter1d(np.abs(v - np.median(v)), SMOOTH_SAMPLES)


# ===========================================================================
# 1. Rotation speed
# ===========================================================================
ratio_off, ratio_on = [], []    # H/N of windows without / with rotation
peak_rel = []                   # height of every pulse peak, in units of H
noise_rel = []                  # highest maximum away from the pulses, in units of H
rpm_std = []

for run in RUNS:
    for step in read_summary(run):
        rotating = step["rpm_mean"] != "nan"
        if rotating:
            rpm_std.append(float(step["rpm_std"]))
        t, v = load_coil(DATA / run / step["stream_file"])
        n = int(round(WINDOW_S / (t[1] - t[0])))                 # 12 500 samples
        for i in range(0, len(v) - n + 1, n):
            vf, e = envelope(v[i:i + n])
            # typical pulse height H and noise level N (at least one ADC step)
            levels = np.unique(np.round(vf, 6))
            adc_step = np.median(np.diff(levels))
            H = np.percentile(e, 99)
            N = max(np.percentile(e, 10), adc_step)
            (ratio_on if rotating else ratio_off).append(H / N)
            if not rotating:
                continue
            # pulse peaks: maxima above H/2, at least 3.6 ms apart
            peaks, _ = find_peaks(e, height=0.5 * H, distance=MIN_DISTANCE)
            peak_rel += list(e[peaks] / H)
            # every other maximum that is not part of a pulse: farther than
            # 30 % of the pulse spacing from every pulse peak, and not at the
            # window edges (a pulse cut off by the edge has no peak of its own)
            half = int(0.3 * np.median(np.diff(peaks)))
            maxima, _ = find_peaks(e)
            away = [m for m in maxima
                    if np.min(np.abs(peaks - m)) > half and half <= m < n - half]
            if away:
                noise_rel.append(e[away].max() / H)

ratio_off, ratio_on = np.array(ratio_off), np.array(ratio_on)
print("ROTATION SPEED")
print(f"  H/N without rotation: {ratio_off.min():.1f} to {ratio_off.max():.1f}  ({len(ratio_off)} windows)")
print(f"  H/N with rotation:    {ratio_on.min():.1f} to {ratio_on.max():.1f}  ({len(ratio_on)} windows)")
print(f"  lowest pulse peak:                {min(peak_rel):.2f} H")
print(f"  highest maximum between pulses:   {max(noise_rel):.2f} H  (median {np.median(noise_rel):.3f} H)")
pulses = 1500 / 60 * 2 * WINDOW_S
print(f"  pulses per window at 1500 rpm: {pulses:.0f} -> one pulse = {100 / pulses:.0f} %")
print(f"  rpm_std of the rotating steps: {min(rpm_std):.2f} to {max(rpm_std):.2f} rpm  ({len(rpm_std)} steps)")

# ===========================================================================
# 2. Scale
# ===========================================================================
intervals, values, stable = [], [], []
for run in RUNS:
    rows = read_scale(DATA / run / "scale.csv")
    times = np.array([datetime.fromisoformat(r["timestamp"]).timestamp() for r in rows])
    intervals += list(np.diff(times))
    values += [float(r["weight"]) for r in rows]
    stable += [int(r["stable"]) for r in rows]
intervals = np.array(intervals)
resolution = np.min(np.diff(np.unique(np.round(values, 4))))

n_per_step, std_all, std_off = [], [], []
for run in RUNS:
    for step in read_summary(run):
        n_per_step.append(len(read_scale(DATA / run / step["scale_file"])))
        std_all.append(float(step["weight_std"]))
        if step["rpm_mean"] == "nan":                      # motor off
            std_off.append(float(step["weight_std"]))

print("\nSCALE")
print(f"  resolution (smallest step between readings): {resolution:.1f} g")
print(f"  time between new readings: median {np.median(intervals) * 1e3:.0f} ms "
      f"(5-95 %: {np.percentile(intervals, 5) * 1e3:.0f}-{np.percentile(intervals, 95) * 1e3:.0f} ms)")
print(f"  readings per step: {min(n_per_step)} to {max(n_per_step)}")
print(f"  marked stable: {100 * np.mean(stable):.0f} % of {len(stable)} readings")
print(f"  weight_std of all steps:  {min(std_all):.2f} to {max(std_all):.2f} g")
print(f"  weight_std, motor off:    {min(std_off):.2f} to {max(std_off):.2f} g")
