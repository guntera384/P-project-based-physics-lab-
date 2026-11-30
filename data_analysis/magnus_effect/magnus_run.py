"""
Magnus effect measurement run: lift (KERN scale) vs. rotation speed (coil + PicoScope).

    python magnus_run.py --duration 30

- The scale is read in the background during the whole run (scale.csv). The
  values that fall into a step's recording are also saved with that step
  (step_XX_scale.csv).
- For every step you set the motor speed, wait until it is steady and press
  Enter. The PicoScope then records DURATION seconds of coil voltage. Right
  after that the step's rotation speed and mean scale reading are printed.
- Type q (or Ctrl+C at the prompt) to finish. Ctrl+C DURING a recording only
  ends that recording early; the data so far are kept.

At the start you are asked for a run name (e.g. 'rough_surface', or use
--name). Output folder data/runs/<name>/, or data/runs/run_<date>_<time>/
without a name (an existing <name> gets the date and time appended):
    scale.csv          every new scale value of the whole run (also between the
                       steps), with PC time; written live
    step_01.csv        coil voltage of step 1 (picoscope_stream.py format), ...
    step_01_scale.csv  every new scale value during the recording of step 1,
                       with PC time (same columns as kern_scale_reader.py), ...
    summary.csv   one row per step: note, start/end time, rpm, weight
                  (rewritten after every step, so nothing is lost on a crash)
    summary.png   mean scale reading vs. rotation speed

Uses kern_scale_reader.py (scale), picoscope_stream.py (scope) and
rotation_frequency.py (rpm) from this folder. See SOP_magnus_run.md.
Requirements: numpy, scipy, matplotlib, pyserial, picosdk
"""

import argparse
import re
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import kern_scale_reader as ksr
import picoscope_stream as ps
import rotation_frequency as rf

# ---------------------------------------------------------------------------
# Settings - defaults, all can be changed on the command line
# ---------------------------------------------------------------------------
DURATION_S = 30.0               # recording time per step (s)
SCALE_PORT = ksr.PORT           # COM port of the scale (Device Manager -> Ports)
OUT_DIR = Path(__file__).parent / "data" / "runs"
# Scope settings are taken from picoscope_stream.py (channel A, +/-200 mV, 25 kS/s)
# ---------------------------------------------------------------------------


class ScaleLogger(threading.Thread):
    """Polls the scale like kern_scale_reader.py and keeps every NEW value with its PC time."""

    def __init__(self, port: str, path: Path):
        super().__init__(daemon=True)
        ksr.PORT = port
        self.serial = ksr.open_scale()          # exits with a list of ports if it fails
        self.serial.reset_input_buffer()
        self.reader = ksr.ScaleReader(self.serial)
        self.reader.start()
        self.file = open(path, "w", encoding="utf-8")       # whole run, written live
        self.file.write(SCALE_HEADER)
        self.values = []                        # (datetime, weight, unit, stable)
        self.unit = ""
        self.lock = threading.Lock()
        self.running = True

    def run(self):
        last_count, next_t = 0, time.monotonic()
        while self.running:
            try:
                if ksr.COMMAND:
                    self.serial.write(ksr.COMMAND)
            except Exception as exc:            # noqa: BLE001 - keep the run alive
                print(f"  ! scale write error: {exc}")
            weight, unit, stable, count = self.reader.snapshot()
            if weight is not None and count != last_count:
                last_count, now = count, datetime.now()
                with self.lock:
                    self.values.append((now, weight, unit, stable))
                    self.unit = unit or self.unit
                self.file.write(scale_line(now, weight, unit, stable))
                self.file.flush()
            next_t += ksr.INTERVAL_S
            time.sleep(max(0.0, next_t - time.monotonic()))

    def between(self, t0: datetime, t1: datetime) -> list:
        """All values with t0 <= time <= t1, as (datetime, weight, unit, stable)."""
        with self.lock:
            return [v for v in self.values if t0 <= v[0] <= t1]

    def latest(self) -> str:
        with self.lock:
            return f"{self.values[-1][1]} {self.unit}" if self.values else "no value yet"

    def stop(self):
        self.running = False
        self.join(timeout=1)
        self.reader.running = False
        self.reader.join(timeout=1)
        self.serial.close()
        self.file.close()


# Same columns as kern_scale_reader.py (only new values are kept, so 'new' is always 1)
SCALE_HEADER = "timestamp;weight;unit;stable;new\n"


def scale_line(t: datetime, weight, unit, stable) -> str:
    return f"{t.isoformat(timespec='milliseconds')};{weight};{unit};{int(stable)};1\n"


def save_scale_values(path: Path, rows: list):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(SCALE_HEADER)
        fh.writelines(scale_line(*row) for row in rows)


COLUMNS = ["step", "note", "start", "end", "duration_s", "rpm_mean", "rpm_std", "n_windows",
           "f_rot_Hz", "weight_mean", "weight_std", "n_weights", "unit", "overrange",
           "stream_file", "scale_file"]


def write_summary(path: Path, steps: list[dict]):
    """Semicolon-separated (German Excel opens it directly)."""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(";".join(COLUMNS) + "\n")
        for s in steps:
            fh.write(";".join(f"{s[c]:.4f}" if isinstance(s[c], float) else str(s[c])
                              for c in COLUMNS) + "\n")


def plot_summary(steps: list[dict], path: Path, title: str):
    good = [s for s in steps if np.isfinite(s["weight_mean"])]
    if not good:
        return None
    fig, ax = plt.subplots(figsize=(7, 4.5))
    rpm = np.array([s["rpm_mean"] for s in good])
    rot = np.isfinite(rpm)
    w, we = np.array([s["weight_mean"] for s in good]), np.array([s["weight_std"] for s in good])
    ax.errorbar(rpm[rot], w[rot], yerr=we[rot], fmt="o", color="#257de0", capsize=3,
                label="step")
    if (~rot).any():                     # no pulses found: motor off -> plotted at 0 rpm
        ax.errorbar(np.zeros((~rot).sum()), w[~rot], yerr=we[~rot], fmt="s", mfc="none",
                    color="#f47230", capsize=3, label="no rotation detected (at 0 rpm)")
    for s, x in zip(good, np.where(rot, rpm, 0.0)):
        ax.annotate(str(s["step"]), (x, s["weight_mean"]), textcoords="offset points",
                    xytext=(5, 5), fontsize=8, color="#666666")
    ax.set(xlabel="rotation speed (rpm)", ylabel=f"scale reading ({good[0]['unit'] or 'g'})",
           title=title)
    ax.grid(color="#e5e5e5")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return fig


def run_folder(name: str) -> Path:
    """data/runs/<name>, or run_<date>_<time> without a name.

    Characters that are not allowed in folder names (and spaces) become '_'.
    If <name> already exists, the date and time are appended, so an earlier
    run is never overwritten.
    """
    stamp = f"{datetime.now():%Y-%m-%d_%H-%M-%S}"
    safe = re.sub(r"[^\w\-.]+", "_", name.strip()).strip("_.")
    if not safe:
        return OUT_DIR / f"run_{stamp}"
    path = OUT_DIR / safe
    return OUT_DIR / f"{safe}_{stamp}" if path.exists() else path


def measure_step(step, note, run_dir, scale, args) -> dict | None:
    rec = ps.record(args.driver, ps.SAMPLE_INTERVAL_US * 1e-6, args.range, ps.CHANNEL,
                    args.duration)
    return evaluate_step(step, note, run_dir, scale, rec)


def evaluate_step(step, note, run_dir, scale, rec) -> dict | None:
    """Save one recording (format of ps.record()) as step_XX.csv + step_XX_scale.csv,
    analyse it and return the summary row. Also used by magnus_gui.py."""
    v, dt, start = rec["v"], rec["dt"], rec["start"]
    if not len(v):
        print("  ! no samples recorded - step not saved")
        return None
    end = start + timedelta(seconds=len(v) * dt)
    stream_file = run_dir / f"step_{step:02d}.csv"
    ps.save(stream_file, v, dt, start, {**rec["meta"], "step": step, "note": note})

    rows = rf.analyse(rf.load(stream_file, rf.WINDOW_S))
    rpm = np.array([r["rpm"] for r in rows if np.isfinite(r["rpm"])])
    scale_rows = scale.between(start, end) if scale else []
    weights = np.array([w for _, w, _, _ in scale_rows])
    scale_file = run_dir / f"step_{step:02d}_scale.csv"
    if scale:
        save_scale_values(scale_file, scale_rows)
    return {
        "step": step, "note": note,
        "start": start.isoformat(timespec="milliseconds"),
        "end": end.isoformat(timespec="milliseconds"),
        "duration_s": len(v) * dt,
        "rpm_mean": float(rpm.mean()) if len(rpm) else np.nan,
        "rpm_std": float(rpm.std(ddof=1)) if len(rpm) > 1 else np.nan,
        "n_windows": len(rpm),
        "f_rot_Hz": float(rpm.mean() / 60) if len(rpm) else np.nan,
        "weight_mean": float(weights.mean()) if len(weights) else np.nan,
        "weight_std": float(weights.std(ddof=1)) if len(weights) > 1 else np.nan,
        "n_weights": len(weights),
        "unit": scale.unit if scale else "",
        "overrange": rec["meta"]["overrange"],
        "stream_file": stream_file.name,
        "scale_file": scale_file.name if scale else "",
    }


def main(argv=None):
    p = argparse.ArgumentParser(description="Magnus effect run: lift vs. rotation speed.")
    p.add_argument("--name", help="run name, e.g. 'rough_surface' (asked at the start if not "
                                  "given; empty = date and time)")
    p.add_argument("--duration", type=float, default=DURATION_S, help="seconds per step")
    p.add_argument("--scale-port", default=SCALE_PORT, help="COM port of the KERN scale")
    p.add_argument("--no-scale", action="store_true", help="run without the scale (rpm only)")
    p.add_argument("--driver", default=ps.DRIVER, choices=["auto", "ps2000a", "ps2000"])
    p.add_argument("--range", type=int, default=ps.RANGE_MV, choices=ps.RANGES_MV,
                   help="scope input range in +/- mV")
    p.add_argument("--no-show", action="store_true", help="do not open the plot at the end")
    args = p.parse_args(argv)

    name = args.name
    if name is None:
        try:
            name = input("Run name (e.g. 'rough_surface'), Enter = use date and time: ")
        except (KeyboardInterrupt, EOFError):
            print("\nCancelled.")
            return
    run_dir = run_folder(name)
    run_dir.mkdir(parents=True)
    scale = None
    if not args.no_scale:
        scale = ScaleLogger(args.scale_port, run_dir / "scale.csv")
        scale.start()
    print(f"Run folder: {run_dir.resolve()}")
    print(f"Scale: {'whole run -> scale.csv, each step -> step_XX_scale.csv' if scale else 'NOT used'}.  "
          f"Recording time per step: {args.duration:.0f} s.")

    steps, step = [], 1
    try:
        while True:
            if scale:
                time.sleep(0.3)
                print(f"\n  current scale reading: {scale.latest()}")
            note = input(f"Step {step}: set air/motor, wait until steady. Note for this step "
                         "(e.g. 'air on, motor off'), Enter = start, q = finish: ").strip()
            if note.lower() == "q":
                break
            result = measure_step(step, note, run_dir, scale, args)
            if result is None:
                continue
            steps.append(result)
            write_summary(run_dir / "summary.csv", steps)
            rpm_txt = (f"{result['rpm_mean']:.1f} +/- {result['rpm_std']:.1f} rpm"
                       if np.isfinite(result["rpm_mean"]) else "no rotation detected")
            w_txt = (f"{result['weight_mean']:.3f} +/- {result['weight_std']:.3f} "
                     f"{result['unit']} ({result['n_weights']} values)"
                     if np.isfinite(result["weight_mean"]) else "no scale values")
            print(f"==> Step {step} '{note}': {rpm_txt} | scale {w_txt}"
                  + ("  | OVER-RANGE: use a larger --range!" if result["overrange"] else ""))
            step += 1
    except (KeyboardInterrupt, EOFError):
        print("\nRun finished.")
    finally:
        if scale:
            scale.stop()

    if not steps:
        print("No steps recorded.")
        return
    write_summary(run_dir / "summary.csv", steps)
    print(f"\n{'step':>4}  {'rpm':>8}  {'scale':>10}  note")
    for s in steps:
        print(f"{s['step']:>4}  {s['rpm_mean']:8.1f}  {s['weight_mean']:10.3f}  {s['note']}")
    fig = plot_summary(steps, run_dir / "summary.png", run_dir.name)
    print(f"\nSaved to {run_dir.resolve()}")
    if fig is not None and not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
