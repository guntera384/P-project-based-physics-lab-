"""
Record the coil voltage continuously with a PicoScope 2000 series scope
(Pico SDK streaming mode), instead of exporting single captures from PicoScope 7.

Why this is better than the PicoScope 7 export
----------------------------------------------
- One gap-free record of any length, instead of 64 separate 0.5 s captures.
- The PC clock time of the first sample is stored in the file. The KERN scale
  logger (kern_scale_reader.py) uses the same PC clock, so the rotation
  frequency and the weight can be matched in time.
- No clicking through "Save all waveforms". The file is ready for
  rotation_frequency.py.
- While it records, the script prints the current rotation speed (rpm) about once per second.

To test the analysis without a scope, use the synthetic file in the same format:
    python rotation_frequency.py data/rotation/test_run_glued_SYNTHETIC.csv

Setup
-----
1. Install the PicoSDK C libraries (picotech.com -> Downloads -> your scope ->
   "PicoSDK", 64-bit if your Python is 64-bit).
2. Install the Python wrappers (import name "picosdk"):
       pip install git+https://github.com/picotech/picosdk-python-wrappers
   (or clone that repository and run "pip install ." inside it)
3. CLOSE PicoScope 7. Only one program at a time can use the scope.
4. python picoscope_stream.py --duration 60
   Ctrl+C stops early; everything recorded until then is still saved.

The 2000 series uses two different drivers. "--driver auto" (the default)
tries ps2000a first, then ps2000, and prints which one opened the scope:
    ps2000a : expected for the 2405A (and 2206B/2207B/2208B, 2205A MSO, ...)
    ps2000  : expected for the 2205A and 2204A
(This model-to-driver list is not verified against Pico's documentation;
the auto mode does not depend on it.)

Requirements: numpy, picosdk
"""

import argparse
import ctypes
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Settings - defaults, all can be changed on the command line
# ---------------------------------------------------------------------------
DRIVER = "auto"            # "auto", "ps2000a" or "ps2000"
CHANNEL = "A"              # input channel of the coil
RANGE_MV = 500             # input range +/- mV. The pulse height grows with speed. Measured
                           # (runs speed_test, smooth_up_test): ~150 mV at 2100 rpm, ~260 mV
                           # at 3700 rpm, 345-390 mV at 4900 rpm -> +/-200 mV clips above
                           # ~2800 rpm. If "OVER-RANGE" shows up, use the next range (1000).
SAMPLE_INTERVAL_US = 40.0  # 40 us = 25 kS/s (same as the PicoScope 7 test run).
                           # Plenty for pulses of ~1 ms; only go lower for f_rot >> 100 Hz.
DURATION_S = 30.0          # length of the recording in seconds
OUT_DIR = Path(__file__).parent / "data" / "checks"   # function checks; gitignored
# ---------------------------------------------------------------------------

RANGES_MV = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000]


def _range_name(range_mv: int, prefix: str) -> str:
    return f"{prefix}_{range_mv}MV" if range_mv < 1000 else f"{prefix}_{range_mv // 1000}V"


# ===========================================================================
# Scope back-ends. Each one has: start(), read() -> new samples in mV, stop()
# ===========================================================================
class PS2000aScope:
    """Driver 'ps2000a' (most current 2000 series models)."""
    name = "ps2000a"

    def __init__(self, dt, range_mv, channel="A", duration_s=None):   # streams until stopped
        from picosdk.functions import assert_pico_ok
        from picosdk.ps2000a import ps2000a as ps
        self.ps, self.ok = ps, assert_pico_ok
        self.range_mv, self.channel = range_mv, channel
        self.handle = ctypes.c_int16()
        self.ok(ps.ps2000aOpenUnit(ctypes.byref(self.handle), None))
        self.overrange = False

        ch = ps.PS2000A_CHANNEL[f"PS2000A_CHANNEL_{channel}"]
        rng = ps.PS2000A_RANGE[_range_name(range_mv, "PS2000A")]
        dc = ps.PS2000A_COUPLING["PS2000A_DC"]
        self.ok(ps.ps2000aSetChannel(self.handle, ch, 1, dc, rng, 0.0))
        for other in "ABCD":         # switch other channels off -> higher max. rate
            if other != channel:     # (fails harmlessly on 2-channel models)
                ps.ps2000aSetChannel(self.handle, ps.PS2000A_CHANNEL[f"PS2000A_CHANNEL_{other}"],
                                     0, dc, rng, 0.0)
        max_adc = ctypes.c_int16()
        self.ok(ps.ps2000aMaximumValue(self.handle, ctypes.byref(max_adc)))
        self.max_adc = max_adc.value

        # driver ring buffer: ~5 s of data (read out every ~20 ms, so this is
        # plenty of margin if Windows stalls the script for a moment)
        self.interval_ns = ctypes.c_int32(int(round(dt * 1e9)))
        self.buf_len = int(max(50_000, 5.0 / dt))
        self.buf = np.zeros(self.buf_len, dtype=np.int16)
        self.ratio_none = ps.PS2000A_RATIO_MODE["PS2000A_RATIO_MODE_NONE"]
        self.ok(ps.ps2000aSetDataBuffers(self.handle, ch,
                                         self.buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                                         None, self.buf_len, 0, self.ratio_none))
        self.chunks = []
        self._cb = ps.StreamingReadyType(self._callback)   # keep a reference!

    def _callback(self, handle, n, start, overflow, trigger_at, triggered, auto_stop, param):
        if n > 0:
            self.chunks.append(self.buf[start:start + n].copy())
        if overflow & (1 << "ABCD".index(self.channel)):
            self.overrange = True

    def start(self):
        ps = self.ps
        self.ok(ps.ps2000aRunStreaming(self.handle, ctypes.byref(self.interval_ns),
                                       ps.PS2000A_TIME_UNITS["PS2000A_NS"],
                                       0, 1_000_000_000, 0, 1, self.ratio_none, self.buf_len))
        self.dt = self.interval_ns.value * 1e-9      # the driver may adjust the interval

    def read(self) -> np.ndarray:
        self.chunks = []
        for _ in range(20):          # collect everything the driver has ready
            n_before = len(self.chunks)
            self.ps.ps2000aGetStreamingLatestValues(self.handle, self._cb, None)
            if len(self.chunks) == n_before:
                break
        if not self.chunks:
            return np.empty(0)
        return np.concatenate(self.chunks).astype(float) * self.range_mv / self.max_adc

    def stop(self):
        self.ps.ps2000aStop(self.handle)
        self.ps.ps2000aCloseUnit(self.handle)


class PS2000Scope:
    """Driver 'ps2000' (older models such as 2204A / 2205A), 'fast streaming'."""
    name = "ps2000"

    def __init__(self, dt, range_mv, channel="A", duration_s=3600.0):
        from picosdk.ps2000 import ps2000
        self.ps = ps2000
        self.range_mv, self.dt = range_mv, dt
        self.ch = "AB".index(channel)
        # samples the driver may collect: the whole recording + 20 % margin
        self.max_samples = int(1.2 * duration_s / dt) + 100_000
        self.handle = ps2000.ps2000_open_unit()
        if self.handle <= 0:
            raise RuntimeError("ps2000_open_unit: no ps2000 scope found "
                               "(0 = none found, -1 = failed to open)")
        rng = ps2000.PS2000_VOLTAGE_RANGE[_range_name(range_mv, "PS2000")]
        if not ps2000.ps2000_set_channel(self.handle, self.ch, 1, 1, rng):
            raise RuntimeError("ps2000_set_channel failed")
        ps2000.ps2000_set_channel(self.handle, 1 - self.ch, 0, 1, rng)
        self.overrange = False
        self.chunks = []
        self._cb = ps2000.GetOverviewBuffersType(self._callback)   # keep a reference!

    def _callback(self, buffers, overflow, triggered_at, triggered, auto_stop, n_values):
        if n_values > 0:
            # buffers[2*ch] = max values; without aggregation max == the sample
            self.chunks.append(np.ctypeslib.as_array(buffers[2 * self.ch],
                                                     shape=(n_values,)).copy())
        if overflow & (1 << self.ch):
            self.overrange = True

    def start(self):
        interval_ns = int(round(self.dt * 1e9))
        ok = self.ps.ps2000_run_streaming_ns(self.handle, interval_ns, 2,  # 2 = ns
                                             self.max_samples, 0, 1, 50_000)
        if not ok:
            raise RuntimeError("ps2000_run_streaming_ns failed (interval too short?)")

    def read(self) -> np.ndarray:
        self.chunks = []
        self.ps.ps2000_get_streaming_last_values(self.handle, self._cb)
        if not self.chunks:
            return np.empty(0)
        return np.concatenate(self.chunks).astype(float) * self.range_mv / 32767

    def stop(self):
        self.ps.ps2000_stop(self.handle)
        self.ps.ps2000_close_unit(self.handle)


def open_scope(driver: str, dt: float, range_mv: int, channel: str, duration_s: float):
    errors = []
    for name, cls in (("ps2000a", PS2000aScope), ("ps2000", PS2000Scope)):
        if driver not in ("auto", name):
            continue
        try:
            return cls(dt, range_mv, channel, duration_s)
        except ImportError:
            sys.exit("The 'picosdk' Python package is missing. See the top of this file.")
        except Exception as exc:        # noqa: BLE001 - report every driver's reason
            errors.append(f"  {name}: {exc}")
    sys.exit("Could not open a PicoScope:\n" + "\n".join(errors) +
             "\nIs PicoScope 7 still open? Is the USB cable plugged in? "
             "Are the PicoSDK C libraries installed?")


# ===========================================================================
# Live frequency display (re-uses the analysis code)
# ===========================================================================
try:        # imported up front: importing it (matplotlib) mid-recording would stall
    import rotation_frequency as rf
except ImportError:
    rf = None


def live_rpm(v, dt):
    """Rotation speed of the last second, for the display only (never fatal)."""
    if rf is None:
        return float("nan")
    try:
        return 60 * rf.window_frequency(rf.find_passes(np.arange(len(v)) * dt, v))[0]
    except Exception:                   # noqa: BLE001
        return float("nan")


# ===========================================================================
def save(path: Path, v: np.ndarray, dt: float, start: datetime, meta: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {"start_time": start.isoformat(timespec="milliseconds"),
            "sample_interval_s": f"{dt:.9g}", "n_samples": len(v), **meta}
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("# PicoScope stream recording (picoscope_stream.py)\n")
        for k, val in meta.items():
            fh.write(f"# {k}: {val}\n")
        fh.write("time_s,voltage_mV\n")
        np.savetxt(fh, np.column_stack((np.arange(len(v)) * dt, v)),
                   fmt=("%.7f", "%.3f"), delimiter=",")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--driver", default=DRIVER, choices=["auto", "ps2000a", "ps2000"])
    p.add_argument("--channel", default=CHANNEL, choices=list("ABCD"))
    p.add_argument("--range", type=int, default=RANGE_MV, choices=RANGES_MV,
                   help="input range in +/- mV")
    p.add_argument("--interval-us", type=float, default=SAMPLE_INTERVAL_US)
    p.add_argument("--duration", type=float, default=DURATION_S, help="seconds")
    p.add_argument("--out", type=Path,
                   help="output CSV file; default data/checks/stream_<time>.csv")
    args = p.parse_args(argv)

    out = args.out or OUT_DIR / f"stream_{datetime.now():%Y-%m-%d_%H-%M-%S}.csv"
    rec = record(args.driver, args.interval_us * 1e-6, args.range, args.channel, args.duration)
    if not len(rec["v"]):
        sys.exit("No samples recorded.")
    save(out, rec["v"], rec["dt"], rec["start"], rec["meta"])
    print(f"Saved {len(rec['v'])} samples ({len(rec['v']) * rec['dt']:.1f} s) to {out.resolve()}")
    print(f"Analyse with:  python rotation_frequency.py \"{out}\"")


def record(driver, dt, range_mv, channel, duration_s, indent="  "):
    """Open the scope, stream for duration_s seconds (Ctrl+C stops early), close it.

    Returns dict(v = samples in mV, dt, start = PC time of the first sample,
    meta = info for the file header). Used by main() and by magnus_run.py.
    """
    scope = open_scope(driver, dt, range_mv, channel, duration_s)
    start = datetime.now()
    scope.start()
    dt = scope.dt if hasattr(scope, "dt") else dt
    t_mono = time.monotonic()
    print(f"{indent}Recording with {scope.name}: channel {channel}, +/-{range_mv} mV, "
          f"{1e-3 / dt:.1f} kS/s, {duration_s:.0f} s. Ctrl+C stops early.")

    chunks, n_total, next_print = [], 0, 1.0
    try:
        while (elapsed := time.monotonic() - t_mono) < duration_s:
            new = scope.read()
            if len(new):
                chunks.append(new)
                n_total += len(new)
            if elapsed >= next_print:
                tail = np.concatenate(chunks)[-int(1.0 / dt):] if chunks else np.empty(0)
                rpm = live_rpm(tail, dt) if len(tail) > 0.5 / dt else float("nan")
                lost = 1 - n_total * dt / elapsed
                print(f"{indent}t = {elapsed:5.1f} s   samples = {n_total:9d}   "
                      f"~ {rpm:6.0f} rpm"
                      + ("   OVER-RANGE: use a larger --range!" if scope.overrange else "")
                      + (f"   (behind by {100 * lost:.0f} %)" if lost > 0.05 else ""))
                next_print += 1.0
            time.sleep(0.02)
    except KeyboardInterrupt:
        print(f"\n{indent}Stopped by user.")
    finally:
        try:
            last = scope.read()             # drain what arrived since the last poll
            if len(last):
                chunks.append(last)
        except Exception:                   # noqa: BLE001
            pass
        scope.stop()

    v = np.concatenate(chunks) if chunks else np.empty(0)
    meta = {"driver": scope.name, "channel": channel, "range_mV": range_mv,
            "overrange": int(scope.overrange)}
    return {"v": v, "dt": dt, "start": start, "meta": meta}


if __name__ == "__main__":
    main()
