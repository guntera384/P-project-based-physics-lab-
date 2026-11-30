"""
Magnus effect run with a live GUI: rotation speed and scale reading as live
graphs, and a button to record a step once both are steady.

    python magnus_gui.py                  # real PicoScope + KERN scale
    python magnus_gui.py --simulate       # no hardware: fake motor + scale, to try it out

Same output and same analysis as magnus_run.py (data/runs/<name>/: scale.csv,
step_XX.csv, step_XX_scale.csv, summary.csv, summary.png), plus

    rpm.csv   the live rotation speed of the whole run (the values in the graph,
              one every RPM_EVERY_S from the last RPM_WINDOW_S of coil voltage),
              written live like scale.csv:  timestamp;rpm;f_rot_Hz;peak_mV
              timestamp = PC time of the middle of that window (same clock as
              scale.csv); rpm = nan: no rotation detected; peak_mV = largest
              |coil voltage| in the window

The differences:
- The PicoScope streams for the whole run, not only during a step, so the
  rotation speed is shown live between the steps. A step is the next
  DURATION seconds of that stream after you press "Start step".
- Live graphs of rpm and scale reading vs. time (recorded steps shaded), plus
  mean, spread and drift over the last few seconds. Use them to judge whether
  both are steady before you start a step.

Only one program can use the scope: close PicoScope 7 and don't run
magnus_run.py at the same time.

Keys: Enter = start step, Esc = stop the current step early (the data so far
are kept). Closing the window finishes the run (summary.csv + summary.png).

Requirements: as magnus_run.py (numpy, scipy, matplotlib, pyserial, picosdk)
"""

import argparse
import queue
import sys
import threading
import time
import tkinter as tk
from datetime import datetime, timedelta
from tkinter import messagebox, simpledialog, ttk

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

import magnus_run as mr
import picoscope_stream as ps
import rotation_frequency as rf

# ---------------------------------------------------------------------------
# Settings - defaults, most can be changed in the window or on the command line
# ---------------------------------------------------------------------------
VIEW_S = 120          # time span shown in the graphs (s); 0 = whole run
STEADY_S = 10         # mean / spread / drift are computed over the last STEADY_S seconds
RPM_EVERY_S = 0.5     # one live rpm value every 0.5 s ...
RPM_WINDOW_S = 1.0    # ... from the last 1 s of coil voltage
REFRESH_MS = 500      # graph update interval
# ps2000 driver: the driver is told a maximum sample count when streaming starts.
# As a precaution the stream is restarted between steps (about 1 s gap in the
# live graph, never during a step) once it has run for RESTART_S.
STREAM_BUDGET_S = 900
RESTART_S = 300
# Over-range warning: shown while the scope reported over-range (or a sample hit
# the range limit) within the last OVER_SHOW_S. The first SETTLE_S after the
# stream starts are ignored: the input can overshoot once when the scope is opened.
OVER_SHOW_S = 2.0
SETTLE_S = 0.5
# ---------------------------------------------------------------------------

C_RPM, C_SCALE, C_UNSTABLE = "#257de0", "#d9622b", "#9a9a9a"
C_STEP, C_REC = "#000000", "#e03131"
RPM_HEADER = "timestamp;rpm;f_rot_Hz;peak_mV\n"


# ===========================================================================
# Scope streaming (background thread)
# ===========================================================================
class ScopeStreamer(threading.Thread):
    """Streams the coil voltage all the time. Keeps a live rpm history and,
    on request, cuts out the next `duration` seconds as a step recording."""

    def __init__(self, scope, reopen, rpm_path):
        super().__init__(daemon=True)
        self.rpm_file = open(rpm_path, "w", encoding="utf-8")     # whole run, written live
        self.rpm_file.write(RPM_HEADER)
        self.scope, self.reopen = scope, reopen     # reopen() -> new scope (ps2000 restart)
        self.rpm = []                  # (datetime, rpm); rpm = nan: no rotation detected
        self.tail = np.empty(0)        # last RPM_WINDOW_S of voltage
        self.request = None            # duration (s) of a requested step
        self.rec = None                # step being recorded
        self.stop_step = False
        self.finished = queue.Queue()  # finished step recordings (ps.record() format)
        self.error = ""
        self.running = True
        self.range_mv = getattr(scope, "range_mv", None)
        self.last_over = -np.inf       # time.monotonic() of the last over-range
        self.peak_mv = np.nan          # largest |U| in the last RPM_WINDOW_S

    # --- called from the GUI ------------------------------------------------
    def start_step(self, duration_s):
        self.stop_step = False
        self.request = duration_s

    def progress(self):
        """(start datetime, seconds recorded, target seconds) or None."""
        rec = self.rec
        return (rec["start"], rec["n"] * self.dt, rec["n_target"] * self.dt) if rec else None

    @property
    def overrange(self):
        """True while there was an over-range in the last OVER_SHOW_S seconds."""
        return time.monotonic() - self.last_over < OVER_SHOW_S

    def _check_overrange(self, new):
        """Driver flag (reset after every read) or a sample at the range limit."""
        over = bool(getattr(self.scope, "overrange", False))
        self.scope.overrange = False
        if self.range_mv and len(new) and np.abs(new).max() >= 0.99 * self.range_mv:
            over = True
        if over and time.monotonic() - self.stream_t0 > SETTLE_S:
            self.last_over = time.monotonic()
            if self.rec is not None:
                self.rec["over"] = True

    # --- thread -------------------------------------------------------------
    def run(self):
        try:
            self._start_scope()
            next_rpm = time.monotonic() + RPM_EVERY_S
            while self.running:
                new = self.scope.read()
                now = datetime.now()
                if len(new):
                    self.tail = np.concatenate((self.tail, new))[-int(RPM_WINDOW_S / self.dt):]
                    self.peak_mv = float(np.abs(self.tail).max())
                    self._record(new, now)
                self._check_overrange(new)
                if time.monotonic() >= next_rpm:
                    next_rpm = time.monotonic() + RPM_EVERY_S
                    full = len(self.tail) >= 0.9 * RPM_WINDOW_S / self.dt
                    rpm = ps.live_rpm(self.tail, self.dt) if full else np.nan
                    t_mid = now - timedelta(seconds=len(self.tail) * self.dt / 2)
                    self.rpm.append((t_mid, rpm))
                    self.rpm_file.write(f"{t_mid.isoformat(timespec='milliseconds')};{rpm:.2f};"
                                        f"{rpm / 60:.4f};{self.peak_mV_txt()}\n")
                    self.rpm_file.flush()
                if self._restart_due():
                    self.scope.stop()
                    self.scope = self.reopen()
                    self._start_scope()
                time.sleep(0.02)
        except BaseException as exc:          # noqa: BLE001 - includes sys.exit from open_scope
            self.error = f"Scope stopped: {exc}"
        finally:
            self.rpm_file.close()
            try:
                self.scope.stop()
            except Exception:                 # noqa: BLE001
                pass

    def peak_mV_txt(self):
        return f"{self.peak_mv:.1f}" if np.isfinite(self.peak_mv) else "nan"

    def _start_scope(self):
        self.scope.start()
        self.dt = self.scope.dt
        self.tail = np.empty(0)
        self.stream_t0 = time.monotonic()

    def _restart_due(self):
        return (self.scope.name == "ps2000" and self.rec is None and self.request is None
                and time.monotonic() - self.stream_t0 > RESTART_S)

    def _record(self, new, now):
        if self.request is not None and self.rec is None:
            self.rec = {"chunks": [], "n": 0, "n_target": int(round(self.request / self.dt)),
                        "start": now - timedelta(seconds=len(new) * self.dt), "over": False}
            self.request = None
        rec = self.rec
        if rec is None:
            return
        rec["chunks"].append(new)
        rec["n"] += len(new)
        if rec["n"] >= rec["n_target"] or self.stop_step:
            self.rec = None
            v = np.concatenate(rec["chunks"])[:rec["n_target"]]
            self.finished.put({"v": v, "dt": self.dt, "start": rec["start"],
                               "meta": {"driver": self.scope.name, "channel": ps.CHANNEL,
                                        "range_mV": getattr(self.scope, "range_mv", ""),
                                        "overrange": int(rec["over"])}})


# ===========================================================================
# Simulation (--simulate): fake motor, coil and scale
# ===========================================================================
class SimMotor:
    """rpm follows the slider in the window with a 3 s time constant."""

    def __init__(self):
        self.target, self.rpm, self.t = 0.0, 0.0, time.monotonic()
        self.lock = threading.Lock()

    def update(self) -> float:
        with self.lock:
            now = time.monotonic()
            self.rpm += (1 - np.exp(-(now - self.t) / 3.0)) * (self.target - self.rpm)
            self.t = now
            return self.rpm


class SimScope:
    """Coil voltage: one bipolar pulse per magnet pass, height ~ rpm, plus noise."""
    name = "simulated"

    def __init__(self, motor, dt, range_mv):
        self.motor, self.dt, self.range_mv = motor, dt, range_mv
        self.overrange, self.phase = False, 0.0
        self.rng = np.random.default_rng()

    def start(self):
        self.t_last = time.monotonic()

    def read(self):
        n = int((time.monotonic() - self.t_last) / self.dt)
        if n == 0:
            return np.empty(0)
        self.t_last += n * self.dt
        f = self.motor.update() / 60
        phase = self.phase + 2 * np.pi * f * self.dt * np.arange(1, n + 1)
        self.phase = phase[-1] % (2 * np.pi)
        theta = np.angle(np.exp(1j * rf.N_MAGNETS * phase)) / rf.N_MAGNETS  # angle to magnet
        sigma = 0.05                                    # pulse width in rad (~1 ms at 1900 rpm)
        amp = 75.0 * f * 60 / 1000                      # ~75 mV per 1000 rpm (speed_test)
        v = amp * (-theta / sigma) * np.exp(0.5 - theta ** 2 / (2 * sigma ** 2))
        return v + self.rng.normal(0, 0.5, n)

    def stop(self):
        pass


class SimScale(mr.ScaleLogger):
    """Like ScaleLogger (writes scale.csv), but the reading drops with rpm."""

    def __init__(self, motor, path):
        threading.Thread.__init__(self, daemon=True)
        self.motor, self.unit, self.values = motor, "g", []
        self.lock, self.running = threading.Lock(), True
        self.file = open(path, "w", encoding="utf-8")
        self.file.write(mr.SCALE_HEADER)
        self.rng = np.random.default_rng()

    def run(self):
        while self.running:
            rpm = self.motor.update()
            weight = round(1.50 - 0.40 * (rpm / 3000) ** 2 + self.rng.normal(0, 0.01), 2)
            now = datetime.now()
            with self.lock:
                self.values.append((now, weight, "g", True))
            self.file.write(mr.scale_line(now, weight, "g", True))
            self.file.flush()
            time.sleep(0.3)

    def stop(self):
        self.running = False
        self.join(timeout=1)
        self.file.close()


# ===========================================================================
# GUI
# ===========================================================================
def steady_stats(t, y, t_now, span):
    """mean, std, drift (= slope x span) of the finite values in the last `span` s."""
    m = (t >= t_now - span) & np.isfinite(y)
    if m.sum() < 3:
        return None
    slope = np.polyfit(t[m], y[m], 1)[0]
    return y[m].mean(), y[m].std(ddof=1), slope * span


class App:
    def __init__(self, root, args, run_dir, streamer, scale, motor=None):
        self.root, self.args, self.run_dir = root, args, run_dir
        self.streamer, self.scale, self.motor = streamer, scale, motor
        self.t0 = datetime.now()
        self.steps, self.step_no = [], 1
        self.busy = False                   # a step is being recorded or saved
        self.note = ""
        self.results = queue.Queue()        # results of the saving thread
        self.rpm_t, self.rpm_v = [], []     # cached graph data (s since start)
        self.sc_t, self.sc_v, self.sc_ok = [], [], []
        self.n_rpm = self.n_sc = 0
        self.rec_spans = []                 # shading of the current recording
        self._build()
        root.protocol("WM_DELETE_WINDOW", self.finish)
        root.bind("<Return>", self.start_step)
        root.bind("<Escape>", self.stop_step)
        self.after_id = root.after(REFRESH_MS, self.refresh)

    def secs(self, t: datetime) -> float:
        return (t - self.t0).total_seconds()

    # --- layout ---------------------------------------------------------------
    def _build(self):
        r = self.root
        r.title(f"Magnus run - {self.run_dir.name}")
        r.geometry("1300x780")
        big = ("Segoe UI", 22, "bold")
        mid = ("Segoe UI", 10)
        bold = ("Segoe UI", 10, "bold")

        self.fig = Figure(figsize=(9, 7), dpi=100)
        self.ax_rpm, self.ax_sc = self.fig.subplots(2, 1, sharex=True)
        self.l_rpm, = self.ax_rpm.plot([], [], color=C_RPM, lw=1.5)
        self.l_sc, = self.ax_sc.plot([], [], color=C_SCALE, lw=1.5, marker="o", ms=3)
        self.l_unst, = self.ax_sc.plot([], [], ls="none", marker="o", ms=4, mfc="none",
                                       color=C_UNSTABLE, label="unstable (no unit)")
        self.ax_rpm.set_ylabel("rpm")
        self.ax_sc.set(ylabel="scale (g)", xlabel="time since start of run (s)")
        for ax, title in ((self.ax_rpm, "Rotation speed"), (self.ax_sc, "Scale reading")):
            ax.set_title(title, loc="left", fontsize=10)
            ax.grid(color="#e5e5e5")
            ax.spines[["top", "right"]].set_visible(False)
        self.fig.tight_layout()
        canvas = FigureCanvasTkAgg(self.fig, master=r)
        canvas.get_tk_widget().pack(side="left", fill="both", expand=True)
        self.canvas = canvas

        side = ttk.Frame(r, padding=10, width=330)
        side.pack(side="right", fill="y")
        side.pack_propagate(False)

        ttk.Label(side, text="Now", font=bold).pack(anchor="w")
        self.now_rpm = ttk.Label(side, text="-", font=big, foreground=C_RPM)
        self.now_rpm.pack(anchor="w")
        self.now_sc = ttk.Label(side, text="-", font=big, foreground=C_SCALE)
        self.now_sc.pack(anchor="w")
        self.warn = ttk.Label(side, text="", foreground=C_REC, font=bold, wraplength=300)
        self.warn.pack(anchor="w")

        row = ttk.Frame(side)
        row.pack(anchor="w", pady=(10, 0))
        ttk.Label(row, text="Last", font=bold).pack(side="left")
        self.steady_var = tk.StringVar(value=str(STEADY_S))
        ttk.Spinbox(row, from_=3, to=120, width=4, textvariable=self.steady_var).pack(
            side="left", padx=4)
        ttk.Label(row, text="s:  mean ± std,  drift", font=bold).pack(side="left")
        self.st_rpm = ttk.Label(side, text="", font=mid)
        self.st_rpm.pack(anchor="w")
        self.st_sc = ttk.Label(side, text="", font=mid)
        self.st_sc.pack(anchor="w")
        self.coil = ttk.Label(side, text="", font=mid, foreground="#666666")
        self.coil.pack(anchor="w")

        ttk.Separator(side).pack(fill="x", pady=10)
        self.step_lbl = ttk.Label(side, text="Step 1", font=bold)
        self.step_lbl.pack(anchor="w")
        ttk.Label(side, text="Note (e.g. 'air on, motor 3'):").pack(anchor="w")
        self.note_var = tk.StringVar()
        self.note_entry = ttk.Entry(side, textvariable=self.note_var, width=40)
        self.note_entry.pack(anchor="w", fill="x")
        row = ttk.Frame(side)
        row.pack(anchor="w", pady=4)
        ttk.Label(row, text="Duration (s):").pack(side="left")
        self.dur_var = tk.StringVar(value=f"{self.args.duration:g}")
        ttk.Spinbox(row, from_=1, to=600, width=6, textvariable=self.dur_var).pack(
            side="left", padx=4)
        row = ttk.Frame(side)
        row.pack(anchor="w", fill="x")
        self.btn_start = ttk.Button(row, text="Start step  (Enter)", command=self.start_step)
        self.btn_start.pack(side="left")
        self.btn_stop = ttk.Button(row, text="Stop early  (Esc)", command=self.stop_step,
                                   state="disabled")
        self.btn_stop.pack(side="left", padx=6)
        self.prog = ttk.Progressbar(side, maximum=1.0)
        self.prog.pack(fill="x", pady=(6, 0))
        self.status = ttk.Label(side, text="Ready.", wraplength=300)
        self.status.pack(anchor="w")

        ttk.Separator(side).pack(fill="x", pady=10)
        ttk.Label(side, text="Recorded steps", font=bold).pack(anchor="w")
        cols = ("step", "rpm", "scale", "note")
        self.tree = ttk.Treeview(side, columns=cols, show="headings", height=8)
        for c, w in zip(cols, (40, 95, 95, 90)):
            self.tree.heading(c, text=c)
            self.tree.column(c, width=w, anchor="e" if c != "note" else "w")
        self.tree.pack(fill="x")

        row = ttk.Frame(side)
        row.pack(anchor="w", pady=(10, 0))
        ttk.Label(row, text="Graph shows last").pack(side="left")
        self.view_var = tk.StringVar(value=str(self.args.view))
        ttk.Spinbox(row, from_=0, to=7200, increment=30, width=6,
                    textvariable=self.view_var).pack(side="left", padx=4)
        ttk.Label(row, text="s (0 = all)").pack(side="left")

        if self.motor is not None:
            ttk.Label(side, text="SIMULATION - motor (rpm):", foreground=C_REC).pack(
                anchor="w", pady=(10, 0))
            tk.Scale(side, from_=0, to=3000, resolution=50, orient="horizontal", length=300,
                     command=lambda v: setattr(self.motor, "target", float(v))).pack(anchor="w")

        ttk.Button(side, text="Finish run", command=self.finish).pack(side="bottom", fill="x")
        ttk.Label(side, text=str(self.run_dir), wraplength=300, foreground="#666666").pack(
            side="bottom", anchor="w", pady=4)
        self.note_entry.focus_set()

    # --- steps ----------------------------------------------------------------
    def start_step(self, event=None):
        if self.busy or self.streamer.error:
            return
        try:
            dur = float(self.dur_var.get())
            assert dur > 0
        except (ValueError, AssertionError):
            messagebox.showerror("Duration", "Duration must be a positive number of seconds.")
            return
        self.note = self.note_var.get().strip()
        self.busy = True
        self.streamer.start_step(dur)
        self.btn_start.state(["disabled"])
        self.btn_stop.state(["!disabled"])
        self.status.config(text=f"Step {self.step_no}: recording ...")

    def stop_step(self, event=None):
        if self.streamer.progress() is not None:
            self.streamer.stop_step = True

    def _check_steps(self):
        try:                                 # recording finished -> save it in the background
            rec = self.streamer.finished.get_nowait()
        except queue.Empty:
            pass
        else:
            self.btn_stop.state(["disabled"])
            self.status.config(text=f"Step {self.step_no}: saving and analysing ...")
            args = (self.step_no, self.note, rec)
            threading.Thread(target=self._save_step, args=args, daemon=True).start()
        try:                                 # saving finished
            step, res = self.results.get_nowait()
        except queue.Empty:
            return
        self.busy = False
        self.btn_start.state(["!disabled"])
        self.prog["value"] = 0
        if isinstance(res, Exception) or res is None:
            self.status.config(text=f"Step {step} NOT saved: {res or 'no samples recorded'}")
            return
        self.steps.append(res)
        mr.write_summary(self.run_dir / "summary.csv", self.steps)
        self._shade(self.secs(datetime.fromisoformat(res["start"])),
                    self.secs(datetime.fromisoformat(res["end"])), str(step))
        rpm_txt = (f"{res['rpm_mean']:.0f} ± {res['rpm_std']:.0f}"
                   if np.isfinite(res["rpm_mean"]) else "no rot.")
        w_txt = (f"{res['weight_mean']:.3f} ± {res['weight_std']:.3f}"
                 if np.isfinite(res["weight_mean"]) else "-")
        self.tree.insert("", "end", values=(step, rpm_txt, w_txt, res["note"]))
        self.tree.yview_moveto(1)
        self.status.config(text=f"Step {step} saved: {rpm_txt} rpm, scale {w_txt} {res['unit']}"
                           + ("  OVER-RANGE: use a larger --range!" if res["overrange"] else ""))
        self.step_no = step + 1
        self.step_lbl.config(text=f"Step {self.step_no}")
        self.note_var.set("")

    def _save_step(self, step, note, rec):
        try:
            res = mr.evaluate_step(step, note, self.run_dir, self.scale, rec)
        except Exception as exc:              # noqa: BLE001 - shown in the window
            res = exc
        self.results.put((step, res))

    def _shade(self, a, b, label, color=C_STEP, alpha=0.07):
        spans = []
        for ax in (self.ax_rpm, self.ax_sc):
            spans.append(ax.axvspan(a, b, color=color, alpha=alpha, lw=0))
        spans.append(self.ax_rpm.text((a + b) / 2, 1.0, label, transform=self.ax_rpm.get_xaxis_transform(),
                                      ha="center", va="top", fontsize=8, color="#555555",
                                      clip_on=True))
        return spans

    # --- periodic update ------------------------------------------------------
    def _new_data(self):
        rpm = self.streamer.rpm
        for t, v in rpm[self.n_rpm:len(rpm)]:
            self.rpm_t.append(self.secs(t))
            self.rpm_v.append(v)
        self.n_rpm = len(self.rpm_t)
        if self.scale:
            with self.scale.lock:
                new = self.scale.values[self.n_sc:]
            for t, w, _, ok in new:
                self.sc_t.append(self.secs(t))
                self.sc_v.append(w)
                self.sc_ok.append(ok)
            self.n_sc += len(new)

    def refresh(self):
        try:
            self._check_steps()
            self._new_data()
            self._draw()
        finally:
            self.after_id = self.root.after(REFRESH_MS, self.refresh)

    def _draw(self):
        t_now = self.secs(datetime.now())
        try:
            view = max(0.0, float(self.view_var.get()))
        except ValueError:
            view = VIEW_S
        try:
            span = max(2.0, float(self.steady_var.get()))
        except ValueError:
            span = STEADY_S
        lo = max(0.0, t_now - view) if view else 0.0
        rt, rv = np.array(self.rpm_t), np.array(self.rpm_v, dtype=float)
        st, sv = np.array(self.sc_t), np.array(self.sc_v, dtype=float)
        ok = np.array(self.sc_ok, dtype=bool)

        m = rt >= lo
        self.l_rpm.set_data(rt[m], rv[m])
        m = st >= lo
        self.l_sc.set_data(st[m], sv[m])
        self.l_unst.set_data(st[m & ~ok], sv[m & ~ok])
        for ax in (self.ax_rpm, self.ax_sc):
            ax.relim(visible_only=True)
            ax.autoscale_view(scalex=False)
        self.ax_sc.set_xlim(lo, max(t_now, lo + 10))
        unit = (self.scale.unit if self.scale else "") or "g"
        self.ax_sc.set_ylabel(f"scale ({unit})")

        # current values and steadiness
        last_rpm = rv[-1] if len(rv) else np.nan
        self.now_rpm.config(text=f"{last_rpm:,.0f} rpm" if np.isfinite(last_rpm)
                            else ("no rotation" if len(rv) else "waiting for scope ..."))
        self.now_sc.config(text=f"{sv[-1]:.3f} {unit}" if len(sv)
                           else ("no scale" if not self.scale else "waiting for scale ..."))
        s = steady_stats(rt, rv, t_now, span)
        self.st_rpm.config(text=f"rpm:    {s[0]:,.0f} ± {s[1]:.1f}    drift {s[2]:+.1f}"
                           if s else "rpm:    -")
        s = steady_stats(st, sv, t_now, span)
        self.st_sc.config(text=f"scale:  {s[0]:.3f} ± {s[1]:.3f}    drift {s[2]:+.3f} {unit}"
                          if s else "scale:  -")
        warn = []
        if self.streamer.error:
            warn.append(self.streamer.error)
        peak, rng = self.streamer.peak_mv, self.streamer.range_mv
        self.coil.config(text=f"coil peak:  {peak:.0f} mV  (scope range ±{rng} mV)"
                         if np.isfinite(peak) else "coil peak:  -")
        if self.streamer.overrange:
            warn.append("OVER-RANGE on the scope: use a larger --range!")
        self.warn.config(text="\n".join(warn))

        # recording in progress
        for a in self.rec_spans:
            a.remove()
        self.rec_spans = []
        prog = self.streamer.progress()
        if prog:
            start, done, target = prog
            a = self.secs(start)
            self.rec_spans = self._shade(a, a + done, f"{self.step_no} (rec.)", C_REC, 0.12)
            self.prog["value"] = done / target
            self.status.config(text=f"Step {self.step_no}: recording {done:5.1f} / {target:.0f} s"
                               "   (Esc = stop early)")
        self.canvas.draw_idle()

    # --- end ------------------------------------------------------------------
    def finish(self):
        if self.busy and not messagebox.askyesno(
                "Finish run", "A step is still being recorded or saved and will be lost.\n"
                              "Finish anyway?"):
            return
        self.root.after_cancel(self.after_id)
        self.root.destroy()


# ===========================================================================
def main(argv=None):
    p = argparse.ArgumentParser(description="Magnus effect run with live graphs.")
    p.add_argument("--name", help="run name (asked in a dialog if not given; empty = date/time)")
    p.add_argument("--duration", type=float, default=mr.DURATION_S, help="seconds per step")
    p.add_argument("--view", type=float, default=VIEW_S, help="seconds shown in the graphs")
    p.add_argument("--scale-port", default=mr.SCALE_PORT, help="COM port of the KERN scale")
    p.add_argument("--no-scale", action="store_true", help="run without the scale (rpm only)")
    p.add_argument("--driver", default=ps.DRIVER, choices=["auto", "ps2000a", "ps2000"])
    p.add_argument("--range", type=int, default=ps.RANGE_MV, choices=ps.RANGES_MV,
                   help="scope input range in +/- mV")
    p.add_argument("--simulate", action="store_true", help="no hardware: fake motor and scale")
    p.add_argument("--no-show", action="store_true", help="do not open the plot at the end")
    args = p.parse_args(argv)

    root = tk.Tk()
    root.withdraw()
    name = args.name
    if name is None:
        name = simpledialog.askstring("Magnus run", "Run name (e.g. 'rough_surface').\n"
                                      "Empty = use date and time.", parent=root)
        if name is None:
            print("Cancelled.")
            return
    if args.simulate and not name.strip():
        name = "SIMULATED"

    dt = ps.SAMPLE_INTERVAL_US * 1e-6
    motor = SimMotor() if args.simulate else None

    def open_scope(driver=args.driver):
        if motor:
            return SimScope(motor, dt, args.range)
        return ps.open_scope(driver, dt, args.range, ps.CHANNEL, STREAM_BUDGET_S)

    scope = scale = None
    try:
        scope = open_scope()                  # sys.exit with the reason if it fails
        run_dir = mr.run_folder(name)
        run_dir.mkdir(parents=True)
        if motor:
            scale = SimScale(motor, run_dir / "scale.csv")
        elif not args.no_scale:
            scale = mr.ScaleLogger(args.scale_port, run_dir / "scale.csv")
    except SystemExit as exc:
        if scope is not None:
            scope.stop()
        messagebox.showerror("Magnus run", f"{exc.code or 'Could not open the hardware.'}\n\n"
                                           "(details in the terminal)")
        raise
    if scale:
        scale.start()
    streamer = ScopeStreamer(scope, lambda: open_scope(scope.name), run_dir / "rpm.csv")
    streamer.start()
    print(f"Run folder: {run_dir.resolve()}")

    app = App(root, args, run_dir, streamer, scale, motor)
    root.deiconify()
    try:
        root.mainloop()
    finally:
        streamer.running = False
        streamer.join(timeout=3)
        if scale:
            scale.stop()

    steps = app.steps
    if not steps:
        print("No steps recorded.")
        return
    mr.write_summary(run_dir / "summary.csv", steps)
    print(f"\n{'step':>4}  {'rpm':>8}  {'scale':>10}  note")
    for s in steps:
        print(f"{s['step']:>4}  {s['rpm_mean']:8.1f}  {s['weight_mean']:10.3f}  {s['note']}")
    fig = mr.plot_summary(steps, run_dir / "summary.png", run_dir.name)
    print(f"\nSaved to {run_dir.resolve()}")
    if fig is not None and not args.no_show:
        plt.show()


if __name__ == "__main__":
    sys.exit(main())
