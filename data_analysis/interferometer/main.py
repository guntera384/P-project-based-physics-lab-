"""
main.py

Entry point and Tkinter/Matplotlib GUI for the Mach-Zehnder quadrature
interferometer experiment. Coordinates MokuController (hardware) and
HeydemannEllipseSolver (physics).
"""

import csv
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Optional

import matplotlib

matplotlib.use("TkAgg")  # Must be called before importing matplotlib.backends

import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure

from moku_controller import MOKU_AVAILABLE, MokuController
from physics_solver import (
    ExperimentConfig,
    HeydemannEllipseSolver,
    MeasurementResult,
)


class InterferometerApp:
    """Main Tkinter GUI driving the Moku:Go piezo controller and phase solver."""

    GEOMETRY_OPTIONS = {
        "√2 (45° Mirror: ΔL = √2·d)": float(np.sqrt(2.0)),
        "√2 / 2 (Report Eq. Sec. 2: ΔL = (√2/2)·d)": float(np.sqrt(2.0) / 2.0),
        "2.0 (Normal Reflection: ΔL = 2·d)": 2.0,
    }

    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Mach-Zehnder Quadrature Interferometer — Piezo Controller")
        self.root.geometry("1360x850")
        self.root.minsize(1100, 740)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self.controller = MokuController()
        self.solver = HeydemannEllipseSolver()
        self.latest_result: Optional[MeasurementResult] = None

        self._init_tk_variables()
        self._build_layout()

    def _init_tk_variables(self) -> None:
        default_cfg = ExperimentConfig(simulation_mode=not MOKU_AVAILABLE)
        self.var_ip = tk.StringVar(value=default_cfg.moku_ip)
        self.var_sim = tk.BooleanVar(value=default_cfg.simulation_mode)

        self.var_waveform = tk.StringVar(value=default_cfg.waveform_type)
        self.var_freq = tk.StringVar(value=str(default_cfg.drive_freq_hz))
        self.var_amp = tk.StringVar(value=str(default_cfg.drive_amp_vpp))
        self.var_offset = tk.StringVar(value=str(default_cfg.drive_offset_v))

        self.var_duration = tk.StringVar(value=str(default_cfg.record_duration_s))
        self.var_range = tk.StringVar(value=default_cfg.input_range_vpp)

        self.var_wavelength = tk.StringVar(value=str(default_cfg.wavelength_nm))
        self.var_geom_label = tk.StringVar(
            value=list(self.GEOMETRY_OPTIONS.keys())[0]
        )

        self.var_status = tk.StringVar(
            value="Disconnected. Enable Simulation Mode or enter Moku:Go IP to connect."
        )

    def _build_layout(self) -> None:
        container = ttk.Frame(self.root)
        container.pack(fill=tk.BOTH, expand=True, padx=8, pady=8)

        # Left column: Fixed-width sidebar so macOS Tk cannot collapse it
        left_frame = ttk.Frame(container, width=395)
        left_frame.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        left_frame.pack_propagate(False)

        self._build_connection_panel(left_frame)
        self._build_piezo_panel(left_frame)
        self._build_scope_panel(left_frame)
        self._build_optics_panel(left_frame)
        self._build_results_panel(left_frame)

        # Right column: Plots
        right_frame = ttk.Frame(container)
        right_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self._build_plots(right_frame)

        # Bottom Status Bar
        status_bar = ttk.Label(
            self.root,
            textvariable=self.var_status,
            relief=tk.SUNKEN,
            anchor=tk.W,
            padding=(8, 4),
        )
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

    def _build_connection_panel(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(parent, text="1. Moku:Go Connection", padding=6)
        box.pack(fill=tk.X, pady=(0, 5))

        row1 = ttk.Frame(box)
        row1.pack(fill=tk.X, pady=1)
        ttk.Label(row1, text="Moku IP:").pack(side=tk.LEFT)
        ttk.Entry(row1, textvariable=self.var_ip, width=16).pack(
            side=tk.LEFT, padx=6
        )
        ttk.Checkbutton(
            row1, text="Simulation Mode", variable=self.var_sim
        ).pack(side=tk.LEFT)

        row2 = ttk.Frame(box)
        row2.pack(fill=tk.X, pady=(4, 0))
        self.btn_connect = ttk.Button(
            row2, text="Connect", command=self._handle_connect
        )
        self.btn_connect.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.btn_disconnect = ttk.Button(
            row2,
            text="Disconnect",
            command=self._handle_disconnect,
            state=tk.DISABLED,
        )
        self.btn_disconnect.pack(side=tk.LEFT, fill=tk.X, expand=True)

    def _build_piezo_panel(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(
            parent, text="2. Piezo Actuator Drive (Moku Out 1, ±5 V max)", padding=6
        )
        box.pack(fill=tk.X, pady=(0, 5))

        grid = ttk.Frame(box)
        grid.pack(fill=tk.X)

        ttk.Label(grid, text="Waveform:").grid(row=0, column=0, sticky=tk.W, pady=1)
        ttk.Combobox(
            grid,
            textvariable=self.var_waveform,
            values=["Sine", "Ramp"],
            state="readonly",
            width=14,
        ).grid(row=0, column=1, sticky=tk.E, pady=1)

        ttk.Label(grid, text="Frequency f_m (Hz):").grid(
            row=1, column=0, sticky=tk.W, pady=1
        )
        ttk.Entry(grid, textvariable=self.var_freq, width=16).grid(
            row=1, column=1, sticky=tk.E, pady=1
        )

        ttk.Label(grid, text="Amplitude (Vpp):").grid(
            row=2, column=0, sticky=tk.W, pady=1
        )
        ttk.Entry(grid, textvariable=self.var_amp, width=16).grid(
            row=2, column=1, sticky=tk.E, pady=1
        )

        ttk.Label(grid, text="DC Offset (V):").grid(
            row=3, column=0, sticky=tk.W, pady=1
        )
        ttk.Entry(grid, textvariable=self.var_offset, width=16).grid(
            row=3, column=1, sticky=tk.E, pady=1
        )

        grid.columnconfigure(0, weight=1)

        btn_row = ttk.Frame(box)
        btn_row.pack(fill=tk.X, pady=(5, 0))
        self.btn_drive = ttk.Button(
            btn_row,
            text="Start / Update Piezo Drive",
            command=self._handle_start_drive,
            state=tk.DISABLED,
        )
        self.btn_drive.pack(side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 4))

        self.btn_stop_drive = ttk.Button(
            btn_row,
            text="Stop Out 1",
            command=self._handle_stop_drive,
            state=tk.DISABLED,
        )
        self.btn_stop_drive.pack(side=tk.LEFT)

    def _build_scope_panel(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(
            parent, text="3. Oscilloscope Time Sequence (Ch1=PDx, Ch2=PDy)", padding=6
        )
        box.pack(fill=tk.X, pady=(0, 5))

        grid = ttk.Frame(box)
        grid.pack(fill=tk.X)

        ttk.Label(grid, text="Recording Duration (s):").grid(
            row=0, column=0, sticky=tk.W, pady=1
        )
        ttk.Entry(grid, textvariable=self.var_duration, width=16).grid(
            row=0, column=1, sticky=tk.E, pady=1
        )

        ttk.Label(grid, text="Input Range:").grid(
            row=1, column=0, sticky=tk.W, pady=1
        )
        ttk.Combobox(
            grid,
            textvariable=self.var_range,
            values=["2Vpp", "10Vpp", "40Vpp"],
            state="readonly",
            width=14,
        ).grid(row=1, column=1, sticky=tk.E, pady=1)

        grid.columnconfigure(0, weight=1)

        self.btn_record = ttk.Button(
            box,
            text="Record Sequence & Solve Piezo d(t)",
            command=self._handle_record_and_solve,
            state=tk.DISABLED,
        )
        self.btn_record.pack(fill=tk.X, pady=(5, 0))

    def _build_optics_panel(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(
            parent, text="4. Interferometer Optical Elements", padding=6
        )
        box.pack(fill=tk.X, pady=(0, 5))

        grid = ttk.Frame(box)
        grid.pack(fill=tk.X)

        ttk.Label(grid, text="Laser Wavelength λ (nm):").grid(
            row=0, column=0, sticky=tk.W, pady=1
        )
        ttk.Entry(grid, textvariable=self.var_wavelength, width=14).grid(
            row=0, column=1, sticky=tk.E, pady=1
        )

        ttk.Label(grid, text="Geometry Factor:").grid(
            row=1, column=0, sticky=tk.W, pady=1
        )
        ttk.Combobox(
            grid,
            textvariable=self.var_geom_label,
            values=list(self.GEOMETRY_OPTIONS.keys()),
            state="readonly",
            width=26,
        ).grid(row=1, column=1, sticky=tk.E, pady=1)

        grid.columnconfigure(0, weight=1)

    def _build_results_panel(self, parent: ttk.Frame) -> None:
        box = ttk.LabelFrame(
            parent, text="5. Heydemann Calibration & Solved Motion", padding=6
        )
        box.pack(fill=tk.BOTH, expand=True)

        self.txt_results = tk.Text(
            box, height=10, width=42, font=("Menlo", 10), state=tk.DISABLED
        )
        self.txt_results.pack(fill=tk.BOTH, expand=True)

        self.btn_export = ttk.Button(
            box,
            text="Export Time Series & d(t) to CSV",
            command=self._handle_export_csv,
            state=tk.DISABLED,
        )
        self.btn_export.pack(fill=tk.X, pady=(5, 0))

    def _build_plots(self, parent: ttk.Frame) -> None:
        self.fig = Figure(figsize=(8.8, 7.6), dpi=100)
        gs = self.fig.add_gridspec(
            2, 2, height_ratios=[1.0, 1.05], hspace=0.35, wspace=0.28
        )

        self.ax_raw = self.fig.add_subplot(gs[0, 0])
        self.ax_lissajous = self.fig.add_subplot(gs[0, 1])
        self.ax_disp = self.fig.add_subplot(gs[1, :])

        self._style_empty_axes()

        self.canvas = FigureCanvasTkAgg(self.fig, master=parent)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        toolbar = NavigationToolbar2Tk(self.canvas, parent)
        toolbar.update()

    def _style_empty_axes(self) -> None:
        self.ax_raw.clear()
        self.ax_raw.set_title("Photodiode Signals vs. Time")
        self.ax_raw.set_xlabel("Time (s)")
        self.ax_raw.set_ylabel("Voltage (V)")
        self.ax_raw.grid(True, alpha=0.3)

        self.ax_lissajous.clear()
        self.ax_lissajous.set_title("Quadrature Lissajous Ellipse (PDy vs. PDx)")
        self.ax_lissajous.set_xlabel("PD_x Voltage (V)")
        self.ax_lissajous.set_ylabel("PD_y Voltage (V)")
        self.ax_lissajous.set_aspect("equal", adjustable="datalim")
        self.ax_lissajous.grid(True, alpha=0.3)

        self.ax_disp.clear()
        self.ax_disp.set_title("Solved Piezo Displacement d(t) from Unwrapped Phase")
        self.ax_disp.set_xlabel("Time (s)")
        self.ax_disp.set_ylabel("Displacement d(t) (µm)")
        self.ax_disp.grid(True, alpha=0.3)

    # --------------------------------------------------------------------------
    # Event Handlers
    # --------------------------------------------------------------------------

    def _read_config(self) -> ExperimentConfig:
        freq = float(self.var_freq.get())
        amp = float(self.var_amp.get())
        offset = float(self.var_offset.get())
        duration = float(self.var_duration.get())
        wavelength = float(self.var_wavelength.get())

        if freq <= 0 or duration <= 0 or wavelength <= 0:
            raise ValueError("Frequency, duration, and wavelength must be positive.")

        geom_factor = self.GEOMETRY_OPTIONS[self.var_geom_label.get()]

        return ExperimentConfig(
            moku_ip=self.var_ip.get(),
            simulation_mode=self.var_sim.get(),
            waveform_type=self.var_waveform.get(),
            drive_freq_hz=freq,
            drive_amp_vpp=amp,
            drive_offset_v=offset,
            record_duration_s=duration,
            input_range_vpp=self.var_range.get(),
            wavelength_nm=wavelength,
            geometry_factor=geom_factor,
        )

    def _handle_connect(self) -> None:
        try:
            status = self.controller.connect(
                ip_address=self.var_ip.get(), simulate=self.var_sim.get()
            )
            self.var_status.set(status)
            self.btn_connect.config(state=tk.DISABLED)
            self.btn_disconnect.config(state=tk.NORMAL)
            self.btn_drive.config(state=tk.NORMAL)
            self.btn_stop_drive.config(state=tk.NORMAL)
            self.btn_record.config(state=tk.NORMAL)
        except Exception as exc:
            messagebox.showerror("Connection Error", str(exc))

    def _handle_disconnect(self) -> None:
        self.controller.disconnect()
        self.var_status.set("Disconnected.")
        self.btn_connect.config(state=tk.NORMAL)
        self.btn_disconnect.config(state=tk.DISABLED)
        self.btn_drive.config(state=tk.DISABLED)
        self.btn_stop_drive.config(state=tk.DISABLED)
        self.btn_record.config(state=tk.DISABLED)

    def _handle_start_drive(self) -> None:
        try:
            cfg = self._read_config()
            msg = self.controller.configure_piezo_drive(cfg)
            self.var_status.set(msg)
        except Exception as exc:
            messagebox.showerror("Piezo Drive Error", str(exc))

    def _handle_stop_drive(self) -> None:
        try:
            self.controller.stop_piezo_drive(channel=1)
            self.var_status.set("Piezo waveform output (Out 1) turned OFF.")
        except Exception as exc:
            messagebox.showerror("Output Error", str(exc))

    def _handle_record_and_solve(self) -> None:
        try:
            cfg = self._read_config()
            self.controller.configure_piezo_drive(cfg)
        except Exception as exc:
            messagebox.showerror("Configuration Error", str(exc))
            return

        self.btn_record.config(state=tk.DISABLED)
        self.var_status.set(
            f"Recording {cfg.record_duration_s:.3f} s sequence from oscilloscope..."
        )

        worker = threading.Thread(
            target=self._run_acquisition_worker, args=(cfg,), daemon=True
        )
        worker.start()

    def _run_acquisition_worker(self, cfg: ExperimentConfig) -> None:
        try:
            t, vx, vy = self.controller.acquire_time_sequence(cfg)
            result = self.solver.solve(t, vx, vy, cfg)
            self.root.after(0, lambda: self._on_acquisition_complete(result, cfg))
        except Exception as exc:
            self.root.after(0, lambda: self._on_acquisition_error(str(exc)))

    def _on_acquisition_error(self, error_msg: str) -> None:
        self.btn_record.config(state=tk.NORMAL)
        self.var_status.set("Acquisition failed.")
        messagebox.showerror("Acquisition Error", error_msg)

    def _on_acquisition_complete(
        self, result: MeasurementResult, cfg: ExperimentConfig
    ) -> None:
        self.latest_result = result
        self.btn_record.config(state=tk.NORMAL)
        self.btn_export.config(state=tk.NORMAL)

        self._update_plots(result, cfg)
        self._update_results_text(result, cfg)

        nyquist_warn = ""
        if result.max_fringe_freq_hz > 0.4 * result.sample_rate_hz:
            nyquist_warn = " [WARNING: Fringe rate near Nyquist — shorten duration]"

        self.var_status.set(
            f"Captured {len(result.time_s)} samples @ {result.sample_rate_hz:.1f} Sa/s | "
            f"Piezo Travel: {result.peak_to_peak_d_um:.3f} µm pk-pk{nyquist_warn}"
        )

    def _update_plots(
        self, res: MeasurementResult, cfg: ExperimentConfig
    ) -> None:
        self._style_empty_axes()

        # 1. Raw Photodiode Traces
        self.ax_raw.plot(
            res.time_s, res.vx_raw, label="PD_x (Ch1)", lw=1.0, color="#1f77b4"
        )
        self.ax_raw.plot(
            res.time_s, res.vy_raw, label="PD_y (Ch2)", lw=1.0, color="#ff7f0e"
        )
        self.ax_raw.legend(loc="upper right", fontsize=8)

        # 2. Lissajous Ellipse (Raw XY + Fitted Heydemann Ellipse)
        self.ax_lissajous.plot(
            res.vx_raw,
            res.vy_raw,
            ".",
            markersize=2.0,
            alpha=0.45,
            color="#2ca02c",
            label="Recorded Data",
        )
        x_fit, y_fit = self.solver.generate_ellipse_curve(res)
        self.ax_lissajous.plot(
            x_fit,
            y_fit,
            "-",
            lw=1.8,
            color="#d62728",
            label="Heydemann Fit",
        )
        self.ax_lissajous.plot(
            res.x0,
            res.y0,
            "kx",
            markersize=7,
            markeredgewidth=1.5,
            label="Center (x₀, y₀)",
        )
        self.ax_lissajous.legend(loc="upper right", fontsize=8)

        # 3. Solved Piezo Displacement d(t)
        d_um = res.displacement_m * 1e6
        self.ax_disp.plot(
            res.time_s, d_um, color="#9467bd", lw=1.5, label="Reconstructed d(t)"
        )
        self.ax_disp.axhline(0.0, color="gray", linestyle="--", lw=0.8)
        self.ax_disp.set_title(
            f"Piezo Mirror Displacement d(t)  |  "
            f"Amplitude A = {res.amplitude_d_um:.3f} µm  |  "
            f"Peak-to-Peak = {res.peak_to_peak_d_um:.3f} µm  (λ = {cfg.wavelength_nm:.0f} nm)"
        )
        self.ax_disp.legend(loc="upper right", fontsize=8)

        self.canvas.draw()

    def _update_results_text(
        self, res: MeasurementResult, cfg: ExperimentConfig
    ) -> None:
        alpha_deg = np.rad2deg(res.alpha_rad)
        fit_status = (
            "Conic Ellipse Fit OK" if res.fit_valid else "Partial-Arc Bounding Box"
        )

        summary = (
            f"Calibration Method : {fit_status}\n"
            f"----------------------------------------\n"
            f"Ellipse Center x0  : {res.x0:+.4f} V\n"
            f"Ellipse Center y0  : {res.y0:+.4f} V\n"
            f"Amplitude a_x      : {res.ax:.4f} V\n"
            f"Amplitude a_y      : {res.ay:.4f} V\n"
            f"Quadrature Error α : {alpha_deg:+.2f} deg\n"
            f"----------------------------------------\n"
            f"Sample Rate        : {res.sample_rate_hz:.1f} Sa/s\n"
            f"Max Fringe Freq    : {res.max_fringe_freq_hz:.1f} Hz\n"
            f"Total Phase Span   : {np.ptp(res.unwrapped_phase_rad):.2f} rad\n"
            f"Piezo Travel (pk-pk): {res.peak_to_peak_d_um:.4f} µm\n"
            f"Piezo Amplitude A  : {res.amplitude_d_um:.4f} µm\n"
        )

        self.txt_results.config(state=tk.NORMAL)
        self.txt_results.delete("1.0", tk.END)
        self.txt_results.insert(tk.END, summary)
        self.txt_results.config(state=tk.DISABLED)

    def _handle_export_csv(self) -> None:
        if self.latest_result is None:
            return

        file_path = filedialog.asksaveasfilename(
            defaultextension=".csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
            initialfile="interferometer_piezo_run.csv",
        )
        if not file_path:
            return

        res = self.latest_result
        with open(file_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    "time_s",
                    "vx_raw_V",
                    "vy_raw_V",
                    "ix_norm",
                    "iy_norm",
                    "unwrapped_phase_rad",
                    "optical_path_diff_m",
                    "piezo_displacement_m",
                ]
            )
            for row in zip(
                res.time_s,
                res.vx_raw,
                res.vy_raw,
                res.ix_norm,
                res.iy_norm,
                res.unwrapped_phase_rad,
                res.opd_m,
                res.displacement_m,
            ):
                writer.writerow(row)

        self.var_status.set(f"Saved dataset to {file_path}")

    def _on_close(self) -> None:
        self.controller.disconnect()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    app = InterferometerApp(root)
    root.mainloop()
