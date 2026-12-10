"""
moku_controller.py

Hardware interface class for connecting to Moku:Go, driving the piezo mirror
with the built-in Waveform Generator, and acquiring synchronized oscilloscope
recordings from PD_x (Ch1) and PD_y (Ch2).
"""

from typing import Dict, Optional, Tuple

import numpy as np

from physics_solver import ExperimentConfig, InterferometerPhysics

try:
    from moku.instruments import Oscilloscope

    MOKU_AVAILABLE = True
except ImportError:
    Oscilloscope = None
    MOKU_AVAILABLE = False


class MokuController:
    """Manages connection, piezo actuation, and oscilloscope capture on Moku:Go."""

    MOKU_GO_MIN_V = -5.0
    MOKU_GO_MAX_V = 5.0

    def __init__(self) -> None:
        self._osc: Optional["Oscilloscope"] = None
        self._is_connected: bool = False
        self._sim_mode: bool = False
        self._active_drive: Dict[str, float] = {
            "freq": 5.0,
            "amp_vpp": 4.0,
            "offset_v": 2.0,
        }

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    @property
    def is_simulated(self) -> bool:
        return self._sim_mode

    def connect(self, ip_address: str, simulate: bool = False) -> str:
        """Connects to Moku:Go Oscilloscope or initializes simulation mode."""
        self.disconnect()

        if simulate:
            self._sim_mode = True
            self._is_connected = True
            return "Connected (Physics Simulation Mode)"

        if not MOKU_AVAILABLE:
            raise RuntimeError(
                "The 'moku' Python library is not installed. "
                "Install it with 'pip install moku' or enable Simulation Mode."
            )

        self._osc = Oscilloscope(ip_address.strip(), force_connect=True)
        self._osc.set_frontend(1, impedance="1MOhm", coupling="DC", range="10Vpp")
        self._osc.set_frontend(2, impedance="1MOhm", coupling="DC", range="10Vpp")
        self._sim_mode = False
        self._is_connected = True
        return f"Connected to Moku:Go at {ip_address.strip()}"

    def disconnect(self) -> None:
        """Safely zeroes output and closes the Moku session."""
        if self._osc is not None:
            try:
                self._osc.generate_waveform(1, type="Off")
                self._osc.relinquish_ownership()
            except Exception:
                pass
            finally:
                self._osc = None
        self._is_connected = False
        self._sim_mode = False

    def validate_drive_limits(
        self, amp_vpp: float, offset_v: float
    ) -> Tuple[float, float]:
        """Verifies waveform amplitude and offset stay within Moku:Go's +/- 5 V rail."""
        v_peak = amp_vpp / 2.0
        v_high = offset_v + v_peak
        v_low = offset_v - v_peak

        if v_high > self.MOKU_GO_MAX_V or v_low < self.MOKU_GO_MIN_V:
            raise ValueError(
                f"Output peaks [{v_low:.2f} V, {v_high:.2f} V] exceed Moku:Go "
                f"limits ({self.MOKU_GO_MIN_V} V to +{self.MOKU_GO_MAX_V} V)."
            )
        return amp_vpp, offset_v

    def configure_piezo_drive(self, config: ExperimentConfig) -> str:
        """Starts or updates the piezo driving waveform on Moku Output 1."""
        if not self._is_connected:
            raise RuntimeError("Not connected to Moku:Go.")

        amp_vpp, offset_v = self.validate_drive_limits(
            config.drive_amp_vpp, config.drive_offset_v
        )
        self._active_drive = {
            "freq": config.drive_freq_hz,
            "amp_vpp": amp_vpp,
            "offset_v": offset_v,
        }

        if self._sim_mode:
            return (
                f"[SIM] Driving Piezo: {config.waveform_type}, "
                f"{config.drive_freq_hz:.2f} Hz, {amp_vpp:.2f} Vpp, Offset {offset_v:.2f} V"
            )

        assert self._osc is not None
        self._osc.generate_waveform(
            channel=config.awg_channel,
            type=config.waveform_type,
            amplitude=amp_vpp,
            frequency=config.drive_freq_hz,
            offset=offset_v,
            symmetry=50.0,
        )
        return (
            f"Moku Out{config.awg_channel}: {config.waveform_type} @ "
            f"{config.drive_freq_hz:.2f} Hz ({amp_vpp:.2f} Vpp, {offset_v:+.2f} V)"
        )

    def stop_piezo_drive(self, channel: int = 1) -> None:
        """Turns off the piezo waveform generator output."""
        if not self._is_connected:
            return
        if not self._sim_mode and self._osc is not None:
            self._osc.generate_waveform(channel=channel, type="Off")

    def acquire_time_sequence(
        self, config: ExperimentConfig
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Records synchronized PD_x (Ch1) and PD_y (Ch2) traces over record_duration_s."""
        if not self._is_connected:
            raise RuntimeError("Not connected to Moku:Go.")

        if self._sim_mode:
            return InterferometerPhysics.simulate_quadrature_signals(config)

        assert self._osc is not None
        for ch in (1, 2):
            self._osc.set_frontend(
                ch, impedance="1MOhm", coupling="DC", range=config.input_range_vpp
            )

        # Configure acquisition window [0, record_duration_s]
        self._osc.set_timebase(0.0, config.record_duration_s)
        raw = self._osc.get_data(wait_reacquire=True)

        # Filter out trailing None entries on long Moku:Go oscilloscope frames
        valid_rows = [
            (t, c1, c2)
            for t, c1, c2 in zip(raw["time"], raw["ch1"], raw["ch2"])
            if t is not None and c1 is not None and c2 is not None
        ]
        if len(valid_rows) < 10:
            raise RuntimeError("Insufficient valid samples returned by Moku:Go.")

        arr = np.asarray(valid_rows, dtype=np.float64)
        t = arr[:, 0] - arr[0, 0]
        vx = arr[:, 1]
        vy = arr[:, 2]
        return t, vx, vy
