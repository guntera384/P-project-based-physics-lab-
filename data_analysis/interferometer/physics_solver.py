"""
physics_solver.py

Physical models, quadrature interferometer equations, Heydemann ellipse
calibration, and phase-unwrapping solver for the Mach-Zehnder piezo experiment.
"""

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass
class ExperimentConfig:
    """Holds hardware, optical, and geometric parameters for the experiment."""

    moku_ip: str = "192.168.73.1"
    simulation_mode: bool = False

    # Piezo actuator drive parameters (Moku:Go limits: +/- 5 V)
    awg_channel: int = 1
    waveform_type: str = "Sine"
    drive_freq_hz: float = 5.0
    drive_amp_vpp: float = 4.0
    drive_offset_v: float = 2.0

    # Oscilloscope acquisition parameters
    record_duration_s: float = 0.5
    input_range_vpp: str = "10Vpp"

    # Optical & geometric parameters
    wavelength_nm: float = 650.0
    geometry_factor: float = float(np.sqrt(2.0))  # delta = geometry_factor * d


@dataclass
class MeasurementResult:
    """Stores raw signals, Heydemann ellipse fit parameters, and solved d(t)."""

    time_s: np.ndarray
    vx_raw: np.ndarray
    vy_raw: np.ndarray

    # Heydemann calibration parameters
    x0: float
    y0: float
    ax: float
    ay: float
    alpha_rad: float  # Quadrature phase error (phi_y - phi_x)
    fit_valid: bool

    # Normalized quadrature signals & reconstructed motion
    ix_norm: np.ndarray
    iy_norm: np.ndarray
    unwrapped_phase_rad: np.ndarray
    opd_m: np.ndarray
    displacement_m: np.ndarray

    # Derived summary metrics
    peak_to_peak_d_um: float
    amplitude_d_um: float
    max_fringe_freq_hz: float
    sample_rate_hz: float


class InterferometerPhysics:
    """Encapsulates analytical physical formulas for the quadrature interferometer."""

    @staticmethod
    def wavenumber(wavelength_nm: float) -> float:
        """Computes optical wavenumber k = 2*pi / lambda in rad/m."""
        lam_m = wavelength_nm * 1e-9
        return 2.0 * np.pi / lam_m

    @staticmethod
    def phase_to_opd(delta_phi_rad: np.ndarray, wavelength_nm: float) -> np.ndarray:
        """Converts optical phase shift (rad) into optical path difference delta(t) (m)."""
        k = InterferometerPhysics.wavenumber(wavelength_nm)
        return delta_phi_rad / k

    @staticmethod
    def opd_to_displacement(opd_m: np.ndarray, geometry_factor: float) -> np.ndarray:
        """Converts optical path difference delta(t) into piezo extension d(t) (m)."""
        return opd_m / geometry_factor

    @staticmethod
    def instantaneous_fringe_frequency(
        unwrapped_phase_rad: np.ndarray, time_s: np.ndarray
    ) -> np.ndarray:
        """Computes f_fringe(t) = (1 / 2*pi) * |d(phi)/dt| in Hz."""
        return np.abs(np.gradient(unwrapped_phase_rad, time_s)) / (2.0 * np.pi)

    @staticmethod
    def theoretical_max_fringe_frequency(
        amplitude_m: float,
        drive_freq_hz: float,
        wavelength_nm: float,
        geometry_factor: float,
    ) -> float:
        """
        Computes maximum instantaneous fringe frequency for sinusoidal motion:
            f_fringe,max = (2 * pi * geometry_factor * A * f_m) / lambda
        """
        lam_m = wavelength_nm * 1e-9
        return (2.0 * np.pi * geometry_factor * amplitude_m * drive_freq_hz) / lam_m

    @staticmethod
    def simulate_quadrature_signals(
        config: ExperimentConfig,
        num_samples: int = 8192,
        piezo_gain_m_per_v: float = 0.75e-6,
        seed: int = 42,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Synthesizes realistic PD_x and PD_y voltage traces using the quadrature
        intensity equations with DC offsets, gain mismatch, and phase error.
        """
        t = np.linspace(0.0, config.record_duration_s, num_samples)

        v_peak = config.drive_amp_vpp / 2.0
        if config.waveform_type == "Ramp":
            phase_m = 2.0 * np.pi * config.drive_freq_hz * t
            drive_ac = (2.0 * v_peak / np.pi) * np.arcsin(np.sin(phase_m))
        else:
            drive_ac = v_peak * np.sin(2.0 * np.pi * config.drive_freq_hz * t)

        d_true = piezo_gain_m_per_v * drive_ac
        delta_true = config.geometry_factor * d_true
        k = InterferometerPhysics.wavenumber(config.wavelength_nm)

        # Experimental imperfections: DC offsets, unequal amplitudes, phase error
        x0, y0 = 1.45, 1.28
        ax, ay = 0.92, 0.78
        phi_x = 0.35
        alpha_err = np.deg2rad(11.5)

        rng = np.random.default_rng(seed)
        vx = (
            x0
            + ax * np.cos(k * delta_true + phi_x)
            + rng.normal(0.0, 0.012, size=t.shape)
        )
        vy = (
            y0
            + ay * np.sin(k * delta_true + phi_x + alpha_err)
            + rng.normal(0.0, 0.012, size=t.shape)
        )
        return t, vx, vy


class HeydemannEllipseSolver:
    """
    Fits the Lissajous ellipse (Heydemann 1981), orthogonalizes quadrature
    photodiode signals, unwraps optical phase, and solves piezo displacement d(t).
    """

    @staticmethod
    def fit_ellipse_conic(x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """
        Halir-Flusser direct least-squares algebraic ellipse fit.
        Returns conic coefficients [A, B, C, D, E, F] for:
            A*x^2 + B*x*y + C*y^2 + D*x + E*y + F = 0
        subject to 4*A*C - B^2 > 0.
        """
        mx, my = np.mean(x), np.mean(y)
        sx = np.std(x) if np.std(x) > 1e-12 else 1.0
        sy = np.std(y) if np.std(y) > 1e-12 else 1.0
        xn = (x - mx) / sx
        yn = (y - my) / sy

        d1 = np.column_stack([xn**2, xn * yn, yn**2])
        d2 = np.column_stack([xn, yn, np.ones_like(xn)])

        s1 = d1.T @ d1
        s2 = d1.T @ d2
        s3 = d2.T @ d2

        s3_inv = np.linalg.pinv(s3)
        t_mat = -s3_inv @ s2.T
        m_mat = s1 + s2 @ t_mat

        # Constraint matrix C1^-1 for 4*A*C - B^2 = 1
        c1_inv = np.array([[0.0, 0.0, 0.5], [0.0, -1.0, 0.0], [0.5, 0.0, 0.0]])
        m_reduced = c1_inv @ m_mat

        eigvals, eigvecs = np.linalg.eig(m_reduced)
        cond = 4.0 * eigvecs[0, :] * eigvecs[2, :] - eigvecs[1, :] ** 2
        valid_idx = np.where(cond > 0)[0]

        if len(valid_idx) == 0:
            raise ValueError("Could not fit a closed ellipse to the recorded data.")

        best_idx = valid_idx[np.argmin(np.abs(eigvals[valid_idx]))]
        a1 = np.real(eigvecs[:, best_idx])
        a2 = t_mat @ a1
        an, bn, cn, dn, en, fn = np.concatenate([a1, a2])

        # Un-normalize conic coefficients back to original voltage coordinates
        A = an / (sx**2)
        B = bn / (sx * sy)
        C = cn / (sy**2)
        D = (dn / sx) - (2.0 * an * mx / (sx**2)) - (bn * my / (sx * sy))
        E = (en / sy) - (2.0 * cn * my / (sy**2)) - (bn * mx / (sx * sy))
        F = (
            fn
            + an * (mx / sx) ** 2
            + bn * (mx * my) / (sx * sy)
            + cn * (my / sy) ** 2
            - dn * (mx / sx)
            - en * (my / sy)
        )
        return np.array([A, B, C, D, E, F], dtype=np.float64)

    def solve(
        self,
        time_s: np.ndarray,
        vx: np.ndarray,
        vy: np.ndarray,
        config: ExperimentConfig,
    ) -> MeasurementResult:
        """Solves calibrated phase and piezo displacement over time."""
        fit_valid = True
        try:
            A, B, C, D, E, F = self.fit_ellipse_conic(vx, vy)
            if A < 0:
                A, B, C, D, E, F = -A, -B, -C, -D, -E, -F

            denom = 4.0 * A * C - B**2
            if denom <= 1e-15 or A <= 0 or C <= 0:
                raise ValueError("Degenerate ellipse discriminant.")

            # Ellipse center (DC offsets)
            x0 = float((B * E - 2.0 * C * D) / denom)
            y0 = float((B * D - 2.0 * A * E) / denom)

            G = -(A * x0**2 + B * x0 * y0 + C * y0**2 + D * x0 + E * y0 + F)
            if G <= 1e-15:
                raise ValueError("Non-positive ellipse scale factor.")

            ax = float(np.sqrt(4.0 * C * G / denom))
            ay = float(np.sqrt(4.0 * A * G / denom))
            sin_alpha = float(np.clip(-B / (2.0 * np.sqrt(A * C)), -0.98, 0.98))
            alpha_rad = float(np.arcsin(sin_alpha))
            cos_alpha = float(np.cos(alpha_rad))
        except Exception:
            # Fallback to bounding-box calibration if phase span < 1/4 fringe
            fit_valid = False
            x0 = 0.5 * (float(np.max(vx)) + float(np.min(vx)))
            y0 = 0.5 * (float(np.max(vy)) + float(np.min(vy)))
            ax = max(0.5 * (float(np.max(vx)) - float(np.min(vx))), 1e-6)
            ay = max(0.5 * (float(np.max(vy)) - float(np.min(vy))), 1e-6)
            alpha_rad = 0.0
            sin_alpha = 0.0
            cos_alpha = 1.0

        # Orthogonalize onto unit circle: Ix_norm = cos(Phi), Iy_norm = sin(Phi)
        ix_norm = (vx - x0) / ax
        iy_raw_norm = (vy - y0) / ay
        iy_norm = (iy_raw_norm - ix_norm * sin_alpha) / cos_alpha

        # Instantaneous wrapped phase -> continuous unwrapped phase
        wrapped_phase = np.arctan2(iy_norm, ix_norm)
        unwrapped_phase = np.unwrap(wrapped_phase)
        delta_phi = unwrapped_phase - unwrapped_phase[0]

        # Convert optical phase shift to OPD delta(t) and piezo displacement d(t)
        opd_m = InterferometerPhysics.phase_to_opd(delta_phi, config.wavelength_nm)
        displacement_m = InterferometerPhysics.opd_to_displacement(
            opd_m, config.geometry_factor
        )
        displacement_centered_m = displacement_m - np.mean(displacement_m)

        dt = float(np.mean(np.diff(time_s))) if len(time_s) > 1 else 1e-3
        sample_rate_hz = 1.0 / dt
        inst_fringe_freq = InterferometerPhysics.instantaneous_fringe_frequency(
            unwrapped_phase, time_s
        )
        max_fringe_freq_hz = float(np.max(inst_fringe_freq))

        ptp_d_um = float(np.ptp(displacement_centered_m) * 1e6)
        amp_d_um = 0.5 * ptp_d_um

        return MeasurementResult(
            time_s=time_s,
            vx_raw=vx,
            vy_raw=vy,
            x0=x0,
            y0=y0,
            ax=ax,
            ay=ay,
            alpha_rad=alpha_rad,
            fit_valid=fit_valid,
            ix_norm=ix_norm,
            iy_norm=iy_norm,
            unwrapped_phase_rad=unwrapped_phase,
            opd_m=opd_m,
            displacement_m=displacement_centered_m,
            peak_to_peak_d_um=ptp_d_um,
            amplitude_d_um=amp_d_um,
            max_fringe_freq_hz=max_fringe_freq_hz,
            sample_rate_hz=sample_rate_hz,
        )

    @staticmethod
    def generate_ellipse_curve(
        result: MeasurementResult, num_pts: int = 400
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generates smooth (x, y) coordinates of the fitted Heydemann ellipse."""
        theta = np.linspace(0.0, 2.0 * np.pi, num_pts)
        x_fit = result.x0 + result.ax * np.cos(theta)
        y_fit = result.y0 + result.ay * np.sin(theta + result.alpha_rad)
        return x_fit, y_fit
