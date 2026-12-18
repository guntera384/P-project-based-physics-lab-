# ---
# jupyter:
#   jupytext:
#     cell_metadata_filter: -jupyter
#     notebook_metadata_filter: -jupytext.text_representation.jupytext_version
#     text_representation:
#       extension: .py
#       format_name: hydrogen
#       format_version: '1.3'
#   kernelspec:
#     display_name: .venv (3.13.2)
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Quadrature interferometer: piezo displacement from `data10min`
#
# **Goal:** find the interference phase $\varphi(t)$ and from it the piezo displacement $d(t)$, although the centre of the
# ellipse drifts during the measurement.
#
# 1. Load the data and find the drive frequency of the piezo.
# 2. Show where the drift comes from.
# 3. remove the drift with a moving average, then fit the ellipse (Heydemann).
# 4. fit drift and phase together.
# 5. repeat for the full recording.
# 6. Check the method and estimate the uncertainty.
#
# **From phase to displacement:** a path difference $\delta$ gives the phase $\varphi = \frac{2\pi}{\lambda}\delta$. The mirror
# stands at 45°, so moving it by $d$ changes the path by $\delta = \sqrt2\,d$. Together: $d = \frac{\lambda}{2\pi\sqrt2}\,\varphi$

# %%
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import least_squares
from scipy.signal import find_peaks

WAVELENGTH = 0.6328             # µm, HeNe laser
ANGLE_UNCERTAINTY = 2.0         # degrees, uncertainty of the 45° mirror angle. ASSUMPTION: replace with your own estimate
DRIVE_AMPLITUDE = 10.0          # V, amplitude of the drive signal (half of peak to peak)
DRIVE_AMPLITUDE_UNCERTAINTY = 1.0   # V, conservative estimate
SWEEP_VOLTAGE = 15.0            # V, end voltage of the DC sweep in direct2, starts at 0 V
SWEEP_VOLTAGE_UNCERTAINTY = 5.0     # V, estimate

UM_PER_RAD = WAVELENGTH / (2 * np.pi * np.sqrt(2))      # converts phase to displacement
UM_PER_FRINGE = 2 * np.pi * UM_PER_RAD                  # one fringe is a phase of 2 pi


def load_measurement(name):
    """Load one recording. Returns time [s], Vx [mV] and Vy [mV]."""
    path = next(Path("measurements").rglob(f"{name}.csv"))

    # Header lines start with '#' in our own programme and with '%' in the Moku data logger.
    with open(path, encoding="utf-8") as file:
        comment_symbol = file.read(1)
    table = pd.read_csv(path, comment=comment_symbol, skipinitialspace=True).to_numpy()

    # return time [s], Vx [mV] and Vy [mV].
    return table[:, 0], 1000 * table[:, 1], 1000 * table[:, 2]


# %% [markdown]
# ## 1. Data and drive frequency
# - logger took 1000 samples per second
# - fastest fringes have only about 6 Hz
# - replace every 20 samples by their mean $\to$ reduces noise, makes fits faster
# - new sampling rate: 50 samples per second

# %%
SAMPLES_PER_BLOCK = 20


def average_blocks(values):
    """Replace every block of 20 samples by its mean."""
    n_blocks = len(values) // SAMPLES_PER_BLOCK
    blocks = values[:n_blocks * SAMPLES_PER_BLOCK].reshape(n_blocks, SAMPLES_PER_BLOCK)
    return blocks.mean(axis=1)


# load data and average over blocks of 20 samples
time_raw, vx_raw, vy_raw = load_measurement("data10min")
time = average_blocks(time_raw)
vx = average_blocks(vx_raw)
vy = average_blocks(vy_raw)
time_step = time[1] - time[0]

# combine Vx and Vy into a single array of shape (n_samples, 2)
signals = np.column_stack([vx, vy])

# %% [markdown]
# ### Drive frequency
#
# Signal repeats with every drive period of the piezo. To find $f$:
# - try many values of $f$
# - add up the spectrum at the multiples of each
# - keep $f$ with the largest sum.

# %%
# perform fft and remove dc offset
frequencies = np.fft.rfftfreq(len(vx), time_step)
spectrum = np.abs(np.fft.rfft(vx - vx.mean())) ** 2

# The generator was set to roughly 0.3 Hz. Search near that value for the frequency whose multiples add up to the most power.
candidates = np.linspace(0.25, 0.35, 7001)
sums = np.zeros(len(candidates))
for multiple in range(1, 21):
    sums += np.interp(multiple * candidates, frequencies, spectrum)

# determine drive frequency and period from the candidate with the largest sum of multiples
DRIVE_FREQUENCY = candidates[np.argmax(sums)]
PERIOD = 1 / DRIVE_FREQUENCY
print(f"drive frequency {DRIVE_FREQUENCY:.4f} Hz, period {PERIOD:.3f} s")

# plot spectrum and multiples of the drive frequency normalized to the maximum of the spectrum above 0.2 Hz
fig, ax = plt.subplots(figsize=(9, 3))
ax.plot(frequencies, spectrum / spectrum[frequencies > 0.2].max(), label="spectrum of $V_x$")
ax.plot(DRIVE_FREQUENCY * np.arange(1, 21), np.zeros(20), "^", label="multiples 1 to 20 of the drive frequency")
ax.set(xlim=(0.2, 6), ylim=(-0.05, 1.3), xlabel="frequency [Hz]", ylabel="power [a.u.]")
ax.legend(ncol=2)
plt.show()

# %% [markdown]
# ## Origin of drift
# If laser power changes, $V_x$ and $V_y$ must change by same percentage
# - intensity is never negative, so fringes sit on a large constant background
# - more power moves the centre of the ellipse away from $(0, 0)$
# - on weak signal, dips are almost invisible
#
# To see drift in `data10min`, we average over exactly one drive period.

# %%
period_samples = int(round(PERIOD / time_step))


def slow_change(values):
    """Moving average over one drive period, as change in percent."""
    smooth = pd.Series(values).rolling(period_samples, center=True).mean().to_numpy()
    # change in percent relative to the mean of the smoothed signal
    return 100 * (smooth / np.nanmean(smooth) - 1)


change_x = slow_change(vx)
change_y = slow_change(vy)

# Find deep dips
dips, _ = find_peaks(-change_x, prominence=2)
dip_times = time[dips]
# time from each dip to the next
spacing = np.diff(dip_times)

# compute correlation between the changes of Vx and Vy, ignoring NaN values
valid = ~np.isnan(change_x)
correlation = np.corrcoef(change_x[valid], change_y[valid])[0, 1]
print(f"correlation between the changes of Vx and Vy: {correlation:.2f}")
print(f"time between deep dips: {spacing[0]:.0f} s at the beginning, {spacing[-1]:.0f} s at the end")

fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, layout="constrained")
axes[0].plot(time, change_x, label="$V_x$")
axes[0].plot(time, change_y, label="$V_y$")
axes[0].plot(dip_times, change_x[dips], "kv", label="deep dips")
axes[0].set(title="Laser Settling Characteristic", ylabel="change [%]")
axes[0].legend(ncol=3, loc="lower right")
axes[1].plot((dip_times[:-1] + dip_times[1:]) / 2, spacing, "o")
axes[1].set(title="Time between two deep dips", xlabel="time [s]", ylabel="spacing [s]", ylim=(0, None))
axes[1].grid()
plt.show()

# %% [markdown]
# ### Likely cause: laser tube warms up again after every restart
# A HeNe laser only emits light whose half wavelengths fit exactly between its two mirrors, $L = q\,\lambda/2$. These allowed frequencies
# (longitudinal modes) are $c/2L$ apart, and only those inside the gain curve of neon (about 1.5 GHz wide) lase [1]. For safety, we switched the laser off
# between runs, so the tube warmed up again each time. A warming tube gets longer, and its modes sweep through the gain curve [1]. Each time $L$ grows by
# $\lambda/2 = 0.32$ µm, every mode has moved to the old place of its neighbour. Neighbouring modes typically have perpendicular polarisations, so the total
# power stays fairly constant, but the power behind a polariser fluctuates [1]. Our detection uses polarising optics, so we probably see these
# fluctuations as regular dips. The sweep is fast after start-up and slows down as the tube reaches its operating temperature [1]. This fits `data10min`: the
# laser had already been on for 10 to 15 min, and the time between deep dips still grows from 34 s to 76 s.
#
# [1] Thorlabs, [Helium-Neon Laser Tutorial](https://www.thorlabs.com/helium-neon-laser-tutorial?tabName=HeNe%20Tutorial), accessed 18 December 2026

# %% [markdown]
# ### Second cause: the centre also moves with the piezo
# average over a full drive period only shows a slow drift. To see what happens within a period, we average over 0.4 s. This is longer than one fringe but shorter than a full drive period

# %%
# four drive periods starting at 120 s
start = 120
shown = (time >= start) & (time < start + 4 * PERIOD)

fig, axes = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, layout="constrained")
for ax, voltage, name in [(axes[0], vx, "$V_x$"), (axes[1], vy, "$V_y$")]:
    # 21 samples * 0.02 s = 0.42 s
    centre = pd.Series(voltage).rolling(21, center=True).mean().to_numpy()

    # fit polynomial of degree 5 through this centre
    factors = np.polyfit(time[shown] - start, centre[shown], 5)
    polynomial = np.polyval(factors, time[shown] - start)

    ax.plot(time[shown], voltage[shown], linewidth=0.8, label="data")
    ax.plot(time[shown], centre[shown], color="black", label="average over 0.4 s")
    ax.plot(time[shown], polynomial, "--", color="tab:red", label="polynomial only")
    # visual guide for drive periods
    for n in range(5):
        ax.axvline(start + n * PERIOD, color="grey", linestyle=":")
    ax.set(ylabel=name + " [mV]")
    ax.margins(y=0.2)
    ax.legend(ncol=3, loc="upper right")
axes[1].set(xlabel="time [s]")
fig.suptitle("Underlying Periodic Pattern")
plt.show()


# %% [markdown]
# - $V_y$ drops by about 80 mV once in every drive period (dotted lines), always at the same turning point of the piezo
# - this is not a leftover of the fringes: they are only about 40 mV high in $V_y$, so their average cannot move by 80 mV
# - it is not the laser power either: $V_x$ would have to drop by the same percentage, but it hardly changes
# - the polynomial follows the slow drift, but not these dips

# %% [markdown]
# ## Find $\varphi(t)$ before background
# We describe the measured signals as:
#
# $$V_x(t) = c_x(t) + a_x\cos\varphi(t) + b_x\sin\varphi(t)$$
# $$V_y(t) = c_y(t) + a_y\cos\varphi(t) + b_y\sin\varphi(t)$$
#
# For the two unknown curves we use:
#
# - Centre $c(t)$: a polynomial in time (laser drift) plus 3 harmonics of the drive, because the centre also moves with the piezo.
# - Phase $\varphi(t)$: 5 harmonics of the drive, because the piezo repeats its motion every period, but not as a perfect sine. Plus a slow drift $\propto t$ and $t^2$, because the arm lengths can change.
#
# We fit sections of four drive periods (14 s) to ensure good results for the polynomial fit. As this is a non-linear fit we use Heydemann's (1981) approach to find an initial guess for $\varphi(t)$

# %%
def moving_average(values):
    """Moving average of each column over 0.4 s."""
    window = 21     # samples: 21 * 0.02 s = 0.42 s.
    return pd.DataFrame(values).rolling(window, center=True, min_periods=1).mean().to_numpy()


def fit_ellipse(x, y):
    """Fit the Heydemann ellipse. Returns alpha [rad], r, p, q."""
    # One row per point, one column per unknown. Every row should give 1.
    matrix = np.column_stack([x**2, y**2, x * y, x, y])
    A, B, C, D, E = np.linalg.lstsq(matrix, np.ones(len(x)), rcond=None)[0]

    alpha = np.arcsin(C / np.sqrt(4 * A * B))
    r = np.sqrt(B / A)
    p = (2 * B * D - E * C) / (C**2 - 4 * A * B)
    q = (2 * A * E - D * C) / (C**2 - 4 * A * B)
    return alpha, r, p, q


def correct_ellipse(x, y, alpha, r, p, q):
    """Turn the ellipse into a circle around zero. Returns R*cos(phi) and R*sin(phi)."""
    cosine = x - p
    sine = (r * (y - q) + cosine * np.sin(alpha)) / np.cos(alpha)
    return cosine, sine


def phase_from_ellipse(data):
    """Fit and correct the ellipse, then return the phase between -pi and pi."""
    x = data[:, 0]
    y = data[:, 1]
    cosine, sine = correct_ellipse(x, y, *fit_ellipse(x, y))
    return np.arctan2(sine, cosine)


SECTION_LENGTH = 4 * PERIOD
POLYNOMIAL_DEGREE = 5
CENTRE_HARMONICS = 3
PHASE_HARMONICS = 5


def harmonics(times, number):
    """One column for each term: cos(2 pi f t), sin(2 pi f t), cos(4 pi f t), sin(4 pi f t), ..."""
    columns = []
    for n in range(1, number + 1):
        columns.append(np.cos(2 * np.pi * n * DRIVE_FREQUENCY * times))
        columns.append(np.sin(2 * np.pi * n * DRIVE_FREQUENCY * times))
    return np.column_stack(columns)


def select_section(start):
    """Returns which samples belong to a section, and their position from -1 (start) to 1 (end)."""
    selected = (time >= start) & (time < start + SECTION_LENGTH)
    # rescale time in each section to (-1, 1) to prevent overflow at high powers
    position = 2 * (time[selected] - start) / SECTION_LENGTH - 1
    return selected, position


def phase_terms(start, n_harmonics=PHASE_HARMONICS):
    """The known functions that make up the phase, one per column. phase = phase_terms @ parameters"""
    selected, position = select_section(start)
    return np.column_stack([harmonics(time[selected], n_harmonics), position, position**2])


def centre_terms(start, degree=POLYNOMIAL_DEGREE, n_harmonics=CENTRE_HARMONICS):
    """The known functions that make up the centre, one per column."""
    selected, position = select_section(start)
    powers = [position**k for k in range(degree + 1)]
    return np.column_stack(powers + [harmonics(time[selected], n_harmonics)])


def start_parameters(data, start, n_harmonics=PHASE_HARMONICS):
    """Rough phase parameters from the moving-average method"""
    selected, _ = select_section(start)
    # extract the rough phase from the ellipse-corrected data, unwrapped to avoid jumps of 2 pi
    rough_phase = np.unwrap(phase_from_ellipse((data - moving_average(data))[selected]))

    # rough phase has arbitrary constant offset --> add extra column of ones to terms
    terms = phase_terms(start, n_harmonics)
    terms_and_offset = np.column_stack([terms, np.ones(len(terms))])
    parameters = np.linalg.lstsq(terms_and_offset, rough_phase, rcond=None)[0]
    return parameters[:-1] # return phase parameters only - offset is swallowed by linear part of model


def fit_section(data, start, parameters, degree=POLYNOMIAL_DEGREE,
                centre_harmonics=CENTRE_HARMONICS, phase_harmonics=PHASE_HARMONICS):
    """Fit one section. 'parameters' are the start values of the phase."""
    # select data of section
    selected, _ = select_section(start)
    section_data = data[selected]

    # compute the known functions that make up the phase and centre, one per column
    terms_phase = phase_terms(start, phase_harmonics)
    terms_centre = centre_terms(start, degree, centre_harmonics)

    def solve_linear_part(parameters):
        """Best centre, a and b for a given phase."""
        # calculate guess phase from parameters
        phase = terms_phase @ parameters
        # determine linear coefficients for the centre and the sine/cosine terms of the phase
        terms = np.column_stack([terms_centre, np.cos(phase), np.sin(phase)])
        factors = np.linalg.lstsq(terms, section_data, rcond=None)[0]
        return phase, terms, factors

    def difference(parameters):
        """returns the difference between the data and the model"""
        _, terms, factors = solve_linear_part(parameters)
        return (section_data - terms @ factors).ravel()     # ravel: both channels in one long list

    # optimize the phase parameters to minimize the difference between the data and the model
    solution = least_squares(difference, parameters)
    # determine linear factors once optimal phase is found
    phase, terms, factors = solve_linear_part(solution.x)

    # Rewrite Vx as Vx = centre + amplitude * cos(phi).
    a_x = factors[-2, 0]
    b_x = factors[-1, 0]
    shift = np.arctan2(b_x, a_x)

    return {
        "time": time[selected],
        "data": section_data,
        "model": terms @ factors,
        "centre": terms[:, :-2] @ factors[:-2],         # everything except the last two terms (cos and sin)
        "phase": phase - shift,
        "fringes": (phase.max() - phase.min()) / (2 * np.pi),   # peak to peak
        "parameters": solution.x,
        "misfit": np.sqrt(np.mean(solution.fun**2)),    # typical difference between data and model in mV
    }


centred_signals = signals - moving_average(signals)

# %% [markdown]
# ### Test-Fit
# 4 drive periods starting at 120s

# %%
# fit section starting at 120s for four periods
fit = fit_section(signals, 120, start_parameters(signals, 120))
print(f"{fit['fringes']:.2f} fringes peak to peak, typical misfit {fit['misfit']:.1f} mV")

# For comparison: phase from the data with the fitted centre
centred = fit["data"] - fit["centre"]
# determine phase from the ellipse-corrected data
measured_phase = phase_from_ellipse(centred)
# correct measured phase to be close to the fitted phase by adding multiples of 2 pi
measured_phase += 2 * np.pi * np.round((fit["phase"] - measured_phase) / (2 * np.pi))
print(f"typical difference between measured and fitted phase: {np.std(measured_phase - fit['phase']):.2f} rad")

fig, axes = plt.subplots(2, 1, figsize=(9, 5), sharex=True, layout="constrained")
axes[0].plot(fit["time"], fit["data"][:, 0], label="data $V_x$")
axes[0].plot(fit["time"], fit["model"][:, 0], "--", label="model")
axes[0].plot(fit["time"], fit["centre"][:, 0], color="black", label="centre")
axes[0].set(ylabel="$V_x$ [mV]")
axes[1].plot(fit["time"], measured_phase, ".", markersize=3, label="measured (arctan2)")
axes[1].plot(fit["time"], fit["phase"], label="fitted $\\varphi(t)$")
axes[1].set(xlabel="time [s]", ylabel="$\\varphi$ [rad]")
for ax in axes:
    ax.margins(y=0.25)                  # leaves room for the legend
    ax.legend(ncol=3, loc="upper right")
plt.show()

# %% [markdown]
# ## Analysis of full 10 minutes
# - cut the recording into sections of four periods
# - each fit starts with the result of the previous one
#
# Each section knows its phase only up to multiples of $2\pi$. We choose the multiple that continues the previous section.

# %%
# determine number of sections
n_sections = int((time[-1] - time[0]) / SECTION_LENGTH)

# calculate starting parameters
parameters = start_parameters(signals, time[0])
sections = []
for i in range(n_sections):
    # fit section
    section = fit_section(signals, time[0] + i * SECTION_LENGTH, parameters)
    # update parameters
    parameters = section["parameters"]

    # adjust phase to be continuous across sections by adding multiples of 2 pi
    if i > 0:
        jump = section["phase"][0] - sections[-1]["phase"][-1]
        section["phase"] -= 2 * np.pi * np.round(jump / (2 * np.pi))
    sections.append(section)

# Put the results of all sections together
full_time = np.concatenate([section["time"] for section in sections])
full_phase = np.concatenate([section["phase"] for section in sections])
# calculate piezo displacement from the phase, subtracting the mean to remove the arbitrary constant offset
displacement = (full_phase - full_phase.mean()) * UM_PER_RAD

section_time = np.array([section["time"].mean() for section in sections])
fringes = np.array([section["fringes"] for section in sections])
misfits = np.array([section["misfit"] for section in sections])
travel = fringes * UM_PER_FRINGE

print(f"{n_sections} sections, misfit {misfits.min():.1f} to {misfits.max():.1f} mV")
print(f"fringes: mean {fringes.mean():.2f}, from {fringes.min():.2f} to {fringes.max():.2f}")

# %%
fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), layout="constrained")
axes[0].plot(full_time, displacement)
axes[0].set(title="Piezo displacement, 4 periods", xlim=(300, 300 + 4 * PERIOD), ylabel="$d$ [µm]")
axes[1].plot(full_time, displacement, linewidth=0.6)
axes[1].set(title="Piezo displacement, full recording", ylabel="$d$ [µm]")
axes[2].plot(section_time, travel, "o", markersize=4)
axes[2].set(title="Peak-to-peak travel in each section", xlabel="time [s]", ylabel="travel [µm]")
plt.show()


# %% [markdown]
# ### Harmonics of the motion
# For a perfect sine, only the first harmonic would be present.

# %%
def harmonic_strength(section, n):
    """Amplitude of harmonic n. Its cosine and sine factors are neighbours in the parameter list."""
    cosine_factor = section["parameters"][2 * (n - 1)]
    sine_factor = section["parameters"][2 * (n - 1) + 1]
    return np.sqrt(cosine_factor**2 + sine_factor**2)


first = np.mean([harmonic_strength(section, 1) for section in sections])
for n in (2, 3):
    strength = np.mean([harmonic_strength(section, n) for section in sections])
    print(f"harmonic {n}: {100 * strength / first:.1f} % of the first")

# %% [markdown]
# ## Checks and uncertainty
# ### Check 1: uniqueness of fringes
# A non-linear fit can get stuck at a wrong solution. Start the fit with piezo motions that are up to 40 % too small or
# too large. A wrong solution reveals itself by a much larger misfit.

# %%
correct_start = start_parameters(signals, 120)

rows = []
for factor in (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4):
    test_fit = fit_section(signals, 120, factor * correct_start)
    rows.append({"start values times": factor, "fringes": test_fit["fringes"], "misfit [mV]": test_fit["misfit"]})
pd.DataFrame(rows).round(2)

# %% [markdown]
# ### Check 2: simulated data
# A small misfit only shows that the curve matches the data. Whether the number of fringes is correct, we can't tell, because we don't know the
# true value. In simulated data we do:
# 1. take the piezo motion from the test-fit and rescale it a little $\to$ true number of fringes is known
# 2. calculate $V_x$ and $V_y$ for this motion
# 3. fit them like the real data
# 4. error = fitted fringes $-$ true fringes
#
# The test is only useful if the simulated data is as difficult as the real data. Thus we include everything we saw above:
# - laser dips
# - drops of $V_y$ at one turning point of the piezo
# - noise
# - fringes in $V_x$ get up to 15 % larger or smaller with the piezo position (seen in the real data, but not part of our model)

# %%
# the test-fit describes the section starting at 120 s
selected, _ = select_section(120)


def simulate(seed):
    """Simulate one section similar to data10min. Returns true number of fringes and the signals."""
    # random numbers, same seed always gives the same numbers
    random = np.random.default_rng(seed)

    ### piezo motion
    # make the measured motion up to 3 % smaller or larger --> every simulation has a different number of fringes
    scale = random.uniform(0.97, 1.03)
    phase = scale * fit["phase"]
    true_fringes = scale * fit["fringes"]
    # piezo position from -1 (one turning point) to 1 (other turning point)
    position = 2 * (phase - phase.min()) / (phase.max() - phase.min()) - 1

    ### centre of the ellipse, in mV
    # Vx: constant, mean of the real data
    centre_x = 2360
    # Vy: drops by 80 mV at position = 1. The exponential function is 1 there and almost 0 at the other turning point
    centre_y = 1330 - 80 * np.exp(-2 * (1 - position))

    ### fringes, in mV
    # amplitudes 26 mV and 20 mV as in the real data, Vx changes by 15 % with the piezo position
    fringes_x = 26 * (1 + 0.15 * position) * np.cos(phase)
    # quadrature error alpha = 65 degrees as in the real data
    fringes_y = 20 * np.sin(phase - np.radians(65))

    ### laser power
    # drops by 3 % every 17 s (deep and shallow dips at the beginning of data10min), random starting point
    # abs(sin) has a sharp kink at every zero --> looks like the dips
    laser_power = 0.97 + 0.03 * np.abs(np.sin(np.pi * fit["time"] / 17 + random.uniform(0, np.pi)))

    ### put everything together
    # fit_section expects an array for the full recording --> fill only the section, the rest stays zero
    simulated = np.zeros_like(signals)
    # laser power changes centre and fringes by the same percentage
    simulated[selected, 0] = laser_power * (centre_x + fringes_x)
    simulated[selected, 1] = laser_power * (centre_y + fringes_y)
    # add noise of 0.6 mV, about the same as in the real data
    simulated[selected] += random.normal(0, 0.6, size=(len(phase), 2))
    return true_fringes, simulated


# repeat test for 20 different simulated data sets
rows = []
for seed in range(20):
    true_fringes, simulated = simulate(seed)
    # start values: result of the test-fit. Same as in the full analysis, where each fit starts with the previous result
    test_fit = fit_section(simulated, 120, fit["parameters"])
    rows.append({
        "true fringes": true_fringes,
        "fitted fringes": test_fit["fringes"],
        "error": test_fit["fringes"] - true_fringes,
        "misfit [mV]": test_fit["misfit"],
    })
simulation = pd.DataFrame(rows)

# typical error: root mean square of all 20 errors
typical_error = np.sqrt(np.mean(simulation["error"]**2))
print(f"typical error {typical_error:.3f} fringes, largest error {simulation['error'].abs().max():.3f} fringes")

# compare last simulated data set to the real data
fig, axes = plt.subplots(1, 2, figsize=(10, 3), sharey=True, layout="constrained")
axes[0].plot(fit["time"], vy[selected], linewidth=0.8)
axes[0].set(title="measured", xlabel="time [s]", ylabel="$V_y$ [mV]")
axes[1].plot(fit["time"], simulated[selected, 1], linewidth=0.8)
axes[1].set(title="simulated", xlabel="time [s]")
plt.show()

# show first 8 results
simulation.head(8).round(3)

# %% [markdown]
# ### Check 3: harmonics and polynomial degree dependency

# %%
rows = []
for degree, centre_harmonics, phase_harmonics in [(5, 3, 5), (3, 3, 5), (7, 3, 5), (5, 3, 4), (5, 4, 5), (5, 5, 8)]:
    results = []
    for start in (0, 120, 240, 420):
        test_fit = fit_section(signals, start, start_parameters(signals, start, phase_harmonics),
                               degree, centre_harmonics, phase_harmonics)
        results.append(test_fit["fringes"])
    rows.append({
        "polynomial degree": degree,
        "centre harmonics": centre_harmonics,
        "phase harmonics": phase_harmonics,
        "mean fringes": np.mean(results),
    })

choices = pd.DataFrame(rows)
choices.round(3)

# %% [markdown]
# ## Result
# Mirror at angle $\theta$: moving it by $d$ changes the path by $2d\cos\theta$. One fringe is a path change of $\lambda$. Thus $N$ fringes give
#
# $$d = \frac{\lambda N}{2\cos\theta}$$
#
# $\lambda$ is known very precisely, so only $N$ and $\theta$ contribute. Gaussian error propagation with $\theta = 45°$, i.e. $\tan\theta = 1$:
#
# $$\frac{\sigma_d}{d} = \sqrt{\left(\frac{\sigma_N}{N}\right)^2 + \left(\tan\theta\,\sigma_\theta\right)^2}$$
#
# **Number of fringes** $\sigma_N$, three parts added quadratically:
# - variation between the sections: standard deviation of all sections
# - precision of the fit: typical error of the simulated data (check 2)
# - choice of polynomial degree and harmonics: half the range in the table of the last check
#
# **Mirror angle** $\sigma_\theta$: `ANGLE_UNCERTAINTY` at the top of the notebook

# %%
# uncertainty of the number of fringes
sigma_sections = fringes.std()
sigma_fit = np.sqrt(np.mean(simulation["error"]**2))
sigma_choices = (choices["mean fringes"].max() - choices["mean fringes"].min()) / 2
sigma_fringes = np.sqrt(sigma_sections**2 + sigma_fit**2 + sigma_choices**2)

# relative uncertainties of the piezo travel, tan(45 degrees) = 1
relative_fringes = sigma_fringes / fringes.mean()
relative_angle = np.radians(ANGLE_UNCERTAINTY)
relative_total = np.sqrt(relative_fringes**2 + relative_angle**2)

# final result
d = travel.mean()
sigma_d = relative_total * d
print("Piezo travel, peak to peak")
print(f"d = ({d:.2f} ± {sigma_d:.2f}) µm")

# show how much each part contributes
relative = np.array([
    sigma_sections / fringes.mean(),
    sigma_fit / fringes.mean(),
    sigma_choices / fringes.mean(),
    relative_angle,
    relative_total,
])
pd.DataFrame({
    "source": ["variation between sections", "precision of the fit", "polynomial degree and harmonics", "mirror angle", "total"],
    "uncertainty [%]": (100 * relative).round(1),
    "uncertainty [µm]": (relative * d).round(3),
})

# %% [markdown]
# ### Travel per volt
# - drive amplitude $U_0 = (10 \pm 1)$ V, read off the device, conservative estimate of the error
# - signal goes from $-U_0$ to $+U_0$, so the peak-to-peak travel $d$ belongs to a voltage change of $2U_0$
#
# $$s = \frac{d}{2U_0}, \qquad \frac{\sigma_s}{s} = \sqrt{\left(\frac{\sigma_d}{d}\right)^2 + \left(\frac{\sigma_{U_0}}{U_0}\right)^2}$$
#
# This is the average over a full sweep. The motion is not a perfect sine (see harmonics), so the travel per volt is not exactly the same everywhere.

# %%
# average travel per volt, voltage changes by 2 * amplitude from lowest to highest point
sensitivity = d / (2 * DRIVE_AMPLITUDE)

# uncertainty from travel and voltage
relative_voltage = DRIVE_AMPLITUDE_UNCERTAINTY / DRIVE_AMPLITUDE
sigma_sensitivity = sensitivity * np.sqrt(relative_total**2 + relative_voltage**2)
print(f"s = ({sensitivity:.2f} ± {sigma_sensitivity:.2f}) µm/V")
print(f"relative uncertainty: {100 * relative_total:.1f} % from the travel, {100 * relative_voltage:.0f} % from the voltage")

# %% [markdown]
# ## DC sweep: `direct2`
# Piezo moves slowly in one direction, nothing repeats. Thus we use the same model as before, but without harmonics:
# - Centre $c(t)$: polynomial only
# - Phase $\varphi(t)$: polynomial only, of higher degree than before because it has to describe the whole motion
#
# Further changes:
# - only one section, as there is only one sweep
# - leave out the first 1.5 s, the sweep has not really started yet
# - fringes are about 36 mV in $V_x$ but only 17 mV in $V_y$. Divide both by these amplitudes, so that they count equally in the fit
# - start value: straight line with 5 fringes, counted in the plot

# %%
# load data and leave out the first 1.5 s
sweep_time, sweep_vx, sweep_vy = load_measurement("direct2")
used = sweep_time >= 1.5
sweep_time = sweep_time[used]
sweep_signals = np.column_stack([sweep_vx[used], sweep_vy[used]])

# approximate fringe amplitudes of Vx and Vy in mV
AMPLITUDES = np.array([36, 17])


def fit_sweep(phase_degree=5, centre_degree=3, start_fringes=5):
    """Same fit as fit_section, but with polynomials only."""
    # rescale time to (-1, 1) as before
    position = np.linspace(-1, 1, len(sweep_time))
    # no constant term in the phase, it is swallowed by a and b
    terms_phase = np.column_stack([position**k for k in range(1, phase_degree + 1)])
    terms_centre = np.column_stack([position**k for k in range(centre_degree + 1)])
    scaled_signals = sweep_signals / AMPLITUDES

    def solve_linear_part(parameters):
        """Best centre, a and b for a given phase."""
        phase = terms_phase @ parameters
        terms = np.column_stack([terms_centre, np.cos(phase), np.sin(phase)])
        factors = np.linalg.lstsq(terms, scaled_signals, rcond=None)[0]
        return phase, terms, factors

    def difference(parameters):
        """returns the difference between the data and the model"""
        _, terms, factors = solve_linear_part(parameters)
        return (scaled_signals - terms @ factors).ravel()

    # start with a straight line. Position goes from -1 to 1, so the slope is half of the total phase
    start = np.zeros(phase_degree)
    start[0] = np.pi * start_fringes
    solution = least_squares(difference, start)
    phase, terms, factors = solve_linear_part(solution.x)

    return {
        "model": terms @ factors * AMPLITUDES,
        "centre": terms[:, :-2] @ factors[:-2] * AMPLITUDES,
        "phase": phase - phase[0],
        "fringes": (phase.max() - phase.min()) / (2 * np.pi),
    }


sweep = fit_sweep()
print(f"{sweep['fringes']:.2f} fringes")

fig, axes = plt.subplots(3, 1, figsize=(9, 7.5), sharex=True, layout="constrained")
for i, name in enumerate(["$V_x$", "$V_y$"]):
    axes[i].plot(sweep_time, sweep_signals[:, i], linewidth=0.8, label="data")
    axes[i].plot(sweep_time, sweep["model"][:, i], "--", label="model")
    axes[i].plot(sweep_time, sweep["centre"][:, i], color="black", label="centre")
    axes[i].set(ylabel=name + " [mV]")
    axes[i].margins(y=0.25)
    axes[i].legend(ncol=3, loc="upper right")
axes[2].plot(sweep_time, sweep["phase"] * UM_PER_RAD)
axes[2].set(title="Piezo displacement", xlabel="time [s]", ylabel="$d$ [µm]")
plt.show()

# %% [markdown]
# ### Uncertainty
# The sweep does not repeat, so we can't use the variation between sections. Instead, we change the polynomial degrees and use half the range
# of the results. The mirror angle contributes as before.

# %%
rows = []
for phase_degree in (1, 3, 5, 7):
    for centre_degree in (1, 3, 5):
        test_fit = fit_sweep(phase_degree, centre_degree)
        rows.append({"phase degree": phase_degree, "centre degree": centre_degree, "fringes": test_fit["fringes"]})
sweep_choices = pd.DataFrame(rows)

# uncertainty of the number of fringes and of the displacement
sweep_fringes = sweep_choices["fringes"].mean()
sigma_sweep_fringes = (sweep_choices["fringes"].max() - sweep_choices["fringes"].min()) / 2
sweep_d = sweep_fringes * UM_PER_FRINGE
sigma_sweep_d = sweep_d * np.sqrt((sigma_sweep_fringes / sweep_fringes)**2 + np.radians(ANGLE_UNCERTAINTY)**2)

print(f"N = {sweep_fringes:.2f} ± {sigma_sweep_fringes:.2f} fringes")
print(f"d = ({sweep_d:.2f} ± {sigma_sweep_d:.2f}) µm")

# one row per phase degree, one column per centre degree
sweep_choices.pivot(index="phase degree", columns="centre degree", values="fringes").round(2)

# %% [markdown]
# ### Travel per volt: comparison with `data10min`
# - voltage was turned up by hand with a DC power supply, as evenly as possible, from 0 to $U = (15 \pm 5)$ V
# - first 1.5 s are missing in the fit. At about 1 V per second this is only around 1 V, small compared to the error of 5 V
# - assumption: 15 V were reached at the end of the recording
#
# $$s = \frac{d}{U}$$
#
# Both measurements are independent, so the two values should agree within their uncertainties.

# %%
# travel per volt of the DC sweep
sweep_sensitivity = sweep_d / SWEEP_VOLTAGE
relative_sweep_d = sigma_sweep_d / sweep_d
relative_sweep_voltage = SWEEP_VOLTAGE_UNCERTAINTY / SWEEP_VOLTAGE
sigma_sweep_sensitivity = sweep_sensitivity * np.sqrt(relative_sweep_d**2 + relative_sweep_voltage**2)

# compare difference of both values to its uncertainty
difference = abs(sensitivity - sweep_sensitivity)
sigma_difference = np.sqrt(sigma_sensitivity**2 + sigma_sweep_sensitivity**2)

print(f"direct2:   s = ({sweep_sensitivity:.2f} ± {sigma_sweep_sensitivity:.2f}) µm/V")
print(f"data10min: s = ({sensitivity:.2f} ± {sigma_sensitivity:.2f}) µm/V")
print(f"difference: ({difference:.2f} ± {sigma_difference:.2f}) µm/V, i.e. {difference / sigma_difference:.1f} standard deviations")
