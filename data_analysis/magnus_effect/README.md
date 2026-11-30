# Magnus effect

We measure the lift on a rotating cylinder in an air channel as a function of its rotation speed. The lift is measured with a KERN scale. The rotation speed comes from a coil that picks up two magnets on the cylinder, read out with a PicoScope.

**On the measurement day, start with [`SOP_magnus_run.md`](SOP_magnus_run.md).**

## Scripts

| File | Purpose |
|---|---|
| `magnus_run.py` | Measurement run: scale + PicoScope together, step by step (one step per motor setting) |
| `magnus_gui.py` | Same run with a window: live graphs of rpm and scale reading (to see when both are steady), "Start step" button. `--simulate` to try it without hardware |
| `picoscope_stream.py` | Continuous PicoScope recording (function checks, or single recordings) |
| `rotation_frequency.py` | Rotation speed (rpm) from a recording or from PicoScope 7 CSV exports |
| `kern_scale_reader.py` | KERN scale readout over RS232 (see [`SOP_kern_scale.md`](SOP_kern_scale.md)) |
| `scale_readout_visualization.ipynb` | Plots of the scale test data |

Extra packages: `pyserial`, plus the Pico SDK and its Python wrappers. See section 2 of the SOP.

## Data

| Folder | Content |
|---|---|
| `data/runs/<run name>/` (or `run_<date>_<time>/`) | Measurement runs from `magnus_run.py` (`summary.csv`, `scale.csv` = whole run, `step_XX.csv` = coil voltage, `step_XX_scale.csv` = scale values of that step; `magnus_gui.py` also writes `rpm.csv` = live rotation speed of the whole run) |
| `data/rotation/test_run/` | Test run: 64 PicoScope 7 captures of 0.5 s each (lowest motor setting, cylinder still speeding up) |
| `data/rotation/test_run_glued_SYNTHETIC.csv` | **Synthetic** test file in the recording format: the first 20 captures, joined with fake noise. Use it to test the analysis without hardware. |
| `data/scale/` | Scale test data |
| `data/checks/` | Function checks from `picoscope_stream.py` (not committed to git) |
