# SOP: Measuring lift vs. rotation speed (Magnus effect)

Use this procedure on the measurement day. It records the rotation speed of the cylinder (coil + PicoScope) and the scale reading (KERN scale) at the same time, for several motor settings.

| File | What it does |
|---|---|
| `magnus_run.py` | **The script for the measurement day.** Runs the whole measurement step by step. |
| `picoscope_stream.py` | Records the coil voltage continuously from the PicoScope (used by `magnus_run.py`; can also run alone). |
| `rotation_frequency.py` | Calculates the rotation speed (rpm) from a recording (used by both scripts; can also run alone). |
| `kern_scale_reader.py` | Reads the scale (used by `magnus_run.py`). For the scale itself see `SOP_kern_scale.md`. |

## 1. Equipment

- PicoScope 2405A or 2205A with USB cable
- Pick-up coil next to the cylinder, connected to scope **channel A** (BNC)
- KERN scale with RS232 cable and USB adapter (see `SOP_kern_scale.md`)
- PC with the project `.venv`

## 2. One-time PC setup

1. Install the **PicoSDK** (picotech.com → Downloads → your scope → PicoSDK, 64-bit).
2. **Close and reopen VS Code completely** afterwards, so that its terminals know where the PicoSDK is.
3. In a terminal in the repository folder, with the venv active:

   ```
   python -m pip install numpy scipy matplotlib pyserial
   python -m pip install git+https://github.com/picotech/picosdk-python-wrappers
   ```

4. Check the analysis without any hardware, using the synthetic test file (it is made from our test run):

   ```
   cd data_analysis\magnus_effect
   python rotation_frequency.py data\rotation\test_run_glued_SYNTHETIC.csv
   ```

   Expected result: about **1833 rpm** (the cylinder was still speeding up, from 1796 to 1863 rpm).


## 3. Connecting

1. Plug in the PicoScope (USB) and connect the coil to channel A.
2. **Close PicoScope 7.** Only one program at a time can use the scope.
3. Connect the scale as in `SOP_kern_scale.md` (scale off while plugging in). Note its COM port (Device Manager → Ports (COM & LPT)).
4. Remove everything from the scale, let it settle, and press **TARE**.

## 4. Function check (5 minutes, before the first run)

Start the motor at a low setting (no air needed) and run:

```
python picoscope_stream.py --duration 10
```

Check that:

- the first line says `Recording with ps2000a` or `Recording with ps2000`. The script finds the right driver for your scope by itself.
- every second a line with roughly the expected speed appears (lowest motor setting ≈ 1900 rpm).
- **no** `OVER-RANGE` warning appears. If one does, add `--range 1000` here and in the run.

Then check the recording it saved (function checks go to `data\checks\`, which is not committed to git):

```
python rotation_frequency.py data\checks\stream_<date>_<time>.csv
```

Repeat the check once at the **highest** motor setting. Its pulses are the largest, so this is where `OVER-RANGE` would show up.

## 5. Measurement run

Start the run (replace `COM6` with the port from step 3):

```
python magnus_run.py --duration 30 --scale-port COM6
```

First, the script asks for a **run name**. Name the run after what you vary between runs, e.g. `rough_surface` or `smooth_d40mm`. Press Enter without a name to use the date and time instead. You can also give the name directly: `--name rough_surface`.

The scale is now logged in the background for the whole run. For every step:

1. Set the air channel and the motor to the next setting.
2. **Wait until the speed and the scale reading are steady.** The current scale reading is shown above the prompt.
3. Type a short note for this step (e.g. `air on, motor 3`) and press **Enter**.
4. The scope records for 30 s and shows the speed once per second. Do not touch the setup.
5. The result of the step is printed, e.g.
   `==> Step 4 'air on, motor 3': 2512.3 +/- 4.1 rpm | scale -1.234 +/- 0.050 g (98 values)`

Type `q` and Enter to finish the run. The summary table and a plot (scale reading vs. rpm) are then shown.

**Recommended order of steps:**

| Step | Air | Motor | Purpose |
|---|---|---|---|
| 1 | off | off | zero of the scale |
| 2 | on | off | air load without rotation (reference for the lift) |
| 3 … n | on | lowest → highest setting | lift vs. rotation speed |
| n+1 | on | off | drift check: should match step 2 |
| n+2 | off | off | drift check: should match step 1 |

Steps with the motor off show `no rotation detected`. That is correct. They are plotted at 0 rpm.

**Ctrl+C:** during a recording, it ends that recording early (the data are kept). At the prompt, it ends the run.

## 6. Output

Each run gets its own folder `data\runs\<run name>\`, or `data\runs\run_<date>_<time>\` without a name. If a folder with that name already exists, the date and time are appended to the new one, so no run is ever overwritten. Spaces and characters that are not allowed in folder names become `_`.

| File | Content |
|---|---|
| `summary.csv` | One row per step: note, start/end time, mean rpm (± std), mean scale reading (± std), number of scale values. Rewritten after every step, so nothing is lost if the PC crashes. |
| `summary.png` | Scale reading vs. rotation speed |
| `scale.csv` | Every new scale value of the whole run with its PC time, also between the steps (e.g. to check drift). Written live during the run. |
| `step_01.csv`, … | Coil voltage of each step. Re-analyse one with `python rotation_frequency.py <run folder>\step_03.csv` |
| `step_01_scale.csv`, … | Every new scale value during the recording of that step, with its PC time. These are exactly the values behind the step's mean in `summary.csv`, so you can re-evaluate them by hand (e.g. drop the first seconds, or keep only `stable = 1`). |

All CSV files use `;`, except the `step_XX.csv` voltage files (`,`). The PicoScope and the scale use the **same PC clock**, so all timestamps match.

## 7. How the rotation speed is calculated (rough overview)

Each time one of the two magnets passes the coil, it induces a short voltage pulse with a positive and a negative half. For every 0.5 s window of a recording:

1. **Clean up:** a 0.2 ms median filter removes single-sample spikes (interference). Then the size of the signal (|U|) is smoothed over 1 ms, which turns each pulse into one hump.
2. **Find the pulses:** every hump higher than half the typical pulse height is a magnet pass. Humps closer together than the pulse spacing at 5000 rpm belong to the same pulse. If the pulses are not clearly above the noise (at least 5×), the window counts as *no rotation*.
3. **Time each pass** at the centre of its pulse.
4. **Count:** revolutions = passes ÷ 2 (two magnets), counted from the first to the last pass of the same magnet. Speed = revolutions ÷ time between those two passes, × 60 for rpm.

Two safety rules keep the count right without throwing any data away:

- **A pulse is missed:** the gap to the next pulse is twice as long, and is counted as two gaps.
- **A "pulse" comes too soon** (less than half the usual gap after the previous one): it cannot be a magnet, so it is ignored.

Both cases are reported as a `note`. The orientation of the magnets does not matter.

**Accuracy:** about 0.2 rpm per 0.5 s window, tested on our test run and on synthetic signals between 1500 and 5000 rpm. Real changes of the motor speed are much larger: in the test run the speed rose from 1796 to 1932 rpm within 30 s after switching on. **So always wait until the speed is steady before starting a step.**

## 8. Limits

- Works for **about 1500–5000 rpm** with two magnets. For slower rotation, lower `RPM_MAX` in `rotation_frequency.py`.
- Input range ±500 mV (default). The pulses grow with speed: measured ≈ 150 mV at 2100 rpm, 260 mV at 3700 rpm and 345–390 mV at 4900 rpm (runs `speed_test`, `smooth_up_test`). ±200 mV would clip above ≈ 2800 rpm.
- Do **not** use PicoScope 7 exports of many short captures for long windows. They have gaps of 6–23 ms between captures. If you have such exports, analyse the folder, which treats every capture on its own: `python rotation_frequency.py <folder>`.

## 9. Troubleshooting

| Problem | Fix |
|---|---|
| `Could not open a PicoScope` | Close PicoScope 7. Check the USB cable. If you installed the PicoSDK recently, restart VS Code completely. |
| `The 'picosdk' Python package is missing` | Wrong Python: activate the `.venv`, or install as in section 2. |
| `Errno 22` / `can't open file '"c:\...'` | You used the ▶ button. Type the command in the terminal instead. |
| `OVER-RANGE` | Use the next input range: `--range 1000`. |
| `no rotation detected` although the motor runs | Coil too far from the cylinder, or coil not on channel A. Check with `picoscope_stream.py --duration 10`. |
| Speed is about half or double the expected value | Check that there are really 2 magnets (`N_MAGNETS`), and that the speed is above 1500 rpm (see section 8). |
| `pulse(s) missed, counted anyway` | Harmless when it happens only now and then. If it happens in many windows, the signal is too weak: move the coil closer. |
| `(behind by xx %)` during a recording | The PC is too slow or busy. Close other programs. |
| Scale: `Could not open COMx` | Wrong `--scale-port`, or another program uses the port. See `SOP_kern_scale.md`. |
| `no scale values` in a step | The scale is not answering. Check `SOP_kern_scale.md`. To measure only the speed, use `--no-scale`. |
