# memristor-sweep-to-spice

Fit seven memristor compact models to measured current-voltage sweeps and export
each fitted model as an ngspice subcircuit that is generated from the same
equations as the fitting code.

Companion code for F. Gül, *From Measured Memristors to SPICE-Ready Compact
Models* (submitted to IEEE Design & Test).

## What it does

1. **Load** a measured sweep (time, voltage, current); detect the instrument
   compliance separately for each polarity and mask it from the error.
2. **Define** each model once as SymPy expressions (`code/models_v2.py`):
   Joglekar (2009), TEAM (2013), VTEAM (2015), Stanford-PKU (2012, isothermal
   reduced form), Yakopcic (2013), dynamic memdiode model DMM (2020/2022) and
   JART VCM v1b (2020, deterministic).
3. **Generate** from those expressions both a numba-compiled Python evaluator
   and an ngspice behavioural (B-source) subcircuit (`code/codegen.py`).
4. **Fit** every model with the same recipe (`code/fit_v2.py`): Sobol screening
   followed by trust-region least squares on a linear plus log-current error,
   with the start state and polarity free.
5. **Check** that the ngspice subcircuit reproduces the Python model on the
   measured drive (`code/run_equivalence.py`). A fit whose export fails is
   refitted with a bound on its mid-state switching rate and tested again
   (`code/make_final.py`); exports that still fail are flagged and diagnosed
   (`code/run_still_fail_diag.py`).
6. **Use** the final set on held-out cycles (`code/run_transfer.py`), in a
   divider circuit (`code/run_circuit.py`, exports that passed step 5 only) and
   under rectangular SET pulses (`code/run_kinetics.py`).

A fifth, volatile class (halide-perovskite cells) is run separately
(`code/run_volatile.sh`, results in `code/results_v2/vol`): the seven models
and a variant of each with one added relaxation term,
`dx/dt = f - x/tau_r` (`models_v2.with_relaxation`), go through the same
fitting and export steps, and every fit then predicts measured pulse
responses that were not used in the fit (`code/run_pulse_vol.py`).

## Quick start

```bash
pip install -r requirements.txt
sudo apt install ngspice            # any recent ngspice (tested with ngspice-44.2)
./download_data.sh                  # third-party datasets, checksummed
cd code
python3 run_v2.py --procs 8         # all fits (JART is the slow one)
bash run_all_after_fits.sh          # everything after the fits, in order
bash run_volatile.sh                # volatile class: fits, export check, pulses
```

`run_all_after_fits.sh` runs the export test, the rate-bounded refits and the
assembly of the final set (`results_v2/fits_final`), the fit tables, a refit of
the TiO2 loops with four times the search budget, the held-out, circuit and
pulse analyses, `make_numbers.py` (every number in the paper, as
`numbers.tex`) and the figures. `MEMBENCH_PROCS` sets the number of worker
processes.
Every simulation inside a fit stops after `codegen.WORK_PER_SAMPLE` device
evaluations per measured sample (see `results_v2/work_calibration.csv` for how
the limit was set); the analyses themselves run without this limit.

Export one fitted model to a subcircuit:

```python
import pickle
from codegen import spice_subckt
from models_v2 import MODELS
r = pickle.load(open("results_v2/fits_final/Yakopcic__TiO2-A1_c01.pkl", "rb"))
print(spice_subckt(MODELS[r["model"]], r["params"], r["x0"], name="MEM"))
```

## Data

| class | source | loops |
|---|---|---|
| Ti/TiO2/Ti | own measurements, two sessions (`data/own/tio2`) | 19 |
| Al/ZnO/Al | own measurements, eight devices (`data/own/zno`); devices described in doi:10.1016/j.mssp.2026.111070 | 13 |
| HfOx | Hua et al., 4TU.ResearchData, doi:10.4121/006465f2-1fed-4062-8bd7-28e290459b3b.v1 (CC BY 4.0) | 10 |
| Ag/MoS2/Au | Marraccini, Zenodo, doi:10.5281/zenodo.17481788 (CC BY 4.0) | 47 |
| MAPbBr3 perovskite (volatile) | Gonzales, Bou, Guerrero, Bisquert, Zenodo, doi:10.5281/zenodo.12656947 (CC BY 4.0); article doi:10.1021/acs.jpclett.4c00945 | 25 + pulse responses |

The first four classes are non-volatile within a sweep (the two branches differ
at low read bias). The perovskite cells lose their state at low bias; their
files carry voltage and current only, and the time axis follows from the
1 V/s scan rate that the source article states for the five-cycle sweep (and
that is assumed for the 20-cell sweeps, whose rate is not stated). The pulse protocols (20 pulses
of 200 ms with 50 ms at 0 V, and a single 5 s pulse, both after 50 ms at 0 V)
are those of the article's Fig. 6; the 50 ms delay is read from the recorded
current. The HfOx files carry no time column; a 10 ms step is assumed. The
Ag/MoS2 sweeps are stored as four segments whose clocks restart at zero;
`datasets.monotonic_time` joins them with one sampling interval in between.

Third-party files are not redistributed here; `download_data.sh` fetches them
unchanged and verifies their SHA-256 sums (the perovskite archive is RAR5 and
is unpacked with `bsdtar` or, if absent, the system libarchive through
`code/extract_archive.py`). Please cite the original records.

## Licence

Code: MIT (`LICENSE`). Own measurement data (`data/own`): CC BY 4.0 (`data/own/LICENSE`).
