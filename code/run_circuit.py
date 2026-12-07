"""
run_circuit.py - circuit-level consequence under MATCHED conditions.

Editor point 3 / R1-4 / R1-7: separate (a) differences caused by the device
fit from (b) differences caused by the Python -> ngspice transfer.

For every fit record:
  bench   : sine source -> R_L -> device -> ground
  drive   : one period, amplitude = max|V| of the measured loop, period =
            duration of the measured loop (real time scale), start state = x0
  R_L     : geometric mean of the device's LRS and HRS resistance read from the
            measured loop (|V| >= 0.2 Vmax), so the load sits between the states
  Python  : codegen.run_divider        ngspice : spice_run.divider
Outputs per fit: peak attenuation A = max|V_RL| / amplitude (Python and SPICE),
state excursion dx, NRMSE(SPICE vs Python) on V_RL.

results_v2/circuit.csv
"""

from __future__ import annotations

import glob
import os
import pickle
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
FITS = os.path.join(HERE, "results_v2", "fits_final")
NPTS = 2000


def load_rl(lp):
    V, I = lp["V"], lp["I"]
    vmax = np.max(np.abs(V))
    sel = (np.abs(V) >= 0.2 * vmax) & (np.abs(I) > 0)
    R = np.abs(V[sel] / I[sel])
    return float(np.sqrt(R.min() * R.max())), float(vmax)


def one(path):
    import codegen
    import spice_run
    from models_v2 import MODELS
    from run_v2 import all_loops
    r = pickle.load(open(path, "rb"))
    if not r.get("ok"):
        return None
    md = MODELS[r["model"]]
    lp = [l for l in all_loops() if l["key"] == r["key"]][0]
    RL, amp = load_rl(lp)
    T = float(lp["t"][-1])
    t = np.linspace(0, T, NPTS)
    Vin = amp * np.sin(2 * np.pi * t / T)
    # model coordinates: the fitted polarity flips the device
    Vin_m = r["pol"] * Vin
    I, Vd, X = codegen.run_divider(md, t, Vin_m, r["params"], r["x0"], RL)
    Vrl_py = Vin_m - Vd
    row = {"model": r["model"], "key": r["key"], "material": r["material"],
           "RL": RL, "amp": amp, "period_s": T,
           "A_py": float(np.max(np.abs(Vrl_py)) / amp),
           "dx_py": float(X.max() - X.min())}
    try:
        ts, Vs, Vp, Is, Xs, row["level"] = spice_run.divider(
            md, r["params"], r["x0"], amp * r["pol"], 1.0 / T, RL, npts=NPTS)
        Vrl_sp = Vs - Vp
        row["A_spice"] = float(np.max(np.abs(Vrl_sp)) / amp)
        row["dx_spice"] = float(Xs.max() - Xs.min())
        row["nrmse_spice_vs_py_pct"] = float(np.sqrt(np.mean((Vrl_sp - Vrl_py) ** 2))
                                             / max(np.ptp(Vrl_py), 1e-30) * 100)
        row["status"] = "ok"
    except Exception as ex:
        row["status"] = f"spice_fail: {str(ex)[:160]}"
    return row


def _args():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", default=FITS, help="folder of fit records")
    ap.add_argument("--out", default="circuit.csv", help="output CSV in results_v2/")
    return ap.parse_args()


def main():
    a = _args()
    paths = sorted(glob.glob(os.path.join(a.fits, "*.pkl")))
    with Pool(int(os.environ.get("MEMBENCH_PROCS", "14"))) as pool:
        rows = [r for r in pool.imap_unordered(one, paths) if r]
    df = pd.DataFrame(rows).sort_values(["material", "key", "model"])
    df.to_csv(os.path.join(HERE, "results_v2", a.out), index=False)
    # decomposition: per loop, spread of A across models vs Python/SPICE gap
    g = df.groupby("key")
    spread = (g["A_py"].max() - g["A_py"].min()) / g["A_py"].mean() * 100
    print("cross-model spread of A per loop [%% of mean]: median %.1f  IQR %.1f-%.1f" %
          (spread.median(), spread.quantile(.25), spread.quantile(.75)))
    print("SPICE vs Python |A| gap [%% of A]: median %.3f  max %.3f" % (
        (100 * (df["A_spice"] - df["A_py"]).abs() / df["A_py"]).median(),
        (100 * (df["A_spice"] - df["A_py"]).abs() / df["A_py"]).max()))
    print(df.groupby("model")[["A_py", "dx_py", "nrmse_spice_vs_py_pct"]].median())


if __name__ == "__main__":
    main()
