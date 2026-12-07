"""
run_kinetics.py - what does each sweep-fitted model predict for pulse SET?

Reviewer 1 (item 6): in RRAM the SET time falls by orders of magnitude when the
pulse amplitude rises by 1-2 V, and quasi-static I-V sweeps do not constrain
this. We therefore take every fitted model AS FITTED to the sweep and ask it
for the time-voltage relation it implies:

  * start state  x_H = lowest state on the fitted sweep trajectory (HRS),
    target       x_T = x_H + 0.5 (x_L - x_H), x_L = highest state (LRS);
  * rectangular pulse of amplitude a * V_max in the SET direction, with
    a in [0.2, 1.6] (V_max = largest |V| of the measured sweep on that side);
  * t_SET(a) = first time x >= x_T (capped at 1e6 s, i.e. "no switching").
  * each pulse simulation has the same deterministic work budget as the fits
    (codegen.WORK_PER_SAMPLE device evaluations per output sample); a pulse
    that exhausts it (or the step limit) before reaching x_T is reported as
    unresolved (NaN), not as "no switching".

Outputs results_v2/kinetics.csv (one row per fit and amplitude) and a per-
model summary: decades of t_SET change per volt around V_max, and whether the
model switches at all below the sweep amplitude.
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
AMPS = np.round(np.linspace(0.2, 1.6, 15), 3)
TGRID = np.concatenate([[0.0], np.logspace(-12, 6, 361)])


def one(path):
    import codegen
    from models_v2 import MODELS
    from run_v2 import all_loops
    r = pickle.load(open(path, "rb"))
    if not r.get("ok"):
        return []
    md = MODELS[r["model"]]
    lp = [l for l in all_loops() if l["key"] == r["key"]][0]
    Vm = r["pol"] * lp["V"]
    _, X, _ = codegen.run(md, lp["t"], Vm, r["params"], r["x0"], tol=1e-5)
    xH, xL = float(X.min()), float(X.max())
    rows = []
    if xL - xH < 0.02:
        return [{"model": r["model"], "key": r["key"], "material": r["material"],
                 "amp_rel": np.nan, "V": np.nan, "t_set": np.nan,
                 "note": "no state excursion on the sweep"}]
    xT = xH + 0.5 * (xL - xH)
    # SET direction: the polarity that raises the state from x_H
    ev = codegen.compile_model(md)
    p = tuple(float(r["params"][q.name]) for q in md.params)
    vpos, vneg = Vm.max(), -Vm.min()
    fpos = ev(vpos, xH, p)[1]
    fneg = ev(-vneg, xH, p)[1]
    sgn, vmax = (1.0, vpos) if fpos >= fneg else (-1.0, vneg)
    for a in AMPS:
        V = np.full(len(TGRID), sgn * a * vmax)
        _, Xp, ok = codegen.run(md, TGRID, V, r["params"], xH, tol=1e-5,
                                work_per_sample=codegen.WORK_PER_SAMPLE)
        hit = np.where(Xp >= xT)[0]
        if len(hit):
            t_set, note = float(TGRID[hit[0]]), ""
        elif ok:
            t_set, note = np.inf, ""
        else:
            t_set, note = np.nan, "unresolved"
        rows.append({"model": r["model"], "key": r["key"], "material": r["material"],
                     "amp_rel": a, "V": a * vmax, "t_set": t_set, "note": note})
    return rows


def summarise(df):
    out = []
    for (m, mat), g in df.dropna(subset=["amp_rel"]).groupby(["model", "material"]):
        med = g.groupby("amp_rel")["t_set"].median()
        vmax = g.groupby("amp_rel")["V"].median()
        fin = np.isfinite(med.values)
        slope = np.nan
        sel = fin & (med.index.values >= 0.8) & (med.index.values <= 1.2)
        if sel.sum() >= 2:
            lv = np.log10(med.values[sel])
            slope = float(-np.polyfit(vmax.values[sel], lv, 1)[0])
        out.append({"model": m, "material": mat, "n_fits": g["key"].nunique(),
                    "t_set_at_Vmax_s": float(med.get(1.0, np.nan)),
                    "decades_per_V_near_Vmax": slope,
                    "lowest_rel_amp_that_switches": float(med.index.values[fin].min()) if fin.any() else np.nan})
    return pd.DataFrame(out)


def _args():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", default=FITS, help="folder of fit records")
    ap.add_argument("--out", default="kinetics.csv", help="output CSV in results_v2/")
    return ap.parse_args()


def main():
    a = _args()
    paths = sorted(glob.glob(os.path.join(a.fits, "*.pkl")))
    with Pool(int(os.environ.get("MEMBENCH_PROCS", "14"))) as pool:
        rows = [x for rr in pool.imap_unordered(one, paths) for x in rr]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "results_v2", a.out), index=False)
    print("unresolved pulses:", int((df["note"] == "unresolved").sum()),
          "of", int(df["amp_rel"].notna().sum()))
    s = summarise(df)
    s.to_csv(os.path.join(HERE, "results_v2", a.out.replace(".csv", "_summary.csv")), index=False)
    print(s.to_string())


if __name__ == "__main__":
    main()
