"""
run_equivalence.py - does the exported ngspice deck reproduce the fitted
Python model, for EVERY fitted model on EVERY loop?

For each fit record in results_v2/fits:
  * Python: codegen.run at tight tolerance (no compliance, the export is the
    device model, not the measurement set-up);
  * ngspice: generated subcircuit driven by the same measured waveform, with
    the solver ladder of spice_run (tight settings first; a run that stops
    early or times out is retried with looser settings; a run that never
    reaches the end time is a failure, never interpolated);
  * report NRMSE(SPICE vs Python) in % of the Python current span over the
    sample instants after t = 0 (at t = 0 both start from the fitted initial
    state; a model whose rate is extreme at the starting voltage switches
    within the first solver step, and the two simulators report that instant
    differently), the maximum state difference, and the solver level.

Classes: match (< 0.01 %), close (< 1 %), mismatch (>= 1 %), ngspice failure.

rate_scale = largest |dx/dt| at mid-state (x = 0.5) over the measured
voltages: a stiffness indicator of the fitted parameter set.

Output: results_v2/equivalence.csv
"""

from __future__ import annotations

import glob
import os
import pickle
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("MEMBENCH_RES", os.path.join(HERE, "results_v2"))   # results_v2/vol for the volatile class
FITS = os.path.join(RES, "fits_final")


def one(path):
    import codegen
    import spice_run
    from models_v2 import MODELS
    from run_v2 import loop_by_key
    r = pickle.load(open(path, "rb"))
    if not r.get("ok"):
        return None
    md = MODELS[r["model"]]
    lp = loop_by_key(r["key"])
    t, V = lp["t"], r["pol"] * lp["V"]
    Ip, Xp, ok = codegen.run(md, t, V, r["params"], r["x0"], tol=1e-7)
    ev = codegen.compile_model(md)
    p = tuple(float(r["params"][q.name]) for q in md.params)
    rate = float(np.max([abs(ev(float(v), 0.5, p)[1]) for v in V]))
    level = ""
    try:
        Is, Xs, level = spice_run.drive(md, r["params"], r["x0"], t, V)
        err = float(np.sqrt(np.mean((Is[1:] - Ip[1:]) ** 2))
                    / max(np.ptp(Ip), 1e-30) * 100)
        dx = float(np.max(np.abs(Xs[1:] - Xp[1:])))
        status = "ok"
        cls = "match" if err < 0.01 else ("close" if err < 1.0 else "mismatch")
    except Exception as ex:
        err, dx, status, cls = np.nan, np.nan, f"spice_fail: {str(ex)[:160]}", "failure"
    return {"model": r["model"], "key": r["key"], "material": r["material"],
            "nrmse_spice_vs_py_pct": err, "max_dx": dx, "py_ok": ok,
            "rate_scale": rate, "level": level, "status": status, "class": cls}


def _args():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", default=FITS, help="folder of fit records")
    ap.add_argument("--out", default="equivalence.csv", help="output CSV in the results folder")
    return ap.parse_args()


def main():
    a = _args()
    paths = sorted(glob.glob(os.path.join(a.fits, "*.pkl")))
    with Pool(int(os.environ.get("MEMBENCH_PROCS", "14"))) as pool:
        rows = [r for r in pool.imap_unordered(one, paths) if r]
    if not rows:
        print("no fit records in", a.fits)
        pd.DataFrame(columns=["model", "key", "material", "nrmse_spice_vs_py_pct", "max_dx",
                              "py_ok", "rate_scale", "level", "status", "class"]
                     ).to_csv(os.path.join(RES, a.out), index=False)
        return
    df = pd.DataFrame(rows).sort_values(["model", "key"])
    out = os.path.join(RES, a.out)
    df.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(pd.crosstab(df["model"], df["class"], margins=True))
    print(pd.crosstab(df["model"], df["level"]))
    g = df.groupby("model")["nrmse_spice_vs_py_pct"]
    print(pd.DataFrame({"median_%": g.median(), "p95_%": g.quantile(.95), "max_%": g.max()}))


if __name__ == "__main__":
    main()
