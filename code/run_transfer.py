"""
run_transfer.py - held-out prediction across cycles (and sessions).

A compact model is used for loops it was not fitted to. For every device with
more than one measured loop, the parameters (and start state, polarity)
fitted on loop i are frozen and used to predict every other loop j of the
same device ("within-session"). For TiO2 the two sessions A1 and A2 are also
crossed ("cross-session": fit on an A1 loop, predict every A2 loop and vice
versa) - this is the 9 x 10 pair count of the earlier version.

The held-out error is compared with the in-sample error of loop j's own fit,
so the ratio tells how much a single-loop fit generalises.

results_v2/transfer.csv, results_v2/transfer_summary.csv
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


def _fits(folder=FITS):
    out = {}
    for p in glob.glob(os.path.join(folder, "*.pkl")):
        r = pickle.load(open(p, "rb"))
        if r.get("ok"):
            out[(r["model"], r["key"])] = r
    return out


def pairs(loops):
    by_dev = {}
    for l in loops:
        by_dev.setdefault(l["device"], []).append(l["key"])
    out = []
    for dev, keys in by_dev.items():
        for a in keys:
            for b in keys:
                if a != b:
                    out.append((a, b, "within-session"))
    a1 = by_dev.get("TiO2-A1", [])
    a2 = by_dev.get("TiO2-A2", [])
    for a in a1:
        for b in a2:
            out.append((a, b, "cross-session"))
            out.append((b, a, "cross-session"))
    return out


def one(job):
    import fit_v2
    from models_v2 import MODELS
    from run_v2 import all_loops
    model, src, dst, kind, r, own = job
    lp = [l for l in all_loops() if l["key"] == dst][0]
    e = fit_v2.exp_from_loop(lp)
    I, _, ok = fit_v2.simulate_exp(MODELS[model], r["params"], r["x0"], e, r["pol"], tol=1e-5)
    if not ok or not np.all(np.isfinite(I)):
        return {"model": model, "src": src, "dst": dst, "kind": kind, "ok": False}
    m = fit_v2.metrics(I, e)
    return {"model": model, "material": r["material"], "src": src, "dst": dst,
            "kind": kind, "ok": True, "nrmse_pct": m["nrmse_pct"],
            "lrmse_dec": m["lrmse_dec"], "r2": m["r2"],
            "own_nrmse_pct": own}


def _args():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", default=FITS, help="folder of fit records")
    ap.add_argument("--out", default="transfer.csv", help="output CSV in results_v2/")
    return ap.parse_args()


def main():
    a = _args()
    from run_v2 import all_loops
    from models_v2 import ORDER
    F = _fits(a.fits)
    own = pd.read_csv(os.path.join(HERE, "results_v2", "fits_table.csv"))
    own = {(a, b): c for a, b, c in own[["model", "key", "nrmse_pct"]].itertuples(index=False)}
    jobs = []
    for src, dst, kind in pairs(all_loops()):
        for m in ORDER:
            if (m, src) in F and (m, dst) in F:
                jobs.append((m, src, dst, kind, F[(m, src)], own.get((m, dst), np.nan)))
    print(len(jobs), "transfer simulations")
    with Pool(int(os.environ.get("MEMBENCH_PROCS", "14"))) as pool:
        rows = list(pool.imap_unordered(one, jobs, chunksize=4))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(HERE, "results_v2", a.out), index=False)
    ok = df[df["ok"]].copy()
    ok["ratio"] = ok["nrmse_pct"] / ok["own_nrmse_pct"]
    s = ok.groupby(["material", "kind", "model"]).agg(
        n=("dst", "count"), heldout_nrmse_med=("nrmse_pct", "median"),
        own_nrmse_med=("own_nrmse_pct", "median"), ratio_med=("ratio", "median"),
        heldout_lrmse_med=("lrmse_dec", "median")).reset_index()
    s.to_csv(os.path.join(HERE, "results_v2", a.out.replace(".csv", "_summary.csv")), index=False)
    pd.set_option("display.width", 200)
    print(s.to_string())
    print("failed:", int((~df["ok"]).sum()))


if __name__ == "__main__":
    main()
