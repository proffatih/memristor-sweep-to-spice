"""
analyse_v2.py - recompute every metric from the stored fitted parameters with
the CURRENT code (so every number in the paper is produced by the released
code), then write the summary tables used in the manuscript.

Outputs (results_v2/):
  fits_table.csv        one row per (model, loop): metrics recomputed
  summary_by_class.csv  per (material, model): median NRMSE, LRMSE, R2, IQR
  ranking.csv           per material: model rank by median objective
  numbers.json          every number quoted in the text

    python3 analyse_v2.py                               # the benchmark
    python3 analyse_v2.py --fits results_v2/fits_effort4 --table effort4_table.csv
                                                        # optimizer-limit check
"""

from __future__ import annotations

import glob
import json
import os
import pickle
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("MEMBENCH_RES", os.path.join(HERE, "results_v2"))   # results_v2/vol for the volatile class
FITS = os.path.join(RES, "fits_final")
EVAL_TOLS = (1e-6, 1e-5, 1e-4, 3e-4)   # tightest first; 3e-4 = fitting tolerance


def _agree(a, b):
    """Two NRMSE values (%) agree: within 5 % of each other or 0.1 points."""
    return np.isfinite(a) and np.isfinite(b) and abs(a - b) <= max(0.05 * abs(b), 0.1)


def evaluate(md, r, e):
    """Metrics of a fit from a converged Python solution.

    The fit is simulated at decreasing tightness; the tightest tolerance whose
    run completes (no step-limit flag) and agrees with the next looser one is
    used. A fit for which no such pair exists has a solution that depends on
    the integration tolerance; it is reported as numerically unstable."""
    import fit_v2
    runs = []
    for tol in EVAL_TOLS:
        I, X, ok = fit_v2.simulate_exp(md, r["params"], r["x0"], e, r["pol"], tol=tol)
        good = bool(ok) and bool(np.all(np.isfinite(I)))
        nr = fit_v2.metrics(I, e)["nrmse_pct"] if good else np.nan
        runs.append((tol, I, X, good, nr))
        if len(runs) >= 2:
            t0, I0, X0, g0, n0 = runs[-2]
            if g0 and _agree(n0, nr):
                return t0, I0, X0, True, abs(n0 - nr)
    t0, I0, X0, g0, n0 = runs[0]
    return t0, I0, X0, False, np.nan


def recompute(path):
    import fit_v2
    from models_v2 import MODELS
    from run_v2 import loop_by_key
    r = pickle.load(open(path, "rb"))
    if not r.get("ok"):
        return {"model": r["model"], "key": r["key"], "ok": False}
    lp = loop_by_key(r["key"])
    e = fit_v2.exp_from_loop(lp)
    tol, I, X, stable, dtol = evaluate(MODELS[r["model"]], r, e)
    m = fit_v2.metrics(I, e)
    obj = float(np.mean(fit_v2.residual_from_I(I, e) ** 2)) if np.all(np.isfinite(I)) else np.nan
    return {"model": r["model"], "key": r["key"], "device": r["device"],
            "material": r["material"], "cycle": r["cycle"], "k": r["k"],
            "pol": r["pol"], "x0": r["x0"], "objective": obj, "wall_s": r["wall_s"],
            "sim_ok": stable, "tol_eval": tol, "nrmse_tol_diff": dtol,
            "ok": stable, "dx_sweep": float(np.nanmax(X) - np.nanmin(X)), **m}


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fits", default=FITS)
    ap.add_argument("--table", default="fits_table.csv")
    a = ap.parse_args()
    paths = sorted(glob.glob(os.path.join(a.fits, "*.pkl")))
    with Pool(int(os.environ.get("MEMBENCH_PROCS", "14"))) as pool:
        rows = list(pool.imap_unordered(recompute, paths))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, a.table), index=False)
    if a.table != "fits_table.csv":
        print(df.groupby("model")[["nrmse_pct", "objective"]].median())
        return
    ok = df[df["ok"]]
    q = lambda p: (lambda s: s.quantile(p))
    summ = ok.groupby(["material", "model"]).agg(
        n=("key", "count"), k=("k", "first"),
        nrmse_med=("nrmse_pct", "median"), nrmse_q1=("nrmse_pct", q(.25)),
        nrmse_q3=("nrmse_pct", q(.75)),
        lrmse_med=("lrmse_dec", "median"), lrmse_q1=("lrmse_dec", q(.25)),
        lrmse_q3=("lrmse_dec", q(.75)),
        r2_med=("r2", "median"), obj_med=("objective", "median"),
        fit_s_med=("wall_s", "median")).reset_index()
    summ.to_csv(os.path.join(RES, "summary_by_class.csv"), index=False)
    summ["rank"] = summ.groupby("material")["obj_med"].rank()
    summ.pivot(index="model", columns="material", values="rank").to_csv(
        os.path.join(RES, "ranking.csv"))
    # paired comparison per loop: how often is each model the best?
    best = ok.loc[ok.groupby("key")["objective"].idxmin()]
    wins = best.groupby(["material", "model"]).size().unstack(fill_value=0)
    wins.to_csv(os.path.join(RES, "wins.csv"))
    nums = {
        "n_loops": int(ok["key"].nunique()),
        "n_fits": int(len(ok)),
        "n_failed": int((~df["ok"]).sum()),
        "loops_by_class": ok.groupby("material")["key"].nunique().to_dict(),
    }
    json.dump(nums, open(os.path.join(RES, "numbers.json"), "w"), indent=1)
    pd.set_option("display.width", 200)
    print(summ[["material", "model", "n", "k", "nrmse_med", "lrmse_med", "r2_med"]].to_string())
    print(wins)
    print(nums)


if __name__ == "__main__":
    main()
