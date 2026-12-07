"""
run_still_fail_diag.py - for the exports that fail step 5 even after the
rate-bounded refit, where do the Python model and the ngspice subcircuit
first part ways?

  bound     : the state trajectories first differ (|dx| > DX) while one of
              them is within NEAR of 0 or 1 (state clamp at a bound)
  interior  : they first differ away from the bounds
  spicefail : ngspice does not finish the run (any tolerance level)
  none      : no state difference above DX (current differs only)

results_v2/still_fail_diag.csv
"""

from __future__ import annotations

import os
import pickle
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("MEMBENCH_RES", os.path.join(HERE, "results_v2"))   # results_v2/vol for the volatile class
DX, NEAR = 1e-4, 1e-2


def one(job):
    import codegen
    import spice_run
    from models_v2 import MODELS
    from run_v2 import loop_by_key
    m, k = job
    lp = loop_by_key(k)
    r = pickle.load(open(os.path.join(RES, "fits_final", f"{m}__{k}.pkl"), "rb"))
    md = MODELS[m]
    t, V = lp["t"], r["pol"] * lp["V"]
    _, X, _ = codegen.run(md, t, V, r["params"], r["x0"], tol=1e-7)
    row = {"model": m, "key": k, "material": lp["material"]}
    try:
        _, Xs, lev = spice_run.drive(md, r["params"], r["x0"], t, V)
    except Exception as ex:
        return {**row, "kind": "spicefail", "detail": str(ex)[:120]}
    d = np.abs(Xs - X)
    if not (d > DX).any():
        return {**row, "kind": "none", "detail": f"max dx {d.max():.1e}"}
    i = int(np.argmax(d > DX))
    near = min(X[i], 1 - X[i], Xs[i], 1 - Xs[i])
    return {**row, "kind": "bound" if near < NEAR else "interior",
            "detail": f"sample {i}: x_py {X[i]:.4f}, x_spice {Xs[i]:.4f}"}


def main():
    ch = pd.read_csv(os.path.join(RES, "final_choice.csv"))
    jobs = [(r.model, r.key) for r in ch[ch["source"] == "primary_export_fails"].itertuples()]
    with Pool(int(os.environ.get("MEMBENCH_PROCS", "14"))) as p:
        rows = p.map(one, jobs)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RES, "still_fail_diag.csv"), index=False)
    print(pd.crosstab(df["model"], df["kind"], margins=True))


if __name__ == "__main__":
    main()
