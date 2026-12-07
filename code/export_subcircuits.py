"""
export_subcircuits.py - write the ngspice subcircuit of every fit in the final
set to results_v2/subcircuits/<model>__<loop>.cir, with the step-5 result in
the header. Exports that failed step 5 are written to subcircuits/flagged/.

    python3 export_subcircuits.py
"""

from __future__ import annotations

import glob
import os
import pickle

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("MEMBENCH_RES", os.path.join(HERE, "results_v2"))   # results_v2/vol for the volatile class


def main():
    from codegen import spice_subckt
    from models_v2 import MODELS
    out = os.path.join(RES, "subcircuits")
    os.makedirs(os.path.join(out, "flagged"), exist_ok=True)
    eq = pd.read_csv(os.path.join(RES, "equivalence.csv")).set_index(["model", "key"])
    n = {"passed": 0, "flagged": 0}
    for path in sorted(glob.glob(os.path.join(RES, "fits_final", "*.pkl"))):
        r = pickle.load(open(path, "rb"))
        e = eq.loc[(r["model"], r["key"])]
        passed = r.get("source") != "primary_export_fails"
        nr = e["nrmse_spice_vs_py_pct"]
        head = (f"* step 5 ({'passed' if passed else 'FAILED - flagged'}): ngspice vs Python "
                f"NRMSE {'n/a' if pd.isna(nr) else f'{nr:.3g} %'} on the measured drive; "
                f"fit source: {r.get('source')}\n"
                f"* polarity {r['pol']:+.0f}: measured device voltage = "
                f"{'' if r['pol'] > 0 else '-'}V(p,n)\n")
        sub = spice_subckt(MODELS[r["model"]], r["params"], r["x0"], name="MEM")
        folder = out if passed else os.path.join(out, "flagged")
        name = f"{r['model']}__{r['key']}.cir"
        open(os.path.join(folder, name), "w").write(head + sub + "\n")
        n["passed" if passed else "flagged"] += 1
    print(n)


if __name__ == "__main__":
    main()
