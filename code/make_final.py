"""
make_final.py - step 5 of the workflow: keep a fit whose ngspice export
reproduces it, otherwise use the stiffness-bounded refit.

    python3 make_final.py pairs      # results_v2/refit_pairs.csv from equivalence_pass1.csv
    python3 make_final.py assemble   # results_v2/fits_final/ + final_choice.csv + equivalence.csv

An export passes when ngspice finishes and its current differs from the
Python model by less than PASS_PCT (NRMSE, %). A fit that fails is refitted
with fit_v2.fit(max_rate=MAX_RATE) (run_v2.py --pairs ... --max-rate ...); the
refit replaces it if its own export passes. A fit that fails both ways is kept
and flagged.
"""

from __future__ import annotations

import os
import pickle
import shutil
import sys

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("MEMBENCH_RES", os.path.join(HERE, "results_v2"))   # results_v2/vol for the volatile class
PASS_PCT = 1.0
MAX_RATE = 1e9      # 1/s


def passes(row):
    return row is not None and row["status"] == "ok" and row["nrmse_spice_vs_py_pct"] < PASS_PCT


def exportable(df):
    """Rows of df (with model, key columns) whose final export passed step 5;
    only these are used where ngspice is the simulator (circuit study)."""
    ch = pd.read_csv(os.path.join(RES, "final_choice.csv"))
    ok = ch[ch["source"] != "primary_export_fails"][["model", "key"]]
    return df.merge(ok, on=["model", "key"])


def fit_ok(df, cols=("model", "key")):
    """Rows of df whose fit has a converged Python solution (analyse_v2:
    ok in fits_table.csv). cols names the model and fit-key columns of df."""
    ft = pd.read_csv(os.path.join(RES, "fits_table.csv"))
    ok = ft[ft["ok"].astype(bool)][["model", "key"]].rename(
        columns={"model": cols[0], "key": cols[1]})
    return df.merge(ok, on=list(cols))


def pairs():
    eq = pd.read_csv(os.path.join(RES, "equivalence_pass1.csv"))
    bad = eq[~eq.apply(passes, axis=1)][["model", "key"]]
    bad.to_csv(os.path.join(RES, "refit_pairs.csv"), index=False)
    print(len(bad), "of", len(eq), "exports fail; refit list written")


def assemble():
    e1 = pd.read_csv(os.path.join(RES, "equivalence_pass1.csv")).set_index(["model", "key"])
    pb = os.path.join(RES, "equivalence_bounded.csv")
    e2 = (pd.read_csv(pb).set_index(["model", "key"]) if os.path.exists(pb)
          else pd.DataFrame(columns=e1.columns))
    out = os.path.join(RES, "fits_final")
    if os.path.isdir(out):
        shutil.rmtree(out)
    os.makedirs(out)
    rows, eq_rows = [], []
    for (m, k), r1 in e1.iterrows():
        r2 = e2.loc[(m, k)] if (m, k) in e2.index else None
        if passes(r1):
            src, eqr = "primary", r1
        elif r2 is not None and passes(r2):
            src, eqr = "bounded", r2
        else:
            src, eqr = "primary_export_fails", r1
        folder = "fits_bounded" if src == "bounded" else "fits"
        rec = pickle.load(open(os.path.join(RES, folder, f"{m}__{k}.pkl"), "rb"))
        rec["source"] = src
        pickle.dump(rec, open(os.path.join(out, f"{m}__{k}.pkl"), "wb"))
        rows.append({"model": m, "key": k, "material": r1["material"], "source": src,
                     "pass1_class": r1["class"], "pass1_nrmse": r1["nrmse_spice_vs_py_pct"],
                     "pass1_rate": r1["rate_scale"],
                     "bounded_class": None if r2 is None else r2["class"],
                     "bounded_nrmse": None if r2 is None else r2["nrmse_spice_vs_py_pct"]})
        eq_rows.append({"model": m, "key": k, **eqr.to_dict(), "source": src})
    ch = pd.DataFrame(rows)
    ch.to_csv(os.path.join(RES, "final_choice.csv"), index=False)
    pd.DataFrame(eq_rows).to_csv(os.path.join(RES, "equivalence.csv"), index=False)
    print(pd.crosstab(ch["model"], ch["source"], margins=True))


if __name__ == "__main__":
    {"pairs": pairs, "assemble": assemble}[sys.argv[1]]()
