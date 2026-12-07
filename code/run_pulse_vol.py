"""
run_pulse_vol.py - sweep-fitted models of the volatile perovskite cells
against MEASURED pulse responses that were not used in any fit.

Data: Gonzales et al. (Zenodo 12656947), Fig. 6 of the source article: at
0.4, 0.8 and 1.2 V, a train of 20 pulses (200 ms on, 50 ms at 0 V) and a
single 5 s pulse (both start after 50 ms at 0 V). The article does not state
which of its cells was pulsed, so every fit (25 loops: 5 cycles of one cell,
one cycle of 20 cells) is used and the spread over loops is reported.

Each final fit (results_v2/vol/fits_final, seven models and their +relax
variants), AS FITTED to its sweep, is driven with the two protocols from the
lowest state on its fitted sweep (the relaxed state). From the current:

  R    = current at the end of the 20th short pulse / current of the single
         pulse after the same time under bias (4 s). A model that keeps its
         state at 0 V gives R = 1 exactly if its state does not move at 0 V;
         R < 1 measures what the device loses in the 0 V gaps.
  t50  = time for the single-pulse current to reach half its value at 5 s
         (undefined when the model's state moves by less than 0.02 under the
         single pulse: its current then does not rise).
  err  = NRMSE of the predicted current against the measured one (both
         protocols, % of the measured span), excluding the 3 ms after each
         voltage edge (displacement-current spikes that none of the models
         contains).

Each prediction is computed at two neighbouring integration tolerances and
accepted only if they agree (as for the fit metrics, analyse_v2.evaluate).

Output: results_v2/vol/pulse.csv (one row per fit and amplitude), the
measured values in pulse_measured.csv, and a per-model summary.
"""

from __future__ import annotations

import glob
import os
import pickle
from multiprocessing import Pool

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get("MEMBENCH_RES", os.path.join(HERE, "results_v2", "vol"))
TOLS = (1e-6, 1e-5, 1e-4)
DT = 5e-4                     # s, simulation output grid
EDGE_SKIP = 3e-3              # s after each edge excluded from err


def _grid():
    from datasets import PVK_DELAY, PVK_SINGLE
    return np.arange(0.0, PVK_DELAY + PVK_SINGLE + 1e-9, DT)


def _edges(kind):
    from datasets import PVK_DELAY, PVK_SINGLE, PVK_TRAIN
    if kind == "single":
        return np.array([PVK_DELAY, PVK_DELAY + PVK_SINGLE])
    k = np.arange(PVK_TRAIN["n"])
    on = PVK_DELAY + k * PVK_TRAIN["period"]
    return np.sort(np.concatenate([on, on + PVK_TRAIN["width"]]))


def _win(t, I, a, b):
    m = (t >= a) & (t <= b)
    return float(np.mean(I[m])) if m.any() else np.nan


def features(t_tr, I_tr, t_sg, I_sg):
    """R, t50 and the three currents they are built from (same windows for
    measurement and model)."""
    from datasets import PVK_DELAY as D, PVK_TRAIN as P
    tend = D + (P["n"] - 1) * P["period"] + P["width"]
    i_end = _win(t_tr, I_tr, tend - 5e-3, tend - 5e-4)
    i_s4 = _win(t_sg, I_sg, D + 4.0 - 2.5e-3, D + 4.0 + 2.5e-3)
    i_s5 = _win(t_sg, I_sg, D + 5.0 - 5e-3, D + 5.0 - 5e-4)
    m = (t_sg > D + 0.01) & (t_sg < D + 5.0)
    hit = np.where(I_sg[m] >= 0.5 * i_s5)[0] if np.isfinite(i_s5) else []
    t50 = float(t_sg[m][hit[0]] - D) if len(hit) else np.nan
    return {"I_end20": i_end, "I_single_4s": i_s4, "I_single_5s": i_s5,
            "R": i_end / i_s4 if i_s4 else np.nan, "t50": t50}


def _mask(t, kind):
    m = np.ones(len(t), bool)
    for e in _edges(kind):
        m &= ~((t >= e) & (t < e + EDGE_SKIP))
    return m


def measured():
    from datasets import load_perovskite_pulses, PVK_PULSE_V
    P = load_perovskite_pulses()
    rows = []
    for va in PVK_PULSE_V:
        (t1, i1), (t2, i2) = P[va]["train"], P[va]["single"]
        rows.append({"V": va, **features(t1, i1, t2, i2)})
    return P, pd.DataFrame(rows)


def _simulate(md, r, x_start, va, tol):
    import codegen
    from datasets import pvk_protocol
    t = _grid()
    out = {}
    for kind in ("train", "single"):
        V = r["pol"] * pvk_protocol(kind, va, t)
        I, X, ok = codegen.run(md, t, V, r["params"], x_start, tol=tol,
                               work_per_sample=codegen.WORK_PER_SAMPLE)
        if not ok or not np.all(np.isfinite(I)):
            return None
        out[kind] = (t, r["pol"] * I, X)
    return out


def _err(sim, P, va):
    num, den = 0.0, 0
    for kind in ("train", "single"):
        tm, im = P[va][kind]
        ts, isim, _ = sim[kind]
        m = _mask(tm, kind)
        d = np.interp(tm[m], ts, isim) - im[m]
        num += float(np.sum(d ** 2))
        den += int(m.sum())
    span = max(np.ptp(P[va]["single"][1]), np.ptp(P[va]["train"][1]))
    return 100.0 * np.sqrt(num / den) / span


def one(path):
    import codegen
    from datasets import PVK_PULSE_V
    from models_v2 import MODELS
    from run_v2 import loop_by_key
    r = pickle.load(open(path, "rb"))
    if not r.get("ok"):
        return []
    md = MODELS[r["model"]]
    lp = loop_by_key(r["key"])
    _, Xs, _ = codegen.run(md, lp["t"], r["pol"] * lp["V"], r["params"], r["x0"], tol=1e-5)
    x_start = float(np.nanmin(Xs))
    # where the fitted model RESETs on the sweep: the measured voltage at the
    # first downward crossing of the state midpoint after the state maximum
    v_reset = np.nan
    if np.nanmax(Xs) - x_start >= 0.05:
        mid = 0.5 * (np.nanmax(Xs) + x_start)
        k0 = int(np.nanargmax(Xs))
        dn = np.where((Xs[k0:-1] >= mid) & (Xs[k0 + 1:] < mid))[0]
        if len(dn):
            v_reset = float(lp["V"][k0 + dn[0] + 1])
    P, _ = measured()
    rows = []
    for va in PVK_PULSE_V:
        prev, res = None, None
        for tol in TOLS[::-1]:            # loosest first; keep the tightest agreeing pair
            sim = _simulate(md, r, x_start, va, tol)
            if sim is None:
                cur = None
            else:
                f = features(sim["train"][0], sim["train"][1], sim["single"][0], sim["single"][1])
                dxs = float(np.ptp(sim["single"][2]))
                if dxs < 0.02:
                    f["t50"] = np.nan
                cur = {**f, "err_pct": _err(sim, P, va), "tol": tol,
                       "dx_single": dxs, "x_end_train": float(sim["train"][2][-1])}
            if cur is not None and prev is not None:
                agree = (abs(cur["err_pct"] - prev["err_pct"]) <= max(0.05 * abs(prev["err_pct"]), 0.1)
                         and (not np.isfinite(cur["R"]) or abs(cur["R"] - prev["R"]) <= 0.01))
                if agree:
                    res = cur
            prev = cur
        row = {"model": r["model"], "base": md.base or md.name, "relax": bool(md.base),
               "key": r["key"], "V": va, "x_start": x_start, "v_reset_sweep": v_reset,
               "tau_r": r["params"].get("tau_r", np.nan), "ok": res is not None}
        if res is not None:
            row.update(res)
        rows.append(row)
    return rows


def main():
    P, meas = measured()
    meas.to_csv(os.path.join(RES, "pulse_measured.csv"), index=False)
    print(meas.to_string())
    paths = sorted(glob.glob(os.path.join(RES, "fits_final", "*.pkl")))
    with Pool(int(os.environ.get("MEMBENCH_PROCS", "14"))) as pool:
        rows = [x for rr in pool.imap_unordered(one, paths) for x in rr]
    df = pd.DataFrame(rows).sort_values(["model", "key", "V"])
    df.to_csv(os.path.join(RES, "pulse.csv"), index=False)
    ok = df[df["ok"]]
    s = ok.groupby(["model", "V"]).agg(n=("key", "count"), R_med=("R", "median"),
                                       t50_med=("t50", "median"),
                                       err_med=("err_pct", "median")).reset_index()
    s.to_csv(os.path.join(RES, "pulse_summary.csv"), index=False)
    print("not accepted (tolerance disagreement or failed run):", int((~df["ok"]).sum()), "of", len(df))
    print(s.to_string())


if __name__ == "__main__":
    main()
