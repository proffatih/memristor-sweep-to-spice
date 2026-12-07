"""
run_v2.py - full v2 benchmark: 7 models x every loop of every device class.

Each (model, loop) fit is written to results_v2/fits/<model>__<loop>.pkl as
soon as it finishes, so the run can be interrupted and resumed.

    python3 run_v2.py [--procs 14] [--only MODEL] [--class TiO2]
    python3 run_v2.py --set volatile --out results_v2/vol/fits   # perovskite class

Optimizer-limit check (is a poor fit the model or the search?):
    python3 run_v2.py --cls TiO2 --effort 4 --out results_v2/fits_effort4
re-fits with four times the evaluation budget (4x Sobol starts, 2x polished
starts, 2x evaluations per polish); the scrambled Sobol sequence has a fixed
seed, so the larger screen contains the default one.
"""

from __future__ import annotations

import argparse
import os
import pickle
import time
import traceback
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "results_v2", "fits")


def _keyed(loops):
    for lp in loops:
        lp["key"] = f"{lp['device']}_c{lp['cycle']:02d}".replace("/", "-").replace(",", "p")
    return loops


def all_loops():
    """The four non-volatile classes of the main benchmark."""
    from datasets import load_tio2, load_zno, load_hfox, load_agmos2_qc
    return _keyed(load_tio2() + load_zno() + load_hfox() + load_agmos2_qc())


def volatile_loops():
    """The volatile class (halide perovskite), treated separately."""
    from datasets import load_perovskite
    return _keyed(load_perovskite())


def loop_by_key(key):
    loops = volatile_loops() if key.startswith("PVK-") else all_loops()
    return [l for l in loops if l["key"] == key][0]


SETTINGS = {
    # model: (n_sobol, n_polish, max_nfev)
    "default": (64, 3, 80),
    "JART-VCM": (48, 2, 50),
}


def job(args):
    model, key, effort, max_rate = args
    path = os.path.join(OUT, f"{model}__{key}.pkl")
    if os.path.exists(path):
        return model, key, "cached"
    import codegen
    import fit_v2
    from models_v2 import MODELS
    lp = loop_by_key(key)
    e = fit_v2.exp_from_loop(lp)
    ns, npol, nf = SETTINGS.get(MODELS[model].base or model, SETTINGS["default"])
    if effort != 1:
        ns, npol, nf = int(ns * effort), int(npol * effort / 2), int(nf * effort / 2)
    t0 = time.time()
    try:
        f = fit_v2.fit(MODELS[model], [e], n_sobol=ns, n_polish=npol, max_nfev=nf,
                       max_rate=max_rate)
        rec = {"model": model, "key": key, "device": lp["device"],
               "material": lp["material"], "cycle": lp["cycle"],
               "params": f.params, "x0": f.x0, "pol": f.pol, "cost": f.cost,
               "metrics": f.metrics[0], "I_sim": f.I_sim[0], "k": f.n_params,
               "wall_s": f.wall_s, "nfev": f.nfev, "icc": e.icc,
               "n": len(e.V), "ok": True,
               "work_per_sample_budget": codegen.WORK_PER_SAMPLE,
               "settings": (ns, npol, nf), "max_rate": max_rate}
    except Exception:
        rec = {"model": model, "key": key, "ok": False,
               "err": traceback.format_exc(), "wall_s": time.time() - t0}
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(rec, fh)
    os.replace(tmp, path)
    return model, key, f"{rec.get('wall_s', 0):.0f}s"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=14)
    ap.add_argument("--only", default=None)
    ap.add_argument("--cls", default=None)
    ap.add_argument("--keys", default=None, help="comma-separated loop keys")
    ap.add_argument("--out", default=None, help="output folder for fit records")
    ap.add_argument("--effort", type=float, default=1.0,
                    help="multiply the search budget (optimizer-limit check)")
    ap.add_argument("--pairs", default=None,
                    help="CSV with columns model,key: fit exactly these pairs")
    ap.add_argument("--max-rate", type=float, default=None,
                    help="refit with a stiffness bound (1/s), see fit_v2.rate_scale")
    ap.add_argument("--set", default="main", choices=("main", "volatile"),
                    help="volatile: the perovskite loops, seven models and their "
                         "+relax variants")
    a = ap.parse_args()
    global OUT
    if a.out:
        OUT = os.path.abspath(a.out)
    os.makedirs(OUT, exist_ok=True)
    from models_v2 import ORDER, VOL_ORDER
    loops = volatile_loops() if a.set == "volatile" else all_loops()
    if a.cls:
        loops = [l for l in loops if l["material"] == a.cls]
    if a.keys:
        ks = set(a.keys.split(","))
        loops = [l for l in loops if l["key"] in ks]
    models = a.only.split(",") if a.only else (
        ORDER + VOL_ORDER if a.set == "volatile" else ORDER)
    # slowest model first so the pool stays busy
    jobs = [(m, l["key"], a.effort, a.max_rate)
            for m in sorted(models, key=lambda m: not m.startswith("JART-VCM"))
            for l in loops]
    if a.pairs:
        import csv
        want = {(r["model"], r["key"]) for r in csv.DictReader(open(a.pairs))}
        jobs = [j for j in jobs if (j[0], j[1]) in want]
    print(f"{len(jobs)} fits", flush=True)
    t0 = time.time()
    with Pool(a.procs, maxtasksperchild=40) as pool:
        for i, (m, k, s) in enumerate(pool.imap_unordered(job, jobs), 1):
            print(f"[{i}/{len(jobs)} {time.time() - t0:7.0f}s] {m:13s} {k:28s} {s}",
                  flush=True)


if __name__ == "__main__":
    main()
