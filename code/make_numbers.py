"""
make_numbers.py - every number quoted in the manuscript, as LaTeX macros.

Reads the result tables written by analyse_v2.py, run_equivalence.py,
run_transfer.py, run_circuit.py, run_kinetics.py and the measured loops, and
writes ../numbers.tex (\\newcommand per number) and results_v2/numbers_all.json.
No number in the text is typed by hand.

Macro names: <quantity><Model><Class>, e.g. \\nrmseDmmTio = median NRMSE (%)
of DMM on the TiO2 loops. Models: Jog Team Vteam Spku Yak Dmm Jart.
Classes: Tio Zno Hfo Agm. The volatile perovskite class (results_v2/vol) has
its own macros, prefixed pvk.
"""

from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results_v2")
OUT_TEX = os.path.join(os.path.dirname(HERE), "numbers.tex")

MCODE = {"Joglekar": "Jog", "TEAM": "Team", "VTEAM": "Vteam", "Stanford-PKU": "Spku",
         "Yakopcic": "Yak", "DMM": "Dmm", "JART-VCM": "Jart"}
CCODE = {"TiO2": "Tio", "ZnO": "Zno", "HfOx": "Hfo", "Ag/MoS2": "Agm"}
MNAME = {"Joglekar": "Joglekar", "TEAM": "TEAM", "VTEAM": "VTEAM",
         "Stanford-PKU": "S-PKU", "Yakopcic": "Yakopcic", "DMM": "DMM",
         "JART-VCM": "JART"}
ORDER = list(MCODE)
CLASSES = list(CCODE)

N = {}      # macro name -> formatted string
RAW = {}    # macro name -> raw value


def put(name, value, fmt="{:.1f}"):
    RAW[name] = value if not isinstance(value, (np.floating, np.integer)) else value.item()
    if isinstance(value, str):
        N[name] = value
    elif value is None or (isinstance(value, float) and not np.isfinite(value)):
        N[name] = "n/a"
    else:
        N[name] = fmt.format(value)


def sci(x, digits=1):
    """x as LaTeX a\\times10^{b} (math mode content)."""
    if not np.isfinite(x) or x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10 ** e
    if round(m, digits) >= 10:
        m, e = m / 10, e + 1
    return f"{m:.{digits}f}\\times10^{{{e}}}"


def read(name):
    p = os.path.join(RES, name)
    return pd.read_csv(p) if os.path.exists(p) else None


# ---------------------------------------------------------------------------
def data_numbers():
    from run_v2 import all_loops
    import datasets as D
    loops = all_loops()
    by = {c: [l for l in loops if l["material"] == c] for c in CLASSES}
    put("nLoops", len(loops), "{:d}")
    put("nFitsPlanned", len(loops) * len(ORDER), "{:d}")
    for c, ls in by.items():
        cc = CCODE[c]
        put(f"nLoops{cc}", len(ls), "{:d}")
        put(f"nDev{cc}", len({l["device"] for l in ls}), "{:d}")
        vm = [float(np.max(np.abs(l["V"]))) for l in ls]
        put(f"vmaxLo{cc}", min(vm), "{:.1f}")
        put(f"vmaxHi{cc}", max(vm), "{:.1f}")
        ns = [len(l["V"]) for l in ls]
        put(f"nSampLo{cc}", min(ns), "{:d}")
        put(f"nSampHi{cc}", max(ns), "{:d}")
        # memory retained at low read bias: |log10 I| difference between the
        # outgoing and returning branch for 0.05 <= |V|/Vmax <= 0.25
        mem = []
        for l in ls:
            V, I = l["V"], l["I"]
            vmx = np.max(np.abs(V))
            best = []
            for s in (1, -1):
                idx = np.where(s * V > 0)[0]
                if len(idx) < 6:
                    continue
                k = idx[np.argmax(s * V[idx])]
                a = [i for i in idx if i < k and 0.05 * vmx <= s * V[i] <= 0.25 * vmx]
                b = [i for i in idx if i > k and 0.05 * vmx <= s * V[i] <= 0.25 * vmx]
                if len(a) >= 2 and len(b) >= 2:
                    best.append(abs(np.log10(np.median(np.abs(I[b])) + 1e-15)
                                    - np.log10(np.median(np.abs(I[a])) + 1e-15)))
            if best:
                mem.append(max(best))
        put(f"memDec{cc}", float(np.median(mem)), "{:.1f}")
    t = by["TiO2"]
    pk = {a: float(np.median([np.max(np.abs(l["I"])) for l in t if l["acq"] == a]))
          for a in ("A1", "A2")}
    put("tioPeakAone", pk["A1"] * 1e6, "{:.2f}")
    put("tioPeakAtwo", pk["A2"] * 1e6, "{:.2f}")
    put("tioPeakRatio", pk["A1"] / pk["A2"], "{:.1f}")
    put("nCycAone", sum(l["acq"] == "A1" for l in t), "{:d}")
    put("nCycAtwo", sum(l["acq"] == "A2" for l in t), "{:d}")
    put("hfoxDtMs", D.HFOX_DT * 1e3, "{:.0f}")
    put("nAgmSheets", len(D.load_agmos2()), "{:d}")
    # compliance-masked fraction per class
    import fit_v2
    for c, ls in by.items():
        fr = [1 - fit_v2.exp_from_loop(l).mask.mean() for l in ls]
        put(f"ccPct{CCODE[c]}", 100 * float(np.median(fr)), "{:.0f}")


def fit_numbers():
    ft = read("fits_table.csv")
    if ft is None:
        return
    ok = ft[ft["ok"]]
    put("nFits", len(ft), "{:d}")
    put("nFitsOk", len(ok), "{:d}")
    put("nFitsFail", int((~ft["ok"]).sum()), "{:d}")
    put("nSimNotOk", int((~ok["sim_ok"].astype(bool)).sum()), "{:d}")
    if "tol_eval" in ok:
        put("nTolLoose", int((ok["tol_eval"] > 1e-6).sum()), "{:d}")
        put("nUnstable", int((~ft["ok"]).sum()), "{:d}")
    for m in ORDER:
        g = ok[ok["model"] == m]
        if not len(g):
            continue
        mc = MCODE[m]
        put(f"k{mc}", int(g["k"].iloc[0]) - 1, "{:d}")       # physical params (k minus x0)
        put(f"fitS{mc}", float(g["wall_s"].median()), "{:.1f}" if g["wall_s"].median() < 10 else "{:.0f}")
        put(f"fitSmax{mc}", float(g["wall_s"].max()), "{:.0f}")
        for c in CLASSES:
            h = g[g["material"] == c]
            if not len(h):
                continue
            cc = CCODE[c]
            put(f"nrmse{mc}{cc}", float(h["nrmse_pct"].median()))
            put(f"lrmse{mc}{cc}", float(h["lrmse_dec"].median()), "{:.2f}")
            put(f"rsq{mc}{cc}", float(h["r2"].median()), "{:.2f}")
    # best model per class (lowest median objective) and paired wins
    for c in CLASSES:
        h = ok[ok["material"] == c]
        if not len(h):
            continue
        cc = CCODE[c]
        med = h.groupby("model")["objective"].median().sort_values()
        b = med.index[0]
        put(f"best{cc}", MNAME[b], "{}")
        put(f"bestNrmse{cc}", float(h[h["model"] == b]["nrmse_pct"].median()))
        put(f"bestLrmse{cc}", float(h[h["model"] == b]["lrmse_dec"].median()), "{:.2f}")
        put(f"second{cc}", MNAME[med.index[1]], "{}")
        best = h.loc[h.groupby("key")["objective"].idxmin()]
        w = best["model"].value_counts()
        put(f"winsBest{cc}", int(w.get(w.index[0], 0)), "{:d}")
        put(f"winsBestName{cc}", MNAME[w.index[0]], "{}")
        for pos, m in enumerate(med.index, start=1):
            put(f"rank{MCODE[m]}{cc}", pos, "{:d}")
        nr = h.groupby("model")["nrmse_pct"].median()
        put(f"nrmseSpreadLo{cc}", float(nr.min()))
        put(f"nrmseSpreadHi{cc}", float(nr.max()))
    rj = [RAW[f"rankJart{CCODE[c]}"] for c in CLASSES if f"rankJart{CCODE[c]}" in RAW]
    if rj:
        put("rankJartBest", min(rj), "{:d}")
        put("rankJartWorst", max(rj), "{:d}")
    # oldest three models: share of loops where they are worse than every
    # newer model (2012+)
    old, new = ["Joglekar", "TEAM", "VTEAM"], ["Stanford-PKU", "Yakopcic", "DMM", "JART-VCM"]
    piv = ok.pivot_table(index="key", columns="model", values="objective")
    have_old = [m for m in old if m in piv]
    have_new = [m for m in new if m in piv]
    if have_old and have_new:
        frac = float((piv[have_new].min(axis=1) < piv[have_old].min(axis=1)).mean())
        put("pctNewBeatsOld", 100 * frac, "{:.0f}")
    # representative loops (also used for Fig. 2)
    rep = {}
    for c in CLASSES:
        g = ok[ok["material"] == c].groupby("key")["nrmse_pct"].median()
        if len(g):
            rep[c] = (g - g.median()).abs().idxmin()
    RAW["representative_loops"] = rep
    # optimizer-limit check (re-fit with 4x the search budget)
    e4 = read("effort4_table.csv")
    prim = read("fits_table_primary.csv")
    if e4 is not None and len(e4) and prim is not None:
        prim = prim[prim["ok"]]
        mrg = e4[e4["ok"]].merge(prim[["model", "key", "objective", "nrmse_pct"]],
                                 on=["model", "key"], suffixes=("_e4", ""))
        gain = 100 * (1 - mrg["objective_e4"] / mrg["objective"])
        put("effortN", len(mrg), "{:d}")
        put("effortGainMed", float(gain.median()), "{:.1f}")
        put("effortGainMax", float(gain.max()), "{:.0f}")
        put("effortNrmseChangeMed", float((mrg["nrmse_pct_e4"] - mrg["nrmse_pct"]).abs().median()), "{:.2f}")
        imp = mrg[gain > 5]
        put("effortNbetter", len(imp), "{:d}")
        put("effortBetterModels", ", ".join(f"{MNAME[m]} {k}" for m, k in
                                            imp["model"].value_counts().items()) or "none", "{}")
        drop = imp["nrmse_pct"] - imp["nrmse_pct_e4"]
        if len(imp):
            put("effortNrmseDropMax", float(drop.max()), "{:.1f}")
        for m in ORDER:
            g = mrg[mrg["model"] == m]
            if len(g):
                put(f"effortNrmse{MCODE[m]}", float(g["nrmse_pct_e4"].median()))
                put(f"effortNrmsePrim{MCODE[m]}", float(g["nrmse_pct"].median()))
        rank_same = []
        for k, g in mrg.groupby("key"):
            if len(g) == len(ORDER):
                rank_same.append(g.sort_values("objective")["model"].iloc[0]
                                 == g.sort_values("objective_e4")["model"].iloc[0])
        if rank_same:
            put("effortBestSamePct", 100 * float(np.mean(rank_same)), "{:.0f}")
    # work budget calibration
    wc = read("work_calibration.csv")
    if wc is not None:
        okc = wc[wc["ok"]]
        put("workNeedMax", sci(float(okc["work_per_sample"].max())), "{}")
        put("workNeedMin", sci(float(okc["work_per_sample"].min())), "{}")
        put("oldJartMaxH", float(wc["fit_wall_s"].max()) / 3600, "{:.0f}")
    import codegen
    put("workBudget", sci(codegen.WORK_PER_SAMPLE, 0), "{}")


def equivalence_numbers():
    ch = read("final_choice.csv")
    eq = read("equivalence.csv")
    if ch is None or eq is None:
        return
    n = len(ch)
    put("eqN", n, "{:d}")
    c1 = ch["pass1_class"].value_counts()
    for cls, name in [("match", "Match"), ("close", "Close"), ("mismatch", "Mismatch"),
                      ("failure", "Failure")]:
        put(f"eqPassOne{name}", int(c1.get(cls, 0)), "{:d}")
        put(f"eqPassOne{name}Pct", 100 * c1.get(cls, 0) / n, "{:.0f}")
    nref = int((~ch["pass1_class"].isin(["match", "close"])).sum())
    put("eqRefit", nref, "{:d}")
    put("eqRefitPct", 100 * nref / n, "{:.0f}")
    put("eqFixed", int((ch["source"] == "bounded").sum()), "{:d}")
    put("eqStillFail", int((ch["source"] == "primary_export_fails").sum()), "{:d}")
    bad = ch[~ch["pass1_class"].isin(["match", "close"])]
    good = ch[ch["pass1_class"].isin(["match", "close"])]
    if len(bad):
        put("eqBadRateMed", sci(float(bad["pass1_rate"].median()), 0), "{}")
        put("eqBadStiffPct", 100 * float((bad["pass1_rate"] > 1e10).mean()), "{:.0f}")
    if len(good):
        put("eqGoodStiffPct", 100 * float((good["pass1_rate"] > 1e10).mean()), "{:.0f}")
    still = ch[ch["source"] == "primary_export_fails"]
    put("eqStillFailModels", ", ".join(f"{MNAME[m]} {k}" for m, k in
                                        still["model"].value_counts().items()) or "none", "{}")
    put("eqStillFailAgm", int((still["material"] == "Ag/MoS2").sum()), "{:d}")
    put("eqStillFailJog", int((still["model"] == "Joglekar").sum()), "{:d}")
    dg = read("still_fail_diag.csv")
    if dg is not None:
        put("eqStillBound", int((dg["kind"] == "bound").sum()), "{:d}")
        put("eqStillSpiceFail", int((dg["kind"] == "spicefail").sum()), "{:d}")
        put("eqStillSpiceFailJart", int(((dg["kind"] == "spicefail")
                                         & (dg["model"] == "JART-VCM")).sum()), "{:d}")
    # fit cost of the replacement
    prim, fin = read("fits_table_primary.csv"), read("fits_table.csv")
    rep = ch[ch["source"] == "bounded"]
    if prim is not None and fin is not None and len(rep):
        prim = prim[prim["ok"].astype(bool)]
        fin = fin[fin["ok"].astype(bool)]
        put("eqRefitPrimUnstable", int(len(rep) - len(rep.merge(prim[["model", "key"]]))), "{:d}")
        a = rep.merge(prim[["model", "key", "nrmse_pct"]], on=["model", "key"])
        a = a.merge(fin[["model", "key", "nrmse_pct"]], on=["model", "key"],
                    suffixes=("_p", "_f"))
        d = a["nrmse_pct_f"] - a["nrmse_pct_p"]
        put("eqRefitDnrmseMed", float(d.median()), "{:+.1f}")
        put("eqRefitDnrmseMax", float(d.max()), "{:+.1f}")
        put("eqRefitBetter", int((d < 0).sum()), "{:d}")
    ok = eq[eq["status"] == "ok"]
    passed = ok[ok["nrmse_spice_vs_py_pct"] < 1.0]
    put("eqFinalPass", len(passed), "{:d}")
    put("eqFinalMatch", int((passed["nrmse_spice_vs_py_pct"] < 0.01).sum()), "{:d}")
    put("eqMed", sci(float(passed["nrmse_spice_vs_py_pct"].median())), "{}")
    put("eqMax", float(passed["nrmse_spice_vs_py_pct"].max()), "{:.2f}")
    lev = passed["level"].value_counts()
    put("eqLevelZero", int(lev.get("L0", 0)), "{:d}")


def circuit_numbers():
    c = read("circuit.csv")
    if c is None:
        return
    from make_final import exportable, fit_ok
    put("cirNall", len(c), "{:d}")
    c = fit_ok(exportable(c))      # exports that passed step 5, converged fits
    ok = c[c["status"] == "ok"]
    put("cirN", len(c), "{:d}")
    put("cirFail", int((c["status"] != "ok").sum()), "{:d}")
    gap = 100 * (ok["A_spice"] - ok["A_py"]).abs() / ok["A_py"]
    put("cirGapMax", float(gap.max()), "{:.3f}")
    put("cirGapMed", sci(float(gap.median())), "{}")
    put("cirNrmseMax", float(ok["nrmse_spice_vs_py_pct"].max()), "{:.3f}")
    g = ok.groupby("key")["A_spice"]
    spread = (g.max() - g.min()) / g.mean() * 100
    put("cirSpreadMed", float(spread.median()), "{:.0f}")
    put("cirSpreadQone", float(spread.quantile(.25)), "{:.0f}")
    put("cirSpreadQthree", float(spread.quantile(.75)), "{:.0f}")
    gr = ok.groupby("key")["A_spice"]
    ratio = gr.max() / gr.min()
    put("cirRatioMed", float(ratio.median()), "{:.1f}")
    for cl in CLASSES:
        s = spread[[k for k in spread.index if ok[ok["key"] == k]["material"].iloc[0] == cl]]
        if len(s):
            put(f"cirSpread{CCODE[cl]}", float(s.median()), "{:.0f}")
    # does the device switch in the divider, or act as a fixed resistor?
    sw = ok["dx_spice"] >= 0.05
    put("cirPctSwitch", 100 * float(sw.mean()), "{:.0f}")
    ps = {}
    for m in ORDER:
        g = ok[ok["model"] == m]
        if len(g):
            ps[m] = 100 * float((g["dx_spice"] >= 0.05).mean())
            put(f"cirPctSwitch{MCODE[m]}", ps[m], "{:.0f}")
    if ps:
        lo, hi = min(ps, key=ps.get), max(ps, key=ps.get)
        put("cirPctSwitchLo", ps[lo], "{:.0f}")
        put("cirPctSwitchLoName", MNAME[lo], "{}")
        put("cirPctSwitchHi", ps[hi], "{:.0f}")
        put("cirPctSwitchHiName", MNAME[hi], "{}")


def transfer_numbers():
    tr = read("transfer.csv")
    if tr is None:
        return
    from make_final import fit_ok
    tr = fit_ok(tr, ("model", "src"))   # source fit must be converged
    put("trN", len(tr), "{:d}")
    put("trFail", int((~tr["ok"].astype(bool)).sum()), "{:d}")
    ok = tr[tr["ok"].astype(bool)].copy()
    ok["ratio"] = ok["nrmse_pct"] / ok["own_nrmse_pct"]
    w = ok[ok["kind"] == "within-session"]
    x = ok[ok["kind"] == "cross-session"]
    put("trNwithin", len(w), "{:d}")
    put("trNcross", len(x), "{:d}")
    put("trRatioMedWithin", float(w["ratio"].median()), "{:.1f}")
    for m in ORDER:
        g = w[w["model"] == m]
        if len(g):
            mc = MCODE[m]
            put(f"trRatio{mc}", float(g["ratio"].median()), "{:.1f}")
            put(f"trHeld{mc}", float(g["nrmse_pct"].median()))
        gx = x[x["model"] == m]
        if len(gx):
            put(f"trCross{MCODE[m]}", float(gx["nrmse_pct"].median()))
    if len(x):
        put("trCrossMed", float(x["nrmse_pct"].median()))
        put("trCrossRatio", float(x["ratio"].median()), "{:.1f}")
    # best held-out model per class (within-session)
    for c in CLASSES:
        g = w[w["material"] == c]
        if len(g):
            med = g.groupby("model")["nrmse_pct"].median().sort_values()
            put(f"trBest{CCODE[c]}", MNAME[med.index[0]], "{}")
            put(f"trBestNrmse{CCODE[c]}", float(med.iloc[0]))


def kinetics_numbers():
    k = read("kinetics.csv")
    if k is None:
        return
    from make_final import fit_ok
    k = fit_ok(k)
    kk = k.dropna(subset=["amp_rel"])
    put("kinNunres", int((k["note"] == "unresolved").sum()), "{:d}")
    put("kinNpulse", len(kk), "{:d}")
    put("kinNoExc", int(k["amp_rel"].isna().sum()), "{:d}")
    ne = k[k["amp_rel"].isna()].drop_duplicates(["model", "key"])
    for c in CLASSES:
        put(f"kinNoExc{CCODE[c]}", int((ne["material"] == c).sum()), "{:d}")
    ft = read("fits_table.csv")
    if ft is not None and len(ne):
        mm = ne.merge(ft[["model", "key", "nrmse_pct"]], on=["model", "key"])
        z = mm[mm["material"] == "ZnO"]
        if len(z):
            put("kinNoExcNrmseZno", float(z["nrmse_pct"].median()))
    put("kinTfloorN", int((k["t_set"] <= 1.0001e-12).sum()), "{:d}")
    at1 = kk[np.isclose(kk["amp_rel"], 1.0)]
    for c in CLASSES:
        g = at1[(at1["material"] == c)]
        if not len(g):
            continue
        med = g.groupby("model")["t_set"].median()
        fin = med[np.isfinite(med) & (med > 0)]
        if len(fin) >= 2:
            put(f"kinSpreadDec{CCODE[c]}", float(np.log10(fin.max() / fin.min())), "{:.0f}")
        # fraction of fits that switch below the sweep amplitude (a <= 0.6)
    lo = kk[kk["amp_rel"] <= 0.61]
    sw = lo.groupby(["model", "key"])["t_set"].apply(lambda s: np.isfinite(s).any())
    put("kinPctSwitchLow", 100 * float(sw.mean()), "{:.0f}")
    s = read("kinetics_summary.csv")
    if s is not None:
        d = s["decades_per_V_near_Vmax"].dropna()
        if len(d):
            put("kinSlopeLo", float(d.min()), "{:.1f}")
            put("kinSlopeHi", float(d.max()), "{:.0f}")
            put("kinSlopeMed", float(d.median()), "{:.1f}")


def vol_numbers():
    """Volatile class (results_v2/vol): fits with and without the relaxation
    term, step 5, and the prediction of measured pulse responses."""
    V = os.path.join(RES, "vol")
    if not os.path.exists(os.path.join(V, "pulse.csv")):
        return
    from models_v2 import base_name
    from run_v2 import volatile_loops
    loops = volatile_loops()
    put("pvkNloops", len(loops), "{:d}")
    put("pvkNcyc", sum(l["acq"] == "Fig2a" for l in loops), "{:d}")
    put("pvkNdev", len({l["device"] for l in loops if l["acq"] == "Fig2c"}), "{:d}")
    put("pvkNmissing", int(sum(l["n_missing"] for l in loops)), "{:d}")
    ft = pd.read_csv(os.path.join(V, "fits_table.csv"))
    ft["ok"] = ft["ok"].astype(bool)
    put("pvkNfits", len(ft), "{:d}")
    put("pvkNfailed", int((~ft["ok"]).sum()), "{:d}")
    ok = ft[ft["ok"]].copy()
    ok["rel"] = ok["model"].str.endswith("+relax")
    ok["base"] = ok["model"].map(base_name)
    b, r = ok[~ok["rel"]], ok[ok["rel"]]
    mb = b.groupby("base")["nrmse_pct"].median()
    mr = r.groupby("base")["nrmse_pct"].median()
    put("pvkNrmseBaseLo", float(mb.min()))
    put("pvkNrmseBaseHi", float(mb.max()))
    put("pvkNrmseRelLo", float(mr.min()))
    put("pvkNrmseRelHi", float(mr.max()))
    for m in ORDER:
        if m in mb:
            put(f"pvkNrmse{MCODE[m]}", float(mb[m]))
        if m in mr:
            put(f"pvkNrmse{MCODE[m]}Rel", float(mr[m]))
    put("pvkNmodelsImproved", int((mr.reindex(mb.index) < mb).sum()), "{:d}")
    pair = b.merge(r, on=["base", "key"], suffixes=("_b", "_r"))
    put("pvkPctImproved", 100 * float((pair["nrmse_pct_r"] < pair["nrmse_pct_b"]).mean()), "{:.0f}")
    put("pvkBestRel", MNAME[mr.idxmin()])
    put("pvkBestBase", MNAME[mb.idxmin()])
    lb = b.groupby("base")["lrmse_dec"].median()
    lr = r.groupby("base")["lrmse_dec"].median()
    put("pvkLrmseBaseMed", float(lb.median()), "{:.2f}")
    put("pvkLrmseRelMed", float(lr.median()), "{:.2f}")
    # step 5
    ch = pd.read_csv(os.path.join(V, "final_choice.csv"))
    ch["rel"] = ch["model"].str.endswith("+relax")
    put("pvkEqN", len(ch), "{:d}")
    put("pvkEqPass", int((ch["source"] != "primary_export_fails").sum()), "{:d}")
    cr = ch[ch["rel"]]
    put("pvkEqNrel", len(cr), "{:d}")
    put("pvkEqPassRel", int((cr["source"] != "primary_export_fails").sum()), "{:d}")
    put("pvkEqRefit", int((ch["source"] != "primary").sum()), "{:d}")
    put("pvkEqFixed", int((ch["source"] == "bounded").sum()), "{:d}")
    eq = pd.read_csv(os.path.join(V, "equivalence.csv"))
    passed = eq.merge(ch[ch["source"] != "primary_export_fails"][["model", "key"]],
                      on=["model", "key"])
    put("pvkEqMax", float(passed["nrmse_spice_vs_py_pct"].max()), "{:.2f}")
    # pulses (only fits with a converged sweep solution and an accepted prediction)
    meas = pd.read_csv(os.path.join(V, "pulse_measured.csv"))
    for vv, tag in ((0.8, "Lo"), (1.2, "Hi")):
        mrow = meas[np.isclose(meas["V"], vv)].iloc[0]
        put(f"pvkRmeas{tag}", float(mrow["R"]), "{:.2f}")
        put(f"pvkTfiftyMeas{tag}", float(mrow["t50"]), "{:.1f}")
    pr = pd.read_csv(os.path.join(V, "pulse.csv"))
    pr = pr.merge(ok[["model", "key"]], on=["model", "key"])
    put("pvkPulseRejected", int((~pr["ok"].astype(bool)).sum()), "{:d}")
    put("pvkPulseN", len(pr), "{:d}")
    pr = pr[pr["ok"].astype(bool)]
    pr["rel"] = pr["model"].str.endswith("+relax")
    for vv, tag in ((0.8, "Lo"), (1.2, "Hi")):
        g = pr[np.isclose(pr["V"], vv)]
        gb, gr = g[~g["rel"]], g[g["rel"]]
        put(f"pvkRbaseMax{tag}", float(gb["R"].max()), "{:.2f}")
        put(f"pvkRbaseMin{tag}", float(gb["R"].min()), "{:.2f}")
        put(f"pvkRrel{tag}", float(gr["R"].median()), "{:.2f}")
        put(f"pvkRrelQone{tag}", float(gr["R"].quantile(.25)), "{:.2f}")
        put(f"pvkRrelQthree{tag}", float(gr["R"].quantile(.75)), "{:.2f}")
        put(f"pvkTfiftyRel{tag}", float(gr["t50"].median()), "{:.2f}")
        put(f"pvkTfiftyBase{tag}", float(gb["t50"].median()), "{:.2f}")
        put(f"pvkErrRel{tag}", float(gr["err_pct"].median()), "{:.0f}")
        put(f"pvkErrBase{tag}", float(gb["err_pct"].median()), "{:.0f}")
        put(f"pvkPctBaseRone{tag}", 100 * float((gb["R"] - 1).abs().le(0.01).mean()), "{:.0f}")
    # the three +relax models that fit best (lowest median NRMSE): their pulse predictions
    top = list(mr.sort_values().index[:3])
    put("pvkTopNames", ", ".join(MNAME[m] for m in top[:-1]) + " and " + MNAME[top[-1]])
    tp = pr[pr["rel"] & pr["model"].map(base_name).isin(top)]
    for vv, tag in ((0.8, "Lo"), (1.2, "Hi")):
        g = tp[np.isclose(tp["V"], vv)].groupby("model")
        put(f"pvkRtopMin{tag}", float(g["R"].median().min()), "{:.2f}")
        put(f"pvkRtopMax{tag}", float(g["R"].median().max()), "{:.2f}")
        put(f"pvkTfiftyTopMin{tag}", float(g["t50"].median().min()), "{:.1f}")
        put(f"pvkTfiftyTopMax{tag}", float(g["t50"].median().max()), "{:.1f}")
    # where the fitted models RESET on the sweep (measured voltage)
    vr = pr.drop_duplicates(["model", "key"])
    for m, tag in (("DMM", "Dmm"), ("DMM+relax", "DmmRel")):
        v = vr[vr["model"] == m]["v_reset_sweep"].dropna()
        put(f"pvkVreset{tag}", float(v.median()), "{:.2f}")
        put(f"pvkVresetN{tag}", len(v), "{:d}")
        put(f"pvkVresetNeg{tag}", int((v < 0).sum()), "{:d}")
    tau = pr[pr["rel"]].drop_duplicates(["model", "key"])["tau_r"]
    put("pvkTauMed", float(tau.median()), "{:.2f}")
    put("pvkTauQone", float(tau.quantile(.25)), "{:.2f}")
    put("pvkTauQthree", float(tau.quantile(.75)), "{:.2f}")


def main():
    data_numbers()
    fit_numbers()
    equivalence_numbers()
    circuit_numbers()
    transfer_numbers()
    kinetics_numbers()
    vol_numbers()
    lines = ["% generated by code/make_numbers.py - do not edit"]
    for k in sorted(N):
        if not k.isalpha():
            raise ValueError(f"macro name {k!r} must be letters only")
        lines.append(f"\\newcommand{{\\{k}}}{{{N[k]}}}")
    open(OUT_TEX, "w").write("\n".join(lines) + "\n")
    json.dump(RAW, open(os.path.join(RES, "numbers_all.json"), "w"), indent=1, default=str)
    print(f"{len(N)} macros -> {OUT_TEX}")


if __name__ == "__main__":
    main()
