"""
make_figs_v3.py - Figs. 2-5 of the reworked manuscript, from results_v2/.

Fig. 2  every model on one representative loop per device class (log|I|)
Fig. 3  fit error per model and class + held-out prediction across cycles
Fig. 4  Python vs ngspice: measured drive (a) and divider circuit (b)
Fig. 5  pulse SET time implied by each sweep-fitted model (a-d); volatile
        perovskite class: sweep fit, measured pulses, train/single ratio (e-g)
"""

from __future__ import annotations

import os
import pickle
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from pro_style import PALETTE, apply  # noqa: E402

apply()
HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results_v2")
OUT = os.path.join(os.path.dirname(HERE), "figures")
ORDER = ["Joglekar", "TEAM", "VTEAM", "Stanford-PKU", "Yakopcic", "DMM", "JART-VCM"]
SHORT = {"Stanford-PKU": "S-PKU", "JART-VCM": "JART"}
CLASSES = ["TiO2", "ZnO", "HfOx", "Ag/MoS2"]
LABEL = {"TiO2": r"TiO$_2$", "ZnO": "ZnO", "HfOx": r"HfO$_x$", "Ag/MoS2": r"Ag/MoS$_2$"}
COL = dict(zip(ORDER, PALETTE))
CCOL = dict(zip(CLASSES, [PALETTE[0], PALETTE[1], PALETTE[2], PALETTE[4]]))


def _save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=300)
    plt.close(fig)


def representative(ft):
    """Per class: the loop whose across-model median NRMSE is the class median."""
    rep = {}
    for c in CLASSES:
        g = ft[ft["material"] == c].groupby("key")["nrmse_pct"].median()
        if len(g):
            rep[c] = (g - g.median()).abs().idxmin()
    return rep


def fig2(ft):
    from run_v2 import all_loops
    loops = {l["key"]: l for l in all_loops()}
    rep = representative(ft)
    fig, axs = plt.subplots(len(CLASSES), len(ORDER), figsize=(7.16, 5.0),
                            sharex="row", sharey="row")
    for i, c in enumerate(CLASSES):
        key = rep.get(c)
        if key is None:
            continue
        lp = loops[key]
        floor = 1e-4 * np.max(np.abs(lp["I"]))
        y = np.abs(lp["I"]) + floor
        lo, hi = np.log10(y.min()), np.log10(y.max())
        ylim = (10 ** (lo - 0.05 * (hi - lo)), 10 ** (hi + 0.28 * (hi - lo)))
        for j, m in enumerate(ORDER):
            ax = axs[i, j]
            ax.plot(lp["V"], np.abs(lp["I"]) + floor, ".", ms=1.6, color="#222222",
                    label="measured")
            path = os.path.join(RES, "fits_final", f"{m}__{key}.pkl")
            sel = ft[(ft["model"] == m) & (ft["key"] == key)]
            if os.path.exists(path) and len(sel):
                r = pickle.load(open(path, "rb"))
                row = sel.iloc[0]
                ax.plot(lp["V"], np.abs(r["I_sim"]) + floor, "-", lw=1.1, color=COL[m])
                ax.text(0.03, 0.97, f"{row.nrmse_pct:.1f}%, {row.lrmse_dec:.2f} dec",
                        transform=ax.transAxes, fontsize=6.2, va="top", ha="left")
            ax.set_yscale("log")
            ax.set_ylim(*ylim)
            ax.grid(alpha=0.2)
            ax.tick_params(labelsize=6.5, length=2)
            ax.tick_params(which="minor", length=0)
            if i == 0:
                ax.set_title(SHORT.get(m, m), fontsize=8, color=COL[m])
            if j == 0:
                ax.set_ylabel(LABEL[c] + "\n|I| (A)", fontsize=7.5)
            if i == len(CLASSES) - 1:
                ax.set_xlabel("V (V)", fontsize=7.5)
    fig.tight_layout(h_pad=0.4, w_pad=0.2)
    _save(fig, "fig2_fits")
    return rep


def fig3(ft, tr):
    fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.5),
                            gridspec_kw={"width_ratios": [1, 1, 0.85]})
    w = 0.8 / len(CLASSES)
    for k, (col, lab, ax) in enumerate([("nrmse_pct", "NRMSE (%)", axs[0]),
                                        ("lrmse_dec", "log-current RMSE (decades)", axs[1])]):
        for ci, c in enumerate(CLASSES):
            for mi, m in enumerate(ORDER):
                v = ft[(ft["material"] == c) & (ft["model"] == m)][col].dropna()
                if not len(v):
                    continue
                x = mi - 0.4 + w * (ci + 0.5)
                q1, q2, q3 = np.percentile(v, [25, 50, 75])
                ax.plot([x, x], [q1, q3], color=CCOL[c], lw=2.2, alpha=0.55,
                        solid_capstyle="butt")
                ax.plot(x, q2, "o", ms=3, color=CCOL[c],
                        label=LABEL[c] if mi == 0 else None)
        ax.set_xticks(range(len(ORDER)))
        ax.set_xticklabels([SHORT.get(m, m) for m in ORDER], rotation=45, ha="right",
                           fontsize=7)
        ax.set_ylabel(lab, fontsize=8)
        ax.set_yscale("log")
        ax.tick_params(labelsize=7)
        ax.set_title("(a)" if k == 0 else "(b)", loc="left", fontsize=9)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=7, ncol=4, loc="upper center", bbox_to_anchor=(0.36, 1.04),
               handletextpad=0.2, columnspacing=1.0, frameon=False)
    ax = axs[2]
    if tr is not None and len(tr):
        from make_final import fit_ok
        t = fit_ok(tr, ("model", "src"))
        t = t[t["ok"] & (t["kind"] == "within-session")].copy()
        t["ratio"] = t["nrmse_pct"] / t["own_nrmse_pct"]
        for mi, m in enumerate(ORDER):
            v = t[t["model"] == m]["ratio"].dropna()
            if not len(v):
                continue
            q1, q2, q3 = np.percentile(v, [25, 50, 75])
            ax.plot([q1, q3], [mi, mi], color=COL[m], lw=2.2, alpha=0.6)
            ax.plot(q2, mi, "o", ms=3.5, color=COL[m])
        ax.axvline(1, color="#666666", lw=0.8, ls="--")
        ax.set_xscale("log")
        from matplotlib.ticker import FixedLocator, FixedFormatter, NullFormatter
        hi = max(5.0, ax.get_xlim()[1])
        ticks = [v for v in (1, 2, 3, 5, 10, 20, 50) if v <= hi]
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FixedFormatter([f"{v:g}" for v in ticks]))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_yticks(range(len(ORDER)))
        ax.set_yticklabels([SHORT.get(m, m) for m in ORDER], fontsize=7)
        ax.invert_yaxis()
        ax.set_xlabel("held-out / own-fit NRMSE", fontsize=8)
        ax.tick_params(labelsize=7)
    ax.set_title("(c)", loc="left", fontsize=9)
    fig.tight_layout(w_pad=0.6, rect=(0, 0, 1, 0.94))
    _save(fig, "fig3_benchmark")


def fig4(e1, e2, cir):
    """(a) step 5: first-pass export check, failures, rate-bounded refits."""
    fig, axs = plt.subplots(1, 2, figsize=(7.16, 2.5))
    rng = np.random.default_rng(0)
    ax = axs[0]
    FAILY = 3e3
    for mi, m in enumerate(ORDER):
        g = e1[e1["model"] == m]
        ok = g[g["status"] == "ok"]
        v = ok["nrmse_spice_vs_py_pct"].clip(lower=1e-7)
        ax.plot(mi - 0.12 + rng.uniform(-0.18, 0.18, len(v)), v, ".", ms=2.5,
                color=COL[m], alpha=0.6, zorder=2)
        nf = int((g["status"] != "ok").sum())
        if nf:
            ax.plot(mi - 0.12 + rng.uniform(-0.18, 0.18, nf), np.full(nf, FAILY), "x",
                    ms=3.5, mew=0.9, color=COL[m], zorder=3)
        if e2 is not None and len(e2):
            b = e2[(e2["model"] == m) & (e2["status"] == "ok")]
            vb = b["nrmse_spice_vs_py_pct"].clip(lower=1e-7)
            ax.plot(mi + 0.22 + rng.uniform(-0.06, 0.06, len(vb)), vb, "o", ms=3,
                    mfc="none", mew=0.8, color=COL[m], zorder=3)
    ax.axhline(1.0, color="#666666", lw=0.8, ls="--", zorder=1)
    ax.axhspan(1e3, 1e4, color="#eeeeee", zorder=0)
    ax.set_yscale("log")
    ax.set_ylim(1e-8, 1e4)
    ax.set_yticks([1e-7, 1e-5, 1e-3, 1e-1, 1e1, FAILY])
    ax.set_yticklabels([r"$10^{-7}$", r"$10^{-5}$", r"$10^{-3}$", r"$10^{-1}$", r"$10^{1}$",
                        "failed"])
    ax.yaxis.set_minor_locator(plt.NullLocator())
    ax.set_xlim(-0.6, len(ORDER) - 0.4)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([SHORT.get(m, m) for m in ORDER], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel("ngspice vs Python\nNRMSE of I (%)", fontsize=8)
    ax.set_title("(a) export check (step 5)", loc="left", fontsize=9)
    ax.tick_params(labelsize=7)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], ls="", marker=".", color="#555555", label="first fit"),
                       Line2D([], [], ls="", marker="o", mfc="none", color="#555555",
                              label="refit, rate-bounded")],
              fontsize=6.3, loc="lower left", ncol=2, handletextpad=0.1, columnspacing=0.8,
              borderpad=0.2, frameon=True, framealpha=0.9)
    ax = axs[1]
    from make_final import exportable, fit_ok
    c = fit_ok(exportable(cir))
    c = c[c["status"] == "ok"]
    w = 0.8 / len(CLASSES)
    for ci, cl in enumerate(CLASSES):
        for mi, m in enumerate(ORDER):
            v = c[(c["material"] == cl) & (c["model"] == m)]
            if not len(v):
                continue
            x = mi - 0.4 + w * (ci + 0.5)
            ax.plot(x + rng.uniform(-w / 3, w / 3, len(v)), v["A_spice"], ".", ms=2.2,
                    color=CCOL[cl], alpha=0.55, label=LABEL[cl] if mi == 0 else None)
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([SHORT.get(m, m) for m in ORDER], rotation=45, ha="right", fontsize=7)
    ax.set_ylabel(r"divider attenuation $A$", fontsize=8)
    ax.set_title("(b) same device, same circuit", loc="left", fontsize=9)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=6.5, ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.08),
              handletextpad=0.1, columnspacing=0.5, markerscale=2.5)
    fig.tight_layout(w_pad=1.0)
    _save(fig, "fig4_spice_circuit")


TFLOOR = 1e-12     # first time point of the pulse simulation (run_kinetics.TGRID)


def _vol_pick():
    """Volatile class: the +relax model with the lowest median NRMSE, and the
    loop whose median NRMSE over the +relax models is the class median."""
    ft = pd.read_csv(os.path.join(RES, "vol", "fits_table.csv"))
    ft = ft[ft["ok"].astype(bool)]
    rel = ft[ft["model"].str.endswith("+relax")]
    best = rel.groupby("model")["nrmse_pct"].median().idxmin()
    g = rel.groupby("key")["nrmse_pct"].median()
    key = (g - g.median()).abs().idxmin()
    return ft, best, key


def _vol_row(axs):
    """Bottom row of Fig. 5: the volatile perovskite class (results_v2/vol)."""
    import run_pulse_vol as rpv
    from datasets import load_perovskite_pulses
    from models_v2 import MODELS, base_name
    from run_v2 import loop_by_key
    ft, best, key = _vol_pick()
    base = base_name(best)
    lp = loop_by_key(key)
    floor = 1e-4 * np.max(np.abs(lp["I"]))
    ax = axs[0]
    ax.plot(lp["V"], np.abs(lp["I"]) + floor, ".", ms=1.4, color="#222222", label="measured")
    for m, ls in ((base, "--"), (best, "-")):
        r = pickle.load(open(os.path.join(RES, "vol", "fits_final", f"{m}__{key}.pkl"), "rb"))
        row = ft[(ft["model"] == m) & (ft["key"] == key)].iloc[0]
        lab = (SHORT.get(base, base) + (" + relaxation" if m == best else "")
               + f" ({row.nrmse_pct:.1f}%)")
        ax.plot(lp["V"], np.abs(r["I_sim"]) + floor, ls, lw=1.1, color=COL[base], label=lab)
    ax.set_yscale("log")
    ax.set_xlabel("V (V)", fontsize=7.5)
    ax.set_ylabel("|I| (A)", fontsize=7.5)
    ax.set_title(r"(e) MAPbBr$_3$: sweep fit", fontsize=8.5)
    ax.legend(fontsize=5.8, loc="upper left", handlelength=1.6)
    # (f) measured pulses at 0.8 V and the prediction of the same fit
    ax = axs[1]
    P = load_perovskite_pulses()
    va = 0.8
    pr = pd.read_csv(os.path.join(RES, "vol", "pulse.csv"))
    sel = pr[(pr["model"] == best) & (pr["key"] == key) & np.isclose(pr["V"], va)].iloc[0]
    r = pickle.load(open(os.path.join(RES, "vol", "fits_final", f"{best}__{key}.pkl"), "rb"))
    sim = rpv._simulate(MODELS[best], r, sel["x_start"], va, sel["tol"])
    for kind, cm, cs in (("single", "#b0b0b0", "-"), ("train", "#505050", "-")):
        t, i = P[va][kind]
        ax.plot(t, i * 1e3, cs, lw=0.5, color=cm,
                label="measured, " + ("5 s pulse" if kind == "single" else "20 pulses"))
    for kind, ls in (("single", "--"), ("train", "-")):
        t, i, _ = sim[kind]
        ax.plot(t, i * 1e3, ls, lw=0.8, color=COL[base],
                label="model, " + ("5 s pulse" if kind == "single" else "20 pulses"))
    ax.set_xlabel("t (s)", fontsize=7.5)
    ax.set_ylabel("I (mA)", fontsize=7.5)
    ax.set_title(f"(f) {va:g} V pulses (not fitted)", fontsize=8.5)
    ax.legend(fontsize=5.6, loc="upper left", handlelength=1.4)
    # (g) R = end of train / single pulse after the same time under bias
    ax = axs[2]
    meas = pd.read_csv(os.path.join(RES, "vol", "pulse_measured.csv"))
    ok = pr[pr["ok"].astype(bool)]
    okfit = ft[["model", "key"]]
    ok = ok.merge(okfit, on=["model", "key"])
    for vv, mk, dx in ((0.8, "o", -0.15), (1.2, "s", 0.15)):
        mr = float(meas.loc[np.isclose(meas["V"], vv), "R"].iloc[0])
        ax.axhline(mr, color="#444444", lw=0.8, ls=":" if vv == 0.8 else "--")
        ax.annotate(f"cell, {vv:g} V", (-0.45, mr), xytext=(0, 2.5),
                    textcoords="offset points", fontsize=5.6, va="bottom", ha="left",
                    color="#444444", bbox=dict(fc="white", ec="none", pad=0.4))
        for mi, m in enumerate(ORDER):
            for suffix, filled in (("", False), ("+relax", True)):
                g = ok[(ok["model"] == m + suffix) & np.isclose(ok["V"], vv)]["R"].dropna()
                if not len(g):
                    continue
                q1, md_, q3 = g.quantile([.25, .5, .75])
                x = mi + dx
                ax.plot([x, x], [q1, q3], "-", lw=0.9, color=COL[m] if filled else "#bbbbbb")
                ax.plot(x, md_, mk, ms=3.2, color=COL[m] if filled else "#bbbbbb",
                        mfc=COL[m] if filled else "white")
    ax.set_xticks(range(len(ORDER)))
    ax.set_xticklabels([SHORT.get(m, m) for m in ORDER], rotation=45, ha="right", fontsize=6.5)
    ax.set_ylabel("train / single pulse", fontsize=7.5)
    ax.set_ylim(0.5, 1.05)
    ax.set_title("(g) current kept in 0 V gaps", fontsize=8.5)
    ax.plot([], [], "o", ms=3.2, color="#666666", label="0.8 V")
    ax.plot([], [], "s", ms=3.2, color="#666666", label="1.2 V")
    ax.plot([], [], "o", ms=3.2, color="#bbbbbb", mfc="white", label="without relaxation")
    ax.legend(fontsize=5.6, loc="lower right", handlelength=1.0)
    for a in axs:
        a.tick_params(labelsize=6.5)
    return best, key


def fig5(kin):
    from make_final import fit_ok
    k = fit_ok(kin).dropna(subset=["amp_rel"]).copy()
    cls = [c for c in CLASSES if c in set(k["material"])]
    vol = os.path.exists(os.path.join(RES, "vol", "pulse.csv"))
    fig = plt.figure(figsize=(7.16, 4.9 if vol else 2.3))
    gs = fig.add_gridspec(2 if vol else 1, 12)
    axs = []
    for i in range(len(cls)):
        axs.append(fig.add_subplot(gs[0, 3 * i:3 * i + 3], sharey=axs[0] if axs else None))
    for i, (ax, c) in enumerate(zip(axs, cls)):
        for m in ORDER:
            g = k[(k["material"] == c) & (k["model"] == m)]
            if not len(g):
                continue
            med = g.groupby("amp_rel")["t_set"].median()
            y = med.replace(np.inf, np.nan)
            ax.plot(med.index, y, "-o", ms=2, lw=1.1, color=COL[m],
                    label=SHORT.get(m, m) if c == cls[0] else None)
        ax.axvline(1.0, color="#666666", lw=0.8, ls="--")
        ax.axhspan(1e-13, TFLOOR, color="#eeeeee", zorder=0)
        ax.set_yscale("log")
        ax.set_ylim(1e-13, 1e7)
        ax.set_title(f"({'abcd'[i]}) " + LABEL[c], fontsize=8.5)
        ax.set_xlabel(r"amplitude / sweep $V_{max}$" if vol else
                      r"pulse amplitude / sweep $V_{max}$", fontsize=7.5)
        ax.tick_params(labelsize=7)
        if i:
            plt.setp(ax.get_yticklabels(), visible=False)
    axs[0].set_ylabel(r"$t_{SET}$ (s)", fontsize=8)
    axs[0].text(0.22, 3e-13, r"$\leq$1 ps", fontsize=6.5, color="#555555", va="center")
    fig.legend(*axs[0].get_legend_handles_labels(), fontsize=6.8, ncol=7, loc="upper center",
               bbox_to_anchor=(0.5, 1.035 if vol else 1.07), handletextpad=0.2,
               columnspacing=0.8)
    picked = None
    if vol:
        bax = [fig.add_subplot(gs[1, 0:4]), fig.add_subplot(gs[1, 4:8]),
               fig.add_subplot(gs[1, 8:12])]
        picked = _vol_row(bax)
    fig.tight_layout(h_pad=1.0)
    _save(fig, "fig5_kinetics")
    return picked


def _read(name):
    p = os.path.join(RES, name)
    return pd.read_csv(p) if os.path.exists(p) else None


def main():
    os.makedirs(OUT, exist_ok=True)
    ft = _read("fits_table.csv")
    ft = ft[ft["ok"]]
    which = sys.argv[1:] or ["2", "3", "4", "5"]
    if "2" in which:
        print("representative loops:", fig2(ft))
    if "3" in which:
        fig3(ft, _read("transfer.csv"))
    if "4" in which:
        fig4(_read("equivalence_pass1.csv"), _read("equivalence_bounded.csv"),
             _read("circuit.csv"))
    if "5" in which:
        print("volatile row (model, loop):", fig5(_read("kinetics.csv")))


if __name__ == "__main__":
    main()
