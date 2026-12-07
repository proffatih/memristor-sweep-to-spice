"""
fit_v2.py - identical fitting recipe for every model (v2).

Changes with respect to v1, each motivated by a reviewer comment:
  * real instrument time axis (v1 used a synthetic 1 s axis)            [R2, Fig.4]
  * log-scaled parameters for quantities spanning decades                [Fig.4]
  * objective = linear error (normalised by the current span) + log-
    current error (normalised by the decades spanned), so the low-current
    branch is fitted as well as the high-current branch                  [R1-3, R2]
  * free initial state x0; both device polarities tried                  [Fig.4]
  * compliance-limited samples excluded from the objective, and the
    simulated SMU limits the device current during fitting                [data]
  * Sobol multi-start screening + polishing of the best starts           [R2]
  * any number of experiments (waveforms) can be fitted jointly          [R1]

Metrics reported per fit (on non-compliance samples):
  NRMSE  = RMSE / (max I - min I)                         [%]
  LRMSE  = RMS of log10|I| error above the noise floor   [decades]
  R2     = linear coefficient of determination
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import qmc

import codegen
from models_v2 import MODELS, ModelDef

FLOOR_REL = 1e-4      # noise floor for the log term, relative to max|I|
CC_FRAC = 0.98        # |I| >= CC_FRAC * Icc  ->  compliance-limited sample


# ---------------------------------------------------------------------------
# parameter transforms
# ---------------------------------------------------------------------------

def _fwd(q, v):
    if q.scale == "log":
        return np.log10(v)
    if q.scale == "neglog":
        return np.log10(-v)
    return v


def _inv(q, u):
    if q.scale == "log":
        return 10.0 ** u
    if q.scale == "neglog":
        return -(10.0 ** u)
    return u


def bounds_u(md: ModelDef):
    lo, hi = [], []
    for q in md.params:
        a, b = _fwd(q, q.lo), _fwd(q, q.hi)
        lo.append(min(a, b))
        hi.append(max(a, b))
    return np.array(lo + [0.0]), np.array(hi + [1.0])     # + x0


def u_to_params(md, u):
    return {q.name: float(_inv(q, ui)) for q, ui in zip(md.params, u[:-1])}, float(u[-1])


def params_to_u(md, params, x0):
    return np.array([_fwd(q, params[q.name]) for q in md.params] + [x0])


def valid(md, params):
    n = md.base or md.name
    if n == "JART-VCM":
        return params["ldet"] < params["lcell"] and params["Ndiscmin"] < params["Ndiscmax"]
    if n == "Stanford-PKU":
        return params["g_min"] < params["g_max"]
    return True


# ---------------------------------------------------------------------------
# experiments and residuals
# ---------------------------------------------------------------------------

@dataclass
class Exp:
    t: np.ndarray
    V: np.ndarray
    I: np.ndarray
    icc: tuple = (0.0, 0.0)   # compliance (positive, negative side); 0 = none

    def __post_init__(self):
        self.Imax = float(np.max(np.abs(self.I)))
        self.span = float(np.ptp(self.I)) or 1e-30
        self.floor = FLOOR_REL * self.Imax
        m = np.ones(len(self.I), bool)
        ip, ineg = self.icc
        if ip > 0:
            m &= ~((self.V > 0) & (np.abs(self.I) >= CC_FRAC * ip))
        if ineg > 0:
            m &= ~((self.V < 0) & (np.abs(self.I) >= CC_FRAC * ineg))
        self.mask = m
        self.ldec = np.log10(self.Imax / self.floor)


def exp_from_loop(lp, use_cc=True):
    from datasets import detect_compliance
    V = np.asarray(lp["V"], float)
    I = np.asarray(lp["I"], float)
    icc = detect_compliance(V, I) if use_cc else (0.0, 0.0)
    return Exp(np.asarray(lp["t"], float), V, I, tuple(icc))


def simulate_exp(md, params, x0, e: Exp, pol=1.0, tol=1e-4, budget=False):
    """budget=True (fitting only) applies codegen.WORK_PER_SAMPLE."""
    icc = e.icc if pol > 0 else (e.icc[1], e.icc[0])
    I, X, ok = codegen.run(md, e.t, pol * e.V, params, x0, icc=icc, tol=tol,
                           work_per_sample=codegen.WORK_PER_SAMPLE if budget else None)
    return pol * I, X, ok


def residual_from_I(I, e: Exp):
    """Error vector of one experiment: linear half and log-current half."""
    m = e.mask
    r1 = (I[m] - e.I[m]) / e.span
    r2 = (np.log10(np.abs(I[m]) + e.floor) - np.log10(np.abs(e.I[m]) + e.floor)) / e.ldec
    return np.concatenate([r1, r2])


def residual_vec(md, params, x0, exps, pol, tol=1e-4, budget=True):
    out = []
    for e in exps:
        I, _, ok = simulate_exp(md, params, x0, e, pol, tol, budget=budget)
        if not ok or not np.all(np.isfinite(I)):
            out.append(np.full(2 * int(e.mask.sum()), 10.0))
            continue
        out.append(residual_from_I(I, e))
    return np.concatenate(out)


def metrics(I_sim, e: Exp):
    m = e.mask
    d = I_sim[m] - e.I[m]
    rmse = float(np.sqrt(np.mean(d ** 2)))
    ss = float(np.sum((e.I[m] - e.I[m].mean()) ** 2)) or 1e-300
    r2 = 1.0 - float(np.sum(d ** 2)) / ss
    above = m & (np.abs(e.I) > 10 * e.floor)
    l = np.log10(np.abs(I_sim[above]) + e.floor) - np.log10(np.abs(e.I[above]) + e.floor)
    return {"rmse": rmse, "nrmse_pct": 100.0 * rmse / e.span, "r2": r2,
            "lrmse_dec": float(np.sqrt(np.mean(l ** 2))) if above.any() else np.nan,
            "n_used": int(m.sum()), "n_cc": int((~m).sum())}


# ---------------------------------------------------------------------------
# informed starting points (from the data extents only)
# ---------------------------------------------------------------------------

def informed(md: ModelDef, exps):
    e = exps[0]
    Vmax = float(np.max(np.abs(e.V)))
    Imax = e.Imax
    p = {q.name: q.default for q in md.params}
    R_LRS = Vmax / Imax
    small = np.abs(e.V) < 0.5 * Vmax
    R_HRS = float(np.max(np.abs(e.V[small]) / (np.abs(e.I[small]) + 1e-18))) if small.any() else 100 * R_LRS
    R_HRS = max(R_HRS, 5 * R_LRS)
    n = md.base or md.name
    if n in ("Joglekar", "TEAM", "VTEAM"):
        p.update(Ron=R_LRS, Roff=R_HRS)
        if n == "VTEAM":
            p.update(V_on=-0.4 * Vmax, V_off=0.4 * Vmax)
        if n == "TEAM":
            p.update(I_on=-0.1 * Imax, I_off=0.1 * Imax)
    elif n == "Stanford-PKU":
        p.update(I0=5 * Imax, V0=max(Vmax / 6, 0.05), B_set=1 / max(Vmax / 4, 0.1),
                 B_reset=1 / max(Vmax / 4, 0.1))
    elif n == "Yakopcic":
        a = Imax / max(np.sinh(0.5 * Vmax), 1.0)
        p.update(a1=a, a2=a, b=0.5, V_p=0.5 * Vmax, V_n=0.5 * Vmax)
    elif n == "DMM":
        a = 3.0 / Vmax
        p.update(a_on=a, a_off=a, i_on=Imax / np.sinh(a * Vmax),
                 i_off=Imax / np.sinh(a * Vmax) / 30, v_s=0.6 * Vmax, v_r=-0.6 * Vmax,
                 eta_s=5 / Vmax * 3, eta_r=5 / Vmax * 3, r_on=0.1 * R_LRS,
                 r_off=0.1 * R_LRS, r_i=1.0)
    for q in md.params:
        p[q.name] = float(np.clip(p[q.name], min(q.lo, q.hi), max(q.lo, q.hi)))
    return p


# ---------------------------------------------------------------------------
# fit
# ---------------------------------------------------------------------------

@dataclass
class Fit:
    model: str
    params: dict
    x0: float
    pol: float
    cost: float
    metrics: list
    I_sim: list
    n_params: int
    wall_s: float
    nfev: int


def rate_scale(md: ModelDef, params, exps, pol):
    """Largest |dx/dt| at mid-state (x = 0.5) over the measured voltages: a
    stiffness indicator of a parameter set."""
    ev = codegen.compile_model(md)
    p = tuple(float(params[q.name]) for q in md.params)
    return max(float(np.max([abs(ev(float(pol * v), 0.5, p)[1]) for v in e.V]))
               for e in exps)


def fit(md: ModelDef, exps, n_sobol=64, n_polish=3, max_nfev=80, seed=0,
        tol_fit=3e-4, pols=(1.0, -1.0), max_rate=None):
    """max_rate (1/s, optional): reject parameter sets whose rate_scale exceeds
    it (used to refit models whose export fails the ngspice check)."""
    t0 = time.time()
    lo, hi = bounds_u(md)
    k = len(lo)

    def too_stiff(par, pol):
        return max_rate is not None and rate_scale(md, par, exps, pol) > max_rate

    def cost_u(u, pol):
        par, x0 = u_to_params(md, u)
        if not valid(md, par) or too_stiff(par, pol):
            return 1e9
        r = residual_vec(md, par, x0, exps, pol, tol_fit)
        return float(np.mean(r ** 2))

    # --- screening -----------------------------------------------------------
    cands = []
    inf = informed(md, exps)
    for pol in pols:
        for x0 in (0.0, 0.5, 1.0):
            u = params_to_u(md, inf, x0)
            cands.append((cost_u(u, pol), u, pol))
    sob = qmc.Sobol(d=k, scramble=True, seed=seed).random(n_sobol)
    for s in sob:
        u = lo + s * (hi - lo)
        for pol in pols:
            cands.append((cost_u(u, pol), u, pol))
    cands.sort(key=lambda c: c[0])

    # --- polishing -------------------------------------------------------------
    best = None
    nfev = 0
    for c0, u0, pol in cands[:n_polish]:
        def fun(u):
            par, x0 = u_to_params(md, u)
            if not valid(md, par) or too_stiff(par, pol):
                return np.full(sum(2 * int(e.mask.sum()) for e in exps), 10.0)
            return residual_vec(md, par, x0, exps, pol, tol_fit)
        try:
            res = least_squares(fun, np.clip(u0, lo, hi), bounds=(lo, hi),
                                method="trf", x_scale="jac", diff_step=1e-3,
                                max_nfev=max_nfev, xtol=1e-10, ftol=1e-10, gtol=1e-10)
            nfev += res.nfev
            c = float(np.mean(res.fun ** 2))
            u = res.x
        except Exception:
            c, u = c0, u0
        if best is None or c < best[0]:
            best = (c, u, pol)
    c, u, pol = best
    par, x0 = u_to_params(md, u)
    mets, sims = [], []
    for e in exps:
        I, _, _ = simulate_exp(md, par, x0, e, pol, tol=1e-6)
        mets.append(metrics(I, e))
        sims.append(I)
    return Fit(md.name, par, x0, pol, c, mets, sims, len(lo), time.time() - t0, nfev)
