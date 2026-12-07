"""
codegen.py - turn one ModelDef (models_v2.py) into
  (a) a numba-compiled evaluator  eval(V, x, p) -> (I, dx/dt, work)
  (b) ngspice behavioural netlist text for the same equations.

Both are printed from the same sympy expressions.

Simulation semantics (identical in Python and ngspice)
-----------------------------------------------------
* The raw state y is integrated; every expression uses xc = min(max(y,0),1)
  (ngspice: state = voltage on a 1 F capacitor, clamp by a B-source).
* Device current at the sample instants uses xc.
* Instrument compliance (fitting only): if |I(V, x)| exceeds Icc the device
  voltage is reduced until |I| = Icc (the SMU leaves voltage-source mode).
* Work budget: every evaluator also returns how many times it evaluated the
  device equations (1 for an explicit model, the number of inner root-solver
  evaluations for DMM and JART). A simulation whose total work exceeds
  a budget x (number of samples) stops and reports failure (used during
  fitting, see WORK_PER_SAMPLE; other analyses run without a budget). This is
  deterministic (machine-independent) and only removes parameter candidates
  for which the integrator collapses the step size; well-behaved fits use a
  small fraction of the budget (see results_v2/work_calibration.csv).
"""

from __future__ import annotations

import math

import numba as nb
import numpy as np
import sympy as sp
from sympy.printing.str import StrPrinter

from models_v2 import MODELS, ModelDef, V, x, I_s, Vd, Vc, Vs_, Vr_, Nn, Tt, Iq, JART_CONST

# ---------------------------------------------------------------------------
# Python / numba
# ---------------------------------------------------------------------------

_NUMBA_CACHE = {}
# fitting budget, in device-equation evaluations per measured sample: 1.7x the
# largest need of any converged fit in an unbudgeted calibration pass
# (results_v2/work_calibration.csv); applied by fit_v2 only.
WORK_PER_SAMPLE = 1.0e6


def _lamb(args, expr):
    f = sp.lambdify(args, expr, modules=[{"Min": min, "Max": max}, "math"])
    return nb.njit(cache=False, fastmath=False)(f)


def compile_model(md: ModelDef):
    """Return njit evaluator ev(V, y, p) -> (I, dxdt, work) with p a float tuple."""
    if md.name in _NUMBA_CACHE:
        return _NUMBA_CACHE[md.name]
    ps = list(md.psyms)

    if md.kind == "explicit":
        Ie = md.exprs["I"]
        fe = md.exprs["f"]
        uses_I = I_s in fe.free_symbols
        Ifn = _lamb([V, x] + ps, Ie)
        ffn = _lamb([V, x, I_s] + ps, fe)

        @nb.njit
        def ev(Vv, y, p):
            xc = min(max(y, 0.0), 1.0)
            Iv = Ifn(Vv, xc, *p)
            return Iv, ffn(Vv, xc, Iv, *p), 1

    elif md.kind == "series":
        Icfn = _lamb([Vd, x] + ps, md.exprs["Ic"])
        Rsfn = _lamb([x] + ps, md.exprs["Rs"])
        Rifn = _lamb([x] + ps, md.exprs["Ri"])
        Rpfn = _lamb([x] + ps, md.exprs["Rp"])
        ffn = _lamb([V, Vc, x] + ps, md.exprs["f"])

        @nb.njit
        def ev(Vv, y, p):
            xc = min(max(y, 0.0), 1.0)
            Rt = Rsfn(xc, *p) + Rifn(xc, *p)
            # solve Vd + Rt * Ic(Vd) = V  (monotone in Vd) by bisection
            lo = min(0.0, Vv)
            hi = max(0.0, Vv)
            w = 1
            for _ in range(80):
                w += 1
                mid = 0.5 * (lo + hi)
                g = mid + Rt * Icfn(mid, xc, *p) - Vv
                if g > 0.0:
                    hi = mid
                else:
                    lo = mid
                if hi - lo < 1e-13 * (1.0 + abs(Vv)):
                    break
            vd = 0.5 * (lo + hi)
            Ib = Icfn(vd, xc, *p)
            vc = Vv - Ib * Rifn(xc, *p)
            Iv = Ib + Vv / Rpfn(xc, *p)
            return Iv, ffn(Vv, vc, xc, *p), w
    elif md.kind == "jart":
        Nx = md.exprs["Nx"]
        sub = {Nn: Nx}
        Ifn = _lamb([Vs_, x, Tt] + ps, md.exprs["Isch"].xreplace(sub))
        Rfn = _lamb([x, Iq] + ps, md.exprs["Rtot"].xreplace(sub))
        Tfn = _lamb([V, Vs_, Vr_, x, Iq] + ps, md.exprs["T"].xreplace(sub))
        ffn = _lamb([V, Vs_, Vr_, x, Tt, Iq] + ps, md.exprs["f"].xreplace(sub))
        T0 = JART_CONST["T0"]

        @nb.njit
        def gres(z, Vv, xc, T, p):
            Im = Ifn(z, xc, T, *p)
            return z + Im * Rfn(xc, Im, *p) - Vv

        @nb.njit
        def solve_vs(Vv, xc, T, p, vguess):
            """Root of Vs + Isch(Vs)*Rtot(I) = V that is continuously connected
            to zero bias. JART v1b's image-force lowering (Eq. 19) makes Isch
            non-monotonic just below Vs = phibn0 - phin, so the KCL can have
            several roots; a SPICE simulator sweeping from 0 V tracks the first
            one, and so do we: scan from 0 towards V, then refine."""
            if Vv == 0.0:
                return 0.0, Ifn(0.0, xc, T, *p), 1
            sgn = 1.0 if Vv > 0.0 else -1.0
            zprev = 0.0
            lo = 0.0
            hi = Vv
            nscan = 40
            w = 1
            for k in range(1, nscan + 1):
                w += 1
                z = Vv * (k / nscan) ** 2
                if sgn * gres(z, Vv, xc, T, p) >= 0.0:
                    lo, hi = zprev, z
                    break
                zprev = z
            for _ in range(52):
                w += 1
                mid = 0.5 * (lo + hi)
                if sgn * gres(mid, Vv, xc, T, p) >= 0.0:
                    hi = mid
                else:
                    lo = mid
                if abs(hi - lo) < 1e-14 * (1.0 + abs(Vv)):
                    break
            z = 0.5 * (lo + hi)
            return z, Ifn(z, xc, T, *p), w

        @nb.njit
        def tmap(Vv, xc, T, p, vg):
            vs, Iv, w = solve_vs(Vv, xc, T, p, vg)
            Tn = Tfn(Vv, vs, Vv - vs, xc, Iv, *p)
            return min(max(Tn, T0), 3000.0), vs, Iv, w

        @nb.njit
        def ev(Vv, y, p):
            xc = min(max(y, 0.0), 1.0)
            T = T0
            vs = 0.5 * Vv
            Iv = 0.0
            w = 0
            for _it in range(60):
                T1, vs, Iv, w1 = tmap(Vv, xc, T, p, vs)
                w += w1
                if abs(T1 - T) < 1e-5 * T:
                    T = T1
                    break
                T2, vs, Iv, w2 = tmap(Vv, xc, T1, p, vs)
                w += w2
                d = T2 - 2.0 * T1 + T
                Tn = T - (T1 - T) ** 2 / d if abs(d) > 1e-12 else T2
                if not (Tn >= T0 and Tn <= 3000.0):
                    Tn = T2
                if abs(Tn - T) < 1e-5 * T:
                    T = Tn
                    break
                T = Tn
            vs, Iv, w3 = solve_vs(Vv, xc, T, p, vs)
            return Iv, ffn(Vv, vs, Vv - vs, xc, T, Iv, *p), w + w3
    else:
        raise ValueError(md.kind)

    _NUMBA_CACHE[md.name] = ev
    return ev


@nb.njit
def _eval_cc(ev, Vv, y, p, iccp, iccn):
    """Evaluate with instrument compliance (per polarity): scale V down until
    |I| <= icc."""
    icc = iccp if Vv >= 0.0 else iccn
    Iv, f, w = ev(Vv, y, p)
    if icc <= 0.0 or abs(Iv) <= icc:
        return Iv, f, Vv, w
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        Im, _f, w1 = ev(mid * Vv, y, p)
        w += w1
        if abs(Im) > icc:
            hi = mid
        else:
            lo = mid
    s = lo
    Iv, f, w1 = ev(s * Vv, y, p)
    return Iv, f, s * Vv, w + w1


@nb.njit
def _be_step(ev, Va, y, h, p, iccp, iccn):
    """Backward-Euler step for dy/dt = f(V, clip(y)) at fixed V (Va).
    Returns (y_new, converged, work)."""
    _, f0, _v, w = _eval_cc(ev, Va, y, p, iccp, iccn)
    z = y + h * f0
    # Newton with secant derivative, then bisection safeguard
    for _ in range(30):
        _, fz, _v, w1 = _eval_cc(ev, Va, z, p, iccp, iccn)
        g = z - y - h * fz
        dz = 1e-7 * (1.0 + abs(z))
        _, fz2, _v, w2 = _eval_cc(ev, Va, z + dz, p, iccp, iccn)
        w += w1 + w2
        dg = 1.0 - h * (fz2 - fz) / dz
        if dg <= 1e-12 or not np.isfinite(dg):
            break
        znew = z - g / dg
        if abs(znew - z) < 1e-12:
            return znew, True, w
        z = znew
    # bisection: g is increasing for dissipative dynamics; bracket around y
    lo, hi = y - 2.0, y + 2.0
    _i, flo, _v, w1 = _eval_cc(ev, Va, lo, p, iccp, iccn)
    _i, fhi, _v, w2 = _eval_cc(ev, Va, hi, p, iccp, iccn)
    w += w1 + w2
    glo = lo - y - h * flo
    ghi = hi - y - h * fhi
    if glo > 0.0 or ghi < 0.0:
        return z, False, w
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        _i, fm, _v, w1 = _eval_cc(ev, Va, mid, p, iccp, iccn)
        w += w1
        gm = mid - y - h * fm
        if gm > 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi), True, w


@nb.njit
def simulate(ev, t, Vt, p, y0, iccp, iccn, tol, wmax):
    """Integrate the state over the measured (t, V) waveform.

    Adaptive backward Euler with step doubling + Richardson extrapolation
    (second order). Returns (I, x, ok, work); stops with ok=False once the
    accumulated work exceeds wmax."""
    n = len(t)
    I = np.empty(n)
    X = np.empty(n)
    y = y0
    ok = True
    Iv, _f, _v, W = _eval_cc(ev, Vt[0], y, p, iccp, iccn)
    I[0] = Iv
    X[0] = min(max(y, 0.0), 1.0)
    for k in range(n - 1):
        ta, tb = t[k], t[k + 1]
        tc = ta
        h = tb - ta
        nsteps = 0
        while tc < tb - 1e-15 * (1.0 + abs(tb)):
            if tc + h > tb:
                h = tb - tc
            # voltage at the end of the sub-step (piecewise-linear drive)
            Vh = Vt[k] + (Vt[k + 1] - Vt[k]) * ((tc + h - ta) / (tb - ta))
            Vm = Vt[k] + (Vt[k + 1] - Vt[k]) * ((tc + 0.5 * h - ta) / (tb - ta))
            y1, c1, w1 = _be_step(ev, Vh, y, h, p, iccp, iccn)
            ym, c2, w2 = _be_step(ev, Vm, y, 0.5 * h, p, iccp, iccn)
            y2, c3, w3 = _be_step(ev, Vh, ym, 0.5 * h, p, iccp, iccn)
            W += w1 + w2 + w3
            if W > wmax:
                I[k + 1:] = np.nan
                X[k + 1:] = np.nan
                return I, X, False, W
            err = abs(y2 - y1)
            nsteps += 1
            if (err <= tol and c1 and c2 and c3) or h < 1e-9 * (tb - ta) or nsteps > 20000:
                y = 2.0 * y2 - y1          # Richardson extrapolation
                if not np.isfinite(y):
                    I[k + 1:] = np.nan
                    X[k + 1:] = np.nan
                    return I, X, False, W
                tc += h
                if err < 0.25 * tol:
                    h *= 2.0
                if nsteps > 20000:
                    ok = False
            else:
                h *= 0.5
        Iv, _f, _v, w1 = _eval_cc(ev, Vt[k + 1], y, p, iccp, iccn)
        W += w1
        I[k + 1] = Iv
        X[k + 1] = min(max(y, 0.0), 1.0)
    return I, X, ok, W


def run(md: ModelDef, t, Vt, params: dict, x0: float, icc=(0.0, 0.0),
        tol: float = 1e-4, work_per_sample: float | None = None,
        return_work: bool = False):
    """Simulate the measured drive. Returns (I, x, ok) [+ work]."""
    ev = compile_model(md)
    p = tuple(float(params[q.name]) for q in md.params)
    t = np.asarray(t, float)
    wps = np.inf if work_per_sample is None else work_per_sample
    I, X, ok, W = simulate(ev, t, np.asarray(Vt, float), p, float(x0),
                           float(icc[0]), float(icc[1]), float(tol),
                           float(wps * len(t)))
    return (I, X, ok, W) if return_work else (I, X, ok)


# ---------------------------------------------------------------------------
# ngspice printer
# ---------------------------------------------------------------------------

class SpicePrinter(StrPrinter):
    """Print sympy expressions in ngspice B-source syntax."""

    def _print_Float(self, e):
        return repr(float(e))

    def _print_Integer(self, e):
        return str(int(e))

    def _print_Rational(self, e):
        return repr(float(e))

    def _print_Pow(self, e):
        b, ex = e.as_base_exp()
        if ex == -1:
            return f"(1/({self._print(b)}))"
        if ex == sp.Rational(1, 2):
            return f"sqrt({self._print(b)})"
        if ex == 2:
            s = self._print(b)
            return f"(({s})*({s}))"
        return f"pow({self._print(b)},{self._print(ex)})"

    def _print_Mul(self, e):
        num, den = e.as_numer_denom()
        if den != 1:
            return f"(({self._print(num)})/({self._print(den)}))"
        return "(" + "*".join(self._print(a) for a in e.args) + ")"

    def _print_Add(self, e):
        return "(" + "+".join(self._print(a) for a in e.args) + ")"

    def _print_Abs(self, e):
        return f"abs({self._print(e.args[0])})"

    def _print_Min(self, e):
        a = [self._print(q) for q in e.args]
        s = a[0]
        for q in a[1:]:
            s = f"min({s},{q})"
        return s

    def _print_Max(self, e):
        a = [self._print(q) for q in e.args]
        s = a[0]
        for q in a[1:]:
            s = f"max({s},{q})"
        return s

    def _print_Piecewise(self, e):
        out = None
        for expr, cond in reversed(e.args):
            if cond == sp.true:
                out = self._print(expr)
            else:
                out = f"(({self._print(cond)}) ? ({self._print(expr)}) : ({out}))"
        return out

    def _print_Relational(self, e):
        return f"{self._print(e.lhs)}{e.rel_op}{self._print(e.rhs)}"

    def _print_Not(self, e):
        return f"!({self._print(e.args[0])})"

    def _print_Pi(self, e):
        return repr(float(sp.pi))

    def _print_And(self, e):
        return "(" + " && ".join(self._print(a) for a in e.args) + ")"

    def _print_Symbol(self, e):
        return e.name

    def _print_Function(self, e):
        return f"{e.func.__name__}({','.join(self._print(a) for a in e.args)})"


_SP = SpicePrinter()


def spice_expr(expr, subs):
    """Substitute numeric parameters / node voltages and print."""
    return _SP.doprint(sp.sympify(expr).xreplace(subs))


def _psubs(md, params):
    return {s: sp.Float(params[s.name], 15) for s in md.psyms}


def spice_subckt(md: ModelDef, params: dict, x0: float, name="MEM"):
    """Two-terminal subcircuit `name p n` implementing the fitted model.

    Internal nodes: xi (raw state, 1 F), xc (clamped state). The initial state
    is set either with `.ic v(<instance>.xi)=x0` (recommended: ngspice then
    solves a consistent operating point at t = 0) or by running .tran with
    'uic', which uses the capacitor's ic value."""
    ps = _psubs(md, params)
    Xn = sp.Symbol("V(xc)")
    lines = [f"* {md.name} ({md.ref}), generated by codegen.py",
             f"* initial state: .ic v(<instance>.xi)={x0:.12g}  (or .tran ... uic)",
             f".subckt {name} p n"]
    if md.kind == "explicit":
        Vpn = sp.Symbol("V(p,n)")
        Ie = md.exprs["I"].xreplace({V: Vpn, x: Xn})
        Iexpr = spice_expr(Ie, ps)
        fe = md.exprs["f"].xreplace({V: Vpn, x: Xn, I_s: sp.Symbol("I(Vsense)")})
        lines += [
            "Vsense p p1 0",
            f"Bdev p1 n I = {Iexpr}",
            f"Bx 0 xi I = {spice_expr(fe, ps)}",
        ]
    elif md.kind == "series":
        # p --Ri-- c --Rs-- d --diode-- n ;  Rp from p to n
        Vdn = sp.Symbol("V(d,n)")
        subs_x = {x: Xn}
        Ic = spice_expr(md.exprs["Ic"].xreplace({Vd: Vdn, **subs_x}), ps)
        Rs = spice_expr(md.exprs["Rs"].xreplace(subs_x), ps)
        Ri = spice_expr(md.exprs["Ri"].xreplace(subs_x), ps)
        Rp = spice_expr(md.exprs["Rp"].xreplace(subs_x), ps)
        fe = md.exprs["f"].xreplace({V: sp.Symbol("V(p,n)"),
                                     Vc: sp.Symbol("V(c,n)"), **subs_x})
        lines += [
            f"Bri p c I = V(p,c)/({Ri})",
            f"Brs c d I = V(c,d)/({Rs})",
            f"Bdi d n I = {Ic}",
            f"Brp p n I = V(p,n)/({Rp})",
            f"Bx 0 xi I = {spice_expr(fe, ps)}",
        ]
    elif md.kind == "jart":
        sub = {Nn: md.exprs["Nx"]}
        S = {x: Xn, Vs_: sp.Symbol("V(p1,s)"), Vr_: sp.Symbol("V(s,n)"),
             Tt: sp.Max(sp.Symbol("V(tn)"), JART_CONST["T0"]),
             Iq: sp.Symbol("I(Vsense)"),
             V: sp.Symbol("V(p,n)")}
        e = lambda k: spice_expr(md.exprs[k].xreplace(sub).xreplace(S), ps)
        lines += [
            "Vsense p p1 0",
            f"Bsch p1 s I = {e('Isch')}",
            f"Bdps s n I = V(s,n)/({e('Rtot')})",
            f"Btn tn 0 V = min(max({e('T')},{JART_CONST['T0']}),3000)",
            f"Bx 0 xi I = {e('f')}",
        ]
    lines += [
        f"Cx xi 0 1 ic={x0:.12g}",
        "Bxc xc 0 V = min(max(V(xi),0),1)",
        ".ends",
    ]
    return "\n".join(lines)


if __name__ == "__main__":
    for name, md in MODELS.items():
        pars = {q.name: q.default for q in md.params}
        print("=" * 70)
        print(spice_subckt(md, pars, 0.5)[:900])


# ---------------------------------------------------------------------------
# series-load circuit (divider): Vin -> R_L -> device -> ground
# ---------------------------------------------------------------------------

@nb.njit
def _eval_div(ev, Vin, y, p, RL):
    """Solve Vdev + RL * I(Vdev, x) = Vin for the device voltage (bisection;
    the left side is increasing in Vdev for every passive device model)."""
    lo = min(0.0, Vin)
    hi = max(0.0, Vin)
    for _ in range(70):
        mid = 0.5 * (lo + hi)
        Im, _f, _w = ev(mid, y, p)
        if mid + RL * Im - Vin > 0.0:
            hi = mid
        else:
            lo = mid
    vd = 0.5 * (lo + hi)
    Iv, f, _w = ev(vd, y, p)
    return Iv, f, vd


@nb.njit
def _be_div(ev, Vin, y, h, p, RL):
    _i, f0, _v = _eval_div(ev, Vin, y, p, RL)
    z = y + h * f0
    for _ in range(30):
        fz = _eval_div(ev, Vin, z, p, RL)[1]
        g = z - y - h * fz
        dz = 1e-7 * (1.0 + abs(z))
        fz2 = _eval_div(ev, Vin, z + dz, p, RL)[1]
        dg = 1.0 - h * (fz2 - fz) / dz
        if dg <= 1e-12 or not np.isfinite(dg):
            break
        zn = z - g / dg
        if abs(zn - z) < 1e-12:
            return zn, True
        z = zn
    lo, hi = y - 2.0, y + 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        gm = mid - y - h * _eval_div(ev, Vin, mid, p, RL)[1]
        if gm > 0.0:
            hi = mid
        else:
            lo = mid
    return 0.5 * (lo + hi), True


@nb.njit
def simulate_divider(ev, t, Vin, p, y0, RL, tol):
    n = len(t)
    I = np.empty(n)
    Vd = np.empty(n)
    X = np.empty(n)
    y = y0
    Iv, _f, vd = _eval_div(ev, Vin[0], y, p, RL)
    I[0] = Iv
    Vd[0] = vd
    X[0] = min(max(y, 0.0), 1.0)
    for k in range(n - 1):
        ta, tb = t[k], t[k + 1]
        tc = ta
        h = tb - ta
        guard = 0
        while tc < tb - 1e-15 * (1.0 + abs(tb)):
            if tc + h > tb:
                h = tb - tc
            Vh = Vin[k] + (Vin[k + 1] - Vin[k]) * ((tc + h - ta) / (tb - ta))
            Vm = Vin[k] + (Vin[k + 1] - Vin[k]) * ((tc + 0.5 * h - ta) / (tb - ta))
            y1, c1 = _be_div(ev, Vh, y, h, p, RL)
            ym, c2 = _be_div(ev, Vm, y, 0.5 * h, p, RL)
            y2, c3 = _be_div(ev, Vh, ym, 0.5 * h, p, RL)
            err = abs(y2 - y1)
            guard += 1
            if err <= tol or h < 1e-9 * (tb - ta) or guard > 20000:
                y = 2.0 * y2 - y1
                tc += h
                if err < 0.25 * tol:
                    h *= 2.0
            else:
                h *= 0.5
        Iv, _f, vd = _eval_div(ev, Vin[k + 1], y, p, RL)
        I[k + 1] = Iv
        Vd[k + 1] = vd
        X[k + 1] = min(max(y, 0.0), 1.0)
    return I, Vd, X


def run_divider(md, t, Vin, params, x0, RL, tol=1e-6):
    ev = compile_model(md)
    p = tuple(float(params[q.name]) for q in md.params)
    return simulate_divider(ev, np.asarray(t, float), np.asarray(Vin, float), p,
                            float(x0), float(RL), float(tol))
