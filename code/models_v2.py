"""
models_v2.py - single-source definitions of the benchmarked compact models.

Every model's constitutive equations are written ONCE, as sympy expressions.
From that single definition the framework generates
  * a numba-compiled Python evaluator   (codegen.compile_model), used for fitting;
  * ngspice behavioural B-source text    (codegen.spice_*),     used for export.
Because both are printed from the same expression objects, the SPICE deck
cannot drift from the fitted model by a transcription error; what remains is
the numerical solution of the same equations by two different solvers, which
`run_equivalence.py` checks for every fitted model.

Adding a model = adding one ModelDef here (equations + parameter table).

Model kinds
-----------
explicit : I = I(V, x),            dx/dt = f(V, x, I)
series   : V = Vd + I_b * Rs(x),   I_b = Ic(Vd, x),  I = I_b + V/Rp
           dx/dt = f(V, Vc, x)  with Vc = V - I_b * Ri   (Dynamic Memdiode Model)
jart     : JART VCM v1b (Schottky + disc/plug/series resistances, local
           temperature from P*Rth); see JART section below.

State x in [0, 1]; the evaluators use the clipped state, the integrators keep
the raw state (as SPICE's 1 F state capacitor does).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import sympy as sp

# common symbols ------------------------------------------------------------
V, x, I_s, Vd, Vc, T = sp.symbols("V x I Vd Vc T", real=True)

SINH_LIM = 50.0
EXP_LIM = 80.0


def ssinh(z):
    """Overflow-safe sinh, identical in Python and SPICE."""
    return sp.sinh(sp.Min(sp.Max(z, -SINH_LIM), SINH_LIM))


def sexp(z):
    """Overflow-safe exp (argument capped), identical in Python and SPICE."""
    return sp.exp(sp.Min(z, EXP_LIM))


@dataclass
class Param:
    name: str
    default: float
    lo: float
    hi: float
    scale: str = "lin"        # lin | log | neglog
    fit: bool = True


@dataclass
class ModelDef:
    name: str
    ref: str
    doi: str
    year: int
    kind: str
    params: List[Param]
    exprs: Dict[str, sp.Expr] = field(default_factory=dict)
    note: str = ""
    base: str = ""            # for a variant: the model it extends

    @property
    def psyms(self) -> Tuple[sp.Symbol, ...]:
        return tuple(sp.Symbol(p.name, real=True) for p in self.params)

    def P(self, name):
        return sp.Symbol(name, real=True)


def _p(*names):
    return [sp.Symbol(n, real=True) for n in names]


# ---------------------------------------------------------------------------
# 1. Joglekar baseline (Strukov 2008 linear drift + Joglekar-Wolf window)
# ---------------------------------------------------------------------------
def _joglekar():
    Ron, Roff, mu, pw = _p("Ron", "Roff", "mu", "pw")
    R = Ron * x + Roff * (1 - x)
    I = V / R
    win = 1 - sp.Max(sp.Abs(2 * x - 1), 1e-15) ** (2 * pw)
    return ModelDef(
        "Joglekar", "Joglekar & Wolf, Eur. J. Phys. 30, 661 (2009)",
        "10.1088/0143-0807/30/4/001", 2009, "explicit",
        [Param("Ron", 1e6, 1e2, 1e8, "log"), Param("Roff", 1e8, 1e4, 1e11, "log"),
         Param("mu", 1e-2, 1e-6, 1e3, "log"), Param("pw", 2.0, 1.0, 10.0)],
        {"I": I, "f": mu * V * win})


# ---------------------------------------------------------------------------
# 2. TEAM (Kvatinsky 2013), current-controlled, linear I-V
# ---------------------------------------------------------------------------
def _team():
    Ron, Roff, Ion, Ioff, kon, koff, aon, aoff = _p(
        "Ron", "Roff", "I_on", "I_off", "k_on", "k_off", "alpha_on", "alpha_off")
    R = Ron * x + Roff * (1 - x)
    I = V / R
    f = sp.Piecewise(
        (koff * sp.Max(sp.Abs(I_s / Ioff - 1), 1e-15) ** aoff * (1 - x), I_s >= Ioff),
        (kon * sp.Max(sp.Abs(I_s / Ion - 1), 1e-15) ** aon * x, I_s <= Ion),
        (0, True))
    return ModelDef(
        "TEAM", "Kvatinsky et al., IEEE TCAS-I 60, 211 (2013)",
        "10.1109/TCSI.2012.2215714", 2013, "explicit",
        [Param("Ron", 1e6, 1e3, 1e8, "log"), Param("Roff", 1e8, 1e5, 1e11, "log"),
         Param("I_on", -1e-7, -1e-2, -1e-12, "neglog"),
         Param("I_off", 1e-7, 1e-12, 1e-2, "log"),
         Param("k_on", -1e-1, -1e3, -1e-6, "neglog"),
         Param("k_off", 1e-1, 1e-6, 1e3, "log"),
         Param("alpha_on", 3.0, 0.5, 8.0), Param("alpha_off", 3.0, 0.5, 8.0)],
        {"I": I, "f": f})


# ---------------------------------------------------------------------------
# 3. VTEAM (Kvatinsky 2015), voltage thresholds, linear I-V
# ---------------------------------------------------------------------------
def _vteam():
    Ron, Roff, Von, Voff, kon, koff, aon, aoff = _p(
        "Ron", "Roff", "V_on", "V_off", "k_on", "k_off", "alpha_on", "alpha_off")
    R = Ron * x + Roff * (1 - x)
    f = sp.Piecewise(
        (koff * sp.Max(sp.Abs(V / Voff - 1), 1e-15) ** aoff * (1 - x), V >= Voff),
        (kon * sp.Max(sp.Abs(V / Von - 1), 1e-15) ** aon * x, V <= Von),
        (0, True))
    return ModelDef(
        "VTEAM", "Kvatinsky et al., IEEE TCAS-II 62, 786 (2015)",
        "10.1109/TCSII.2015.2433536", 2015, "explicit",
        [Param("Ron", 1e6, 1e3, 1e8, "log"), Param("Roff", 1e8, 1e5, 1e11, "log"),
         Param("V_on", -1.0, -5.0, -0.05), Param("V_off", 1.0, 0.05, 5.0),
         Param("k_on", -1e-1, -1e3, -1e-6, "neglog"),
         Param("k_off", 1e-1, 1e-6, 1e3, "log"),
         Param("alpha_on", 3.0, 0.5, 8.0), Param("alpha_off", 3.0, 0.5, 8.0)],
        {"I": V / R, "f": f})


# ---------------------------------------------------------------------------
# 4. Stanford-PKU (Guan, Yu, Wong 2012) - reduced isothermal gap dynamics
# ---------------------------------------------------------------------------
def _spku():
    I0, g0, V0, gmin, gmax, As, Ar, Bs, Br = _p(
        "I0", "g0", "V0", "g_min", "g_max", "A_set", "A_reset", "B_set", "B_reset")
    g = gmax - x * (gmax - gmin)
    I = I0 * sp.exp(-g / g0) * ssinh(V / V0)
    span = sp.Max(gmax - gmin, 1e-12)
    f = sp.Piecewise(
        (As * ssinh(Bs * V) * (1 - x) / span, V >= 0),
        (Ar * ssinh(Br * V) * x / span, True))
    return ModelDef(
        "Stanford-PKU", "Guan, Yu, Wong, IEEE EDL 33, 1405 (2012)",
        "10.1109/LED.2012.2210856", 2012, "explicit",
        [Param("I0", 5e-6, 1e-12, 1e-2, "log"), Param("g0", 0.25e-9, 1e-11, 5e-9, "log"),
         Param("V0", 0.25, 0.01, 5.0, "log"), Param("g_min", 0.1e-9, 1e-11, 1e-9, "log"),
         Param("g_max", 1.7e-9, 3e-10, 5e-9, "log"),
         Param("A_set", 5e-9, 1e-14, 1e-3, "log"), Param("A_reset", 5e-9, 1e-14, 1e-3, "log"),
         Param("B_set", 0.8, 0.05, 20.0, "log"), Param("B_reset", 0.8, 0.05, 20.0, "log")],
        {"I": I, "f": f},
        note="isothermal reduced form: dg/dt = -A sinh(B V) with SET/RESET "
             "coefficients; the full model's local temperature and field-"
             "enhancement terms are absorbed into A and B.")


# ---------------------------------------------------------------------------
# 5. Yakopcic (2013)
# ---------------------------------------------------------------------------
def _yakopcic():
    a1, a2, b, Vp, Vn, Ap, An, xp, xn, alp, aln = _p(
        "a1", "a2", "b", "V_p", "V_n", "A_p", "A_n", "x_p", "x_n", "alpha_p", "alpha_n")
    I = sp.Piecewise((a1 * x * ssinh(b * V), V >= 0), (a2 * x * ssinh(b * V), True))
    wp = sp.Piecewise(((xp - x) / (1 - xp) + 1, x >= xp), (1, True))
    wn = sp.Piecewise((x / (1 - xn), x <= 1 - xn), (1, True))
    f = sp.Piecewise(
        (Ap * (sexp(V) - sp.exp(Vp)) * sp.exp(-alp * (x - xp)) * wp, V > Vp),
        (-An * (sexp(-V) - sp.exp(Vn)) * sp.exp(aln * (x - 1 + xn)) * wn, V < -Vn),
        (0, True))
    return ModelDef(
        "Yakopcic", "Yakopcic et al., IEEE TCAD 32, 1201 (2013)",
        "10.1109/TCAD.2013.2252057", 2013, "explicit",
        [Param("a1", 1e-7, 1e-14, 1e-2, "log"), Param("a2", 1e-7, 1e-14, 1e-2, "log"),
         Param("b", 0.5, 1e-3, 10.0, "log"), Param("V_p", 0.5, 1e-3, 8.0),
         Param("V_n", 0.5, 1e-3, 8.0), Param("A_p", 4e-3, 1e-9, 1e3, "log"),
         Param("A_n", 4e-3, 1e-9, 1e3, "log"), Param("x_p", 0.3, 0.01, 0.99),
         Param("x_n", 0.5, 0.01, 0.99), Param("alpha_p", 1.0, 0.01, 20.0),
         Param("alpha_n", 5.0, 0.01, 20.0)],
        {"I": I, "f": f})


# ---------------------------------------------------------------------------
# 6. Dynamic Memdiode Model (Miranda & Sune 2020; SPICE form Aguirre et al. 2022)
# ---------------------------------------------------------------------------
def _dmm():
    ion, ioff, aon, aoff, ron, roff, etas, vs, etar, vr, gam, ri, rpp = _p(
        "i_on", "i_off", "a_on", "a_off", "r_on", "r_off",
        "eta_s", "v_s", "eta_r", "v_r", "gam", "r_i", "R_pp")

    def K(on, off):
        return off + (on - off) * x

    Ic = K(ion, ioff) * ssinh(K(aon, aoff) * Vd)          # diode branch current
    Rs = K(ron, roff)
    # tau_S = exp(-eta_s (Vc - v_s)), tau_R = exp(eta_r x^gam (Vc - v_r))
    f = sp.Piecewise(
        ((1 - x) * sexp(etas * (Vc - vs)), V >= 0),
        (-x * sexp(-etar * sp.Max(x, 1e-12) ** gam * (Vc - vr)), True))
    return ModelDef(
        "DMM", "Miranda & Sune, IEEE TNANO 19, 837 (2020); Aguirre et al., "
               "Micromachines 13, 330 (2022)",
        "10.1109/TNANO.2020.3039391", 2020, "series",
        [Param("i_on", 1e-4, 1e-12, 1e-1, "log"), Param("i_off", 1e-7, 1e-14, 1e-2, "log"),
         Param("a_on", 2.0, 0.05, 20.0, "log"), Param("a_off", 2.0, 0.05, 20.0, "log"),
         Param("r_on", 10.0, 1e-1, 1e7, "log"), Param("r_off", 10.0, 1e-1, 1e9, "log"),
         Param("eta_s", 10.0, 0.1, 200.0, "log"), Param("v_s", 1.0, 0.01, 8.0),
         Param("eta_r", 10.0, 0.1, 200.0, "log"), Param("v_r", -1.0, -8.0, -0.01),
         Param("gam", 1.0, 0.0, 5.0), Param("r_i", 50.0, 1e-1, 1e7, "log"),
         Param("R_pp", 1e12, 1e5, 1e15, "log")],
        {"Ic": Ic, "Rs": Rs, "Ri": ri, "Rp": rpp, "f": f},
        note="dl/dt = (1-l)/tau_S(Vc) - l/tau_R(Vc); snapback disabled "
             "(I_SB -> inf), as in the original voltage-only DBM.")


# ---------------------------------------------------------------------------
# 7. JART VCM v1b (Bengel et al. 2020), deterministic (r = rdet, l = ldet)
# ---------------------------------------------------------------------------
# Equations transcribed from the published Verilog-A source
# "JART VCM 1b veriloga-var.va" (Juelich DATA, doi:10.26165/JUELICH-DATA/LUA8QY),
# equation numbers as in its comments. Variability latching (Eqs. 21-24) is
# disabled (rnew = rdet, lnew = ldet), which reduces v1b-var to v1b.
Q = 1.602176634e-19
KB = 1.380649e-23
HP = 6.62607015e-34
EPS0 = 8.8541878128e-12
JART_CONST = dict(Arichardson=6.01e5, mdiel=9.10938e-31, zvo=2, T0=293.0,
                  epsphib=5.5, phin=0.1, un=4e-6, a=0.25e-9, nyo=2e13,
                  R0=719.2437, Rthline=90471.47, alphaline=3.92e-3)
Vs_, Vr_, Nn, Tt, Iq = sp.symbols("Vs Vr N T Iq", real=True)


def _jart():
    (phibn0, eps, Nmax, Nmin, Nplug, dWa, Rth0, rdet, lcell, ldet, rsc,
     RTiOx) = _p("phibn0", "eps", "Ndiscmax", "Ndiscmin", "Nplug", "dWa", "Rth0",
                 "rdet", "lcell", "ldet", "Rtheff_scaling", "RTiOx")
    c = JART_CONST
    zvo = c["zvo"]
    A = sp.pi * rdet ** 2
    eps_eff = eps * EPS0
    epsphib_eff = c["epsphib"] * EPS0
    N26 = Nn * 1e26
    kT = KB * Tt
    # Eq. 19 image-force barrier lowering (V_sch = Vs_)
    psi = c["phin"] * 0 + (phibn0 - c["phin"] - Vs_)
    phibn_l = phibn0 - ((Q ** 3 * zvo * N26 * psi) /
                        (8 * sp.pi ** 2 * epsphib_eff ** 3)) ** sp.Rational(1, 4)
    phibn = sp.Piecewise((sp.Max(phibn_l, 0), Vs_ < phibn0 - c["phin"]),
                         (phibn0, True))
    # Eqs. 14-18 Schottky / tunnel current
    W00 = (Q * HP / (4 * sp.pi)) * sp.sqrt(zvo * N26 / (c["mdiel"] * eps_eff))
    W0 = W00 / sp.tanh(W00 / kT)
    epsprime = W00 / (W00 / kT - sp.tanh(W00 / kT))
    I_tfe = (-A * c["Arichardson"] * Tt / KB *
             sp.sqrt(sp.pi * W00 * Q * (sp.Abs(Vs_) + phibn / sp.cosh(W00 / kT) ** 2)) *
             sexp(-Q * phibn / W0) * (sexp(Q * sp.Abs(Vs_) / epsprime) - 1))
    I_te = (A * c["Arichardson"] * Tt ** 2 * sexp(-phibn * Q / kT) *
            (sexp(Q / kT * Vs_) - 1))
    Isch = sp.Piecewise((I_tfe, Vs_ < 0), (I_te, True))
    # Eqs. 12-13 resistances
    Rdisc = ldet * 1e-9 / (N26 * zvo * Q * c["un"] * A)
    Rplug = (lcell - ldet) * 1e-9 / (Nplug * 1e26 * zvo * Q * c["un"] * A)
    Rser = RTiOx + c["R0"] * (1 + c["R0"] * c["alphaline"] * Iq ** 2 * c["Rthline"])
    Rtot = Rdisc + Rplug + Rser
    # Eqs. 5-6 temperature (V = device voltage, Vr_ = V across disc/plug/series)
    Rtheff = sp.Piecewise((Rth0 * rsc, V > 0), (Rth0, True))
    P = (Vs_ + Vr_ * (Rdisc + Rplug) / Rtot) * Iq
    Tex = c["T0"] + Rtheff * P
    # Eqs. 1-4, 7-11 ion migration
    cvo = (Nplug + Nn) / 2 * 1e26
    E_ion = sp.Piecewise(((Vs_ + Vr_ * (Rdisc + Rplug) / Rtot) / (lcell * 1e-9), V > 0),
                         (Vr_ * Rdisc / Rtot / (ldet * 1e-9), True))
    Flim = sp.Piecewise((1 - (Nmin / Nn) ** 10, V > 0), (1 - (Nn / Nmax) ** 10, True))
    gam = sp.Max(sp.Min(zvo * Q * E_ion * c["a"] / (sp.pi * dWa * Q), 1), -1)
    dWamin = dWa * Q * (sp.sqrt(1 - gam ** 2) - gam * sp.pi / 2 + gam * sp.asin(gam))
    dWamax = dWa * Q * (sp.sqrt(1 - gam ** 2) + gam * sp.pi / 2 + gam * sp.asin(gam))
    Iion = (zvo * Q * cvo * c["a"] * c["nyo"] * A *
            (sp.exp(-dWamin / kT) - sp.exp(-dWamax / kT)) * Flim)
    active = sp.And(sp.Not(sp.And(Nn < Nmin, V > 0)), sp.Not(sp.And(Nn > Nmax, V < 0)))
    dNdt = sp.Piecewise((-Iion / (A * ldet * 1e-9 * Q * zvo) / 1e26, active), (0, True))
    # state x = ln(N/Nmin)/ln(Nmax/Nmin)
    Nx = Nmin * (Nmax / Nmin) ** x
    f = (dNdt / (Nn * sp.log(Nmax / Nmin)))
    return ModelDef(
        "JART-VCM", "Bengel et al., IEEE TCAS-I 67, 4618 (2020)",
        "10.1109/TCSI.2020.3018502", 2020, "jart",
        [Param("phibn0", 0.18, 0.1, 0.5), Param("eps", 17.0, 10.0, 25.0),
         Param("Ndiscmax", 20.0, 0.001, 1100.0, "log"),
         Param("Ndiscmin", 0.008, 0.0001, 100.0, "log"),
         Param("Nplug", 20.0, 0.001, 100.0, "log"), Param("dWa", 1.35, 0.8, 1.5),
         Param("Rth0", 15.72e6, 1e6, 20e6, "log"), Param("rdet", 45e-9, 5e-9, 100e-9, "log"),
         Param("lcell", 3.0, 2.0, 5.0), Param("ldet", 0.4, 0.1, 5.0, "log"),
         Param("Rtheff_scaling", 0.27, 0.1, 1.0), Param("RTiOx", 650.0, 0.0, 5000.0)],
        {"Isch": Isch, "Rtot": Rtot, "Rdp": Rdisc + Rplug, "T": Tex,
         "f": f, "Nx": Nx},
        note="parameters fitted inside the ranges declared in the published "
             "Verilog-A source; a, nyo, phin, un, epsphib, R0, Rthline, "
             "alphaline at their published defaults; constraint ldet < lcell.")


MODELS = {m.name: m for m in (_joglekar(), _team(), _vteam(), _spku(),
                              _yakopcic(), _dmm(), _jart())}
ORDER = ["Joglekar", "TEAM", "VTEAM", "Stanford-PKU", "Yakopcic", "DMM", "JART-VCM"]


# ---------------------------------------------------------------------------
# Volatile extension: the same model plus one relaxation term
# ---------------------------------------------------------------------------
# dx/dt = f(V, x, ...) - x / tau_r. In every model x = 0 is the high-
# resistance state, so the added term returns the state to it with time
# constant tau_r at any bias, and the model loses its state at 0 V. One
# parameter (tau_r) is added; nothing else changes, and the Python evaluator
# and the ngspice subcircuit are generated from the extended expression.
RELAX = "+relax"
TAU_R = sp.Symbol("tau_r", real=True)


def with_relaxation(md: ModelDef) -> ModelDef:
    ex = dict(md.exprs)
    ex["f"] = md.exprs["f"] - x / TAU_R
    return ModelDef(md.name + RELAX, md.ref, md.doi, md.year, md.kind,
                    list(md.params) + [Param("tau_r", 1.0, 1e-4, 1e3, "log")],
                    ex, note=(md.note + " " if md.note else "") +
                    "volatile variant: dx/dt = f - x/tau_r.", base=md.name)


VOL_ORDER = [m + RELAX for m in ORDER]
MODELS.update({m.name: m for m in (with_relaxation(MODELS[b]) for b in ORDER)})


def base_name(name: str) -> str:
    return name[:-len(RELAX)] if name.endswith(RELAX) else name
