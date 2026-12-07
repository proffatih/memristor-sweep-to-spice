"""
spice_run.py - run a generated subcircuit in stock ngspice and read it back.

Two test benches:
  * drive  : ideal voltage source with the measured PWL waveform across the
             device (the I-V characterisation condition);
  * divider: sinusoidal source -> series load R_L -> device (circuit condition).

Solver settings. A run is tried with the tight tolerances of LADDER[0]; if
ngspice fails, times out or stops before the end time ("timestep too small"),
it is repeated with the looser settings of the next level. A run that does
not reach the end time at any level raises SpiceFailure - a partial run is
never interpolated as if it were complete. The level used is returned.
"""

from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np

from codegen import spice_subckt
from models_v2 import ModelDef


def _pwl(t, v):
    return " ".join(f"{a:.12g} {b:.12g}" for a, b in zip(t, v))


# (name, .options, timeout in s)
LADDER = [
    ("L0", "reltol=1e-6 abstol=1e-18 vntol=1e-9 method=gear maxord=2 itl4=200", 120),
    ("L1", "reltol=1e-4 abstol=1e-15 vntol=1e-7 method=gear maxord=2 itl4=200", 240),
    ("L2", "reltol=1e-3 abstol=1e-12 vntol=1e-6 method=gear maxord=2 itl4=500", 240),
]
# every level: a 1e15 ohm shunt from each node to ground (rshunt) and a
# consistent operating point at t = 0 with the state fixed by .ic, instead of
# 'uic' (which starts internal series nodes at 0 V and can fail at t = 0)
COMMON = "rshunt=1e15"


class SpiceFailure(RuntimeError):
    pass


def _run(deck: str, ncols: int, timeout: float):
    with tempfile.TemporaryDirectory() as d:
        cir = os.path.join(d, "deck.cir")
        out = os.path.join(d, "out.txt")
        with open(cir, "w") as fh:
            fh.write(deck.replace("@OUT@", out))
        r = subprocess.run(["ngspice", "-b", cir], capture_output=True,
                           text=True, timeout=timeout)
        if not os.path.exists(out):
            raise RuntimeError("no output: " + (r.stdout + r.stderr)[-300:])
        a = np.atleast_2d(np.loadtxt(out))
    # wrdata writes (t, v) pairs per vector
    return a[:, 0], [a[:, 2 * k + 1] for k in range(ncols)]


def _opts(tend, n, level, x0):
    dt_max = tend / (n * 20)
    return (f".ic v(xm.xi)={x0:.12g}\n"
            f".options {LADDER[level][1]} {COMMON}\n"
            f".tran {dt_max:.6g} {tend:.12g} 0 {dt_max:.6g}")


def _run_ladder(make_deck, ncols: int, tend: float, levels=None):
    """Run make_deck(level) down the LADDER; return (ts, cols, level name)."""
    why = []
    for lev in (range(len(LADDER)) if levels is None else levels):
        name, _, timeout = LADDER[lev]
        try:
            ts, cols = _run(make_deck(lev), ncols, timeout)
        except subprocess.TimeoutExpired:
            why.append(f"{name}: timeout {timeout}s")
            continue
        except RuntimeError as ex:
            why.append(f"{name}: {str(ex)[:60]}")
            continue
        if ts[-1] < tend * (1 - 1e-6):
            why.append(f"{name}: stopped at {ts[-1] / tend:.3f} of the run")
            continue
        return ts, cols, name
    raise SpiceFailure("; ".join(why))


def drive(md: ModelDef, params: dict, x0: float, t, V, levels=None):
    """Measured-waveform drive; returns I(t), x(t) at the sample instants and
    the solver level used."""
    t = np.asarray(t, float)
    if np.any(np.diff(t) <= 0):
        raise ValueError("time axis must be strictly increasing")
    sub = spice_subckt(md, params, x0)
    pwl = _pwl(t, V)

    def deck(level):
        return f"""* drive bench {md.name}
{sub}
Vin p 0 PWL({pwl})
Xm p 0 MEM
{_opts(t[-1], len(t), level, x0)}
.control
run
wrdata @OUT@ i(Vin) v(Xm.xc)
.endc
.end
"""
    ts, (I, X), lev = _run_ladder(deck, 2, t[-1], levels)
    return -np.interp(t, ts, I), np.interp(t, ts, X), lev


def divider(md: ModelDef, params: dict, x0: float, amp, freq, RL, ncyc=1,
            npts=2000, levels=None):
    """Sine source (amp, freq) -> R_L -> device.
    Returns t, Vin, Vdev, I, x and the solver level used."""
    tend = ncyc / freq
    sub = spice_subckt(md, params, x0)

    def deck(level):
        return f"""* divider bench {md.name}
{sub}
Vin s 0 SIN(0 {amp:.12g} {freq:.12g} 0 0 0)
RL s p {RL:.12g}
Xm p 0 MEM
{_opts(tend, npts, level, x0)}
.control
run
wrdata @OUT@ v(s) v(p) i(Vin) v(Xm.xc)
.endc
.end
"""
    ts, (Vs, Vp, I, X), lev = _run_ladder(deck, 4, tend, levels)
    tg = np.linspace(0, tend, npts)
    return (tg, np.interp(tg, ts, Vs), np.interp(tg, ts, Vp),
            -np.interp(tg, ts, I), np.interp(tg, ts, X), lev)
