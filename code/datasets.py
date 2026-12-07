"""
datasets.py - measured I-V loops used by the v2 benchmark, with REAL time axes.

Every loop is returned as a dict
    {"device", "material", "acq", "cycle", "t", "V", "I", "source"}
with t in seconds taken from the instrument record (not a synthetic axis).

Sources
-------
TiO2 (Ti/TiO2/Ti on SiO2, +/-7 V sweeps): two independent acquisitions,
    9 + 10 = 19 loops. A third file (xlsx) is a spreadsheet export of the
    9-cycle acquisition (identical V, I values) and is therefore not used.
ZnO (wafer SPT438, devices 101-108, bipolar sweeps of +/-0.7 to +/-1.5 V,
    0.18 s per step): 2 + 1 + 1 + 5 + 1 + 1 + 1 + 1 = 13 loops from eight
    devices on one wafer (cycle-to-cycle on 101/104, device-to-device across
    all eight). These devices belong to the population of the published ZnO
    PUF study (doi:10.1016/j.mssp.2026.111070), which reported their switching
    statistics and conduction mechanisms but fitted no compact model. The instrument compliance (0.3-0.4 mA) is reached near
    the positive peak; compliance-limited points are flagged in `icc`.
"""

from __future__ import annotations

import os
import numpy as np

# Own measurements: data/own/{tio2,zno} inside the repository (the folders can
# be overridden with the MEMBENCH_TIO2 / MEMBENCH_ZNO environment variables).
_OWN = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                    "data", "own")
TIO2_DIR = os.environ.get("MEMBENCH_TIO2", os.path.join(_OWN, "tio2"))
ZNO_DIR = os.environ.get("MEMBENCH_ZNO", os.path.join(_OWN, "zno"))

TIO2_FILES = [
    ("Ti_Tio2_Ti_sio2__20_1ar_o2__-7_-__7_138_point_9_cyle.asc", "A1", 9, 276),
    ("16_05_2022__-7_7_10_cycle_125_pnt.asc", "A2", 10, 250),
]
ZNO_DEVICES = ["101", "102", "103", "104", "105", "106", "107", "108"]


def _read_asc(path):
    rows = []
    in_data = False
    with open(path, encoding="latin1") as fh:
        for line in fh:
            if line.startswith("[[DATA]]"):
                in_data = True
                continue
            if not in_data:
                continue
            p = line.split()
            try:
                rows.append([float(p[0]), float(p[1]), float(p[2])])
            except (ValueError, IndexError):
                continue
    return np.array(rows)


def load_tio2():
    loops = []
    for fname, acq, ncyc, ppc in TIO2_FILES:
        a = _read_asc(os.path.join(TIO2_DIR, fname))
        for k in range(ncyc):
            seg = a[k * ppc:(k + 1) * ppc]
            if len(seg) < ppc:
                break
            t = seg[:, 2] - seg[0, 2]
            loops.append({"device": f"TiO2-{acq}", "material": "TiO2",
                          "acq": acq, "cycle": k + 1, "t": t,
                          "V": seg[:, 0].copy(), "I": seg[:, 1].copy(),
                          "source": fname})
    return loops


def _read_dat(path):
    cycles, cur = [], []
    with open(path, encoding="latin1") as fh:
        for line in fh:
            if "DONGU" in line:
                if cur:
                    cycles.append(np.array(cur))
                cur = []
                continue
            p = line.strip().split(",")
            try:
                cur.append([float(p[0]), float(p[1]), float(p[2])])
            except (ValueError, IndexError):
                continue
    if cur:
        cycles.append(np.array(cur))
    return cycles


def load_zno(devices=ZNO_DEVICES):
    loops = []
    for d in devices:
        fname = f"SPT438_{d}_V 1_MEM.DAT"
        for k, c in enumerate(_read_dat(os.path.join(ZNO_DIR, fname))):
            t = c[:, 2] - c[0, 2]
            icc = float(np.max(np.abs(c[:, 1])))
            loops.append({"device": f"ZnO-{d}", "material": "ZnO", "icc": icc,
                          "acq": f"SPT438_{d}", "cycle": k + 1, "t": t,
                          "V": c[:, 0].copy(), "I": c[:, 1].copy(),
                          "source": fname})
    return loops


def load_all():
    return load_tio2() + load_zno()


if __name__ == "__main__":
    for lp in load_all():
        dt = np.diff(lp["t"])
        print(f"{lp['device']:10s} c{lp['cycle']:2d} n={len(lp['V']):4d} "
              f"T={lp['t'][-1]:7.2f}s dt_med={np.median(dt):.3f} "
              f"mono={np.all(dt > 0)} V0={lp['V'][0]:+.2f} "
              f"Vmax={lp['V'].max():+.2f} Vmin={lp['V'].min():+.2f} "
              f"|I|max={np.abs(lp['I']).max():.2e}")


# ---------------------------------------------------------------------------
# Open third-party datasets (CC BY 4.0), downloaded unchanged to data/open_raw
# ---------------------------------------------------------------------------
OPEN_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                        "data", "open_raw")
HFOX_DT = 1.0e-2   # s per step: the B1500 files carry no time column (assumed)


def load_hfox():
    """TU Delft forming-free HfOx (4TU, doi:10.4121/006465f2-1fed-4062-8bd7-
    28e290459b3b, CC BY 4.0): 10 cycles, each a RESET sweep followed by a SET
    sweep, 1 mA compliance. One loop = RESET + SET of the same cycle count."""
    path = os.path.join(OPEN_DIR, "hfox", "10_cycles.csv")
    blocks, cur, kind, count = [], None, None, None
    with open(path, encoding="utf-8-sig") as fh:
        for line in fh:
            p = [s.strip() for s in line.strip().split(",")]
            if p[0] == "I/V Sweep":
                if cur:
                    blocks.append((kind, count, np.array(cur)))
                kind, cur = p[1], []
                continue
            if p[0] == "Count":
                count = int(p[1])
                continue
            try:
                cur.append([float(p[1]), float(p[2])])
            except (ValueError, IndexError):
                continue
    if cur:
        blocks.append((kind, count, np.array(cur)))
    loops = []
    for c in sorted({b[1] for b in blocks}, reverse=True):
        rs = [b[2] for b in blocks if b[1] == c and b[0] == "RESET"]
        st = [b[2] for b in blocks if b[1] == c and b[0] == "SET"]
        if not rs or not st:
            continue
        a = np.vstack([rs[0], st[0]])
        t = np.arange(len(a)) * HFOX_DT
        loops.append({"device": "HfOx-TUD", "material": "HfOx", "acq": "TUD",
                      "cycle": 11 - c, "t": t, "V": a[:, 0], "I": a[:, 1],
                      "icc": 1e-3, "time_assumed": True,
                      "source": "10_cycles_1.5V_-1.5V_ff_2.4V_25degree_a_1mAcc_best.csv"})
    return loops


def monotonic_time(t_raw):
    """Join segments whose time restarts at zero into one increasing axis.

    The Ag/MoS2 files record each sweep as four segments (0 -> +V, +V -> 0,
    0 -> -V, -V -> 0), each with its own clock starting at 0; the junction
    voltage is measured twice. Each new segment is placed one sampling
    interval (the median step of the file) after the end of the previous one.
    """
    t_raw = np.asarray(t_raw, float)
    d = np.diff(t_raw)
    step = float(np.median(d[d > 0]))
    t = t_raw.copy()
    off = 0.0
    for i in range(1, len(t)):
        if t_raw[i] <= t_raw[i - 1]:
            off = t[i - 1] + step - t_raw[i]
        t[i] = t_raw[i] + off
    return t


def load_agmos2():
    """Ag/MoS2/Au (Zenodo 17481788, CC BY 4.0): one timed sweep per device,
    recorded as four segments whose clocks restart (see monotonic_time)."""
    import openpyxl
    wb = openpyxl.load_workbook(os.path.join(OPEN_DIR, "agmos2",
                                             "ReRAM-IVcharacteristic.xlsx"),
                                read_only=True, data_only=True)
    loops = []
    for s in wb.sheetnames:
        rows = []
        for r in wb[s].iter_rows(min_row=2, values_only=True):
            try:
                rows.append([float(r[0]), float(r[1]), float(r[2])])
            except (TypeError, ValueError, IndexError):
                continue
        a = np.array(rows)
        if len(a) < 50:
            continue
        loops.append({"device": f"AgMoS2-{s.replace('.csv', '')}",
                      "material": "Ag/MoS2", "acq": s, "cycle": 1,
                      "t": monotonic_time(a[:, 0] - a[0, 0]), "V": a[:, 1],
                      "I": a[:, 2], "source": "ReRAM-IVcharacteristic.xlsx"})
    return loops


def qc_loop(lp, min_abs_v=1.0, min_hyst_dec=1.0, max_cc_frac=0.5):
    """Pre-declared inclusion criteria for third-party loops (applied before
    any fitting): both polarities swept to |V| >= min_abs_v, a hysteresis of at
    least min_hyst_dec decades somewhere in the loop, less than max_cc_frac of
    samples on a flat compliance plateau, and the sweep returns to ~0 V."""
    V, I = lp["V"], lp["I"]
    if V.max() < min_abs_v or V.min() > -min_abs_v:
        return False, "range"
    if abs(V[-1]) > 0.05 * np.max(np.abs(V)):
        return False, "open"
    ip, ineg = detect_compliance(V, I)
    on_cc = np.zeros(len(I), bool)
    if ip > 0:
        on_cc |= (V > 0) & (np.abs(I) >= 0.98 * ip)
    if ineg > 0:
        on_cc |= (V < 0) & (np.abs(I) >= 0.98 * ineg)
    cc = float(np.mean(on_cc))
    if cc >= max_cc_frac:
        return False, "compliance"
    # hysteresis: compare |I| on the two passes through the same voltage bin
    best = 0.0
    for sgn in (1, -1):
        sel = np.where(sgn * V > 0.1 * min_abs_v)[0]
        if len(sel) < 6:
            continue
        for v0 in np.linspace(0.2, 0.9, 8) * min_abs_v * sgn:
            idx = np.where(np.abs(V - v0) < 0.04 * min_abs_v)[0]
            if len(idx) >= 2:
                a = np.abs(I[idx]) + 1e-13
                best = max(best, np.log10(a.max() / a.min()))
    if best < min_hyst_dec:
        return False, f"hyst {best:.2f}"
    return True, f"hyst {best:.2f} cc {cc:.2f}"


def load_agmos2_qc():
    out = []
    for lp in load_agmos2():
        ok, why = qc_loop(lp)
        lp["qc"] = why
        if ok:
            out.append(lp)
    return out


def detect_compliance(V, I, rel=2e-3, min_run=5):
    """Per-polarity compliance level from flat plateaus: >= min_run consecutive
    samples whose |I| changes by < rel while V keeps changing. Returns
    (icc_pos, icc_neg); 0 where no plateau exists."""
    out = []
    for sgn in (1, -1):
        a = np.abs(I)
        levels = []
        run = 1
        for k in range(1, len(I)):
            same = (sgn * V[k] > 0 and sgn * V[k - 1] > 0 and
                    abs(a[k] - a[k - 1]) <= rel * max(a[k], 1e-15) and
                    abs(V[k] - V[k - 1]) > 0 and a[k] > 1e-9)
            if same:
                run += 1
                if run == min_run:
                    levels.append(a[k])
            else:
                run = 1
        out.append(float(np.median(levels)) if levels else 0.0)
    return out[0], out[1]


# ---------------------------------------------------------------------------
# Volatile class: MAPbBr3 halide-perovskite cells (Gonzales, Bou, Guerrero,
# Bisquert, J. Phys. Chem. Lett. 15, 6496 (2024); data Zenodo 12656947,
# CC BY 4.0). FTO/PEDOT:PSS/MAPbBr3/Au. The archive is unpacked by
# download_data.sh into data/open_raw/perovskite/extracted/.
# ---------------------------------------------------------------------------
PVK_DIR = os.path.join(OPEN_DIR, "perovskite", "extracted")
PVK_RATE = 1.0          # V/s: stated in the source article for Fig. 2a; assumed for Fig. 2c
PVK_PULSE_V = (0.4, 0.8, 1.2)   # Fig. 6: single 5 s pulse vs 20 x 200 ms, period 250 ms, 0 V between
PVK_TRAIN = dict(n=20, width=0.2, period=0.25)
PVK_SINGLE = 5.0
PVK_DELAY = 0.05        # s at 0 V before the first pulse (from the recorded current; same in all six files)


def _num(s):
    try:
        return float(s)
    except ValueError:
        return np.nan


def _pvk_cols(name, skip):
    rows = []
    with open(os.path.join(PVK_DIR, name), encoding="latin1") as fh:
        for i, line in enumerate(fh):
            if i >= skip and line.strip():
                rows.append(line.rstrip("\n").split("\t"))
    nc = max(len(r) for r in rows)
    return np.array([[_num(r[j]) if j < len(r) else np.nan for j in range(nc)] for r in rows])


def _sweep_time(V):
    """Time axis of a constant-rate sweep: t = (sum of |dV|) / rate. The
    source files carry voltage and current only. The article states 1 V/s for
    the five-cycle sweep (Fig. 2a); the same rate is assumed for the 20-cell
    sweeps (Fig. 2c), whose rate is not stated."""
    return np.concatenate([[0.0], np.cumsum(np.abs(np.diff(V)))]) / PVK_RATE


def load_perovskite():
    """25 loops: 5 consecutive cycles of one device (Fig. 2a, 2.44 mV steps)
    and one cycle of each of 20 devices (Fig. 2c, 20 mV steps). Samples whose
    current is missing in the file ('--') are dropped after the time axis is
    built from the full voltage sequence."""
    loops = []
    a = _pvk_cols(os.path.join("Figure 2", "Fig2a.txt"), 2)
    for s in range(1, 6):
        b = a[a[:, 2] == s]
        t = _sweep_time(b[:, 0])
        keep = np.isfinite(b[:, 1])
        loops.append({"device": "PVK-A", "material": "Perovskite", "acq": "Fig2a",
                      "cycle": s, "t": t[keep], "V": b[keep, 0], "I": b[keep, 1],
                      "n_missing": int((~keep).sum()), "source": "Figure 2/Fig2a.txt"})
    c = _pvk_cols(os.path.join("Figure 2", "Fig2c.txt"), 3)
    for d in range(c.shape[1] // 2):
        V, I = c[:, 2 * d], c[:, 2 * d + 1]
        m = np.isfinite(V)
        V, I = V[m], I[m]
        t = _sweep_time(V)
        keep = np.isfinite(I)
        loops.append({"device": f"PVK-D{d + 1:02d}", "material": "Perovskite",
                      "acq": "Fig2c", "cycle": 1, "t": t[keep], "V": V[keep],
                      "I": I[keep], "n_missing": int((~keep).sum()),
                      "source": "Figure 2/Fig2c.txt"})
    return loops


def load_perovskite_pulses():
    """Measured current under the Fig. 6 protocols: for each amplitude, a
    train of 20 pulses (200 ms, period 250 ms, 0 V between) and a single 5 s
    pulse. Returns {Va: {"train": (t, I), "single": (t, I)}}."""
    out = {}
    for va, f in zip(PVK_PULSE_V, ("Fig6a.txt", "Fig6c.txt", "Fig6e.txt")):
        a = _pvk_cols(os.path.join("Figure 6", f), 3)
        rec = {}
        for j, kind in ((0, "train"), (2, "single")):
            m = np.isfinite(a[:, j]) & np.isfinite(a[:, j + 1])
            rec[kind] = (a[m, j], a[m, j + 1])
        out[va] = rec
    return out


def pvk_protocol(kind, va, t):
    """Applied voltage of a Fig. 6 protocol at times t (first pulse at PVK_DELAY)."""
    t = np.asarray(t, float) - PVK_DELAY
    if kind == "single":
        return np.where((t >= 0) & (t <= PVK_SINGLE), va, 0.0)
    k = np.floor(t / PVK_TRAIN["period"])
    on = (t - k * PVK_TRAIN["period"]) < PVK_TRAIN["width"]
    return np.where(on & (k >= 0) & (k < PVK_TRAIN["n"]), va, 0.0)
