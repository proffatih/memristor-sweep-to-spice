#!/bin/bash
# Volatile class (halide perovskite): the seven models and their +relax
# variants, through the same steps 4-5 as the main benchmark, then the test
# against measured pulse responses. Results in results_v2/vol/.
# Usage: bash run_volatile.sh   (from the code/ folder; fits are resumable)
set -euo pipefail
cd "$(dirname "$0")"
export MEMBENCH_PROCS=${MEMBENCH_PROCS:-14}
export MEMBENCH_RES="$PWD/results_v2/vol"
P=$MEMBENCH_PROCS
V=$MEMBENCH_RES
step() { echo "=== $1 $(date +%T)"; }
step fits;                python3 run_v2.py --set volatile --procs "$P" --out "$V/fits"
step equivalence-pass1;   python3 run_equivalence.py --fits "$V/fits" --out equivalence_pass1.csv
step refit-list;          python3 make_final.py pairs
step refit-bounded;       python3 run_v2.py --set volatile --procs "$P" --pairs "$V/refit_pairs.csv" --max-rate 1e9 --out "$V/fits_bounded"
step equivalence-bounded; python3 run_equivalence.py --fits "$V/fits_bounded" --out equivalence_bounded.csv
step assemble;            python3 make_final.py assemble
step subcircuits;         python3 export_subcircuits.py
step analyse;             python3 analyse_v2.py
step pulses;              python3 run_pulse_vol.py
step done
