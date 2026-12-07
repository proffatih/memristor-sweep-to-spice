#!/bin/bash
# Everything after the benchmark fits (results_v2/fits), in order.
# Usage: bash run_all_after_fits.sh   (from the code/ folder)
set -euo pipefail
cd "$(dirname "$0")"
export MEMBENCH_PROCS=${MEMBENCH_PROCS:-14}
P=$MEMBENCH_PROCS
step() { echo "=== $1 $(date +%T)"; }
# step 5: export check, refit of failing exports with a stiffness bound, final set
step equivalence-pass1;   python3 run_equivalence.py --fits results_v2/fits --out equivalence_pass1.csv
step refit-list;          python3 make_final.py pairs
step refit-bounded;       python3 run_v2.py --procs "$P" --pairs results_v2/refit_pairs.csv --max-rate 1e9 --out results_v2/fits_bounded
step equivalence-bounded; python3 run_equivalence.py --fits results_v2/fits_bounded --out equivalence_bounded.csv
step assemble;            python3 make_final.py assemble
step still-fail-diag;     python3 run_still_fail_diag.py
step subcircuits;         python3 export_subcircuits.py
# fit tables: first-pass fits and the final set
step analyse-primary;     python3 analyse_v2.py --fits results_v2/fits --table fits_table_primary.csv
step analyse-final;       python3 analyse_v2.py
# optimizer-limit check on TiO2 (same recipe, 4x budget)
step effort4-fit;         python3 run_v2.py --procs "$P" --cls TiO2 --effort 4 --out results_v2/fits_effort4
step effort4-tab;         python3 analyse_v2.py --fits results_v2/fits_effort4 --table effort4_table.csv
# step 6: use checks on the final set
step circuit;             python3 run_circuit.py
step transfer;            python3 run_transfer.py
step kinetics;            python3 run_kinetics.py
step numbers;             python3 make_numbers.py
step figures;             python3 make_fig_workflow.py && python3 make_figs_v3.py
step done
