# Grid-dependent decisions about temporal averaging in periodic transport simulations

Da Lin, Yi Zha, Shuting Wu, Yimeng Li and Yu Zhang

This release contains finite-volume transport solvers and archived observations for the double gyre and switching rolls. The analysis integrates disagreement over error tolerances for each source and counts refinement once per batch. All 192 transfer histories agree at 10% tolerance. Across 5% to 15%, 83 have a positive reversal width and the integrated disagreement is 1.13494%.

## Reproduce the comparisons from the archived data

Run from the repository root with Python 3.11 or newer. Keep assertions enabled. The replay uses the measured timing data and does not solve the PDE.

    python -m pip install -r requirements.txt
    shasum -a 256 -c MANIFEST.sha256
    python replay.py
    python sensitivity.py
    python analysis.py

The first script checks calibration, policy decisions and rounded table entries against data/check_values.json. The second verifies 32 batch deletions, two full designs and eight timing comparisons. The third writes three plots to figures/ and regenerates coverage.csv. Run the checksum check before regeneration. On Linux sha256sum can replace shasum -a 256.

## Optional solver runs

These commands can take substantial time. They write new curves and timing files under results/ without changing data/. The comparison scripts use data/ to retain the original budgets. New hardware and library versions can change timings and budget-matched scales. No full spatial fields are archived.

    mkdir -p results
    export PYTHONPATH="$PWD"
    python experiments/exp24_timing.py
    python experiments/exp25_timing.py
    python experiments/exp25_design.py
    python experiments/exp25_refine.py
    python experiments/exp27_timing.py
    python experiments/exp27_design.py

## Design and data dictionary

Calibration uses the first 20 double-gyre configurations and checks the next eight. See experiments/exp24_timing.py for the parameter products. For both transfer families the patch center, width, diffusivity and amplitude vary in that order, with amplitude fastest. The six source centers are in temporal_homog/gyre.py. The transfer parameters and grid levels are in experiments/exp25_design.py.

The prefix exp24 denotes calibration and checking. Flow indices follow the
first three design rows in sequence, varying A fastest, then P, then D.
Steps 25 and 27 denote the double gyre and switching rolls. The transfer
indices follow the order of the Cartesian product in the article, starting
at zero. Each flow array stores grid (S, M, F, H, plus the reverse-path
grid in step 24), model (averaged, resolved), source and sample time.
Forward SDIRK histories use flow keys in the reference archives. Doubled CN
uses flow keys in exp25_refined and extra keys in exp27_reference.

In exp27_flows and exp27_summary, cn, ref and deep are fractions relative
to fine CN, forward SDIRK and doubled CN. The last is available on a subset.
The columns cost and wall distinguish estimated interval-average seconds
from measured seconds at 10 percent. Timing files contain individual passes.
The component files retain medians and sample counts.

In batch_deletions.csv, omitted = -1 denotes the full design. Each remaining
row excludes all six sources in one batch. budget_s is the remaining split
cost. The scale columns give the common half-width and the multiplier of A/D.
Loss columns ending in _pct are percentages over tolerances from 5 to 15
percent. In timing_check.csv, signed_error_pct is 100 times the difference
between the component estimate and the measured total divided by that total.
Both use the same runs at a tolerance of 10 percent.

## Citation and licensing

Cite the five authors above, this title and release v1.0.0. Code is available under the [MIT license](LICENSE). All files in data/ and coverage.csv are distributed under [CC BY 4.0](data/LICENSE.txt). The software license in the repository metadata applies to code.
