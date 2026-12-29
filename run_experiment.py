#!/usr/bin/env python3
"""Run the full synthetic diacritization experiment.

Writes results/results.json and the three charts in docs/images/, then
prints the headline table.  All data is synthetic (see README).
"""

from sindhi_diacritization.experiment import format_report, run_experiment

if __name__ == "__main__":
    print(format_report(run_experiment()))
