"""Every choice that affects a number in the results lives here."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("GOBIG_ROOT", Path.cwd()))
DATA = Path(os.environ.get("GOBIG_DATA", ROOT / "data"))
RESULTS = Path(os.environ.get("GOBIG_RESULTS", ROOT / "results"))

# --- SAML-D -----------------------------------------------------------------
SAMLD_KAGGLE = "berkanoztas/synthetic-transaction-monitoring-dataset-aml"
# Which rows train and which are scored. `val_start` begins the last training month, used only
# for LightGBM early stopping. Choices about features and metrics are made on "june", which lies
# inside the training period of "test". Results are reported on "test".
SAMLD_PERIODS = {
    "june": {"val_start": "2023-05-01", "test_start": "2023-06-01", "test_end": "2023-07-01"},
    "test": {"val_start": "2023-06-01", "test_start": "2023-07-01", "test_end": "2023-08-24"},
}

# Test rows sent to the API: every positive in the window, plus this many randomly drawn
# negatives, each weighted so the sample stands for the whole window. Sized with LightGBM so that
# 95% of sampling errors in AP stay below 0.007 (results/samld_test_size.csv). With the 1,813
# positives this is just under TabPFN-4's limit of 1,000,000 test rows per request.
SAMLD_TEST_NEGATIVES = 998_000
SAMLD_TEST_SEED = 20230701

# Share of the window an analyst reviews, and share of the laundering they want to catch.
REVIEW_BUDGETS = (0.001, 0.005, 0.01)
CATCH_TARGETS = (0.5, 0.8, 0.9, 0.95)
# The headline metric is AP. The plain-language workload metric is the number of transfers an
# analyst must check, best first, to catch 90% of the laundering. It was chosen on June with
# LightGBM, before any TabPFN result (results/samld_june_workload.csv): recall at a 1% budget was
# already at its ceiling, and the 80% and 95% targets varied far more by seed. It is always shown
# split into cases the simulator shortcut flags and the rest (`by_case` in every run's metrics),
# because with LightGBM nearly all of its 1M -> full saving came from the flagged cases.
HEADLINE_METRIC = "ap"
WORKLOAD_METRIC = "alerts_to_catch_0.9"

# --- Sizes and seeds ----------------------------------------------------------
FULL = 0  # sentinel: every training row
SIZES = (100_000, 300_000, 1_000_000, 3_000_000, FULL)
SEEDS = (0, 1, 2)
TABPFN35_MAX_ROWS = 1_000_000
