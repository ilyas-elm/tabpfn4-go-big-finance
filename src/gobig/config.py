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

# Test rows sent to the API: every positive in the window, plus a random sample of negatives,
# each weighted so the sample stands for the whole window. A smaller sample is inside a larger one.
# The API price grows with the square of (training rows + test rows), so the token budget sets
# the size (decided 2026-12-10): 200,000 negatives, or 120,000 if the quota stays at 5M tokens.
# Neither meets the target fixed before prices were known (95% of AP errors below 0.007, met by
# 998,000 negatives); results/samld_test_size.csv gives the error of each size.
SAMLD_TEST_SETTINGS = {"default": 200_000, "fallback": 120_000}
SAMLD_TEST_SETTING = os.environ.get("GOBIG_SAMLD_TEST", "default")
SAMLD_TEST_NEGATIVES = SAMLD_TEST_SETTINGS[SAMLD_TEST_SETTING]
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

# --- HMDA 2023 ------------------------------------------------------------------
# Rows of the test pool sent to the API, per task. Sized with LightGBM (results/hmda_test_size.csv).
# API test sets. The size check (results/hmda_test_size.csv) gives 200k for both. Denial is fixed at
# 100k for every run, decided before any TabPFN result, so that two fits at 1M+ rows fit in 5M tokens.
HMDA_TEST_ROWS = {"denial": 100_000, "rate": 200_000}
HMDA_REVIEW_SHARES = (0.10, 0.25)  # share of applications reviewed, riskiest first
HMDA_RATE_BANDS_BP = (12.5, 25, 50)  # "priced within" this many basis points

# --- Sizes and seeds ----------------------------------------------------------
FULL = 0  # sentinel: every training row
SIZES = (100_000, 300_000, 1_000_000, 3_000_000, FULL)
SEEDS = (0, 1, 2)
TABPFN35_MAX_ROWS = 1_000_000
