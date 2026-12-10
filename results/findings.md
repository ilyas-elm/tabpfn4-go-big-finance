# Recorded findings: SAML-D with LightGBM

Written by `python -m gobig.findings` from the CSV files in this folder. Each line names the file and row it comes from. Unless marked June, numbers are on the test window: 1 July to 23 August 2023, 1,558,821 transfers, 1,813 of them laundering. Full size is 7,946,031 training rows. Intervals are 95% bootstrap intervals that resample sending accounts and seeds; a change is called measurable only when its interval excludes zero.

## Metrics

- The headline metric is AP (average precision). The workload metric is the number of alerts an analyst must check, best first, to catch 90% of the laundering. It was chosen on June, before any TabPFN result, because it was the least noisy target that could still move (seed SD at 1M rows: 36, against 128 for 80% and 620 for 95%). `samld_june_workload.csv`, rows `alerts_to_catch_*`.

## Where LightGBM stops improving (sending bank's view)

- 1M → full: AP 0.757 → 0.814, change +0.057 (95% CI +0.037 to +0.077; measurable). Alerts to catch 90%: 4,367 → 3,520, change −848 (95% CI −1,472 to −281; measurable). `samld_lightgbm_gain.csv`, feature_set `sender_view`, from_rows 1000000.
- 3M → full: AP 0.813 → 0.814, change +0.002 (95% CI −0.013 to +0.019; not measurable). Alerts to catch 90%: 3,454 → 3,520, change +66 (95% CI −328 to +400; not measurable). `samld_lightgbm_gain.csv`, feature_set `sender_view`, from_rows 3000000.

LightGBM gains measurably from 1M rows to full, but not from 3M rows to full: it stops improving at about 3M rows. This is LightGBM with fixed settings; it says nothing about where TabPFN-4 stops improving.

## The 1M → full workload saving, split by case type

Rule-caught cases are the laundering transfers flagged by the simulator shortcut (a first-ever transfer between two accounts that were both already active). `samld_leak_check.csv`, rule `shortcut`.

- Rule-caught cases (1,255): alerts to catch 90% 4,527 → 3,145, change −1,382 (95% CI −1,903 to −699; measurable). AP on these cases alone 0.619 → 0.705, change +0.086 (95% CI +0.056 to +0.115; measurable).
- Other cases (558): alerts to catch 90% 1,825 → 1,711, change −114 (95% CI −592 to +1,056; not measurable). AP on these cases alone 0.801 → 0.864, change +0.063 (95% CI +0.034 to +0.093; measurable).
- Rule-caught cases are 69% of the cases and give 79% of the AP gain (95% CI 70% to 87%). The stop rule set before the check (at least 90% of the gain from rule-caught cases, or no measurable gain in the others) was not met. `samld_leak_verdict.csv`, rule `shortcut`.

Most of the workload saving comes from cases that the simulator's quirk makes easier. On the other cases the saving is too small to measure, even though their AP rises.

## What the model can see decides whether more rows help

AP on the whole test window, mean of three seeds (lowest to highest). `samld_curve.csv`, model `lightgbm`, columns `window_ap*`.

| What the model sees | 0.1M | 0.3M | 1M | 3M | full |
|---|---|---|---|---|---|
| both accounts' history | 0.990 (0.974–0.999) | 0.999 (0.998–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) | 1.000 (1.000–1.000) |
| sending bank's view (main setup) | 0.439 (0.412–0.463) | 0.642 (0.612–0.675) | 0.757 (0.748–0.772) | 0.813 (0.807–0.818) | 0.814 (0.805–0.832) |
| sending bank's view without the six 'is this payee new?' features |  |  | 0.459 (0.449–0.471) |  | 0.548 (0.538–0.555) |
| the transfer alone | 0.018 (0.004–0.044) | 0.070 (0.057–0.078) | 0.086 (0.085–0.087) | 0.100 (0.097–0.102) | 0.103 (0.103–0.104) |
