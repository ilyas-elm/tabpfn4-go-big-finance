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

# Recorded findings: HMDA 2023 with LightGBM

Decided 2023 mortgage applications, split at random once: a test pool, a choice set for choosing metrics, and training rows. Denial: 6,996,607 training rows, test pool 498,945, of which 24.9% were denied. Interest rate: originated loans only, 4,791,256 training rows, test pool 342,052, average rate 7.03%. A small lender, or small county, has fewer than 1,000 decided applications in 2023 (11.0% and 8.8% of test applications). `hmda_split.csv`.

Labels are lenders' decisions and prices, not ground truth about borrowers. Numbers below are on the whole test pool. Intervals are 95% bootstrap intervals that resample applications and seeds; a change is called measurable only when its interval excludes zero.

## Metrics and test-set size, fixed before any TabPFN result

- Denial: headline AP. Plain-language metric: decisions called right, share of applications where the model's call matches the lender's decision, calling an application denied when its predicted chance of denial is 50% or more. It is the candidate whose 1M → full change on the choice set was largest against its spread across seeds (48 seed SDs; `precision@0.1` 26, `recall@0.1` 26, `recall@0.25` 23, `reviews_to_catch_0.8` 29). Test-set size rule: 200,000 rows, the smallest size tried whose 95% sampling error in AP (0.0019) is below the target (0.0020). `hmda_choice_workload.csv`, `hmda_test_size.csv`.
- Denial API test set: fixed at 100,000 rows instead, before any TabPFN result, to fit the token allowance. The sampling error in AP is then 0.0036, above the target. `hmda_test_size.csv`.
- LightGBM's 1M → full gain for small lenders is still measurable on that test set with one seed per size: +0.050 to +0.056 AP across the three seeds, lowest interval end +0.042 (11,001 small-lender applications, 1,614 denied). `hmda_100k_check.csv`.
- Rate: headline RMSE. Plain-language metric: average error, the average gap between the predicted and the actual interest rate, in basis points (100 bp = one percentage point). It is the candidate whose 1M → full change on the choice set was largest against its spread across seeds (43 seed SDs; `within_25bp` 24, `within_50bp` 35, `within_12.5bp` 19, `median_error_bp` 42). Test-set size rule: 200,000 rows, the smallest size tried whose 95% sampling error in RMSE (0.31 bp) is below the target (0.50 bp). `hmda_choice_workload.csv`, `hmda_test_size.csv`.
- Rate API test set: fixed at 100,000 rows instead, before any TabPFN result, to fit the token allowance. The sampling error in RMSE is then 0.63 bp, above the target. `hmda_test_size.csv`.
- Calling every application approved scores 75.1% on decisions called right, so that metric starts high. `hmda_split.csv`.
- No single field gives the answer away. Best single field for denial: `dti`, AP 0.559 (2.24× the denial rate). For the rate: `lei`, R² 0.33. `hmda_single_feature.csv`.

## Where LightGBM stops improving: denial

- 1M → full, all applications: AP 0.834 → 0.854, change +0.020 (95% CI +0.019 to +0.020; measurable, better). Decisions called right: 88.2% → 89.0%, change +0.8 points (95% CI +0.7 points to +0.8 points; measurable, better). `hmda_lightgbm_gain.csv`, task `denial`, from_rows 1000000, rows `all`.
- 1M → full, small lenders: AP 0.634 → 0.691, change +0.057 (95% CI +0.053 to +0.061; measurable, better). Decisions called right: 89.7% → 90.6%, change +0.9 points (95% CI +0.8 points to +1.1 points; measurable, better). `hmda_lightgbm_gain.csv`, task `denial`, from_rows 1000000, rows `small_lender`.
- 1M → full, small counties: AP 0.832 → 0.852, change +0.020 (95% CI +0.019 to +0.022; measurable, better). Decisions called right: 87.0% → 87.8%, change +0.9 points (95% CI +0.7 points to +1.0 points; measurable, better). `hmda_lightgbm_gain.csv`, task `denial`, from_rows 1000000, rows `small_county`.
- 3M → full, all applications: AP 0.846 → 0.854, change +0.008 (95% CI +0.007 to +0.008; measurable, better). Decisions called right: 88.6% → 89.0%, change +0.3 points (95% CI +0.3 points to +0.4 points; measurable, better). `hmda_lightgbm_gain.csv`, task `denial`, from_rows 3000000, rows `all`.
- 3M → full, small lenders: AP 0.666 → 0.691, change +0.025 (95% CI +0.023 to +0.028; measurable, better). Decisions called right: 90.2% → 90.6%, change +0.4 points (95% CI +0.3 points to +0.5 points; measurable, better). `hmda_lightgbm_gain.csv`, task `denial`, from_rows 3000000, rows `small_lender`.
- 3M → full, small counties: AP 0.843 → 0.852, change +0.008 (95% CI +0.007 to +0.010; measurable, better). Decisions called right: 87.4% → 87.8%, change +0.4 points (95% CI +0.2 points to +0.5 points; measurable, better). `hmda_lightgbm_gain.csv`, task `denial`, from_rows 3000000, rows `small_county`.

On AP, LightGBM is still improving at full size: the gain from 3M rows to full is measurable.
The gain from 3M rows to full is 40% of the gain from 1M rows to full.
From 1M rows to full, small lenders gain more than all applications on this metric (0.057 against 0.020; the intervals do not overlap). They also start further behind (0.634 against 0.834 at 1M rows).
This is LightGBM with fixed settings; it says nothing about where TabPFN-4 stops improving.

AP on the whole test pool by training rows, mean of three seeds (lowest to highest). `hmda_curve.csv`, task `denial`, model `lightgbm`, columns `pool_*`.

| Applications | 0.1M | 0.3M | 1M | 3M | full |
|---|---|---|---|---|---|
| all applications | 0.802 (0.802–0.802) | 0.820 (0.819–0.820) | 0.834 (0.834–0.835) | 0.846 (0.846–0.846) | 0.854 (0.854–0.854) |
| small lenders | 0.580 (0.578–0.581) | 0.604 (0.603–0.607) | 0.634 (0.631–0.637) | 0.666 (0.664–0.668) | 0.691 (0.691–0.692) |
| small counties | 0.800 (0.800–0.801) | 0.817 (0.816–0.817) | 0.832 (0.832–0.832) | 0.843 (0.843–0.844) | 0.852 (0.851–0.852) |

## Where LightGBM stops improving: interest rate

- 1M → full, all applications: RMSE 78.1 bp → 73.1 bp, change −5.0 bp (95% CI −5.2 bp to −4.8 bp; measurable, better). Average error: 57.0 bp → 53.5 bp, change −3.5 bp (95% CI −3.6 bp to −3.4 bp; measurable, better). `hmda_lightgbm_gain.csv`, task `rate`, from_rows 1000000, rows `all`.
- 1M → full, small lenders: RMSE 93.0 bp → 82.5 bp, change −10.5 bp (95% CI −11.3 bp to −9.8 bp; measurable, better). Average error: 66.9 bp → 59.5 bp, change −7.3 bp (95% CI −7.7 bp to −7.0 bp; measurable, better). `hmda_lightgbm_gain.csv`, task `rate`, from_rows 1000000, rows `small_lender`.
- 1M → full, small counties: RMSE 81.4 bp → 75.5 bp, change −5.9 bp (95% CI −6.4 bp to −5.3 bp; measurable, better). Average error: 59.4 bp → 55.3 bp, change −4.1 bp (95% CI −4.4 bp to −3.8 bp; measurable, better). `hmda_lightgbm_gain.csv`, task `rate`, from_rows 1000000, rows `small_county`.
- 3M → full, all applications: RMSE 74.2 bp → 73.1 bp, change −1.2 bp (95% CI −1.3 bp to −1.0 bp; measurable, better). Average error: 54.3 bp → 53.5 bp, change −0.8 bp (95% CI −0.9 bp to −0.7 bp; measurable, better). `hmda_lightgbm_gain.csv`, task `rate`, from_rows 3000000, rows `all`.
- 3M → full, small lenders: RMSE 84.9 bp → 82.5 bp, change −2.4 bp (95% CI −2.9 bp to −1.9 bp; measurable, better). Average error: 61.2 bp → 59.5 bp, change −1.7 bp (95% CI −2.0 bp to −1.3 bp; measurable, better). `hmda_lightgbm_gain.csv`, task `rate`, from_rows 3000000, rows `small_lender`.
- 3M → full, small counties: RMSE 76.8 bp → 75.5 bp, change −1.3 bp (95% CI −1.7 bp to −0.9 bp; measurable, better). Average error: 56.2 bp → 55.3 bp, change −0.9 bp (95% CI −1.1 bp to −0.7 bp; measurable, better). `hmda_lightgbm_gain.csv`, task `rate`, from_rows 3000000, rows `small_county`.

On RMSE, LightGBM is still improving at full size: the gain from 3M rows to full is measurable.
The gain from 3M rows to full is 23% of the gain from 1M rows to full.
From 1M rows to full, small lenders gain more than all applications on this metric (10.5 bp against 5.0 bp; the intervals do not overlap). They also start further behind (93.0 bp against 78.1 bp at 1M rows).
This is LightGBM with fixed settings; it says nothing about where TabPFN-4 stops improving.

RMSE on the whole test pool by training rows, mean of three seeds (lowest to highest). `hmda_curve.csv`, task `rate`, model `lightgbm`, columns `pool_*`.

| Applications | 0.1M | 0.3M | 1M | 3M | full |
|---|---|---|---|---|---|
| all applications | 90.2 bp (90.0 bp–90.3 bp) | 83.6 bp (83.5 bp–83.6 bp) | 78.1 bp (78.0 bp–78.1 bp) | 74.2 bp (74.2 bp–74.2 bp) | 73.1 bp (72.9 bp–73.2 bp) |
| small lenders | 110.8 bp (110.5 bp–111.1 bp) | 102.9 bp (102.5 bp–103.2 bp) | 93.0 bp (92.7 bp–93.3 bp) | 84.9 bp (84.6 bp–85.0 bp) | 82.5 bp (82.1 bp–82.8 bp) |
| small counties | 95.5 bp (95.3 bp–95.6 bp) | 87.6 bp (87.4 bp–88.1 bp) | 81.4 bp (81.2 bp–81.5 bp) | 76.8 bp (76.6 bp–76.9 bp) | 75.5 bp (75.4 bp–75.7 bp) |

# Recorded findings: TabPFN-4 on HMDA denial at 100k rows, 1M rows and full size

One fit per size, seed 0, on the same 100,000 test applications as LightGBM with seed 0. Intervals are 95% bootstrap intervals over test applications. They do not cover how much a result moves with the seed. `hmda_tabpfn_vs_lightgbm.csv`, metric `ap`.

| AP | Model | 100k rows | 1M rows | Full size | Gain from 100k to 1M | Gain from 1M to full |
|---|---|---|---|---|---|---|
| All applications | TabPFN-4 | 0.841 | 0.860 | 0.869 | +0.019 (95% CI +0.018 to +0.020) | +0.009 (95% CI +0.008 to +0.010) |
| All applications | LightGBM | 0.803 | 0.836 | 0.856 | +0.033 (95% CI +0.031 to +0.035) | +0.020 (95% CI +0.019 to +0.021) |
| Small lenders | TabPFN-4 | 0.659 | 0.730 | 0.769 | +0.072 (95% CI +0.061 to +0.082) | +0.039 (95% CI +0.031 to +0.047) |
| Small lenders | LightGBM | 0.589 | 0.644 | 0.700 | +0.055 (95% CI +0.046 to +0.065) | +0.056 (95% CI +0.046 to +0.064) |

- All applications, TabPFN-4 minus LightGBM: at 100k +0.038 (95% CI +0.037 to +0.040), at 1M +0.024 (95% CI +0.023 to +0.026), at full size +0.014 (95% CI +0.012 to +0.015). TabPFN-4 at 100k rows minus LightGBM at 1M: +0.005 (95% CI +0.004 to +0.007). TabPFN-4 at 1M rows minus LightGBM at full size: +0.004 (95% CI +0.003 to +0.006). Difference between the two gains, 100k to 1M: −0.014 (95% CI −0.016 to −0.012); 1M to full: −0.011 (95% CI −0.012 to −0.010).
- Small lenders, TabPFN-4 minus LightGBM: at 100k +0.069 (95% CI +0.058 to +0.080), at 1M +0.086 (95% CI +0.074 to +0.098), at full size +0.069 (95% CI +0.059 to +0.079). TabPFN-4 at 100k rows minus LightGBM at 1M: +0.014 (95% CI +0.004 to +0.024). TabPFN-4 at 1M rows minus LightGBM at full size: +0.030 (95% CI +0.021 to +0.039). Difference between the two gains, 100k to 1M: +0.017 (95% CI +0.005 to +0.029); 1M to full: −0.017 (95% CI −0.027 to −0.007).
- The server does not report how many training rows it used (`rows_check`: not reported). Its settings for the run list no row subsampling. The full-size prediction took 712 s of server time against 74 s at 1M rows (9.6 times), for 7.0 times the rows; preparing the training rows took 181 s against 26 s. That fits with more rows being used, but it is not proof that every row was. `runs.csv`.
- LightGBM tuned on the choice set (`hmda_tuning.csv`), seed 0, TabPFN-4 minus tuned LightGBM: all applications at 1M +0.023 (95% CI +0.022 to +0.025), at full size +0.013 (95% CI +0.012 to +0.015); small lenders at 1M +0.082 (95% CI +0.071 to +0.093), at full size +0.068 (95% CI +0.059 to +0.078). TabPFN-4 at 1M minus tuned LightGBM at full size: all +0.004 (95% CI +0.003 to +0.005), small lenders +0.030 (95% CI +0.021 to +0.039). Tuned minus first settings at full size: all +0.000 (95% CI −0.001 to +0.001), small lenders +0.001 (95% CI −0.003 to +0.005).

# Recorded findings: a second TabPFN-4 seed on HMDA denial

AP on the same 100,000 test applications. Intervals resample test applications only. `hmda_seeds.csv`.

- All applications. TabPFN-4 seed 0: 1M 0.8601, full 0.8692, seed 1: 1M 0.8606, full 0.8691. LightGBM seed 0: 1M 0.8357, full 0.8556, seed 1: 1M 0.8356, full 0.8560, seed 2: 1M 0.8369, full 0.8558. TabPFN-4 seed 1 minus seed 0: at 1M +0.0005 (95% CI −0.0003 to +0.0012), at full size −0.0001 (95% CI −0.0003 to +0.0002), gain −0.0005 (95% CI −0.0013 to +0.0003). TabPFN-4 at 1M minus LightGBM at full size, seed 0 +0.0045 (95% CI +0.0033 to +0.0055), seed 1 +0.0046 (95% CI +0.0035 to +0.0057).
- Small lenders. TabPFN-4 seed 0: 1M 0.7303, full 0.7691, seed 1: 1M 0.7366, full 0.7681. LightGBM seed 0: 1M 0.6444, full 0.7000, seed 1: 1M 0.6496, full 0.7025, seed 2: 1M 0.6514, full 0.7014. TabPFN-4 seed 1 minus seed 0: at 1M +0.0063 (95% CI −0.0012 to +0.0138), at full size −0.0010 (95% CI −0.0029 to +0.0008), gain −0.0073 (95% CI −0.0150 to +0.0003). TabPFN-4 at 1M minus LightGBM at full size, seed 0 +0.0303 (95% CI +0.0210 to +0.0395), seed 1 +0.0341 (95% CI +0.0255 to +0.0434).

# Recorded findings: TabPFN-4 on the HMDA interest rate

One TabPFN-4 fit per size, seed 0, on the same 100,000 test loans as LightGBM with seed 0. Errors in basis points; lower is better. 95% bootstrap intervals; they do not cover the seed. `hmda_rate_tabpfn_vs_lightgbm.csv`.

| Rows | Metric | Model | 100k | 1M | full |
|---|---|---|---|---|---|
| All loans | rmse_bp | TabPFN-4 | 75.9 | 70.1 | 68.3 |
| All loans | rmse_bp | LightGBM | 90.9 | 78.3 | 73.3 |
| All loans | mae_bp | TabPFN-4 | 54.2 | 50.6 | 49.4 |
| All loans | mae_bp | LightGBM | 65.1 | 57.2 | 53.6 |
| All loans | within_25bp | TabPFN-4 | 31.5 | 33.6 | 34.6 |
| All loans | within_25bp | LightGBM | 26.5 | 29.3 | 31.2 |
| Small lenders | rmse_bp | TabPFN-4 | 86.4 | 71.9 | 68.3 |
| Small lenders | rmse_bp | LightGBM | 110.1 | 92.1 | 81.1 |
| Small lenders | mae_bp | TabPFN-4 | 60.7 | 51.2 | 48.5 |
| Small lenders | mae_bp | LightGBM | 77.8 | 66.6 | 59.3 |
| Small lenders | within_25bp | TabPFN-4 | 28.2 | 33.5 | 35.9 |
| Small lenders | within_25bp | LightGBM | 23.3 | 25.4 | 28.2 |

- All loans, rmse_bp (bp). 100k: TabPFN-4 minus LightGBM −15.0 (95% CI −15.6 to −14.3); 1M: TabPFN-4 minus LightGBM −8.2 (95% CI −8.7 to −7.8); full: TabPFN-4 minus LightGBM −5.0 (95% CI −5.3 to −4.7); 100k to 1M: TabPFN-4 −5.8 (95% CI −6.3 to −5.3), LightGBM −12.5 (95% CI −13.0 to −12.1), difference +6.7 (95% CI +6.1 to +7.4); 1M to full: TabPFN-4 −1.8 (95% CI −2.0 to −1.6), LightGBM −5.1 (95% CI −5.4 to −4.8), difference +3.3 (95% CI +2.9 to +3.6); TabPFN-4 at 100k, LightGBM at 1M: −2.4 (95% CI −2.9 to −1.9); TabPFN-4 at 1M, LightGBM at full: −3.2 (95% CI −3.5 to −2.8).
- All loans, mae_bp (bp). 100k: TabPFN-4 minus LightGBM −10.9 (95% CI −11.1 to −10.6); 1M: TabPFN-4 minus LightGBM −6.6 (95% CI −6.8 to −6.4); full: TabPFN-4 minus LightGBM −4.3 (95% CI −4.4 to −4.1); 100k to 1M: TabPFN-4 −3.6 (95% CI −3.8 to −3.5), LightGBM −7.9 (95% CI −8.1 to −7.7), difference +4.3 (95% CI +4.0 to +4.5); 1M to full: TabPFN-4 −1.3 (95% CI −1.3 to −1.2), LightGBM −3.6 (95% CI −3.7 to −3.4), difference +2.3 (95% CI +2.2 to +2.5); TabPFN-4 at 100k, LightGBM at 1M: −3.0 (95% CI −3.2 to −2.8); TabPFN-4 at 1M, LightGBM at full: −3.0 (95% CI −3.2 to −2.9).
- All loans, within_25bp (points per 100 loans). 100k: TabPFN-4 minus LightGBM +5.0 (95% CI +4.8 to +5.3); 1M: TabPFN-4 minus LightGBM +4.3 (95% CI +4.1 to +4.6); full: TabPFN-4 minus LightGBM +3.4 (95% CI +3.1 to +3.6); 100k to 1M: TabPFN-4 +2.1 (95% CI +1.9 to +2.4), LightGBM +2.8 (95% CI +2.6 to +3.1), difference −0.7 (95% CI −1.1 to −0.4); 1M to full: TabPFN-4 +1.0 (95% CI +0.8 to +1.1), LightGBM +1.9 (95% CI +1.7 to +2.2), difference −1.0 (95% CI −1.3 to −0.7); TabPFN-4 at 100k, LightGBM at 1M: +2.2 (95% CI +1.9 to +2.5); TabPFN-4 at 1M, LightGBM at full: +2.4 (95% CI +2.1 to +2.7).
- Small lenders, rmse_bp (bp). 100k: TabPFN-4 minus LightGBM −23.7 (95% CI −25.9 to −21.4); 1M: TabPFN-4 minus LightGBM −20.2 (95% CI −22.0 to −18.4); full: TabPFN-4 minus LightGBM −12.8 (95% CI −14.1 to −11.4); 100k to 1M: TabPFN-4 −14.5 (95% CI −16.5 to −12.6), LightGBM −18.0 (95% CI −19.7 to −16.2), difference +3.5 (95% CI +1.5 to +5.5); 1M to full: TabPFN-4 −3.6 (95% CI −4.4 to −2.8), LightGBM −11.0 (95% CI −12.2 to −9.9), difference +7.4 (95% CI +6.2 to +8.7); TabPFN-4 at 100k, LightGBM at 1M: −5.7 (95% CI −7.4 to −3.9); TabPFN-4 at 1M, LightGBM at full: −9.2 (95% CI −10.5 to −7.8).
- Small lenders, mae_bp (bp). 100k: TabPFN-4 minus LightGBM −17.0 (95% CI −18.2 to −15.9); 1M: TabPFN-4 minus LightGBM −15.4 (95% CI −16.3 to −14.4); full: TabPFN-4 minus LightGBM −10.8 (95% CI −11.6 to −10.0); 100k to 1M: TabPFN-4 −9.5 (95% CI −10.3 to −8.6), LightGBM −11.1 (95% CI −12.1 to −10.2), difference +1.7 (95% CI +0.7 to +2.7); 1M to full: TabPFN-4 −2.8 (95% CI −3.2 to −2.4), LightGBM −7.3 (95% CI −8.0 to −6.7), difference +4.6 (95% CI +3.8 to +5.3); TabPFN-4 at 100k, LightGBM at 1M: −5.9 (95% CI −6.7 to −5.0); TabPFN-4 at 1M, LightGBM at full: −8.0 (95% CI −8.8 to −7.3).
- Small lenders, within_25bp (points per 100 loans). 100k: TabPFN-4 minus LightGBM +4.9 (95% CI +3.9 to +5.9); 1M: TabPFN-4 minus LightGBM +8.1 (95% CI +7.0 to +9.2); full: TabPFN-4 minus LightGBM +7.7 (95% CI +6.7 to +8.8); 100k to 1M: TabPFN-4 +5.3 (95% CI +4.3 to +6.2), LightGBM +2.1 (95% CI +1.1 to +3.0), difference +3.2 (95% CI +1.9 to +4.5); 1M to full: TabPFN-4 +2.4 (95% CI +1.7 to +3.2), LightGBM +2.8 (95% CI +2.0 to +3.7), difference −0.4 (95% CI −1.5 to +0.7); TabPFN-4 at 100k, LightGBM at 1M: +2.9 (95% CI +1.9 to +3.8); TabPFN-4 at 1M, LightGBM at full: +5.3 (95% CI +4.3 to +6.3).
- LightGBM was not tuned for the interest rate.

# Recorded findings: TabPFN-4 on SAML-D, the sending bank's view

One TabPFN-4 fit per size, seed 0, on the same 121,813 test transfers (all 1,813 laundering, 120,000 others weighted) as LightGBM with seed 0. Intervals resample whole sending accounts. 95% bootstrap intervals; they do not cover the seed. `samld_tabpfn_vs_lightgbm.csv`.

| Rows | Metric | Model | 100k | 1M | full |
|---|---|---|---|---|---|
| All cases | ap | TabPFN-4 | 0.765 | 0.872 | 0.892 |
| All cases | ap | LightGBM | 0.426 | 0.773 | 0.836 |
| All cases | alerts_to_catch_0.9 | TabPFN-4 | 4,214 | 2,683 | 2,592 |
| All cases | alerts_to_catch_0.9 | LightGBM | 16,852 | 4,058 | 3,215 |
| All cases | recall@0.005 | TabPFN-4 | 95.7 | 99.2 | 99.4 |
| All cases | recall@0.005 | LightGBM | 80.3 | 95.7 | 98.0 |
| Cases the shortcut flags | ap | TabPFN-4 | 0.662 | 0.798 | 0.839 |
| Cases the shortcut flags | ap | LightGBM | 0.401 | 0.658 | 0.740 |
| Cases the shortcut flags | alerts_to_catch_0.9 | TabPFN-4 | 3,595 | 2,193 | 2,038 |
| Cases the shortcut flags | alerts_to_catch_0.9 | LightGBM | 11,315 | 4,036 | 2,829 |
| Cases the shortcut flags | recall@0.005 | TabPFN-4 | 96.5 | 99.4 | 99.7 |
| Cases the shortcut flags | recall@0.005 | LightGBM | 85.7 | 95.4 | 97.9 |
| Other cases | ap | TabPFN-4 | 0.754 | 0.890 | 0.887 |
| Other cases | ap | LightGBM | 0.151 | 0.804 | 0.877 |
| Other cases | alerts_to_catch_0.9 | TabPFN-4 | 3,292 | 1,320 | 1,942 |
| Other cases | alerts_to_catch_0.9 | LightGBM | 38,753 | 1,826 | 1,397 |
| Other cases | recall@0.005 | TabPFN-4 | 96.6 | 99.3 | 99.5 |
| Other cases | recall@0.005 | LightGBM | 71.5 | 98.0 | 99.1 |

- All cases, ap (AP). 100k: TabPFN-4 minus LightGBM +0.338 (95% CI +0.291 to +0.381); 1M: TabPFN-4 minus LightGBM +0.098 (95% CI +0.077 to +0.120); full: TabPFN-4 minus LightGBM +0.056 (95% CI +0.040 to +0.073); 100k to 1M: TabPFN-4 +0.107 (95% CI +0.084 to +0.132), LightGBM +0.347 (95% CI +0.298 to +0.388), difference −0.240 (95% CI −0.284 to −0.191); 1M to full: TabPFN-4 +0.020 (95% CI +0.007 to +0.033), LightGBM +0.062 (95% CI +0.039 to +0.085), difference −0.042 (95% CI −0.064 to −0.020); TabPFN-4 at 100k, LightGBM at 1M: −0.009 (95% CI −0.036 to +0.018); TabPFN-4 at 1M, LightGBM at full: +0.036 (95% CI +0.017 to +0.055).
- All cases, alerts_to_catch_0.9 (alerts). 100k: TabPFN-4 minus LightGBM −12,638 (95% CI −16,661 to −9,004); 1M: TabPFN-4 minus LightGBM −1,375 (95% CI −1,960 to −908); full: TabPFN-4 minus LightGBM −623 (95% CI −999 to −376); 100k to 1M: TabPFN-4 −1,531 (95% CI −2,063 to −1,025), LightGBM −12,793 (95% CI −16,817 to −9,147), difference +11,262 (95% CI +7,603 to +15,362); 1M to full: TabPFN-4 −91 (95% CI −376 to +117), LightGBM −843 (95% CI −1,323 to −389), difference +753 (95% CI +260 to +1,272); TabPFN-4 at 100k, LightGBM at 1M: +156 (95% CI −467 to +714); TabPFN-4 at 1M, LightGBM at full: −532 (95% CI −960 to −272).
- All cases, recall@0.005 (% of laundering caught). 100k: TabPFN-4 minus LightGBM +15.4 (95% CI +12.1 to +18.9); 1M: TabPFN-4 minus LightGBM +3.5 (95% CI +2.3 to +4.6); full: TabPFN-4 minus LightGBM +1.4 (95% CI +0.7 to +2.3); 100k to 1M: TabPFN-4 +3.5 (95% CI +2.4 to +4.4), LightGBM +15.4 (95% CI +12.2 to +18.8), difference −11.9 (95% CI −15.5 to −8.6); 1M to full: TabPFN-4 +0.2 (95% CI −0.2 to +0.8), LightGBM +2.3 (95% CI +1.3 to +3.2), difference −2.0 (95% CI −3.1 to −0.9); TabPFN-4 at 100k, LightGBM at 1M: +0.0 (95% CI −1.3 to +1.4); TabPFN-4 at 1M, LightGBM at full: +1.2 (95% CI +0.4 to +2.0).
- Cases the shortcut flags, ap (AP). 100k: TabPFN-4 minus LightGBM +0.261 (95% CI +0.211 to +0.304); 1M: TabPFN-4 minus LightGBM +0.140 (95% CI +0.106 to +0.174); full: TabPFN-4 minus LightGBM +0.099 (95% CI +0.072 to +0.126); 100k to 1M: TabPFN-4 +0.136 (95% CI +0.100 to +0.168), LightGBM +0.257 (95% CI +0.205 to +0.301), difference −0.121 (95% CI −0.169 to −0.069); 1M to full: TabPFN-4 +0.041 (95% CI +0.018 to +0.062), LightGBM +0.082 (95% CI +0.043 to +0.118), difference −0.041 (95% CI −0.077 to −0.002); TabPFN-4 at 100k, LightGBM at 1M: +0.004 (95% CI −0.036 to +0.046); TabPFN-4 at 1M, LightGBM at full: +0.058 (95% CI +0.026 to +0.090).
- Cases the shortcut flags, alerts_to_catch_0.9 (alerts). 100k: TabPFN-4 minus LightGBM −7,720 (95% CI −9,861 to −5,488); 1M: TabPFN-4 minus LightGBM −1,842 (95% CI −2,660 to −1,271); full: TabPFN-4 minus LightGBM −791 (95% CI −1,142 to −519); 100k to 1M: TabPFN-4 −1,401 (95% CI −2,154 to −934), LightGBM −7,279 (95% CI −9,381 to −5,164), difference +5,878 (95% CI +3,750 to +7,928); 1M to full: TabPFN-4 −156 (95% CI −376 to +13), LightGBM −1,207 (95% CI −1,894 to −688), difference +1,051 (95% CI +480 to +1,804); TabPFN-4 at 100k, LightGBM at 1M: −441 (95% CI −1,181 to +260); TabPFN-4 at 1M, LightGBM at full: −636 (95% CI −1,012 to −337).
- Cases the shortcut flags, recall@0.005 (% of laundering caught). 100k: TabPFN-4 minus LightGBM +10.8 (95% CI +8.2 to +12.9); 1M: TabPFN-4 minus LightGBM +4.0 (95% CI +2.7 to +5.6); full: TabPFN-4 minus LightGBM +1.8 (95% CI +0.9 to +2.7); 100k to 1M: TabPFN-4 +2.9 (95% CI +2.0 to +4.2), LightGBM +9.6 (95% CI +7.0 to +11.8), difference −6.8 (95% CI −8.9 to −4.0); 1M to full: TabPFN-4 +0.3 (95% CI −0.2 to +0.8), LightGBM +2.5 (95% CI +1.5 to +3.9), difference −2.2 (95% CI −3.7 to −1.1); TabPFN-4 at 100k, LightGBM at 1M: +1.1 (95% CI −0.4 to +2.6); TabPFN-4 at 1M, LightGBM at full: +1.4 (95% CI +0.6 to +2.4).
- Other cases, ap (AP). 100k: TabPFN-4 minus LightGBM +0.603 (95% CI +0.500 to +0.683); 1M: TabPFN-4 minus LightGBM +0.086 (95% CI +0.056 to +0.118); full: TabPFN-4 minus LightGBM +0.010 (95% CI −0.006 to +0.025); 100k to 1M: TabPFN-4 +0.136 (95% CI +0.084 to +0.195), LightGBM +0.653 (95% CI +0.572 to +0.708), difference −0.517 (95% CI −0.600 to −0.412); 1M to full: TabPFN-4 −0.003 (95% CI −0.024 to +0.016), LightGBM +0.073 (95% CI +0.044 to +0.105), difference −0.076 (95% CI −0.110 to −0.044); TabPFN-4 at 100k, LightGBM at 1M: −0.050 (95% CI −0.107 to +0.003); TabPFN-4 at 1M, LightGBM at full: +0.013 (95% CI −0.008 to +0.032).
- Other cases, alerts_to_catch_0.9 (alerts). 100k: TabPFN-4 minus LightGBM −35,461 (95% CI −49,934 to −14,996); 1M: TabPFN-4 minus LightGBM −506 (95% CI −895 to −39); full: TabPFN-4 minus LightGBM +545 (95% CI −947 to +908); 100k to 1M: TabPFN-4 −1,972 (95% CI −2,323 to −1,025), LightGBM −36,927 (95% CI −51,262 to −16,374), difference +34,955 (95% CI +14,466 to +49,838); 1M to full: TabPFN-4 +623 (95% CI −402 to +1,129), LightGBM −428 (95% CI −856 to +1,350), difference +1,051 (95% CI −623 to +1,570); TabPFN-4 at 100k, LightGBM at 1M: +1,466 (95% CI +454 to +1,972); TabPFN-4 at 1M, LightGBM at full: −78 (95% CI −1,661 to +428).
- Other cases, recall@0.005 (% of laundering caught). 100k: TabPFN-4 minus LightGBM +25.1 (95% CI +16.4 to +33.6); 1M: TabPFN-4 minus LightGBM +1.3 (95% CI −0.0 to +2.9); full: TabPFN-4 minus LightGBM +0.4 (95% CI −0.5 to +1.3); 100k to 1M: TabPFN-4 +2.7 (95% CI +1.5 to +4.5), LightGBM +26.5 (95% CI +18.4 to +35.1), difference −23.8 (95% CI −32.4 to −15.0); 1M to full: TabPFN-4 +0.2 (95% CI −0.5 to +1.0), LightGBM +1.1 (95% CI +0.0 to +2.4), difference −0.9 (95% CI −2.6 to +0.4); TabPFN-4 at 100k, LightGBM at 1M: −1.4 (95% CI −3.7 to +0.4); TabPFN-4 at 1M, LightGBM at full: +0.2 (95% CI −1.3 to +1.4).
- LightGBM seed 0 was the best of its three seeds at full size on this test set.
