# Technical appendix

Numbers come from the CSV files in [results](results). The README's numbers, and the main ones here, are checked against those files by `tests/test_readme.py`.

## The TabPFN-4 runs

HMDA denial, seed 0, 100,000 test rows, 41 input columns. Full size and 1M rows ran on 14 December 2026, 100k rows on 17 December. Source: [results/runs.csv](results/runs.csv) and the three `tabpfn-v4` files in [results/runs](results/runs).

| | Full size | 1M rows | 100k rows |
|---|---|---|---|
| Training rows sent | 6,996,607 | 1,000,000 | 100,000 |
| Server time, preparing the training rows | 180.7 s | 26.4 s | 4.1 s |
| Server time, prediction | 712.2 s | 74.4 s | 8.9 s |
| Total time seen from the laptop, with upload | 927 s | 113 s | 23 s |
| Tokens quoted beforehand | 2,416,084 | 2,416,084 | 93,805 |
| Tokens charged | 2,416,084 | 2,416,084 | 93,839 |
| Training rows used, according to the server | not reported | not reported | not reported |
| Fit job ID | `01a27650-0847-7613-b834-622667282348` | `01a2765d-f6f0-7c42-a2f0-538f5cd597fc` | `01a28623-00c5-7f81-9b76-0b41b76657d3` |
| Prediction job ID | `01a27652-f153-7f51-9d0f-777b5eea1f4d` | `01a2765e-6988-7b10-969e-92467573f020` | `01a28623-1f61-7fd2-8701-d50876ff6334` |

All three used `tabpfn-client` 0.11.5, model file `tabpfn-v4-20261116`, 4 estimators and otherwise default settings, with the 27 category columns declared as categories. Each was one fit and one prediction request. Together they were charged 4,926,007 tokens, which matches the account's usage figure afterwards.

### Did the server use all 7 million rows?

**The server does not report a row count, so this is not confirmed.** What we can see:

- The settings it returned for the run list no row subsampling.
- Prediction took 9.6 times as long for 7.0 times as many rows. Preparing the training rows took 6.9 times as long.
- The full-size run scored measurably better.

This fits with far more than 1 million rows being used. It does not prove that every row was. Prior Labs can check with the job IDs above.

## Results with ranges

95% ranges from 2,000 bootstrap resamples of the 100,000 test applications, with the same resample for every model. They cover the luck of which applications were tested. They do **not** cover how much a result moves with the seed. Source: [results/hmda_tabpfn_vs_lightgbm.csv](results/hmda_tabpfn_vs_lightgbm.csv), which also has the ranges for every other number in the README tables.

| AP | Model | 100k rows | 1M rows | Full size | Gain, 100k to 1M | Gain, 1M to full |
|---|---|---|---|---|---|---|
| All applicants | TabPFN-4 | 0.841 | 0.860 | 0.869 | +0.019 (+0.018 to +0.020) | +0.009 (+0.008 to +0.010) |
| All applicants | LightGBM | 0.803 | 0.836 | 0.856 | +0.033 (+0.031 to +0.035) | +0.020 (+0.019 to +0.021) |
| Small lenders | TabPFN-4 | 0.659 | 0.730 | 0.769 | +0.072 (+0.061 to +0.082) | +0.039 (+0.031 to +0.047) |
| Small lenders | LightGBM | 0.589 | 0.644 | 0.700 | +0.055 (+0.046 to +0.065) | +0.056 (+0.046 to +0.064) |

| TabPFN-4 minus LightGBM, AP | All applicants | Small lenders |
|---|---|---|
| Both at 100k rows | +0.038 (+0.037 to +0.040) | +0.069 (+0.058 to +0.080) |
| Both at 1M rows | +0.024 (+0.023 to +0.026) | +0.086 (+0.074 to +0.098) |
| Both at full size | +0.014 (+0.012 to +0.015) | +0.069 (+0.059 to +0.079) |
| TabPFN-4 at 100k, LightGBM at 1M | +0.005 (+0.004 to +0.007) | +0.014 (+0.004 to +0.024) |
| TabPFN-4 at 1M, LightGBM at full size | +0.004 (+0.003 to +0.006) | +0.030 (+0.021 to +0.039) |
| TabPFN-4's gain minus LightGBM's, 100k to 1M | −0.014 (−0.016 to −0.012) | +0.017 (+0.005 to +0.029) |
| TabPFN-4's gain minus LightGBM's, 1M to full | −0.011 (−0.012 to −0.010) | −0.017 (−0.027 to −0.007) |

| Small lenders, denied among the 10% rated riskiest | 1M rows | Full size | Gain in points |
|---|---|---|---|
| TabPFN-4 | 79.0% | 84.3% | +5.3 (+3.2 to +6.5) |
| LightGBM | 71.4% | 76.1% | +4.6 (+2.9 to +6.2) |

One comparison is a tie: yes/no calls for all applicants, TabPFN-4 at 1M rows minus LightGBM at full size, is +0.09 points (−0.01 to +0.18).

AP depends on how common denials are, so AP levels should not be compared between the two groups (25.0% denied overall, 14.7% at small lenders).

### The result in everyday terms

The README's tables give TabPFN-4 at three sizes. Here both models are side by side at 1M rows and full size, on four measures, with the same 100,000 test applications.

| Applicants at small lenders | LightGBM, 1M rows | LightGBM, 7M rows | TabPFN-4, 1M rows | TabPFN-4, 7M rows |
|---|---|---|---|---|
| Of 100 applications it is most sure about, how many were denied | 71 | 76 | 79 | 84 |
| Share of applications to read, riskiest first, to find 80% of the denials | 36% | 31% | 28% | 25% |
| Yes/no calls right, out of 100 | 89.7 | 90.8 | 91.4 | 92.0 |
| Ranking score (AP) | 0.644 | 0.700 | 0.730 | 0.769 |

| All applicants | LightGBM, 1M rows | LightGBM, 7M rows | TabPFN-4, 1M rows | TabPFN-4, 7M rows |
|---|---|---|---|---|
| Of 100 applications it is most sure about, how many were denied | 98.6 | 99.3 | 99.5 | 99.7 |
| Share of applications to read, riskiest first, to find 80% of the denials | 32% | 30% | 29% | 28% |
| Yes/no calls right, out of 100 | 88.2 | 89.1 | 89.2 | 89.6 |
| Ranking score (AP) | 0.836 | 0.856 | 0.860 | 0.869 |

"Most sure about" means the 10% of applications the model rates most likely to be denied. At small lenders, 84 in 100 of those had really been denied when TabPFN-4 saw all 7 million rows, up from 79 with 1 million. We picked this figure after the runs, because it is the easiest to picture. The ranking score is the measure we fixed before any TabPFN-4 result.

For scale, always answering "approved" would be right 85.3 times out of 100 at small lenders and 75.0 times overall. Every step from 1M rows to full size in these tables is larger than the uncertainty from the choice of test applications.

### A second TabPFN-4 seed

On 20 December 2026 we ran TabPFN-4 again on denial with seed 1, at full size and at 1M rows. At 1M rows a new seed draws a different random million applications; at full size the rows are the same and only the model's own randomness changes. Both runs were made by `gobig.sweep`. Source: [results/hmda_seeds.csv](results/hmda_seeds.csv), from `.venv/bin/python -m gobig.decisive seeds`.

| Seed 1 | Full size | 1M rows |
|---|---|---|
| Training rows sent | 6,996,607 | 1,000,000 |
| Server time, preparing the training rows | 178.5 s | 25.9 s |
| Server time, prediction | 715.7 s | 76.6 s |
| Tokens quoted beforehand | 2,416,084 | 2,416,084 |
| Tokens charged | 2,416,084 | 2,416,085 |
| Training rows used, according to the server | not reported | not reported |
| Fit job ID | `01a290d1-a641-7cd0-89d2-c001a6df7dae` | `01a290df-a8a0-7a31-825c-a4a3f1ad7bcd` |
| Prediction job ID | `01a290d4-8b3e-7943-9edc-63deef121658` | `01a290e0-1a9b-79e1-8fe2-00edeb3bd557` |

The 1M run was charged one token more than quoted. Prediction took 9.3 times as long at full size.

| AP | Model | 1M rows | Full size | Gain, 1M to full |
|---|---|---|---|---|
| All applicants | TabPFN-4, seed 0 | 0.860 | 0.869 | +0.009 (+0.008 to +0.010) |
| All applicants | TabPFN-4, seed 1 | 0.861 | 0.869 | +0.009 (+0.008 to +0.009) |
| All applicants | TabPFN-4, seed 1 minus seed 0 | +0.0005 (−0.0003 to +0.0012) | −0.0001 (−0.0003 to +0.0002) | −0.0005 (−0.0013 to +0.0003) |
| All applicants | LightGBM, seeds 0 to 2 | 0.8356 to 0.8369 | 0.8556 to 0.8560 | |
| Small lenders | TabPFN-4, seed 0 | 0.730 | 0.769 | +0.039 (+0.031 to +0.047) |
| Small lenders | TabPFN-4, seed 1 | 0.737 | 0.768 | +0.031 (+0.024 to +0.039) |
| Small lenders | TabPFN-4, seed 1 minus seed 0 | +0.0063 (−0.0012 to +0.0138) | −0.0010 (−0.0029 to +0.0008) | −0.0073 (−0.0150 to +0.0003) |
| Small lenders | LightGBM, seeds 0 to 2 | 0.6444 to 0.6514 | 0.7000 to 0.7025 | |

| AP, same seed for both models | All applicants | Small lenders |
|---|---|---|
| TabPFN-4 at 1M minus LightGBM at full size, seed 0 | +0.004 (+0.003 to +0.006) | +0.030 (+0.021 to +0.039) |
| TabPFN-4 at 1M minus LightGBM at full size, seed 1 | +0.005 (+0.003 to +0.006) | +0.034 (+0.026 to +0.043) |

The ranges here cover the choice of test applications, as above. Two seeds are too few to say how far TabPFN-4 can move with the seed; they show only that in these two runs the gaps to LightGBM stayed above zero.

## Data: HMDA 2023

- **Source:** the CFPB's public 2023 loan-level file. Size and SHA-256 of the copy used are in [results/hmda_source.csv](results/hmda_source.csv). The CFPB has since changed the file behind the same address, so `make hmda-data` downloads the exact copy used here from this repo's releases and stops if its fingerprint differs. The CFPB page remains the original source.
- **Task:** denied against approved (originated, or approved but not accepted). Withdrawn, incomplete and purchased loans are excluded.
- **Split:** random within 2023, because the public file has no application date. Training 6,996,607 rows, test pool 498,945, and a separate choice set of 499,769 used to pick metrics.
- **Test set:** the same 100,000 rows of the pool for every model and size, with 24,984 denials. Small lenders: 11,001 rows, 1,614 denials.
- **Training sets:** nested random subsets of 100k, 300k, 1M, 3M and all rows. For a given seed, both models get the same rows.
- **Never read:** race, ethnicity, sex, age, and the minority share of the census tract.
- **Left out because they depend on the outcome:** interest rate, rate spread, costs, fees, points, lender credits, high-cost status, purchaser, who the loan is payable to, property value and combined loan-to-value ratio. Denial reasons are never used. Reasons per field are in [src/gobig/hmda.py](src/gobig/hmda.py).
- **Copies:** 611 of the 100,000 test applications have an identical twin among the training rows. Without them, no AP changes by more than 0.0013 and the conclusions are the same: [results/hmda_duplicate_check.csv](results/hmda_duplicate_check.csv).

## Baseline: LightGBM

LightGBM 4.7.0 with 63 leaves, learning rate 0.1 and the category columns declared as categories, lender included. The number of trees is chosen by early stopping on a random tenth of the training rows; the model is then refitted on all of them. Every fit stopped before its cap. Settings are the same at all five sizes. These are the "first settings"; a tuned version follows below.

Three seeds per size; the comparison with TabPFN-4 uses seed 0 for both. Fitting on an Apple M2 laptop with 8 GB of memory:

| Training rows | Fit time, lowest to highest of three seeds | Trees |
|---|---|---|
| 100,000 | 5–6 s | 192–282 |
| 300,000 | 14–16 s | 536–648 |
| 1,000,000 | 54–60 s | 1,376–1,565 |
| 3,000,000 | 259–326 s | 3,476–4,363 |
| 6,996,607 | 1,036–1,145 s | 7,278–8,122 |

### Tuned LightGBM

To check that TabPFN-4's lead is not down to LightGBM's settings, we tuned LightGBM on the choice set, with these rules fixed before any tuned score on the test applications was seen ([src/gobig/tune.py](src/gobig/tune.py)):

- **Candidates:** the first settings and 24 random combinations of 63 to 1,023 leaves, 20 to 300 rows per leaf, 50% to 100% of the columns per tree, an L2 penalty of 0 to 10, and three settings for how finely categories such as the lender are split (`min_data_per_group` 10 to 100, `cat_smooth` 1 to 30, `max_cat_threshold` 32 to 128). They control how LightGBM handles columns with many categories, such as the lender. The same 24 draws at all five sizes.
- **Not tuned:** the learning rate stayed at 0.1, so that a full-size fit stays under about 20 minutes on the laptop. The number of trees is still chosen by early stopping. Only the denial task was tuned.
- **Which fits:** every candidate at 100k, 300k and 1M rows. At 3M rows and full size, only the first settings and the three best at 1M.
- **The choice:** the highest AP on the choice set, all applicants, seed 0. The chosen settings were then fitted with seeds 1 and 2 as well.

Choice-set AP is seed 0. Test AP is the mean of three seeds on the 100,000 test applications. Source: [results/hmda_tuning.csv](results/hmda_tuning.csv), and the `lightgbm-tuned` rows of [results/runs.csv](results/runs.csv).

| Training rows | Candidates fitted | Chosen | Choice-set AP, first → tuned | Test AP, first → tuned | Test AP at small lenders, first → tuned |
|---|---|---|---|---|---|
| 100,000 | 25 | 127 leaves, 50 rows per leaf, min_data_per_group 100 | 0.8018 → 0.8032 | 0.8028 → 0.8043 | 0.5913 → 0.5988 |
| 300,000 | 25 | 255 leaves, 20 rows per leaf, min_data_per_group 100 | 0.8194 → 0.8201 | 0.8208 → 0.8207 | 0.6179 → 0.6207 |
| 1,000,000 | 25 | 1,023 leaves, 20 rows per leaf, min_data_per_group 30 | 0.8344 → 0.8354 | 0.8361 → 0.8363 | 0.6485 → 0.6489 |
| 3,000,000 | 4 | 1,023 leaves, 20 rows per leaf, min_data_per_group 30 | 0.8458 → 0.8465 | 0.8479 → 0.8485 | 0.6775 → 0.6817 |
| 6,996,607 | 4 | 63 leaves, 20 rows per leaf, min_data_per_group 10 | 0.8537 → 0.8540 | 0.8558 → 0.8558 | 0.7013 → 0.7018 |

Side by side with TabPFN-4:

| Ranking score (AP), seed 0 | 100k rows | 1M rows | 7M rows |
|---|---|---|---|
| All applicants: LightGBM, first settings | 0.803 | 0.836 | 0.856 |
| All applicants: LightGBM, tuned | 0.804 | 0.837 | 0.856 |
| All applicants: TabPFN-4 | 0.841 | 0.860 | 0.869 |
| Small lenders: LightGBM, first settings | 0.589 | 0.644 | 0.700 |
| Small lenders: LightGBM, tuned | 0.596 | 0.648 | 0.701 |
| Small lenders: TabPFN-4 | 0.659 | 0.730 | 0.769 |

Tuning raised LightGBM's score by 0.001 or less across all applicants, and by 0.007 or less at small lenders. TabPFN-4 stays ahead at 100,000, 1 million and 7 million rows, the three sizes where both were run.

With ranges, seed 0 (same bootstrap as above):

| AP | All applicants | Small lenders |
|---|---|---|
| Tuned minus first settings, at 100k rows | +0.001 (+0.000 to +0.002) | +0.007 (+0.001 to +0.014) |
| Tuned minus first settings, at 1M rows | +0.001 (+0.000 to +0.002) | +0.004 (−0.003 to +0.010) |
| Tuned minus first settings, at full size | +0.000 (−0.001 to +0.001) | +0.001 (−0.003 to +0.005) |
| TabPFN-4 minus tuned LightGBM, both at 100k rows | +0.037 (+0.035 to +0.039) | +0.062 (+0.051 to +0.074) |
| TabPFN-4 minus tuned LightGBM, both at 1M rows | +0.023 (+0.022 to +0.025) | +0.082 (+0.071 to +0.093) |
| TabPFN-4 minus tuned LightGBM, both at full size | +0.013 (+0.012 to +0.015) | +0.068 (+0.059 to +0.078) |
| TabPFN-4 at 1M minus tuned LightGBM at full size | +0.004 (+0.003 to +0.005) | +0.030 (+0.021 to +0.039) |

## Choices made along the way

- **AP was the main metric, and "yes/no calls right" the plain-language one, before any TabPFN-4 result.** The "84 in 100" figure was picked afterwards, because it is the easiest to picture; the README says so next to it. Its 10% share was already set in the code. All four measures are in the README tables.
- **The test set is smaller than our own rule asked for.** The rule gave 200,000 rows. We fixed it at 100,000 before any TabPFN-4 result, so that two large runs fitted the API budget. LightGBM's small-lender gain was first checked to be measurable at that size: [results/hmda_100k_check.csv](results/hmda_100k_check.csv).
- **LightGBM's learning rate and tree cap were raised** after early HMDA fits reached the cap without stopping. All HMDA fits were then rerun with the new settings.

## Second dataset: SAML-D (synthetic)

LightGBM first, then TabPFN-4 below. The task is to spot laundering among 1,558,821 transfers from 1 July to 23 August 2023, 1,813 of them laundering, after training on up to 7,946,031 earlier ones. Three seeds per size.

![Line chart of average precision against training rows for three views. With both accounts' history LightGBM is near perfect from 100,000 rows up. With the sending bank's view it rises from 0.44 to 0.81 and levels off at about 3 million rows. With the transfer alone it stays at 0.10 or below.](plots/samld_views_ap.png)

| What the model sees, AP | 1M rows | 3M rows | 7.9M rows |
|---|---|---|---|
| Sending bank's view (main setup) | 0.757 | 0.813 | 0.814 |
| Both accounts' history | 1.000 | 1.000 | 1.000 |
| The transfer alone | 0.086 | 0.100 | 0.103 |

- **From 3M rows to all of them,** the main setup's AP changes by +0.002 (95% range −0.013 to +0.019): not measurable.
- **The simulator leaves a shortcut.** A first-ever transfer between two accounts that were both already active is laundering in every one of the 1,255 cases in the test window. That one rule catches 69% of the cases. A model that sees both accounts finds it easily, so the main setup uses only what the sending bank would know. **We chose that view after finding the shortcut.**
- **Some early runs were scored on the same July and August window:** LightGBM at 100k to 300k rows, the first look at the shortcut, and a first check of the test-set size. Later choices were made on June.
- **Alerts needed to catch 90% of the laundering, from 1M rows to all:** 4,367 to 3,520 overall. On the shortcut cases alone the count falls by 1,382 (95% range 699 to 1,903). On the others it falls by 114, with a range from 592 fewer to 1,056 more: not measurable.

### TabPFN-4 on SAML-D

The sending bank's view only, 33 input columns, seed 0. The full-size and 1M runs were made on 19 December 2026, the 100k run on 20 December, all with the same client version, model file and number of estimators as the HMDA runs. Source: [results/runs.csv](results/runs.csv) and the `samld` `tabpfn-v4` files in [results/runs](results/runs).

**Test set.** All 1,813 laundering transfers of the test window and 120,000 of the other 1,557,008, drawn at random and weighted by 12.98 so that AP and alert counts stand for the whole window. The set was fixed before any TabPFN-4 run on SAML-D. LightGBM is scored on the same rows, which is why its numbers here differ from the whole-window numbers above.

| | Full size | 1M rows | 100k rows |
|---|---|---|---|
| Training rows sent | 7,946,031 | 1,000,000 | 100,000 |
| Server time, preparing the training rows | 90.5 s | 11.8 s | 1.4 s |
| Server time, prediction | 814.3 s | 53.9 s | 6.0 s |
| Total time seen from the laptop, with upload | 945 s | 82 s | 12 s |
| Tokens quoted beforehand | 2,499,826 | 2,499,826 | 110,551 |
| Tokens charged | 2,499,826 | 2,499,826 | 110,551 |
| Training rows used, according to the server | not reported | not reported | not reported |
| Fit job ID | `01a28b9e-6149-7ef0-9a14-3ec5d8909345` | `01a28bac-9845-7353-90d8-6776d8a07800` | `01a290d1-542e-7982-98f3-857a8e060582` |
| Prediction job ID | `01a28b9f-e806-7ce2-a905-fc62d4e211d3` | `01a28bac-cffa-7cd3-bb80-8a21857be66e` | `01a290d1-5fba-7482-9364-455edddd8358` |

The server does not report a row count here either. Prediction took 15.1 times as long for 7.9 times as many rows, and preparing the training rows 7.7 times as long.

95% ranges from 2,000 bootstrap resamples of whole sending accounts, the same resample for both models; they do not cover the seed. LightGBM is seed 0, which at full size was the best of its three seeds on this test set (0.795 to 0.836). Each case group keeps every non-laundering transfer and only its own laundering ones: 1,255 flagged by the shortcut, 558 others. Source: [results/samld_tabpfn_vs_lightgbm.csv](results/samld_tabpfn_vs_lightgbm.csv).

| AP | Model | 100k rows | 1M rows | Full size | Gain, 100k to 1M | Gain, 1M to full |
|---|---|---|---|---|---|---|
| All cases | TabPFN-4 | 0.765 | 0.872 | 0.892 | +0.107 (+0.084 to +0.132) | +0.020 (+0.007 to +0.033) |
| All cases | LightGBM | 0.426 | 0.773 | 0.836 | +0.347 (+0.298 to +0.388) | +0.062 (+0.039 to +0.085) |
| Cases the shortcut flags | TabPFN-4 | 0.662 | 0.798 | 0.839 | +0.136 (+0.100 to +0.168) | +0.041 (+0.018 to +0.062) |
| Cases the shortcut flags | LightGBM | 0.401 | 0.658 | 0.740 | +0.257 (+0.205 to +0.301) | +0.082 (+0.043 to +0.118) |
| Other cases | TabPFN-4 | 0.754 | 0.890 | 0.887 | +0.136 (+0.084 to +0.195) | −0.003 (−0.024 to +0.016) |
| Other cases | LightGBM | 0.151 | 0.804 | 0.877 | +0.653 (+0.572 to +0.708) | +0.073 (+0.044 to +0.105) |

| TabPFN-4 minus LightGBM, AP | All cases | Cases the shortcut flags | Other cases |
|---|---|---|---|
| Both at 100k rows | +0.338 (+0.291 to +0.381) | +0.261 (+0.211 to +0.304) | +0.603 (+0.500 to +0.683) |
| Both at 1M rows | +0.098 (+0.077 to +0.120) | +0.140 (+0.106 to +0.174) | +0.086 (+0.056 to +0.118) |
| Both at full size | +0.056 (+0.040 to +0.073) | +0.099 (+0.072 to +0.126) | +0.010 (−0.006 to +0.025) |
| TabPFN-4 at 100k, LightGBM at 1M | −0.009 (−0.036 to +0.018) | +0.004 (−0.036 to +0.046) | −0.050 (−0.107 to +0.003) |
| TabPFN-4 at 1M, LightGBM at full size | +0.036 (+0.017 to +0.055) | +0.058 (+0.026 to +0.090) | +0.013 (−0.008 to +0.032) |
| TabPFN-4's gain minus LightGBM's, 100k to 1M | −0.240 (−0.284 to −0.191) | −0.121 (−0.169 to −0.069) | −0.517 (−0.600 to −0.412) |
| TabPFN-4's gain minus LightGBM's, 1M to full | −0.042 (−0.064 to −0.020) | −0.041 (−0.077 to −0.002) | −0.076 (−0.110 to −0.044) |

| Alerts to catch 90% | Model | 100k rows | 1M rows | Full size | Change, 100k to 1M | Change, 1M to full |
|---|---|---|---|---|---|---|
| All cases | TabPFN-4 | 4,214 | 2,683 | 2,592 | −1,531 (−2,063 to −1,025) | −91 (−376 to +117) |
| All cases | LightGBM | 16,852 | 4,058 | 3,215 | −12,793 (−16,817 to −9,147) | −843 (−1,323 to −389) |
| Cases the shortcut flags | TabPFN-4 | 3,595 | 2,193 | 2,038 | −1,401 (−2,154 to −934) | −156 (−376 to +13) |
| Cases the shortcut flags | LightGBM | 11,315 | 4,036 | 2,829 | −7,279 (−9,381 to −5,164) | −1,207 (−1,894 to −688) |
| Other cases | TabPFN-4 | 3,292 | 1,320 | 1,942 | −1,972 (−2,323 to −1,025) | +623 (−402 to +1,129) |
| Other cases | LightGBM | 38,753 | 1,826 | 1,397 | −36,927 (−51,262 to −16,374) | −428 (−856 to +1,350) |

On the other cases at full size, LightGBM needs fewer alerts than TabPFN-4 (1,397 against 1,942), but the range of the difference, +545 (−947 to +908), includes zero. The comparison needs the SAML-D data, so `make report` does not rebuild it: run `.venv/bin/python -m gobig.versus compare samld` after `make data`. The repo keeps TabPFN-4's scores for these test transfers, but no SAML-D rows or labels.

The licence is CC BY-NC-SA 4.0. This repo contains results computed from SAML-D, but none of its rows.

## Interest rates on HMDA

Loans that were made only, seed 0, the same 100,000 test loans for both models, 43 input columns. All three TabPFN-4 runs were made on 18 December 2026, with the same client version, model file and number of estimators as the denial runs. Source: [results/runs.csv](results/runs.csv) and the three `hmda_rate` `tabpfn-v4` files in [results/runs](results/runs).

| | Full size | 1M rows | 100k rows |
|---|---|---|---|
| Training rows sent | 4,791,256 | 1,000,000 | 100,000 |
| Server time, preparing the training rows | 122.2 s | 26.1 s | 4.3 s |
| Server time, prediction | 458.3 s | 72.1 s | 8.8 s |
| Total time seen from the laptop, with upload | 600 s | 106 s | 35 s |
| Tokens quoted beforehand | 2,418,936 | 2,418,936 | 94,323 |
| Tokens charged | 2,418,936 | 2,418,936 | 94,336 |
| Training rows used, according to the server | not reported | not reported | not reported |
| Fit job ID | `01a2869a-bc2a-7212-9d5d-1df913fa1b46` | `01a286a3-df7e-7e93-a152-bcd364d151fe` | `01a288f3-2aa1-7421-8c56-de48347d380c` |
| Prediction job ID | `01a2869c-b786-71f2-ab3e-ab8c86df4efc` | `01a286a4-51a1-7180-95f6-481972fbf2f8` | `01a288f3-57d5-7202-a4b1-3f2602df24d1` |

The server does not report a row count here either. Prediction took 6.4 times as long for 4.8 times as many rows, and preparing the training rows 4.7 times as long.

Typical error (RMSE) in basis points, lower is better. 95% ranges from 2,000 bootstrap resamples of the 100,000 test loans, the same resample for both models; they do not cover the seed. Source: [results/hmda_rate_tabpfn_vs_lightgbm.csv](results/hmda_rate_tabpfn_vs_lightgbm.csv), which also has the average error and the share of loans within 25 basis points.

| RMSE, basis points | Model | 100k rows | 1M rows | Full size | Change, 100k to 1M | Change, 1M to full |
|---|---|---|---|---|---|---|
| All loans | TabPFN-4 | 75.9 | 70.1 | 68.3 | −5.8 (−6.3 to −5.3) | −1.8 (−2.0 to −1.6) |
| All loans | LightGBM | 90.9 | 78.3 | 73.3 | −12.5 (−13.0 to −12.1) | −5.1 (−5.4 to −4.8) |
| Small lenders | TabPFN-4 | 86.4 | 71.9 | 68.3 | −14.5 (−16.5 to −12.6) | −3.6 (−4.4 to −2.8) |
| Small lenders | LightGBM | 110.1 | 92.1 | 81.1 | −18.0 (−19.7 to −16.2) | −11.0 (−12.2 to −9.9) |

| TabPFN-4 minus LightGBM, RMSE | All loans | Small lenders |
|---|---|---|
| Both at 100k rows | −15.0 (−15.6 to −14.3) | −23.7 (−25.9 to −21.4) |
| Both at 1M rows | −8.2 (−8.7 to −7.8) | −20.2 (−22.0 to −18.4) |
| Both at full size | −5.0 (−5.3 to −4.7) | −12.8 (−14.1 to −11.4) |
| TabPFN-4 at 100k, LightGBM at 1M | −2.4 (−2.9 to −1.9) | −5.7 (−7.4 to −3.9) |
| TabPFN-4 at 1M, LightGBM at full size | −3.2 (−3.5 to −2.8) | −9.2 (−10.5 to −7.8) |
| TabPFN-4's change minus LightGBM's, 100k to 1M | +6.7 (+6.1 to +7.4) | +3.5 (+1.5 to +5.5) |
| TabPFN-4's change minus LightGBM's, 1M to full | +3.3 (+2.9 to +3.6) | +7.4 (+6.2 to +8.7) |

A negative difference means TabPFN-4's error is smaller. The last two rows are positive because LightGBM's error falls more. LightGBM was tuned only for denial, not for the interest rate. Over three seeds and the whole test pool, its average error falls from 0.57 to 0.54 percentage points between 1M rows and all 4,791,256 loans: [results/findings.md](results/findings.md).

## Limits

- One TabPFN-4 seed per size, except denial at 1M rows and full size, which have two: three sizes for each task. The shape of its curves between them is unknown, and so is whether they level off before the full size.
- One year of one country's data, with a random split. This does not test how the models hold up as conditions change.
- TabPFN-3.5 was not run. Its 1M-row limit, and TabPFN-4's 10M, are from Prior Labs' documentation.
- Labels are lenders' decisions, including any bias in them. Fairness was not measured.

## Rerunning everything

The step-by-step guide, [TUTORIAL.md](TUTORIAL.md), covers every command: rebuilding the results, starting again from the raw data, and repeating the TabPFN-4 runs.
