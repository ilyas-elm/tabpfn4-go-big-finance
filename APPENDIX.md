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

LightGBM 4.7.0 with 63 leaves, learning rate 0.1 and the category columns declared as categories, lender included. The number of trees is chosen by early stopping on a random tenth of the training rows; the model is then refitted on all of them. Every fit stopped before its cap. Settings are the same at every size and **were not tuned further**.

Three seeds per size; the comparison with TabPFN-4 uses seed 0 for both. Fitting on an Apple M2 laptop with 8 GB of memory:

| Training rows | Fit time, lowest to highest of three seeds | Trees |
|---|---|---|
| 100,000 | 5–6 s | 192–282 |
| 300,000 | 14–16 s | 536–648 |
| 1,000,000 | 54–60 s | 1,376–1,565 |
| 3,000,000 | 259–326 s | 3,476–4,363 |
| 6,996,607 | 1,036–1,145 s | 7,278–8,122 |

## Choices made along the way

- **AP was the main metric, and "yes/no calls right" the plain-language one, before any TabPFN-4 result.** The "84 in 100" figure was picked afterwards, because it is the easiest to picture; the README says so next to it. Its 10% share was already set in the code. All four measures are in the README tables.
- **The test set is smaller than our own rule asked for.** The rule gave 200,000 rows. We fixed it at 100,000 before any TabPFN-4 result, so that two large runs fitted the API budget. LightGBM's small-lender gain was first checked to be measurable at that size: [results/hmda_100k_check.csv](results/hmda_100k_check.csv).
- **LightGBM's learning rate and tree cap were raised** after early HMDA fits reached the cap without stopping. All HMDA fits were then rerun with the new settings.

## Second dataset: SAML-D (synthetic)

Only LightGBM has been run here. The task is to spot laundering among 1,558,821 transfers from 1 July to 23 August 2023, 1,813 of them laundering, after training on up to 7,946,031 earlier ones. Three seeds per size.

| What the model sees, AP | 1M rows | 3M rows | 7.9M rows |
|---|---|---|---|
| Sending bank's view (main setup) | 0.757 | 0.813 | 0.814 |
| Both accounts' history | 1.000 | 1.000 | 1.000 |
| The transfer alone | 0.086 | 0.100 | 0.103 |

- **From 3M rows to all of them,** the main setup's AP changes by +0.002 (95% range −0.013 to +0.019): not measurable.
- **The simulator leaves a shortcut.** A first-ever transfer between two accounts that were both already active is laundering in every one of the 1,255 cases in the test window. A model that sees both accounts finds it easily, so the main setup uses only what the sending bank would know. **We chose that view after finding the shortcut.**
- **Some early runs were scored on the same July and August window:** LightGBM at 100k to 300k rows, the first look at the shortcut, and a first check of the test-set size. Later choices were made on June.
- **Alerts needed to catch 90% of the laundering, from 1M rows to all:** 4,367 to 3,520 overall. On the shortcut cases alone the count falls by 1,382 (95% range 699 to 1,903). On the others it falls by 114, with a range from 592 fewer to 1,056 more: not measurable.

The licence is CC BY-NC-SA 4.0. This repo contains results computed from SAML-D, but none of its rows.

## Interest rates on HMDA

Only LightGBM has been run. Its average error falls from 0.57 to 0.54 percentage points between 1M rows and all 4,791,256 loans. Details are in [results/findings.md](results/findings.md).

## Limits

- One TabPFN-4 seed per size, and only two sizes. The shape of its curve between them is unknown, and so is whether it levels off before 7 million.
- One year of one country's data, with a random split. This does not test how the models hold up as conditions change.
- TabPFN-3.5 was not run. Its 1M-row limit, and TabPFN-4's 10M, are from Prior Labs' documentation.
- Labels are lenders' decisions, including any bias in them. Fairness was not measured.

## Rerunning everything

| Command | What it does | Needs |
|---|---|---|
| `make report` | Rebuilds the comparison, findings and plot from saved results | Python 3.10+ |
| `make test` | Runs the checks on small made-up data | Python 3.10+ |
| `make hmda-data hmda-lightgbm hmda-checks` | Downloads HMDA (4.3 GB unzipped) and refits LightGBM | several hours |
| `make data shortcuts lightgbm checks` | The same for SAML-D | a Kaggle account and its API credentials (`KAGGLE_USERNAME` and `KAGGLE_KEY`, or `~/.kaggle/kaggle.json`) |
| `make all` | All of the above except the tests | all of the above |

Run `make setup` first for anything beyond the first two. The saved TabPFN-4 scores are reused, so none of these commands spends tokens. The HMDA step stops if the file is not the exact one used here, so saved scores are never matched to different applications.

To repeat the TabPFN-4 runs themselves, build the HMDA data, delete the three `tabpfn-v4` files in `results/runs`, then run:

```bash
.venv/bin/python -m gobig.decisive full
```

```bash
.venv/bin/python -m gobig.decisive small --rows-not-reported-ok
```

```bash
.venv/bin/python -m gobig.decisive tiny
```

Each command asks for your Prior Labs token and checks the price before sending anything. Together they were charged 4,926,007 tokens when we ran them. The 100k run was first made by `gobig.sweep`, our run queue, which sends the same request.
