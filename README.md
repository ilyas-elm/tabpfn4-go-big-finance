# Is it worth showing a model every example? 7 million US mortgage decisions, put to the test

A family applies for a mortgage. Will the lender say no?

**Even with 1 million example applications, TabPFN-4 ranks applications by their risk of denial better than LightGBM, a widely used standard method, does with all 7 million, tuned or not. The gap is biggest for applicants at small lenders.**

On a score where 1.0 is perfect, that is 0.730 against 0.700 at small lenders, and a narrow 0.860 against 0.856 across all applicants.

![Two line charts of average precision against training rows. TabPFN-4 is above LightGBM, tuned or not, at 100,000, 1 million and 7 million rows, with a much wider gap for applicants at small lenders. Tuned LightGBM, dashed, lies almost on top of the first settings.](plots/hmda_denial_ap.png)

- **TabPFN-4 beat LightGBM with 100,000, 1 million and 7 million rows, the three sizes we tested,** by most at small lenders. It was also ahead on interest rates (with 100,000, 1 million and 4.8 million rows) and on simulated money laundering (with 100,000, 1 million and 7.9 million).
- **More rows still help TabPFN-4.** At small lenders its score goes from 0.659 with 100,000 rows to 0.730 with 1 million. With all 7 million, its score rises to 0.769 at small lenders and 0.869 across all applicants.
- **Cautions.** LightGBM gains *more* from the extra rows than TabPFN-4 does. Tuning LightGBM did not close the gap. TabPFN-4 was run twice only for denial with 1 million and 7 million rows, where the two runs differed by 0.006 or less; every other TabPFN-4 number is one run.

The mortgage data is real and public, but its labels are lenders' decisions. They don't say whether a borrower would have repaid, or whether a decision was fair.

## Run it yourself in one command

```bash
make report
```

This rebuilds the comparison, the findings and the plots from the saved results in this repo. It needs Python 3.10 or newer, but no data download, no API token and no tokens spent. On a Mac, LightGBM also needs `brew install libomp`. To start again from the raw data, see the [appendix](APPENDIX.md#rerunning-everything).

## The result in everyday terms

All four columns are scored on the same 100,000 applications, held back from every model.

| Applicants at small lenders | LightGBM, 1M rows | LightGBM, 7M rows | TabPFN-4, 1M rows | TabPFN-4, 7M rows |
|---|---|---|---|---|
| Of 100 applications it is most sure about, how many were denied | 71 | 76 | 79 | **84** |
| Share of applications to read, riskiest first, to find 80% of the denials | 36% | 31% | 28% | **25%** |
| Yes/no calls right, out of 100 | 89.7 | 90.8 | 91.4 | **92.0** |
| Ranking score (AP) | 0.644 | 0.700 | 0.730 | **0.769** |

| All applicants | LightGBM, 1M rows | LightGBM, 7M rows | TabPFN-4, 1M rows | TabPFN-4, 7M rows |
|---|---|---|---|---|
| Of 100 applications it is most sure about, how many were denied | 98.6 | 99.3 | 99.5 | **99.7** |
| Share of applications to read, riskiest first, to find 80% of the denials | 32% | 30% | 29% | **28%** |
| Yes/no calls right, out of 100 | 88.2 | 89.1 | 89.2 | **89.6** |
| Ranking score (AP) | 0.836 | 0.856 | 0.860 | **0.869** |

"Most sure about" means the 10% of applications the model rates most likely to be denied. At small lenders, 84 in 100 of those had really been denied when TabPFN-4 saw all 7 million rows, up from 79 with 1 million. **We picked this figure after the runs, because it is the easiest to picture.** The ranking score is the measure we fixed before any TabPFN-4 result.

For scale, always answering "approved" would be right 85.3 times out of 100 at small lenders and 75.0 times overall.

Every step from 1 million to 7 million rows in these tables is larger than the uncertainty from the choice of test applications. The ranges are in the [appendix](APPENDIX.md#results-with-ranges).

## Did tuning LightGBM change this?

Hardly. We tried 24 other settings for LightGBM, such as bigger trees and other ways of handling the lender column. At each of the five sizes we kept the one that scored best on a separate set of 499,769 applications, never on the test applications.

| Ranking score (AP) | 100k rows | 1M rows | 7M rows |
|---|---|---|---|
| All applicants: LightGBM, first settings | 0.803 | 0.836 | 0.856 |
| All applicants: LightGBM, tuned | 0.804 | 0.837 | 0.856 |
| All applicants: TabPFN-4 | 0.841 | 0.860 | 0.869 |
| Small lenders: LightGBM, first settings | 0.589 | 0.644 | 0.700 |
| Small lenders: LightGBM, tuned | 0.596 | 0.648 | 0.701 |
| Small lenders: TabPFN-4 | 0.659 | 0.730 | 0.769 |

Tuning raised LightGBM's score by 0.001 or less across all applicants, and by 0.007 or less at small lenders. TabPFN-4 stays ahead at 100,000, 1 million and 7 million rows, the three sizes where both were run. With 1 million rows it is still ahead of tuned LightGBM with all 7 million: by 0.004 overall and 0.030 at small lenders. The ranges, and how the settings were chosen, are in the [appendix](APPENDIX.md#tuned-lightgbm).

## The interest rate tells the same story

For the loans that were made, we also asked each model to predict the interest rate. Errors are in basis points: 100 basis points is one percentage point.

![Two line charts of interest-rate error against training rows. TabPFN-4's error is below LightGBM's at 100,000, 1 million and 4.8 million rows, for all loans and, by more, for loans from small lenders.](plots/hmda_rate_rmse.png)

| Interest rate, the same 100,000 test loans | LightGBM, 1M rows | LightGBM, 4.8M rows | TabPFN-4, 1M rows | TabPFN-4, 4.8M rows |
|---|---|---|---|---|
| Typical error, all loans (basis points, lower is better) | 78.3 | 73.3 | 70.1 | **68.3** |
| Typical error, loans from small lenders | 92.1 | 81.1 | 71.9 | **68.3** |
| All loans predicted within a quarter of a percentage point, out of 100 (higher is better) | 29.3 | 31.2 | 33.6 | **34.6** |

- **With 1 million rows, TabPFN-4's error is 3.2 basis points smaller than LightGBM's with all 4.8 million** (range 2.8 to 3.5).
- **With only 100,000 rows, TabPFN-4's error (75.9) is already below LightGBM's with 1 million (78.3),** by 2.4 basis points (range 1.9 to 2.9).
- **More rows help TabPFN-4, but less and less.** From 100,000 to 1 million rows its error falls by 5.8 points. From 1 million to 4.8 million rows its error falls by 1.8 points across all loans and by 3.6 at small lenders. LightGBM's falls by 5.1 and 11.0, so here too LightGBM gains more.
- LightGBM was tuned only for denial, where TabPFN-4's lead across all applicants was small (0.014 in ranking score with all rows), and not for the interest rate, where TabPFN-4's error is 7% lower than LightGBM's with all rows. Ranges and run details are in the [appendix](APPENDIX.md#interest-rates-on-hmda).

## Why more rows can help

Many methods, LightGBM included, boil their examples down to a set of rules and then put the examples away. TabPFN-4 works more like an analyst with the whole archive on the desk: it doesn't train on your data, it reads the example cases and answers the new one. The question is whether a bigger archive makes for better answers.

The archive has a size limit, set out in Prior Labs' documentation. The previous version, TabPFN-3.5, can't take more than 1 million rows: that is the dashed line in the plot. So everything to the right of the line is something only TabPFN-4 can do. TabPFN-4 takes up to 10 million, so all 7 million mortgage decisions fit.

That may be why small lenders gain most. A lender with 700 examples in the full set has only about 100 of them in a random 1 million rows. This is our reading of the result. We did not test the cause separately.

## A rule of thumb

**If the cases you care about are spread over many small groups, test more rows. If only the overall average matters, 1 million rows may already be close.** Here, going from 1 million to 7 million rows, the ranking score rose by 0.039 for small lenders and by 0.009 overall. From 100,000 to 1 million rows it rose by 0.072 and 0.019. This comes from one dataset, so treat it as something to check on your own data.

## Where more rows didn't help much

- **Overall yes/no calls.** Going from 1 million to 7 million rows gave TabPFN-4 only 0.4 more right answers per 100. On this measure, TabPFN-4 with 1 million rows and LightGBM with 7 million are too close to separate.
- **TabPFN-4's edge shrinks as rows are added.** LightGBM starts lower and catches up part of the way. With small lenders, the lead in ranking score goes from 0.086 at 1 million rows to 0.069 at 7 million.
- **The interest rate, with TabPFN-4.** From 1 million to 4.8 million loans its typical error fell by only 1.8 basis points, about 0.02 percentage points.
- **Spotting money laundering, with LightGBM.** Past about 3 million example transfers, more rows brought no measurable gain.
- **Spotting money laundering, with TabPFN-4.** From 1 million to 7.9 million rows, the checking needed to catch 90% of the laundering fell by only 91 transfers, too little to measure, and the cases the shortcut does not flag gained nothing measurable.
- **Cost.** Each TabPFN-4 run with 1 million rows or more was charged about 2.4 million API tokens (2,418,936 for the interest rate, 2,416,084 for denial), against 93,839 with 100,000 rows. Prior Labs' default limits are 5,000,000 tokens a day and 5,000,000 a month: two such runs a day, and two a month. For this study the monthly limit was raised on request. LightGBM trained on all 7 million rows on a laptop in under 20 minutes.

## What the model can see matters too

A bank's analyst can only check a tiny fraction of millions of transfers. Which ones come first? We tried this on SAML-D, a *computer-generated* set of 9.5 million transfers, giving LightGBM three different views of the same data. The next section adds TabPFN-4.

![Line chart of average precision against training rows for three views. With both accounts' history LightGBM is near perfect from 100,000 rows up. With the sending bank's view it rises from 0.44 to 0.81 and levels off at about 3 million rows. With the transfer alone it stays at 0.10 or below.](plots/samld_views_ap.png)

- **Both accounts' history:** near perfect with only 100,000 rows, so more rows have nothing to add. That is the simulator's doing. In the test period, every first-ever transfer between two accounts that were both already active was laundering. That one rule catches 69% of the cases, and real laundering would not be so tidy.
- **What the sending bank sees:** here more rows help, up to a point. The score was 0.757 with 1 million rows, 0.813 with 3 million and 0.814 with all 7.9 million. This is our main setup, because a real bank sees only its own customer's side. We chose it after finding the shortcut.
- **The transfer alone:** amount, time and type say too little. The score stays at 0.10 or below.

With the sending bank's view, going from 1 million rows to all of them cut LightGBM's checking (average of three fits, all 1.56 million test transfers) needed to catch 90% of the laundering from 4,367 to 3,520 transfers. Most of that saving comes from the cases the shortcut makes easier. On the other cases it is too small to measure.

## Spotting money laundering: TabPFN-4 against LightGBM

We then gave TabPFN-4 the sending bank's view. Both models are scored on one fixed test set: all 1,813 laundering transfers from the test period and 120,000 of the others, weighted to stand for all of them.

![Line chart of average precision against training rows on SAML-D. TabPFN-4 is above LightGBM at 100,000, 1 million and 7.9 million rows. LightGBM rises steeply up to about 3 million rows; TabPFN-4 starts much higher and rises less.](plots/samld_tabpfn_ap.png)

| Sending bank's view, the same test set | LightGBM, 1M rows | LightGBM, 7.9M rows | TabPFN-4, 1M rows | TabPFN-4, 7.9M rows |
|---|---|---|---|---|
| Ranking score (AP, higher is better) | 0.773 | 0.836 | 0.872 | **0.892** |
| Transfers to check, riskiest first, to catch 90% of the laundering (fewer is better) | 4,058 | 3,215 | 2,683 | **2,592** |

- **With 1 million rows, TabPFN-4 already scores above LightGBM with all 7.9 million,** by 0.036 (range 0.017 to 0.055).
- **With only 100,000 rows, TabPFN-4 scores about what LightGBM reaches with 1 million:** 0.765 against 0.773, a difference too small to call (−0.009, range −0.036 to +0.018). LightGBM with 100,000 rows scores 0.426.
- **More rows help TabPFN-4, but less and less, and past 1 million measurably only on the cases the shortcut flags.** From 100,000 to 1 million rows its score rose by 0.107. From 1 million to 7.9 million rows it rose by 0.020 (range 0.007 to 0.033). On the other cases it did not change measurably past 1 million (−0.003, range −0.024 to +0.016).
- **LightGBM's line is one fit, and at 7.9 million rows it was the best of three** (0.795 to 0.836). The data is computer-generated, so treat this as a test of the method, not of real banks.

## What this does not show

- **How much TabPFN-4 varies between runs, beyond one check.** For denial we ran TabPFN-4 a second time with 1 million and 7 million rows. Its scores moved by 0.006 or less, and with the second run TabPFN-4 at 1 million rows was again ahead of LightGBM at 7 million: by 0.005 overall and 0.034 at small lenders. Every other TabPFN-4 number is a single run. LightGBM, run three times per size, moved by at most 0.007 on the small-lender ranking score at these two sizes.
- **That every one of the 7 million rows was used.** The server does not report a row count. The signs fit with it, but they are not proof: see the [appendix](APPENDIX.md#did-the-server-use-all-7-million-rows).
- **How TabPFN-3.5 would score.** We did not run it. TabPFN-4's score at 1 million rows is TabPFN-4's own, not a stand-in for TabPFN-3.5's.
- **A forecast.** The public file has no application dates, so the test applications are a random sample from the same year as the examples.
- **A way to decide on loans.** Race, ethnicity, sex and age were kept out of the inputs, but other fields, such as location, can stand in for them. We did not measure fairness.

## Glossary

- **AP (average precision):** one score for how well a model puts the denied applications at the top of its list. 1.0 is perfect. Random guessing would score 0.25 for all applicants and 0.15 at small lenders.
- **Rows:** the examples given to the model. Here, one row is one mortgage application and the lender's decision.
- **TabPFN-4:** Prior Labs' model for tables, used through its online service.
- **LightGBM:** a free, widely used method that builds thousands of small decision trees.
- **HMDA:** the US Home Mortgage Disclosure Act, which makes lenders publish data on their mortgage applications. We use 2023.
- **Small lender:** fewer than 1,000 decided applications in 2023. They received 11% of the applications.
- **Basis point:** one hundredth of a percentage point. A rate of 7.00% and one of 6.75% are 25 basis points apart.
- **Typical error (RMSE):** the square root of the average squared gap between the predicted and the real interest rate, so large misses count extra.
- **SAML-D:** a public, computer-generated set of bank transfers, some marked as money laundering.

## Where things are

- [APPENDIX.md](APPENDIX.md): setup, run times, job IDs, ranges and limits
- [results/runs.csv](results/runs.csv): every run
- [results/hmda_tabpfn_vs_lightgbm.csv](results/hmda_tabpfn_vs_lightgbm.csv): every number in the tables above, with its range
- [results/hmda_rate_tabpfn_vs_lightgbm.csv](results/hmda_rate_tabpfn_vs_lightgbm.csv): the same for the interest rate
- [results/findings.md](results/findings.md): all recorded findings, including the SAML-D results
- [src/gobig](src/gobig): the code
