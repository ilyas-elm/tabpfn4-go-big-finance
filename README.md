# Is it worth showing a model every example? 7 million US mortgage decisions, put to the test

A family applies for a mortgage. Will the lender say no?

**Shown 7 million example decisions instead of 1 million, TabPFN-4 got better at answering that, most of all for applicants at small lenders. Of the tenth of small-lender applications it was most sure would be denied, 84 in 100 really had been, up from 79.**

![Two line charts of average precision against training rows. TabPFN-4 is above LightGBM at 1 million and at 7 million rows, with a much wider gap for applicants at small lenders.](plots/hmda_denial_ap.png)

- **TabPFN-4 beat LightGBM, a widely used standard method, at both sizes we tested.** Even with 1 million rows it ranked applications better than LightGBM did with all 7 million.
- **Small lenders are where it matters.** TabPFN-4's lead is largest there, and so is its gain from seeing more rows.
- **Three cautions.** LightGBM gains *more* from the extra rows than TabPFN-4 does. TabPFN-4 was run only once per size. LightGBM was not tuned further, and tuning could narrow the gap.

The mortgage data is real and public, but its labels are lenders' decisions. They don't say whether a borrower would have repaid, or whether a decision was fair.

## Run it yourself in one command

```bash
make report
```

This rebuilds the comparison, the findings and the plot from the saved results in this repo. It needs Python 3.10 or newer, but no data download, no API token and no tokens spent. On a Mac, LightGBM also needs `brew install libomp`. To start again from the raw data, see the [appendix](APPENDIX.md#rerunning-everything).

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

"Most sure about" means the 10% of applications the model rates most likely to be denied. For scale, always answering "approved" would be right 85.3 times out of 100 at small lenders and 75.0 times overall.

Every step from 1 million to 7 million rows in these tables is larger than the uncertainty from the choice of test applications. The ranges are in the [appendix](APPENDIX.md#results-with-ranges).

## Why more rows can help

Many methods, LightGBM included, boil their examples down to a set of rules and then put the examples away. TabPFN-4 works more like an analyst with the whole archive on the desk: it doesn't train on your data, it reads the example cases and answers the new one. The question is whether a bigger archive makes for better answers.

The archive has a size limit, set out in Prior Labs' documentation. The previous version, TabPFN-3.5, accepts at most 1 million rows: the dashed line in the plot. TabPFN-4 accepts 10 million, so all 7 million mortgage decisions fit.

That may be why small lenders gain most. A lender with 700 examples in the full set has only about 100 of them in a random 1 million rows. This is our reading of the result. We did not test the cause separately.

## A rule of thumb

**If the cases you care about are spread over many small groups, test more rows. If only the overall average matters, 1 million rows may already be close.** Here the ranking score rose by 0.039 for small lenders and by 0.009 overall. This comes from one dataset, so treat it as something to check on your own data.

## Where more rows didn't help much

- **Overall yes/no calls.** Going from 1 million to 7 million rows gave TabPFN-4 only 0.4 more right answers per 100. On this measure, TabPFN-4 with 1 million rows and LightGBM with 7 million are too close to separate.
- **TabPFN-4's edge shrinks as rows are added.** LightGBM starts lower and catches up part of the way. With small lenders, the lead in ranking score goes from 0.086 at 1 million rows to 0.069 at 7 million.
- **Spotting money laundering, with LightGBM.** On SAML-D, a *synthetic* set of bank transfers, LightGBM improved up to about 3 million rows and then stopped: its ranking score was 0.813 with 3 million and 0.814 with all 7.9 million. From 1 million rows to all of them, the checking needed to catch 90% of the laundering fell from 4,367 to 3,520 transfers. Most of that saving comes from cases that a quirk of the simulator makes easier; on the other cases it is too small to measure. We have not run TabPFN-4 on this data.
- **Cost.** Each TabPFN-4 run was charged 2,416,084 API tokens. LightGBM trained on all 7 million rows on a laptop in under 20 minutes.

## What this does not show

- **How much TabPFN-4 varies between runs.** Our API budget covered one run per size. LightGBM, run three times per size, moved by at most 0.007 on the small-lender ranking score at these two sizes.
- **That every one of the 7 million rows was used.** The server does not report a row count. The signs fit with it, but they are not proof: see the [appendix](APPENDIX.md#did-the-server-use-all-7-million-rows).
- **How TabPFN-3.5 would score.** The plot shows its documented row limit. We did not run it.
- **A forecast.** The public file has no application dates, so the test applications are a random sample from the same year as the examples.
- **A way to decide on loans.** Race, ethnicity, sex and age were kept out of the inputs, but other fields, such as location, can stand in for them. We did not measure fairness.

## Glossary

- **AP (average precision):** one score for how well a model puts the denied applications at the top of its list. 1.0 is perfect. Random guessing would score 0.25 for all applicants and 0.15 at small lenders.
- **Rows:** the examples given to the model. Here, one row is one mortgage application and the lender's decision.
- **TabPFN-4:** Prior Labs' model for tables, used through its online service.
- **LightGBM:** a free, widely used method that builds thousands of small decision trees.
- **HMDA:** the US Home Mortgage Disclosure Act, which makes lenders publish data on their mortgage applications. We use 2023.
- **Small lender:** fewer than 1,000 decided applications in 2023. They received 11% of the applications.
- **SAML-D:** a public, computer-generated set of bank transfers, some marked as money laundering.

## Where things are

- [APPENDIX.md](APPENDIX.md): setup, run times, job IDs, ranges and limits
- [results/runs.csv](results/runs.csv): every run
- [results/hmda_tabpfn_vs_lightgbm.csv](results/hmda_tabpfn_vs_lightgbm.csv): every number in the tables above, with its range
- [results/findings.md](results/findings.md): all recorded findings, including the interest-rate and SAML-D results
- [src/gobig](src/gobig): the code
