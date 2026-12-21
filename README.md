# Do more examples make better predictions? TabPFN-4 on mortgages and money laundering

Banks and lenders make predictions all day. Will this mortgage application be turned down? What interest rate will this loan get? Is this bank transfer money laundering? Their models learn from past cases, and they have millions of them.

TabPFN-4, a new AI model for tables from Prior Labs, can take up to 10 million examples at once. Its previous version stopped at 1 million. **We tested whether the extra examples really make its predictions better.** We used three financial tasks and compared TabPFN-4 with LightGBM, a widely used standard tool for this kind of data.

## In short

- **Yes, more examples helped TabPFN-4 in all three tasks.** The biggest jump came from going from 100,000 to 1 million examples. Going on to all of them, up to 7.9 million, still helped measurably, but less.
- **The cases with the least data gained most: applicants at small lenders.** Take the small-lender applications that TabPFN-4 rated most likely to be denied, its riskiest 10%. 72 in 100 of them were really denied when it learned from 100,000 examples, 79 in 100 when it learned from 1 million, and 84 in 100 when it learned from all 7 million.
- **TabPFN-4 beat LightGBM at all three sizes we tested, in all three tasks.** Even with 1 million examples, it beat LightGBM trained on all of them. But past 1 million examples, LightGBM gains more from the extra ones, so the gap narrows as the data grows. See [where more examples didn't help much](#where-more-examples-didnt-help-much).

## How TabPFN-4 uses examples

Most prediction tools, LightGBM included, study their examples, boil them down to a set of rules, and put the examples away. TabPFN-4 works more like an experienced analyst with the whole archive on the desk: for each new case, it reads the past cases and answers in their light. So the question is whether a bigger archive gives better answers.

The archive has a size limit, set out in Prior Labs' documentation. TabPFN-3.5 takes at most 1 million examples; TabPFN-4 takes up to 10 million. So everything past 1 million examples in this study is something only TabPFN-4 can do.

## The data

Two datasets and three tasks. Each model learns from examples whose answers are known, then is scored on cases it has never seen. Within each task, both models are scored on the same test cases, whatever the number of examples.

| | Mortgages (HMDA 2023) | Money laundering (SAML-D) |
|---|---|---|
| What it is | US mortgage applications from 2023, which lenders must publish by law | Bank transfers made up by a simulator, some of them marked as laundering |
| Real or made up | Real | Computer-generated, because real laundering records are secret |
| Tasks | 1. Will the lender turn the application down? 2. For loans that were made, what interest rate? | 3. Which transfers are laundering? |
| Examples to learn from | Up to 7.0 million applications, and 4.8 million loans for the interest rate | Up to 7.9 million transfers |
| Test cases | 100,000 applications, and 100,000 loans | 1.56 million transfers from 1 July to 23 August 2023, 1,813 of them laundering |

The mortgage answers are lenders' decisions. They don't say whether a borrower would have repaid, or whether a decision was fair. Race, ethnicity, sex and age were kept out of the models' inputs.

## Task 1: will the mortgage application be turned down?

A family applies for a mortgage. Lenders, regulators and applicants all want to know which applications are likely to be denied. Each model ranked 100,000 applications it had never seen, from most to least likely to be denied. We look closely at **applicants at small lenders**, those with fewer than 1,000 decided applications in 2023, because each of these lenders leaves only a few examples behind.

**More examples made TabPFN-4 better at each step, most of all for applicants at small lenders.**

![Two line charts of the ranking score against the number of examples. TabPFN-4 is above LightGBM, tuned or not, at 100,000, 1 million and 7 million examples, with a much wider gap for applicants at small lenders. Both lines rise as examples are added.](plots/hmda_denial_ap.png)

| Applicants at small lenders | TabPFN-4, 100,000 examples | TabPFN-4, 1 million | TabPFN-4, all 7 million | LightGBM, all 7 million |
|---|---|---|---|---|
| Of its riskiest 10% of applications, how many in 100 were denied | 72 | 79 | **84** | 76 |
| Share of applications to check, riskiest first, to find 80% of the denials | 34% | 28% | **25%** | 31% |
| Ranking score (1.0 is perfect) | 0.659 | 0.730 | **0.769** | 0.700 |

Across all applicants, the pattern is the same but smaller. TabPFN-4's ranking score goes from 0.841 to 0.860 to 0.869, against 0.856 for LightGBM with all 7 million.

- **Each step up in examples helped,** by more than the luck of which applications were tested could explain.
- **Why small lenders gain most.** A lender with 700 applications in the full set has only about 100 of them among a random 1 million. With all 7 million, TabPFN-4 sees all 700. This is our reading of the result; we did not test the cause separately.
- **LightGBM was not just badly set up.** We tried 24 other settings for it. Its scores changed by 0.007 or less, and TabPFN-4 with 1 million examples still beat tuned LightGBM with all 7 million (the dashed line in the plot).
- We chose the "out of 100" measure after the runs, because it is the easiest to picture. The ranking score, which we fixed before seeing any TabPFN-4 result, tells the same story.

## Task 2: what interest rate will the loan get?

For the loans that were made, each model predicted the interest rate of 100,000 loans it had never seen. Errors are in basis points, hundredths of a percentage point. If the real rate is 7.00% and the model says 6.75%, it is 25 basis points off.

**More examples cut TabPFN-4's error, most of all for loans from small lenders: from 86.4 to 68.3 basis points.**

![Two line charts of the interest-rate error against the number of examples. TabPFN-4's error is below LightGBM's at 100,000, 1 million and 4.8 million examples, for all loans and, by more, for loans from small lenders. Both errors fall as examples are added.](plots/hmda_rate_rmse.png)

| Interest rate | TabPFN-4, 100,000 examples | TabPFN-4, 1 million | TabPFN-4, all 4.8 million | LightGBM, all 4.8 million |
|---|---|---|---|---|
| Typical error, loans from small lenders (basis points, lower is better) | 86.4 | 71.9 | **68.3** | 81.1 |
| Typical error, all loans | 75.9 | 70.1 | **68.3** | 73.3 |
| All loans predicted within a quarter of a percentage point, out of 100 | 31.5 | 33.6 | **34.6** | 31.2 |

- **Each step up in examples helped.** At small lenders, the error fell by 14.5 basis points from 100,000 to 1 million examples, and by 3.6 more from 1 million to all 4.8 million.
- **With 1 million examples, TabPFN-4 was already closer than LightGBM with all 4.8 million,** for all loans and for small lenders.
- LightGBM was tuned only for task 1, where TabPFN-4's lead across all applicants was small (0.014 in ranking score with all examples). It was not tuned for the interest rate, where TabPFN-4's error is 7% lower than LightGBM's with all examples.

## Task 3: which bank transfers are money laundering?

Banks must report suspicious transfers, but their analysts can check only a tiny share of millions. A good model puts the laundering at the top of the list, so that fewer checks catch more of it. Each model ranked the transfers from 1 July to 23 August 2023, 1,813 of them laundering among 1.56 million. To save tokens, it ranked all 1,813 and a random 120,000 of the others, weighted to stand for the rest. As a real bank would, each model saw only what the sending bank sees.

**From 100,000 to 1 million examples, the transfers an analyst must check to catch 90% of the laundering fell from 4,214 to 2,683.**

![Line chart of the ranking score against the number of examples on SAML-D. TabPFN-4 is above LightGBM at 100,000, 1 million and 7.9 million examples. TabPFN-4 rises steeply up to 1 million and little after; LightGBM rises steeply up to about 3 million.](plots/samld_tabpfn_ap.png)

| Money laundering | TabPFN-4, 100,000 examples | TabPFN-4, 1 million | TabPFN-4, all 7.9 million | LightGBM, all 7.9 million |
|---|---|---|---|---|
| Transfers to check, riskiest first, to catch 90% of the laundering (fewer is better) | 4,214 | 2,683 | **2,592** | 3,215 |
| Ranking score (1.0 is perfect) | 0.765 | 0.872 | **0.892** | 0.836 |

- **With all 7.9 million examples, the ranking score rose again,** from 0.872 to 0.892. But the checking fell by only 91 transfers, too little to measure.
- **With 1 million examples, TabPFN-4 already beat LightGBM with all 7.9 million,** on both measures.
- **A warning about this data.** The simulator leaves a shortcut: in the test period, a first-ever transfer between two accounts that were both already active was always laundering. That rule alone catches 69% of the cases. Past 1 million examples, TabPFN-4's ranking score rose measurably only on those cases. So treat this task as a test of the method, not of real banks. More in the [appendix](APPENDIX.md#second-dataset-saml-d-synthetic).

## Where more examples didn't help much

- **Mortgage yes/no calls, across all applicants.** From 1 million to 7 million examples, TabPFN-4 got only 0.4 more applications right per 100.
- **Interest rates, across all loans.** From 1 million to 4.8 million examples, TabPFN-4's typical error fell by only 1.8 basis points, about 0.02 percentage points.
- **Money laundering, past 1 million examples.** The checking fell by only 91 transfers, too little to measure, and the cases the shortcut does not flag gained nothing measurable. On those cases, LightGBM with all the examples caught up: the two can't be told apart.
- **The gap narrows as the data grows.** From 1 million examples to all of them, LightGBM gained more than TabPFN-4 in all three tasks.
- **Cost.** Each TabPFN-4 run with 1 million examples or more cost 2.4 to 2.5 million tokens, against about 0.1 million with 100,000 examples. Prior Labs' default limits are 5,000,000 tokens a day and 5,000,000 a month: two big runs a day, and two a month. For this study the monthly limit was raised on request. LightGBM learned from all 7 million mortgage applications on a laptop in under 20 minutes.

## What this does not show

- **How much TabPFN-4 varies from run to run, beyond one check.** We repeated the two biggest mortgage-denial runs. The ranking scores moved by less than 0.01, and TabPFN-4 with 1 million examples was again ahead of LightGBM with all 7 million. Every other TabPFN-4 number is a single run.
- **That the server used every example.** It doesn't report how many it used. The signs fit, but they are not proof: see the [appendix](APPENDIX.md#did-the-server-use-all-7-million-rows).
- **How TabPFN-3.5 would score.** We did not run it.
- **A forecast.** The public mortgage file has no application dates, so the test applications are a random sample from the same year as the examples.
- **A tool for deciding on loans.** Race, ethnicity, sex and age were kept out of the inputs, but other fields, such as location, can stand in for them. We did not measure fairness.

## Try it yourself

You can rebuild every number and plot on this page on a laptop, in a few minutes, for free and without downloading any data. The [step-by-step guide](TUTORIAL.md) shows how. It also shows how to go further, up to repeating the TabPFN-4 runs.

## Glossary

- **Example:** one past case with a known answer, such as one mortgage application and the lender's decision. Also called a row.
- **TabPFN-4:** Prior Labs' AI model for tables, used through its online service.
- **LightGBM:** a free, widely used tool that builds thousands of small decision trees. It is the usual standard for this kind of data.
- **Ranking score (average precision, AP):** how well a model puts the cases that matter, such as denials or laundering, at the top of its list. 1.0 is perfect. Random guessing would score 0.25 for all mortgage applicants, 0.15 at small lenders and 0.001 for laundering.
- **Small lender:** a lender with fewer than 1,000 decided applications in 2023. Together they received 11% of the applications.
- **Basis point:** a hundredth of a percentage point.
- **Typical error (RMSE):** the square root of the average squared gap between the predicted and the real interest rate, so that big misses count extra.
- **Range:** where a result would probably land with a different random set of test cases. When the range of a difference includes zero, the difference is too small to measure.
- **Token:** the unit Prior Labs charges in.
- **HMDA:** the US Home Mortgage Disclosure Act, which makes lenders publish data on their mortgage applications.
- **SAML-D:** a public, computer-generated set of bank transfers, some marked as money laundering.

## Where things are

- [TUTORIAL.md](TUTORIAL.md): how to rebuild and rerun everything, step by step
- [APPENDIX.md](APPENDIX.md): the technical details, including every result with its range, run times, job IDs, choices and limits
- [results/runs.csv](results/runs.csv): every run
- [results/hmda_tabpfn_vs_lightgbm.csv](results/hmda_tabpfn_vs_lightgbm.csv), [results/hmda_rate_tabpfn_vs_lightgbm.csv](results/hmda_rate_tabpfn_vs_lightgbm.csv) and [results/samld_tabpfn_vs_lightgbm.csv](results/samld_tabpfn_vs_lightgbm.csv): every number in the three tasks' tables, with its range
- [results/findings.md](results/findings.md): every recorded finding, in words
- [src/gobig](src/gobig): the code
