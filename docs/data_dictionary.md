# Data dictionary

Each row represents one Taiwanese credit card customer. The observation window is April through September 2005. The target is default on the next payment. The workbook includes the following columns. Monetary amounts are nominal New Taiwan dollars (NT$).

| Original field | Meaning | Project handling |
|---|---|---|
| ID | Source customer identifier | Unique split key and audit join only |
| LIMIT_BAL | Granted credit limit, including supplementary family credit | Positive denominator for utilisation |
| SEX | 1 male, 2 female in the original coding | Audit only. Historical categories limit interpretation |
| EDUCATION | 1 graduate school, 2 university, 3 high school, 4 other | Audit only. Preserve undocumented 0, 5 and 6 |
| MARRIAGE | 1 married, 2 single, 3 other | Audit only. Preserve undocumented 0 |
| AGE | Age in years | Audit only. Age bands appear in the model card |
| PAY_0, PAY_2, PAY_3, PAY_4, PAY_5, PAY_6 | September, August, July, June, May, April status respectively | −1 is paid duly. Positive codes count months delayed, with 9 representing nine or more. Retain −2 and 0 as distinct undocumented codes. Only strictly positive codes count as delays |
| BILL_AMT1 … BILL_AMT6 | Statement amount for September back to April | Retain signed balances, including credits. A negative statement does not imply a negative payment |
| PAY_AMT1 … PAY_AMT6 | Amount paid in September back to April | Nonnegative. A zero records no payment amount in that month |
| default payment next month | Observed next-payment default, 1 yes and 0 no | Standardised to DEFAULT for evaluation |

September's payment is paired with August's statement for repayment ratios. April's payment has no March statement in this extract. A statement measures an outstanding amount, and the ratio is a proxy for repayment relative to the preceding balance. The source does not allocate each payment to a particular invoice. Nonpositive prior balances are ineligible denominators. The latest payment remains available in PAY_AMT1.

The 30,000 unique customers include 35 repeated complete non-ID observations and 817 repeated financial profiles beyond the first. Retaining distinct IDs preserves sparse and zero-activity profiles. The counts cannot identify duplicate people across different source IDs. There are no missing cells. A total of 3,932 statement entries are negative. Repayment status values range from −2 through 8 in the workbook. The codebook also permits 9. Exact per-column ranges and category counts are saved in the audit. [Data quality report](../reports/data_quality.json) · [UCI variable definitions](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)
