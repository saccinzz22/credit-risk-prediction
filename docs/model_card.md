# Model card · next-payment default

**Release 20261126T132602Z-fcf1f7** is a CPU-trained histogram gradient boosting classifier for studying portfolio modelling, calibration, explainability and model serving. Its intended users are students and reviewers reproducing a historical experiment. Credit approval, pricing, collections and adverse-action decisions fall outside its intended use.

## Data and model

The model uses 19 financial inputs from 30,000 Taiwanese card customers. Derived features summarise utilisation, balances, payments and delay histories through September 2005. Customers are stratified by outcome across 21,000 training, three 1,500-customer validation groups and 4,500 test records. Financial preprocessing and median imputation fit inside training folds. IDs and four demographic columns are excluded from the feature allowlist.

The selected estimator fits 90 boosting iterations with learning rate 0.06, at most 15 leaves per tree, and no resampling. Original and engineered features yield 40 input columns before tree fitting. The validation Brier score for raw probabilities was 0.136843, against 0.136882 for sigmoid and 0.139066 for isotonic calibration. The release therefore serves the base probability. The packaging round trip matched predictions within an absolute tolerance of 1e−12.

## Frozen test measurements

| Quantity | Value | 95% stratified bootstrap interval |
|---|---:|---:|
| ROC-AUC | 0.7835 | 0.7665–0.7994 |
| Average precision | 0.5600 | 0.5306–0.5930 |
| Brier score | 0.1343 | 0.1292–0.1389 |
| Recall at 0.135 | 0.8434 | 0.8193–0.8635 |
| Hypothetical cost | 2,456 | 2,342–2,580.05 |

The 0.135 policy yielded 840 true positives, 156 false negatives, 1,676 false positives and 1,828 true negatives. Precision was 0.3339 and specificity 0.5217. False-alarm volume is substantial. The assumed five-unit cost of a missed default drove the policy. Both costs and risk bands are illustrative. Intervals condition on the fitted model, sample prevalence and one random split.

## Subgroup assessment

Sex-code 1 contained 1,766 customers and sex-code 2 contained 2,734. Their observed default rates were 25.4% and 20.0%. Their false-positive rates were 50.8% and 46.0%, and ROC-AUCs were 0.7582 and 0.8015. Mean predictions underestimated the observed rate for code 1 by 2.6 percentage points and overestimated it for code 2 by 1.6 points. Among education codes 1 and 2, recall was 79.7% and 87.4%. These sample differences warrant investigation. Subgroup estimates can fluctuate, and no adjust-for-multiple-comparisons inference was performed.

Age 60+ had only 43 test observations. Stratified rates requiring enough outcomes are suppressed below 50 records or with only one outcome. The table retains descriptive counts, prevalence and mean probabilities for context. Financial histories may encode unequal access to credit. Omitting direct demographic inputs cannot establish fairness. A false alarm could lead to harmful scrutiny if the prototype were misused. A missed event could understate portfolio risk. [Full subgroup table](../reports/evaluation/fairness.csv)

## Explanation and external validity

Mean absolute SHAP ranked delayed-month count, mean positive delay and September status highest. Attribution is on the base log-odds scale with a 64-customer training background and a seeded 160-customer held-out explanation sample. Correlated raw histories and derived features share information. Importance depends on the model and background. Hypothetically changing one feature does not establish a causal intervention.

The population, collection period and historical labels limit transportability. Random splits of a single snapshot provide no forward-period test. The dataset is unrepresentative of contemporary Indian borrowers. Real deployment would require representative recent data, forward validation, domain-specific cost and harm assessment, governance and regulatory review. [Evaluation output](../reports/evaluation/metrics.json) · [Dataset provenance](../data/README.md)
