# Experiment report

**Question.** Can six months of financial records predict the next default, produce informative probabilities, and support an explicit illustrative classification policy? All measurements below come from the full CPU run with seed 42, two workers, sequential stratified folds and a verified UCI workbook. There are 21,000 training customers, 1,500 for model/calibration selection, 1,500 for calibration fitting, 1,500 for policy selection and 4,500 for the final evaluation. Reusing the selection cohort for multiple model comparisons can produce optimism. Independent policy and test cohorts bound the resulting leakage risk.

## 1 · Original-feature baselines

**Hypothesis and method.** Recent behaviour should carry signal above prevalence. Compare seven classifiers on the same five training folds. One-hot status codes and scale financial inputs for logistic regression. Median-impute tree inputs without scaling. Hyperparameters are recorded in configs/base.yaml.

| Model | Mean ROC-AUC ± fold SD | Mean AP | Final fit, seconds |
|---|---:|---:|---:|
| Prevalence dummy | 0.5000 ± 0.0000 | 0.2212 | 0.024 |
| Logistic regression | 0.7688 ± 0.0082 | 0.5449 | 0.112 |
| Decision tree | 0.7579 ± 0.0081 | 0.5130 | 0.110 |
| Random forest | 0.7813 ± 0.0090 | 0.5568 | 1.119 |
| Histogram gradient boosting | 0.7831 ± 0.0092 | 0.5628 | 0.167 |
| XGBoost | 0.7798 ± 0.0079 | 0.5543 | 0.074 |
| LightGBM | 0.7827 ± 0.0092 | 0.5600 | 0.127 |

**Finding.** Both linear and tree families ranked defaults above chance. The two strongest ensemble families advanced to the feature experiment. Fold variation exceeds several model-to-model gaps. Fold SD describes variation across partitions and cannot be read as a confidence interval.

## 2 · Feature ablation

**Hypothesis and method.** Summaries of consecutive and repeated delays could make patterns easier to learn. Add 21 backward-looking financial summaries to the same original columns, then refit with the same folds and parameters.

| Model | Raw → engineered CV AUC | Raw → engineered CV AP |
|---|---:|---:|
| Logistic | 0.7688 → 0.7770 | 0.5449 → 0.5475 |
| Histogram boosting | 0.7831 → 0.7866 | 0.5628 → 0.5657 |
| LightGBM | 0.7827 → 0.7880 | 0.5600 → 0.5659 |

**Finding.** Each family improved in mean CV ranking, although engineered logistic selection AUC fell from 0.7646 to 0.7626. The experiment supports retaining the feature set for the selected ensemble. It does not establish that each derived column helps individually.

## 3 · Imbalance treatments

**Hypothesis and method.** Increasing the training influence of defaults may raise recall at 0.5 while distorting probabilities. Compare within-fold sampling against raw logistic regression, and fold-specific positive-class weights against raw XGBoost. SMOTENC uses categorical repayment codes, scaled financial distances and minority/majority sampling ratio 0.6. Other random sampling treatments balance classes.

| Candidate | CV AP | Selection recall | Precision | Brier | Cost at 0.5 |
|---|---:|---:|---:|---:|---:|
| Logistic, unweighted | 0.5449 | 0.3373 | 0.6707 | 0.1393 | 1,155 |
| Balanced logistic | 0.5432 | 0.5331 | 0.5014 | 0.1819 | 951 |
| Random over | 0.5432 | 0.5392 | 0.5056 | 0.1815 | 940 |
| Random under | 0.5419 | 0.5392 | 0.5000 | 0.1826 | 944 |
| SMOTENC | 0.5400 | 0.4398 | 0.5959 | 0.1516 | 1,029 |
| XGBoost, unweighted | 0.5543 | 0.3494 | 0.6667 | 0.1373 | 1,138 |
| XGBoost, weighted | 0.5510 | 0.5693 | 0.4846 | 0.1796 | 916 |

**Finding.** Every treatment raised recall and lowered the assumed cost at this fixed threshold, but increased Brier loss and lowered CV AP. A threshold change also changes recall without forcing a shift in the estimated probability scale. The frozen pipeline uses no resampling. SMOTENC can still generate implausible cross-month trajectories even when status codes remain valid.

## 4 · Bounded hyperparameter search and model choice

**Hypothesis and method.** Tree complexity and shrinkage may improve the two strongest families. Run 20 sequential seeded Optuna trials per family, maximising mean training-fold ROC-AUC on the engineered representation. Compare the winning trials to their original configurations.

Histogram boosting advanced from 0.7866 to 0.7880 mean AUC and 0.5657 to 0.5664 AP. LightGBM rounded to 0.7880 AUC both before and after tuning, with AP moving from 0.5659 to 0.5645. The best histogram trial used learning rate 0.04354, 100 iterations and 18 leaves. Optimising among noisy fold means can favour chance. The experiment does not establish that 20 trials exhausted either search space.

Candidates within 0.002 of the best CV AUC were filtered to within 0.005 of the best remaining AP, then within 0.002 of the best remaining selection Brier. Among candidates within 0.02 cost units per selection customer of the best at the assumed-cost threshold of 1/6, preference went to simpler inputs, a predeclared model-family order, then median single-record latency. These tolerances are engineering choices. The resulting candidate was **features_hist**, using the original 90-iteration configuration. [All candidate metrics](evaluation/comparison.csv) · [Histogram trials](evaluation/trials_hist.csv) · [LightGBM trials](evaluation/trials_lgbm.csv)

## 5 · Probability calibration

**Hypothesis and method.** Post-fit calibration may reduce probability error. Freeze the training-fitted estimator. Fit sigmoid and isotonic alternatives on 1,500 calibration customers and compare them with the raw output on the separate selection cohort.

| Method | Brier | Log loss |
|---|---:|---:|
| Raw | 0.136843 | 0.433480 |
| Sigmoid | 0.136882 | 0.433611 |
| Isotonic | 0.139066 | 0.593802 |

**Finding.** Raw won by the predetermined Brier rule. The difference from sigmoid was small. Isotonic's worse log loss is consistent with an overly confident step function in sparsely sampled score regions. This experiment offers limited precision for differentiating the first two methods. [Reliability diagram](evaluation/calibration.png)

## 6 · Cost-sensitive thresholds

**Hypothesis and method.** A lower threshold should reduce missed defaults under a 5:1 cost ratio. Sweep the separate policy cohort in steps of 0.005, include all-positive/all-negative rules, and compare four selection objectives. In a tie the first grid point wins. True outcomes cost zero. Units are hypothetical.

| Objective | Threshold | Recall | Policy cost |
|---|---:|---:|---:|
| Default | 0.500 | 0.3795 | 1,095 |
| Highest F1 | 0.295 | 0.5572 | 880 |
| Highest precision at recall ≥ 0.70 | 0.180 | 0.7139 | 836 |
| Lowest cost | 0.135 | 0.8404 | 826 |

**Finding.** The 269-unit reduction from the default threshold is an in-sample policy-validation result. An observed optimum can move across cohorts. The risk-band display has independent boundaries at 0.20, 0.50 and 0.75. [Operating points](evaluation/thresholds.csv)

## 7 · Global and individual explanations

**Hypothesis and method.** Prior delay should influence the fitted model. Compute interventional TreeSHAP using 64 seeded training customers and 160 seeded test examples. Reconstruct base-model predictions from the additive explanations. Independently permute each original field four times on the same evaluation sample. Archive signed logistic coefficients for the linear baseline.

Mean absolute SHAP values were 0.273 for delayed-month count, 0.248 for mean positive delay and 0.217 for September status, in base log odds. Permuting the credit limit and September status reduced sample ROC-AUC by 0.057 and 0.056 respectively. Shuffling an original field changes all summaries derived from it, so its importance answers a different question.

The first false positive in frozen test order had probability 0.244 and an observed non-default. Mean positive delay added 0.314 log-odds units. The first false negative scored 0.051 and defaulted. Direction, input values and the full decomposition for both examples are archived. Individual outcomes remain uncertain even when a score is calibrated. Correlation and background choice limit causal interpretation. Recreate both waterfalls with make evaluate.

## 8 · Computational performance

**Hypothesis and method.** Moderate CPU models should serve single examples locally. Measure whole-pipeline training with a monotonic clock, median latency across nine warm single-record predictions, batch inference for 1,500 selection rows, and compressed artifact size. CV executes sequentially with at most two estimator workers.

The engineered histogram model fit in 0.311 s and had median single-record inference of 4.274 ms. Its candidate pipeline occupied 98,952 bytes. The raw forest needed 1.119 s, 16.354 ms and 1,116,676 bytes. The raw logistic pipeline took 0.112 s, 1.423 ms and 3,277 bytes. The released bundle occupied 100,174 bytes. Timing includes preprocessing, and these local warm measurements exclude HTTP travel, cold starts and concurrent load. They do not establish a service latency guarantee.

## 9 · Frozen test evaluation

**Hypothesis and method.** A fixed model, calibration and policy should retain useful ranking on held-out customers from the same cohort. Score 4,500 customers after writing the release. Generate 500 seeded class-stratified bootstrap resamples without refitting.

ROC-AUC was **0.7835** (95% interval 0.7665–0.7994), average precision **0.5600** (0.5306–0.5930), Brier **0.1343**, and log loss **0.4279**. The policy caught 840 of 996 defaults, missed 156 and generated 1,676 false alarms. Precision was 0.3339, recall 0.8434 and hypothetical cost 2,456. The observed default rate rose across the four illustrative bands from 11.2% to 29.6%, 62.5% and 82.7%. The highest band contained only 104 customers. These measurements describe historical within-population discrimination and error trade-offs. Generalisation to new periods and countries remains unknown. [Held-out metrics](evaluation/metrics.json) · [Band counts](evaluation/bands.csv) · [Subgroup limitations](../docs/model_card.md)
