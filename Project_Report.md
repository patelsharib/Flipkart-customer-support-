# Flipkart Customer Support Satisfaction Analysis

## Project summary (595 words)

This project examines customer-support satisfaction in the supplied Flipkart support dataset and asks whether ticket context can help identify cases likely to receive a low customer satisfaction score. The business use considered is prioritizing process review or follow-up capacity. The target is defined as CSAT 1–3 versus CSAT 4–5 before modeling. A score is not a direct measure of the entire service experience, and a prediction is not a judgment about a customer or employee. The analysis is intended as an educational decision-support study, not an automated customer or staffing system.

The source file contains 85,907 records and 20 columns. It covers issue reports from July 28 through August 31, 2023, and survey response dates from August 1 to August 31. There are no exact duplicate rows. CSAT is concentrated at the high end: 59,617 responses are rated 5, while 15,071 records (17.5%) fall in the low-CSAT class. A strong class imbalance makes accuracy alone misleading, so the project reports average precision, ROC AUC, precision, recall, F1, F2, balanced accuracy, and the share of cases the model would flag.

Data preparation parses the issue, survey, and order timestamps; derives issue hour, weekday, weekend, order age, and log item price; and preserves explicit indicators where order or price fields are absent. The project excludes customer comments, ticket and order identifiers, and staff names. Comments are missing in 66.5% of rows; item price and order time are each missing in about 80%. In addition, 3,128 response timestamps precede the corresponding issue timestamp. Because these timing fields are unreliable, response delay is not used as a predictor. Survey dates define chronological windows only and are not model inputs.

The training period is August 1–21 (56,291 cases), validation is August 22–24 (8,911), and the final holdout is August 25–31 (20,705). A no-information baseline is compared with balanced logistic regression, random forest, and histogram gradient boosting. The model is selected on validation average precision, then the alert threshold is tuned on that same validation window using F2. The selected balanced logistic regression reaches validation average precision of 0.234. On the final week it reaches average precision 0.229 and ROC AUC 0.627, compared with the holdout low-CSAT prevalence of 0.152. At a fixed 0.50 threshold, precision is 19.7% and recall is 62.9%. The validation-tuned threshold reaches 93.4% recall, but flags 85.2% of all tickets with 16.7% precision. The ranking lift is real but modest, and the high-recall operating point is not practical for queue reduction.

Exploratory analysis finds a 26.5% low-CSAT rate among email tickets versus 17.3% inbound and 16.8% outcall. Cancellation (24.1%), Product Queries (23.1%), and Order Related (21.4%) are higher than Returns (14.8%). The three planned chi-square tests find associations between low CSAT and channel, issue category, and shift after Holm correction. Cramer’s V values are small (0.039–0.090), so the large sample makes modest differences statistically detectable; the associations are not causal findings. Feature permutation suggests subcategory, order age, and item price carry the most ranking signal, but those fields are sparse and should not be treated as verified drivers.

The practical recommendation is to use category-level results to review processes such as cancellations and product information, while measuring whether changes improve later CSAT. Do not use this model to rank agents, deny support, or automate routing. A stronger follow-up would add several months of data, improve order context and timestamp consistency, define a realistic alert capacity, and evaluate on multiple future time windows. It should also check calibration, subgroup performance, and operational costs before any limited pilot. The final test contains one week, so temporal stability is unknown.

## Data, validation, and headline results

- Records: 85,907; columns: 20; duplicate rows: 0.
- Low CSAT (score 1–3): 15,071 (17.5%).
- Chronological split: training Aug 1–21 (56,291), validation Aug 22–24 (8,911), test Aug 25–31 (20,705).
- Model choice: **Balanced logistic regression**, selected by validation average precision.
- Test average precision: 0.229; prevalence baseline: 0.152; ROC AUC: 0.627.

### Validation comparison

| Model | Average precision | ROC AUC |
|---|---:|---:|
| Balanced logistic regression | 0.234 | 0.619 |
| Random forest | 0.234 | 0.617 |
| Histogram gradient boosting | 0.233 | 0.620 |
| No-information baseline | 0.164 | 0.500 |

### Final holdout operating points

| Operating point | Threshold | Avg. precision | ROC AUC | Precision | Recall | Flagged share |
|---|---:|---:|---:|---:|---:|---:|
| baseline_fixed_0.50 | 0.500 | 0.152 | 0.500 | 0.000 | 0.000 | 0.0% |
| fixed_0.50 | 0.500 | 0.229 | 0.627 | 0.197 | 0.629 | 48.6% |
| validation_tuned_F2 | 0.315 | 0.229 | 0.627 | 0.167 | 0.934 | 85.2% |

The validation-tuned F2 threshold was 0.315. It catches many low ratings but flags 93.4% of tickets, so it is too broad for a capacity-limited alert queue. A fixed 0.50 threshold is more selective, but precision is only modestly above the holdout base rate. Neither result supports automated routing today.

## Planned association checks

Three chi-square tests were chosen before interpretation. Holm correction adjusts their p-values.

| Association | χ² | Holm adjusted p | Cramer’s V | Significant at 0.05 |
|---|---:|---:|---:|:---:|
| Channel vs low CSAT | 176.84 | 7.98e-39 | 0.045 | True |
| Issue category vs low CSAT | 690.78 | 1.53e-140 | 0.090 | True |
| Agent shift vs low CSAT | 130.96 | 2.43e-27 | 0.039 | True |

All three associations are statistically detectable, but effect sizes are small. The dataset is large, and differences between groups do not show that a channel, issue, or shift causes low satisfaction.

## Practical recommendations

1. Review cancellation, product-information, and order-related support flows. Their observed low-CSAT rates are elevated; start with process mapping and customer follow-up rather than agent-level scoring.
2. Improve completeness of order age and price context. Both are absent in about four out of five rows, limiting the usefulness and stability of related signals.
3. Correct event-time data before using response speed. More than three thousand rows have a response time earlier than the issue time.
4. Do not deploy automated customer triage or employee monitoring from this model. Agree on a manageable review capacity, then evaluate a threshold against that capacity on several future date windows.
5. If renewed, collect a longer time span, add only fields known at prediction time, evaluate calibration and subgroup error rates, and compare with a simple rules-based baseline.

## Limitations and privacy

The data covers only one month of survey responses, so future-period performance is uncertain. Ratings are imbalanced, some predictors are very sparse, and timestamps contain inconsistencies. Statistical significance is not causation. Staff names, ticket/order IDs, and free-text remarks are excluded from modeling; the supplied CSV itself contains them and is ignored by Git. Keep the raw file private unless you have permission to share it. The saved model is an educational candidate only.

## Chart guide

1. **CSAT score distribution:** check ordinal class imbalance and prevalence.
2. **Low versus high CSAT:** make the classification base rate visible.
3. **Survey response volume by date:** check changing daily sample size.
4. **Mean CSAT by survey date:** inspect short-term survey variation.
5. **Ticket volume by channel:** compare workload mix.
6. **Low-CSAT rate by channel:** compare dissatisfaction proportions across channels.
7. **Ticket volume by issue category:** identify high-volume support flows.
8. **Low-CSAT rate by category:** compare categories with at least 100 cases.
9. **Most common subcategories:** inspect detail within issue categories.
10. **Highest low-CSAT subcategories:** highlight sizable subcategory risks (n ≥ 300).
11. **Low-CSAT by tenure band:** examine association with broad experience groups.
12. **Low-CSAT by shift:** compare service periods at aggregate level.
13. **Recorded product category:** show product coverage and missingness.
14. **Log item-price distribution:** inspect skew among rows with observed price.
15. **Low-CSAT by issue hour:** inspect time-of-day variation.
16. **Mean CSAT by issue weekday:** compare reported weekday averages.
17. **Most-missing fields:** guide feature exclusions and data-quality priorities.
18. **Numeric correlation heatmap:** inspect pairwise associations, not causation.
19. **Test ROC curve:** show ranking tradeoffs across thresholds.
20. **Test precision–recall curve:** evaluate minority-class detection against prevalence.
21. **Test confusion matrix:** make false positives and false negatives concrete.
22. **Permutation importance:** show which feature groups affect test ranking when shuffled.
