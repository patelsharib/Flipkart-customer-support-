# Seven-minute project presentation script

The assignment brief asks for a video of at least seven minutes. This timed outline is ready to record with screen capture; it is not a video file. Show the notebook, report, selected charts, and evaluation tables while speaking.

## 0:00–0:45 — Opening and objective

“Hi, this project studies Flipkart customer-support satisfaction. I use the supplied support-survey dataset to understand which ticket contexts are associated with low customer satisfaction. The prediction target is a CSAT score from one to three. Scores four and five are the comparison class. The aim is to explore whether a model can help prioritize support improvement work, not to automate decisions about customers or staff.”

## 0:45–1:40 — Dataset

“The file contains 85,907 rows and 20 columns. It includes contact channel, issue category and subcategory, survey date, agent tenure and shift, optional order details, comments, and the CSAT score. Scores are imbalanced: about 17.5 percent are low. The ratings are concentrated at five. Duplicate rows were not found. Several fields are sparse: comments are missing for about two-thirds of rows, while price and order time are missing for roughly four-fifths. There are 59,617 five-star surveys, about 69 percent of the data, while the smallest group is score two. This uneven mix is why a model that simply predicts the most common rating could appear accurate without finding the cases the business wants to review.”

## 1:40–2:35 — Data quality and preparation

“I parse the issue and survey dates and create hour, weekday, and weekend features. The survey date is used only to split time periods; it is not given to the model. I exclude customer remarks, ticket and order identifiers, and staff names. Some response timestamps are earlier than the issue timestamp, so I do not calculate a response-delay model feature. I keep missingness visible for order age and item price rather than pretending those details are complete.”

## 2:35–3:30 — Exploratory findings

“The exploratory charts show a large concentration of tickets in Returns and Order Related. Email contacts have a higher observed low-CSAT share than inbound and outcall contacts. Cancellation and Product Queries also show higher low-score shares than Returns. These are descriptive associations, not proof that the channel or issue itself causes dissatisfaction. The charts also show substantial differences in the coverage of product and order fields. Looking at rates alongside counts matters: a small issue group can have an unstable percentage, so the category chart only ranks categories above a minimum number of cases. For example, cancellation has about a 24 percent low-score share, product queries about 23 percent, and returns about 15 percent. These differences are useful starting points for investigating policy clarity, product information, or return steps.”

## 3:30–4:20 — Statistical checks

“I preselected three chi-square association checks: support channel, issue category, and agent shift versus low CSAT. Holm correction is applied to the three p-values. The sample is large, so statistical significance must be considered alongside Cramer’s V, which is small. The tests say the distributions differ; they do not explain why, and they do not establish causation.”

## 4:20–5:30 — Modeling approach

“I train using survey dates through August 21, tune on August 22 to 24, and reserve August 25 to 31 as a final chronological holdout. I compare a no-information baseline, balanced logistic regression, random forest, and histogram gradient boosting. Average precision is the selection metric because low ratings are the minority class. The alert threshold is selected on validation data using F2, which weights recall more than precision. A time-based split is important because a random split would mix dates from the same short period into training and testing. That can make performance look more stable than it is on genuinely later data. I use the last week only once as the final check, after choosing the model and threshold on earlier dates.”

## 5:30–6:30 — Results

“Balanced logistic regression ranks first on the validation window. On the untouched final week, the average precision is about 0.229 against a low-CSAT base rate of about 0.152, and ROC AUC is about 0.627. This is a modest lift. With a 0.50 threshold, recall is about 63 percent and precision about 20 percent. The validation-tuned threshold catches about 93 percent of low ratings, but flags about 85 percent of all tickets. That alert burden is too high for a practical queue-prioritization system.”

## 6:30–7:15 — Recommendations and close

“My recommendation is not to deploy this model for automated routing, employee evaluation, or customer decisions. Use the issue-category findings to review process bottlenecks, especially cancellation and product-information flows, and measure outcomes. A future modeling pass should use a longer time period, more complete order context, consistent timestamps, and a business-defined review capacity. Evaluate on several later periods and include fairness and privacy checks. The feature-importance chart says subcategory and partial order context help the model’s ranking, but permutation importance is not causal evidence. A pilot should also check whether high-risk scores are calibrated, how results vary across customer groups, and how many additional low-score cases are found per staff hour. In summary, the model provides a small ranking improvement but does not yet deliver a practical alert system. Thank you.”
