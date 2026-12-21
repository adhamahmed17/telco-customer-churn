# Telco customer churn prediction

Course project for CS475 Data Mining at MSA University, by Adham Ahmed and Saifeldin Mohammad.

A telecom company loses money every time a customer cancels. This project predicts which customers are about to leave, using only data the company already has, so it can reach them early with an offer.

The final model, a tuned Random Forest, catches 294 of the 374 churners in the test set (recall 0.786). We also wrote a decision tree from scratch, which catches 300 of them at almost the same error cost.

## Dataset

[Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn) (IBM sample data): 7,043 customers, 21 columns covering account details, services and billing. 26.5% of the customers churned, so the classes are imbalanced.

The CSV is not included in this repo. Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` from Kaggle and put it in the `notebooks` folder.

## What we found

| Group | Churn rate |
|---|---|
| All customers | 26.5% |
| Month-to-month contract | 42.7% |
| Two-year contract | 2.8% |
| First 6 months as a customer | 52.9% |
| More than 4 years as a customer | 9.5% |
| Fiber optic internet | 41.9% |
| Paying by electronic check | 45.3% |

![Churn rate by contract, internet service and payment method](figures/churn_rate_by_category.png)

Contract type and tenure are the strongest signals. K-means on tenure and monthly charges split customers into four groups, and new customers with high bills churn at 49.2%. Apriori found that fiber optic plus the first year leads to churn with confidence 0.70 and lift 2.63.

## Models

All models were trained on the same stratified 80/20 split, with random oversampling applied only to the training data (inside each fold during cross-validation), and tuned with stratified 5-fold cross-validation on F1 for the churn class.

| Model (test set) | Recall | Precision | F1 | Error cost |
|---|---|---|---|---|
| Random Forest (300 trees, min_samples_leaf 20) | 0.786 | 0.535 | 0.636 | 656 |
| Our decision tree from scratch (entropy, depth 3) | 0.802 | 0.511 | 0.624 | 657 |
| Logistic Regression (C = 0.1) | 0.781 | 0.505 | 0.613 | 696 |
| scikit-learn decision tree (depth 3) | 0.754 | 0.518 | 0.614 | 722 |
| Predict "no churn" for everyone | 0 | - | 0 | 1,870 |

Error cost assumes a missed churner costs 5 and an unneeded retention offer costs 1.

![Confusion matrices of the tuned models](figures/final_confusion_matrices.png)

### Decision tree from scratch

Built on the Lecture 6 to 8 code and extended to handle numeric columns. It supports Gini and entropy, multiway splits for categorical columns and best-threshold splits for numeric ones, stops at pure nodes, when no features are left, at a maximum depth, at a minimum node size or when no split helps, and falls back to the node's majority class for categories it never saw in training. It was checked against the Play Tennis example from the lectures (Gini 0.459, entropy 0.940, 14 of 14 correct).

It beats scikit-learn's tree of the same depth because one multiway split on Contract separates all three contract types, leaving depth for other features.

## Notebooks

Run them in this order, since each one reads files the previous one writes:

1. `Phase1_Preprocessing.ipynb`: cleaning, encoding, PCA check, stratified split and scaling
2. `Phase2_EDA.ipynb`: descriptive statistics, plots and correlations
3. `Phase2_DataMining.ipynb`: K-means, Apriori and the first classification models
4. `Phase3_Evaluation.ipynb`: cross-validation, tuning, cost-sensitive score and learning curve
5. `Phase3_ScratchDecisionTree.ipynb`: our own decision tree and its comparison with the other models

They were run on Google Colab. The first code cell mounts Google Drive and finds the CSV there; to run locally, skip that cell and put the CSV next to the notebooks.

Requirements: Python 3, pandas, numpy, scikit-learn, matplotlib.

The full written reports for all three phases are in `reports/Telco_Churn_Reports.pdf`.
