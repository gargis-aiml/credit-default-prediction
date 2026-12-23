# Credit Default Prediction — Probability of Default

An end-to-end machine learning project to estimate the probability of credit-card customers defaulting on their next month's payment.

## Project Overview

Credit default prediction is an important component of credit-risk management. Financial institutions need to identify customers who may be at higher risk of default to support early-warning monitoring and risk assessment.

This project uses the **UCI Default of Credit Card Clients** dataset to develop a probability of default (PD) model using XGBoost.

**Objective:** Predict the probability of a customer defaulting on their next payment based on demographic information, credit limits, repayment history, bill statements and payment behaviour.

## Dataset

- Source: UCI Default of Credit Card Clients
- Observations: 30,000
- Original explanatory variables: 23
- Target: `default payment next month`
- Target classes: 0 (Non-default), 1 (Default)

The analysis uses historical customer information from April to September 2005.

## Project Workflow

The project is organised into three Jupyter notebooks:

| Notebook | Key activities |
|---|---|
| `01_exploratory_data_analysis.ipynb` | Data inspection, target distribution, missing values, repayment behaviour and exploratory analysis |
| `02_feature_engineering.ipynb` | Data preparation, investigation of unusual observations and creation of six additional financial and behavioural features |
| `03_model_development.ipynb` | Stratified data splitting, XGBoost training, hyperparameter tuning, probability calibration, threshold selection, evaluation and SHAP explainability |

### Feature Engineering

Six additional features were retained to capture customer payment behaviour and credit exposure:

- Aggregate payment-to-bill ratio
- Number of months with no positive bill amount
- Average bill amount over six months
- Maximum bill amount over six months
- Average credit utilisation
- Bill amount trend

Data-quality decisions were documented, including the treatment of repayment-status values, negative bill amounts, high credit utilisation and missing engineered ratios.

### Modelling Approach

XGBoost was selected for its ability to model nonlinear relationships and feature interactions in structured tabular data.

The modelling workflow included:

1. Stratified 60:20:20 train, validation and test split.
2. Initial XGBoost model development.
3. Hyperparameter optimisation using RandomizedSearchCV with five-fold stratified cross-validation.
4. Platt scaling using logistic regression for probability calibration.
5. Classification threshold selection based on validation performance.
6. Final evaluation on the held-out test dataset.
7. SHAP-based global feature importance and prediction explainability.

## Model Performance

The tuned model achieved the following results on the independent test dataset:

| Metric | Test result |
|---|---:|
| ROC-AUC | 0.7919 |
| PR-AUC | 0.5807 |
| Brier score | 0.1315 |
| Log loss | 0.4208 |

At the selected classification threshold of **0.1418**:

| Metric | Test result |
|---|---:|
| Precision | 0.3375 |
| Recall | 0.8372 |
| F1-score | 0.4811 |
| Accuracy | 0.6005 |

The threshold was selected to prioritise recall and reduce missed default cases. This increased the number of false-positive predictions, highlighting the trade-off between identifying potential defaulters and limiting unnecessary customer reviews.

## Model Explainability

SHAP analysis identified the following as influential features:

- Most recent repayment status
- Average credit utilisation
- Previous months' repayment status
- Monthly payment amounts
- Bill amount trend
- Aggregate payment-to-bill ratio

Recent repayment behaviour was the strongest contributor to model predictions, followed by average credit utilisation.

These findings support the potential use of repayment patterns and credit exposure indicators in early-warning risk monitoring.

## Business Application

The model demonstrates how customer repayment behaviour, credit utilisation and payment activity can be combined to estimate default probabilities.

Potential applications include:

- Prioritising accounts for early-warning monitoring.
- Identifying deterioration in repayment behaviour.
- Monitoring customers with persistently high credit utilisation.
- Supporting risk-based customer reviews and early interventions.

The model is intended as a decision-support demonstration, not an autonomous credit approval or rejection system.

## Limitations

- The dataset represents historical credit-card behaviour from 2005 and may not reflect current lending environments.
- The selected threshold reflects a recall-oriented modelling objective, not a validated bank-specific cost or risk policy.
- Further validation on recent and representative data is required.
- Fairness, stability, data drift and probability calibration should be assessed before any production deployment.

## Technologies

Python | Pandas | NumPy | Matplotlib | Seaborn | Scikit-learn | XGBoost | SHAP | Jupyter Notebook

## Reproducibility

The notebooks document the complete analytical workflow, from exploratory analysis through model evaluation and explainability.

Refer to the individual notebooks for implementation details, assumptions and analysis.

## Data Source

UCI Machine Learning Repository — Default of Credit Card Clients Dataset.

https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
