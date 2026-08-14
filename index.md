---
layout: default
title: Applied Machine Learning Portfolio
---

# Applied Machine Learning Portfolio

**Alex Heyert**  
M.S. Data Analytics coursework — Northwest Missouri State University

Seven applied machine learning projects developed across graduate coursework, progressing from problem formulation and feature engineering through supervised modeling, ensemble methods, model deployment, and black-box model analysis.

**Technical scope:** Python · pandas · NumPy · scikit-learn · seaborn · matplotlib · FastAPI · joblib · REST APIs · Render · model evaluation · feature engineering · feature selection · ensemble methods · model diagnostics · decision-boundary analysis

> The projects are presented as a progression rather than seven isolated notebooks. Modules 1 and 2 share one repository; the remaining modules each have their own repository.

---

## Featured Projects

### 07 — Interrogating a Deployed Machine Learning Model

**Black-box model analysis · API testing · sensitivity analysis · 1D/2D/3D decision-space visualization · robustness testing**

I treated a deployed penguin-species classifier as an external system and investigated its behavior without relying on the training pipeline. I first confirmed baseline predictions, then swept one feature at a time, created a two-dimensional prediction grid, extended the analysis into three dimensions, and deliberately tested invalid and extreme inputs.

The experiments showed that **bill length strongly influenced predictions under the tested baselines**, while flipper length and body mass had limited marginal effects when varied independently. The three-dimensional sweep showed that combinations of bill length, bill depth, and flipper length produced a more complex decision surface than the one-dimensional sweeps suggested.

Edge-case testing also exposed an important deployment problem: missing fields were rejected, but physically implausible values such as negative dimensions, zero body mass, and extreme bill lengths could still produce predictions. That led to concrete recommendations for input-range validation, confidence reporting, and monitoring of out-of-range requests.

**Why I feature it:** This project goes beyond fitting a model. It examines prediction behavior, interactions, failure modes, and deployment-level validation from the outside.

[Repository](https://github.com/ajaneh/ml-07-applied) · [Project report](https://github.com/ajaneh/ml-07-applied/blob/main/docs/index.md) · [Interactive 3D decision surface](https://ajaneh.github.io/ml-07-applied/images/fixed_body_mass_3d_graph.html)

---

### 04 — Diamond Price Regression and Model Diagnostics

**Regression · feature engineering · residual analysis · model comparison · RMSE · MAE · R²**

Using Seaborn's diamonds dataset (**53,940 observations**), I modeled diamond price and compared simple linear, polynomial, and two-feature regression approaches.

I began with carat as a single predictor, then used correlation analysis to identify additional dimensional features. Because `x`, `y`, and `z` represented physical dimensions, I engineered a **volume** feature rather than treating the three dimensions independently.

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| 1-feature linear | 1549.64 | 1009.50 | 0.849 |
| 1-feature polynomial | 1447.18 | 843.44 | 0.868 |
| 2-feature linear | 1516.99 | 1000.47 | 0.856 |

The polynomial model improved the numerical metrics, but residual plots and extrapolation showed why metrics alone were insufficient: the fitted curve eventually implied decreasing price as carat increased and could become unrealistic outside the observed range. I therefore treated the better R² as only part of the evaluation and proposed a log transformation of the heavily right-skewed price target as a next experiment.

**Why I feature it:** The strongest part of this project is model diagnosis—not simply achieving the highest score.

[Repository](https://github.com/ajaneh/ml-04-regression) · [Project report](https://github.com/ajaneh/ml-04-regression/blob/main/docs/index.md)

---

### 06 — Serving a Machine Learning Model with FastAPI

**Model serialization · FastAPI · REST endpoint design · validation · logging · deployment**

This project moved a trained model out of a notebook and behind an API. A `RandomForestClassifier` for penguin-species prediction was serialized with `joblib` and served through FastAPI.

My work focused on the **serving layer rather than retraining the model**. I modified the endpoint to:

- persist prediction requests through logging;
- return prediction probabilities alongside the predicted class;
- provide useful error details for invalid requests;
- return appropriate HTTP responses; and
- deploy the service on Render.

This project connects machine learning work with software engineering: model artifact → application startup → request validation → prediction → API response → deployment.

**Why I feature it:** It demonstrates the transition from model development to an externally usable prediction service.

[Repository](https://github.com/ajaneh/ml-06-serving) · [Project report](https://github.com/ajaneh/ml-06-serving/blob/main/docs/index.md)

---

## Model Development Projects

### 05 — Ensemble Models for Diamond Classification

**Decision trees · random forests · histogram gradient boosting · class imbalance · balanced accuracy**

I reframed the diamonds dataset as a set of multiclass classification problems, predicting **cut, clarity, and color** from numeric features. I compared a single decision tree against a random forest and `HistGradientBoostingClassifier`.

Because the class distributions were uneven, I used stratified train/test splits, balanced class weights, and **balanced accuracy** rather than relying on ordinary accuracy alone.

| Target | Single tree | Random forest | Gradient boosting | Best model |
|---|---:|---:|---:|---|
| Cut | 0.629 | 0.706 | **0.735** | Gradient boosting |
| Clarity | 0.248 | **0.517** | 0.488 | Random forest |
| Color | 0.218 | **0.414** | 0.376 | Random forest |

The main finding was not that one ensemble method always won. Model performance depended on the prediction target, and clarity/color remained substantially more difficult than cut with the selected feature set.

[Repository](https://github.com/ajaneh/ml-05-ensembles) · [Project report](https://github.com/ajaneh/ml-05-ensembles/blob/main/docs/index.md)

---

### 03 — Multiclass Wine Classification and Feature Selection

**Decision tree · logistic regression · feature selection · multiclass metrics · model criticism**

Using scikit-learn's wine dataset, I classified **178 wines from three cultivars** using 13 chemical measurements.

A decision-tree baseline achieved **94% test accuracy**. I then explored logistic regression and mutual-information feature selection, including an experiment using five selected features.

One reduced-feature experiment produced a perfect held-out result. Rather than treating that as proof of a perfect model, I identified a methodological concern: feature selection and model evaluation were not fully isolated within a validation pipeline. A better follow-up would perform feature selection inside cross-validation so that the test data remain completely untouched by model-selection decisions.

**Why it matters:** The useful result was not the perfect score; it was recognizing why an unusually strong result deserved scrutiny.

[Repository](https://github.com/ajaneh/ml-03-classification) · [Project report](https://github.com/ajaneh/ml-03-classification/blob/main/docs/index.md)

---

## Foundations

### 02 — Titanic Feature Engineering and Logistic Regression

**Missing-data handling · categorical encoding · engineered features · binary classification · confusion matrix**

For the Titanic dataset (**891 passengers**), I prepared data for a binary survival model and created an engineered **family-size** feature from sibling/spouse and parent/child counts.

The final logistic-regression model used:

- age;
- fare;
- passenger class;
- sex; and
- engineered family size.

On the original held-out split, the model achieved **79.89% accuracy**. The confusion matrix showed more false negatives than false positives, illustrating why accuracy alone does not fully describe classifier behavior.

This project was primarily about the preprocessing decisions that happen before model fitting: missing values, encoding categorical information, selecting usable features, and constructing a feature with a plausible relationship to the target.

[Project folder](https://github.com/ajaneh/ml-01-intro/tree/main/notebooks/project02) · [Notebook](https://github.com/ajaneh/ml-01-intro/blob/main/notebooks/project02/ml_02_alex.ipynb)

---

### 01 — Life Expectancy Regression

**Problem formulation · exploratory analysis · train/test split · linear regression · scaling · interpretation**

My first project used Seaborn's `healthexp` dataset (**274 observations**) to frame a supervised regression problem. The numeric target was `Life_Expectancy`, with `Year` and `Spending_USD` used as predictors in the fitted linear model.

The model produced:

- **Training R²:** 0.898
- **Testing R²:** 0.909

The exercise established the basic workflow used throughout the later projects: identify a target, distinguish classification from regression, select features, create a held-out test set, fit a model, and interpret the result.

The result should be read as predictive rather than causal: health spending and life expectancy both vary across countries and time, and the simple model does not isolate those effects.

[Repository](https://github.com/ajaneh/ml-01-intro) · [Notebook](https://github.com/ajaneh/ml-01-intro/blob/main/notebooks/ml_01_alex.ipynb)

---

## Progression Across the Portfolio

| Stage | Evidence in the portfolio |
|---|---|
| Problem formulation | Defined numeric and categorical targets and selected candidate predictors |
| Data preparation | Missing-value handling, categorical encoding, scaling, engineered features |
| Baseline modeling | Linear regression, logistic regression, decision trees |
| Model comparison | Polynomial regression, random forests, histogram gradient boosting |
| Evaluation | Accuracy, balanced accuracy, precision/recall/F1, RMSE, MAE, R², confusion matrices |
| Model diagnosis | Residual analysis, extrapolation behavior, feature-selection concerns |
| Deployment | Serialized model artifact, FastAPI prediction service, logging and HTTP responses |
| Model behavior analysis | API probing, feature sweeps, decision grids, 3D visualization, edge-case testing |

---

## Repository Map

| Module | Focus | Location |
|---|---|---|
| 01 | ML problem formulation and regression | [`ml-01-intro`](https://github.com/ajaneh/ml-01-intro) |
| 02 | Feature engineering and binary classification | [`ml-01-intro/notebooks/project02`](https://github.com/ajaneh/ml-01-intro/tree/main/notebooks/project02) |
| 03 | Multiclass classification | [`ml-03-classification`](https://github.com/ajaneh/ml-03-classification) |
| 04 | Regression and model diagnostics | [`ml-04-regression`](https://github.com/ajaneh/ml-04-regression) |
| 05 | Ensemble classification | [`ml-05-ensembles`](https://github.com/ajaneh/ml-05-ensembles) |
| 06 | Model serving | [`ml-06-serving`](https://github.com/ajaneh/ml-06-serving) |
| 07 | Deployed-model investigation | [`ml-07-applied`](https://github.com/ajaneh/ml-07-applied) |

---

## About This Work

These projects were completed as part of graduate Applied Machine Learning coursework. The repositories retain the original notebooks, instructor-provided project framework, and my project-specific modifications and analyses. This portfolio page is a consolidated view of the work I completed and the technical progression across the course.

[GitHub profile](https://github.com/ajaneh)
