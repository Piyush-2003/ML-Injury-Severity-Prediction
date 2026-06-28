# Injury Severity Prediction — US Road Accident Classification

**Module:** CSC8635 Machine Learning  
**Dataset:** FARS (Fatality Analysis Reporting System) — 100K+ US road accidents

---

## What this is

A multi-class classification project predicting injury severity from road accident data. The FARS dataset has 20 features and over 100,000 records, with significant class imbalance across severity levels — which turned out to be the main challenge to solve.

---

## The Problem

Standard accuracy is a misleading metric when classes are imbalanced. A model that always predicts the majority class can score 80%+ accuracy while completely failing on the minority classes that matter most. This project prioritised Macro F1-Score throughout to ensure minority class performance wasn't swept under the rug.

---

## What I built

**Data preprocessing pipeline:**
- Missing value imputation (median for numerical, mode for categorical)
- One-Hot Encoding for high-cardinality categorical features, producing 150+ dummy variables
- Stratified 70/15/15 train/validation/test split to preserve class distribution

**Models compared:**
- Logistic Regression — baseline linear model, struggled with non-linear relationships
- Random Forest — ensemble approach, handled the feature space much better
- XGBoost and LightGBM — gradient boosted trees for final comparison

**Handling class imbalance:**
- `class_weight='balanced'` on baseline models
- SMOTE (Synthetic Minority Over-sampling Technique) on training set before final model fitting

**Hyperparameter tuning:**
- HalvingRandomSearchCV on Random Forest — more efficient than full grid search on large datasets
- Tuned: n_estimators, max_depth, min_samples_split, class_weight

**Evaluation:**
- Macro F1, Weighted F1, Precision, Recall per class
- Confusion matrix visualisation
- Feature importance plot (top 15 features)

---

## Key Results

Random Forest with SMOTE and tuned hyperparameters outperformed the baseline on Macro F1, with meaningful improvement on minority severity classes that the baseline model was largely ignoring.

---

## Stack

Python · Scikit-learn · XGBoost · LightGBM · imbalanced-learn · Pandas · Matplotlib · Seaborn
