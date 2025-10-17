# 🔍 Fraud Transaction Detection Dashboard

A concise Streamlit dashboard for analysing transaction data and predicting fraud.  
The project contains an interactive Home dashboard for exploration and a Detection page for creating transaction samples and getting model predictions.

Live demo: https://thunderer9506-fraud-transaction-detection-home-xjlx3h.streamlit.app/

---

## Overview

This repository provides:
- An exploratory dashboard that visualises fraud distribution, amounts, temporal patterns and feature correlations.
- A detection interface where users can craft a transaction sample, run a trained model and view prediction confidence plus model evaluation metrics.

Designed to give analysts and stakeholders a quick, actionable view of fraud patterns and a lightweight UX for model inference.

---

## Key Pages & Features

- Home (Dashboard)
  - Top-level KPIs (total transactions, fraud count/amount, fraud rate)
  - Data overview with sample and statistics
  - Visualizations: fraud distribution, fraud scenarios, amount analysis, time series and correlation heatmap
  - Short, actionable key findings

- Detection
  - Form-based transaction sample creation (customer, terminal, amount, timestamp features)
  - Predict button with label and probability (if model supports predict_proba)
  - Model evaluation viewer: scalar metrics and confusion matrix visualization
  - Sidebar shows selected input values and accepts an evaluation file upload

---

## Files the app expects (to enable full features)

- model.pkl — serialized trained model (placed in project root). The Detection page uses this to predict.
- evaluation.json / evaluation.pkl (optional) — model evaluation results used to populate the "Model Evaluation Metrics" section.

Recommended evaluation keys (JSON example):
```json
{
  "accuracy": 0.9987,
  "precision": 0.75,
  "recall": 0.62,
  "f1": 0.68,
  "roc_auc": 0.95,
  "confusion_matrix": [[1730000, 5000], [9000, 14000]]
}
```

Accepted formats: JSON, PKL, CSV (CSV can represent the confusion matrix).

---

## Recommended evaluation metrics to provide
- accuracy, precision, recall, f1-score
- roc_auc (ROC AUC) and/or pr_auc (Precision-Recall AUC) if available
- confusion_matrix (2x2 array)
- optional: per-class precision/recall or a classification_report-like dict

Providing these makes the Detection page more informative and helps validate model behavior on imbalanced fraud data.

---

## UX & Design suggestions (already applied / recommended)
- Keep KPIs prominent and add trend deltas for recent periods
- Use tabs to separate exploration vs. model inference
- Allow uploading an evaluation file via sidebar to inspect metrics without changing code
- Add filters (date range, terminal/customer subsets) to the Home dashboard for ad-hoc analysis
- Add an export/report button for key charts and metrics (PDF/CSV)

---

## Contact / Notes

This dashboard is built with Streamlit and standard Python data science libraries (pandas, matplotlib, seaborn, plotly). For best results in Detection, ensure the model expects the same feature set and scales used during training.
