# IBM Employee Attrition Prediction

A machine learning project developed for **GCI Global 2025 at The University of Tokyo**, focusing on employee attrition prediction and identifying factors associated with workforce retention.

## Dataset

- 1,470 employee records
- 44 original columns
- Binary classification: Attrition (Yes/No)
- Course-modified IBM HR dataset

## Methodology

1. Exploratory Data Analysis (EDA)
2. Data Preprocessing & Feature Engineering
3. Leakage-aware Data Splitting
4. Model Training & 5-Fold Cross-Validation
5. Threshold Optimization
6. Model Evaluation & Interpretation

## Models

- Logistic Regression
- Random Forest
- XGBoost

XGBoost was selected based on its cross-validation average precision.

## Results

| Metric | XGBoost (Holdout) |
|---|---:|
| Accuracy | 86.05% |
| ROC AUC | 0.8034 |
| Average Precision | 0.5791 |
| Precision | 62.86% |
| Recall | 44.00% |
| F1 Score | 0.5176 |

### Confusion Matrix

![Confusion Matrix](assets/confusion-matrix.png)

### Precision-Recall Curve

![Precision-Recall Curve](assets/precision-recall-curve.png)

## Feature Importance

![Feature Importance](assets/feature-importance.png)

Permutation importance identified **Incentive, Job Level, and Stress Rating** as the most influential predictive features in the fitted model.

These findings provide exploratory insights into employee attrition patterns rather than causal conclusions.

## Tech Stack

- Python
- Pandas & NumPy
- Matplotlib & Seaborn
- Scikit-learn
- XGBoost

## Getting Started

```bash
pip install -r requirements.txt
python scripts/run_notebook.py
```

## Project Resources

- [Jupyter Notebook](OmniCampus25UGM_FarhanAP.ipynb)
- [Project Presentation](OmniCampus25UGM_FarhanAP.pdf)
- [Model Evaluation Results](results/)

*Developed as part of GCI Global 2025, Matsuo-Iwasawa Laboratory, The University of Tokyo.*
