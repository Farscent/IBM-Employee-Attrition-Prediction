# Employee Attrition Prediction

Can a machine learning model identify more employees who left than a majority-class baseline? This project compares four classifiers on a course-modified IBM HR dataset. I developed it for **GCI Global 2025** at the Matsuo-Iwasawa Laboratory, The University of Tokyo.

**[Read the executed notebook](OmniCampus25UGM_FarhanAP.ipynb)** · **[View all results](results/)** · **[See the original course presentation](OmniCampus25UGM_FarhanAP.pdf)**

## Results

On the 2024 holdout, **XGBoost caught 22 of 50 attrition cases** at a threshold of **0.30**. It missed 28 cases and incorrectly flagged 13 employees who stayed. The baseline achieved **82.99% accuracy** by predicting that everyone stayed, missing all 50 attrition cases.

| 2024 holdout metric | Dummy at 0.50 | XGBoost at 0.50 | XGBoost at 0.30 |
| --- | ---: | ---: | ---: |
| Average precision | 0.1701 | 0.5791 | 0.5791 |
| ROC AUC | 0.5000 | 0.8034 | 0.8034 |
| Accuracy | 82.99% | 86.05% | 86.05% |
| Precision | 0.00% | 80.00% | 62.86% |
| Recall | 0.00% | 24.00% | 44.00% |
| F1 | 0.0000 | 0.3692 | 0.5176 |

Lowering the threshold from 0.50 to 0.30 caught 10 more attrition cases and raised 10 more false alarms. Accuracy stayed the same because those changes offset each other. Both thresholds use the same ranking scores, so average precision and ROC AUC stay the same. See the [precision–recall curve](assets/precision-recall-curve.png) and [full holdout metrics](results/holdout_metrics.csv).

![Confusion matrix at the selected 0.30 threshold, showing 231 true negatives, 13 false positives, 28 false negatives, and 22 true positives](assets/confusion-matrix.png)

## How the model was built

The dataset has **1,470 rows and 44 columns**, with an attrition label of `Yes` or `No`. I set aside the **294 rows labelled 2024** for the final evaluation. Removing 28 earlier rows with IDs found in the holdout left **1,148 rows labelled 2023** for development.

1. **Explore the development data.** Check class balance, department sizes and attrition rates, distributions, and feature correlations.
2. **Prepare the inputs.** Drop the target, ID, year, and constant columns. Create four features from ratios and products of existing columns. Learn how to fill missing values, scale numbers, and one-hot encode categories using only the training portion of each fold.
3. **Compare four classifiers.** Use the same five stratified folds for a dummy baseline, logistic regression, random forest, and XGBoost. XGBoost had the highest mean average precision (**0.6197**), the selection metric for ranking uncommon attrition cases.
4. **Choose the threshold and test.** Pick the cutoff with the highest F1 on development predictions made while each row was held out of training. Refit the chosen pipeline on all development rows and evaluate it on the 2024 holdout.

See the [cross-validation results](results/cv_summary.csv), [threshold comparison](results/thresholds.csv), and [run settings](results/summary.json).

## Interpretation and limitations

Shuffling **Incentive**, **Job Level**, or **Stress Rating** caused the largest average drops in holdout average precision. This shows which inputs the fitted model relied on in this sample. Measuring the effect of changing pay, job level, or stress would require a separate study. See the [permutation importance chart](assets/feature-importance.png).

The course modified the dataset, and the timing of some fields is unclear. An earlier version of the project explored the full dataset. A fresh dataset would be needed to validate the model independently and check calibration and subgroup performance.

## Run the notebook

The saved results were generated with Python **3.13.3**. From the repository root, run these commands in a Python environment for the project.

```bash
python -m pip install -r requirements.txt
python scripts/run_notebook.py
```

The runner executes the notebook in a fresh kernel and regenerates the plots and result files. You can also open the notebook in Jupyter or VS Code and run all cells. The analysis uses pandas, NumPy, scikit-learn, XGBoost, Matplotlib, and Seaborn.

The original presentation reports an earlier version of the analysis. This repository uses the course-supplied dataset and has no separate dataset license documented here. AI assistance was used to revise the code and explanations.
