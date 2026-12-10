# Credit Risk Assessment

This project explores credit-risk classification using a tabular loan dataset. The Jupyter notebook performs exploratory data analysis, prepares the data, trains several classifiers, compares their results, and examines selected metrics across demographic and loan subgroups.

## Repository contents

- `credit_risk_model.ipynb` — the end-to-end analysis and modeling workflow.
- `credit_risk.csv` — dataset used by the notebook (32,581 records).
- `charts/` — generated visualizations, including class distributions, model confusion matrices, ROC curves, and feature importance.

## Getting started

Use Python 3.10 or later. From the repository directory, install the notebook dependencies:

```bash
python -m pip install pandas seaborn matplotlib scikit-learn imbalanced-learn xgboost lightgbm jupyter
```

Start Jupyter and open the notebook:

```bash
jupyter notebook credit_risk_model.ipynb
```

Run the notebook cells from top to bottom. The notebook reads `credit_risk.csv` using a relative path, so run it with the repository directory as the working directory. It generates visualizations as it runs; some notebook cells save figures in the working directory.

## Workflow

1. Explore dataset shape, missing values, numeric distributions, categorical values, and correlations.
2. Impute missing employment-length and interest-rate values with their column means, then encode categorical features.
3. Split the data into training and test sets, apply SMOTE to the training set, and standardize the features.
4. Train and compare Logistic Regression, Random Forest, Gradient Boosting, XGBoost, LightGBM, Decision Tree, and MLP classifiers.
5. Evaluate models with accuracy, precision, recall, F1-score, ROC-AUC, classification reports, confusion matrices, and ROC curves.
6. Review XGBoost feature importance and selected accuracy/F1 metrics across age, home-ownership, and loan-intent groups.

The prediction target is `Status` (values `0` and `1`). Confirm the dataset's original documentation before assigning a real-world interpretation to those labels.

## Important limitations

This is an exploratory modeling project, not a validated lending or decision system. Subgroup accuracy and F1 comparisons are limited diagnostics; they do not establish fairness or rule out disparate impact. The notebook's preprocessing and evaluation choices should be reviewed, and results validated on appropriate, representative data, before any consequential use.

## Data fields

The CSV includes `Age`, `Income`, `Home`, `Emp_length`, `Intent`, `Amount`, `Rate`, `Status`, `Percent_income`, `Default`, and `Cred_length`, along with an `Id` column that the notebook removes before modeling.
