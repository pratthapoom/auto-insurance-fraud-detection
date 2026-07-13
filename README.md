# Auto Insurance Fraud Detection

A machine learning project for detecting potentially fraudulent auto insurance claims using claim, policyholder, vehicle, and policy information.

## Project Objective

The objective is to predict whether an insurance claim is fraudulent. The target variable is:

```text
FraudFound_P
```

Because fraud cases are rare, this project focuses on imbalanced classification and evaluates models with precision, recall, F1-score, specificity, AUC, and MCC rather than accuracy alone.

## Dataset

The project uses the **Vehicle Insurance Claim Fraud Detection** dataset from Kaggle:

https://www.kaggle.com/datasets/shivamb/vehicle-claim-fraud-detection

The dataset is included in the `data/` folder so the notebooks can be reviewed and reproduced easily.

| File | Description |
|---|---|
| `fraud_oracle.csv` | Original dataset |
| `df_preped.csv` | Cleaned and prepared dataset |
| `df_model.csv` | Encoded, model-ready dataset |

Original dataset size:

- 15,420 rows
- 33 columns
- Fraud rate of approximately 6%

Cleaned/modeling dataset size:

- 15,100 rows
- 77 model-ready columns after encoding and feature engineering

## Workflow

The notebooks should be reviewed in this order:

| Step | Notebook | Description |
|---|---|---|
| 1 | `01_data_preparation.ipynb` | Data quality assessment, cleaning, and preparation |
| 2 | `02_data_preprocessing.ipynb` | Encoding, feature engineering, and creation of the model-ready dataset |
| 3 | `03_exploratory_data_analysis.ipynb` | Exploratory analysis and fraud-pattern investigation |
| 4 | `04_logistic_regression.ipynb` | Baseline logistic regression model |
| 5 | `05_random_forest.ipynb` | Random Forest model |
| 6 | `06_xgboost.ipynb` | XGBoost model |
| 7 | `07_lightgbm.ipynb` | LightGBM model and feature importance |
| 8 | `08_catboost.ipynb` | CatBoost model |
| 9 | `09_autogluon.ipynb` | AutoGluon automated modeling experiment |

## Modeling Approach

The project compares several classification models:

- Logistic Regression
- Random Forest
- XGBoost
- LightGBM
- CatBoost
- AutoGluon Tabular

The project also tests class-imbalance strategies, including:

- Class weighting
- Random undersampling

## Results

The dataset is highly imbalanced, with fraudulent claims representing only about 6% of the original data. LightGBM performed strongly among the manually tuned models, and the AutoGluon experiment produced strong results with a LightGBM-based model.

| Metric | Value |
|---|---:|
| Accuracy | 0.97 |
| Precision | 0.72 |
| Recall | 0.75 |
| F1-score | 0.74 |

Feature-importance and SHAP analysis suggested that variables related to fault, policy type, vehicle category, age, and claim timing were important for fraud prediction.

## Key Takeaways

- Accuracy alone is not enough for this problem because the positive class is rare.
- LightGBM and AutoGluon produced strong fraud-detection performance.
- Feature importance helped connect model behavior back to claim and policy characteristics.
- The dataset contains variables that may not be reliable in a real-world fraud system.

## Data Quality Note

Variables such as `PolicyNumber` and `RepNumber` may improve model performance but may not be meaningful or stable for real-world deployment. Results should be interpreted as a portfolio modeling exercise rather than a production-ready fraud system.

## Repository Structure

```text
auto-insurance-fraud-detection/
|-- data/
|   |-- df_model.csv
|   |-- df_preped.csv
|   |-- fraud_oracle.csv
|   `-- README.md
|-- models/
|   `-- README.md
|-- notebooks/
|   |-- 01_data_preparation.ipynb
|   |-- 02_data_preprocessing.ipynb
|   |-- 03_exploratory_data_analysis.ipynb
|   |-- 04_logistic_regression.ipynb
|   |-- 05_random_forest.ipynb
|   |-- 06_xgboost.ipynb
|   |-- 07_lightgbm.ipynb
|   |-- 08_catboost.ipynb
|   `-- 09_autogluon.ipynb
|-- .gitignore
|-- README.md
`-- requirements.txt
```

## Getting Started

Create a virtual environment and install the dependencies:

```bash
python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
jupyter notebook
```

Open the notebooks in the `notebooks/` folder and run them in order.

## Skills Demonstrated

- Data cleaning
- Exploratory data analysis
- Feature engineering
- Categorical encoding
- Imbalanced classification
- Model comparison
- Scikit-learn
- XGBoost, LightGBM, and CatBoost
- AutoGluon
- Optuna hyperparameter tuning
- SHAP explainability
- Model evaluation

## Notes and Limitations

- Modeling notebooks may take time to run because they include hyperparameter tuning.
- AutoGluon can be heavy to install and may require a compatible Python environment.
- Model files are not included. If training notebooks are rerun, generated `.joblib` files can be saved in the `models/` folder.
- Results may vary slightly when rerunning because of random splitting, resampling, and tuning.
