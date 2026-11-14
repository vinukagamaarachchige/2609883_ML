# CM2604 Coursework Part 01 - Telco Customer Churn Prediction
KNN, Logistic Regression and Random Forest on the Kaggle "Telco Customer Churn" dataset.

## Structure
- `01_EDA.ipynb` - Task 1: exploratory data analysis
- `02_Modelling.ipynb` - Task 2: preprocessing, hyper-parameter tuning, evaluation
- `03_Ethics_and_Fairness.ipynb` - Task 3: threshold and fairness checks (needs notebook 2 to be run first)
- `src/preprocessing.py` - cleaning, feature engineering, preprocessing pipeline (used by the notebooks and tests)
- `tests/test_pipeline.py` - pytest unit tests
- `data/` raw CSV, `figures/` and `results/` generated outputs

## Run
```
pip install -r requirements.txt
jupyter notebook        # open and run the notebooks in order 01, 02, 03
pytest
```
Run Jupyter from the project root so the relative paths work. Random seed is fixed at 42.
