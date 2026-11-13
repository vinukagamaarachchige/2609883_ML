"""Unit tests for the preprocessing and modelling pipeline. Run with: pytest"""
import os, sys
import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from preprocessing import load_and_clean, add_features, build_preprocessor, NUM_COLS

DATA = os.path.join(os.path.dirname(__file__), "..", "data", "Telco-Customer-Churn.csv")


@pytest.fixture(scope="module")
def data():
    X, y = load_and_clean(DATA)
    return add_features(X), y


def test_dataset_size(data):
    X, y = data
    assert len(X) == 7043 and len(y) == 7043


def test_no_customer_id_column(data):
    assert "customerID" not in data[0].columns


def test_totalcharges_numeric_and_complete(data):
    X, _ = data
    assert X["TotalCharges"].dtype.kind == "f"
    assert X["TotalCharges"].isna().sum() == 0


def test_target_is_binary_with_expected_rate(data):
    _, y = data
    assert set(y.unique()) == {0, 1}
    assert y.mean() == pytest.approx(0.265, abs=0.005)


def test_redundant_levels_merged(data):
    X, _ = data
    for col in X.select_dtypes("object"):
        assert "No internet service" not in set(X[col])
        assert "No phone service" not in set(X[col])


def test_engineered_features(data):
    X, _ = data
    assert {"NumServices", "AvgMonthlySpend", "AutoPay"} <= set(X.columns)
    assert X["NumServices"].between(0, 9).all()
    assert (X["AvgMonthlySpend"] >= 0).all()


def test_stratified_split_keeps_churn_rate(data):
    X, y = data
    _, _, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    assert abs(ytr.mean() - yte.mean()) < 0.01
    assert len(yte) == 1409


def test_preprocessor_consistent_shape_and_scaling(data):
    X, y = data
    Xtr, Xte, _, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    pre = build_preprocessor(X)
    A = pre.fit_transform(Xtr)
    B = pre.transform(Xte)
    assert A.shape[1] == B.shape[1]
    assert not np.isnan(A).any() and not np.isnan(B).any()
    # numeric columns come first and should be standardised on the training set
    assert np.allclose(A[:, :len(NUM_COLS)].mean(axis=0), 0, atol=1e-6)


def test_unseen_category_does_not_crash(data):
    X, _ = data
    pre = build_preprocessor(X).fit(X)
    row = X.iloc[[0]].copy()
    row["PaymentMethod"] = "Cryptocurrency"  # category never seen in training
    assert pre.transform(row).shape[1] == pre.transform(X.iloc[[0]]).shape[1]


def test_probabilities_valid_and_reproducible(data):
    X, y = data
    Xtr, Xte, ytr, _ = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

    def run():
        p = Pipeline([("pre", build_preprocessor(X)), ("clf", LogisticRegression(max_iter=2000, random_state=42))])
        return p.fit(Xtr, ytr).predict_proba(Xte)[:, 1]

    a, b = run(), run()
    assert ((a >= 0) & (a <= 1)).all()
    assert np.allclose(a, b)
