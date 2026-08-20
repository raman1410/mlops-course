import joblib
import pytest
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

RECALL_FLOOR = 0.90
F1_FLOOR = 0.90
MAX_TRAIN_TEST_GAP = 0.15


@pytest.fixture(scope="module")
def trained_pipeline():
    data = load_breast_cancer(as_frame=True)
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", RandomForestClassifier(n_estimators=100, random_state=42)),
    ])
    pipeline.fit(X_train, y_train)
    return pipeline, X_train, X_test, y_train, y_test


def test_recall_meets_floor(trained_pipeline):
    """The gate from Module 2 DESIGN.md: never ship a model catching less than 90% of positives."""
    pipeline, _, X_test, _, y_test = trained_pipeline
    preds = pipeline.predict(X_test)
    recall = recall_score(y_test, preds)
    assert recall >= RECALL_FLOOR, f"Recall {recall:.3f} below floor {RECALL_FLOOR}"


def test_f1_meets_floor(trained_pipeline):
    pipeline, _, X_test, _, y_test = trained_pipeline
    preds = pipeline.predict(X_test)
    f1 = f1_score(y_test, preds)
    assert f1 >= F1_FLOOR, f"F1 {f1:.3f} below floor {F1_FLOOR}"


def test_no_severe_overfitting(trained_pipeline):
    """Lesson 1.6, Experiment C, as an automated assertion."""
    pipeline, X_train, X_test, y_train, y_test = trained_pipeline
    gap = pipeline.score(X_train, y_train) - pipeline.score(X_test, y_test)
    assert gap <= MAX_TRAIN_TEST_GAP, f"Train/test gap {gap:.3f} exceeds {MAX_TRAIN_TEST_GAP}"


def test_prediction_output_shape(trained_pipeline):
    """A basic contract test: predictions come back as expected — catches silent API-shape breaks."""
    pipeline, _, X_test, _, _ = trained_pipeline
    preds = pipeline.predict(X_test)
    assert len(preds) == len(X_test)
    assert set(preds).issubset({0, 1})
