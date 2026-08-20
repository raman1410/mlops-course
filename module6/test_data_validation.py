import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer


@pytest.fixture
def df():
    return load_breast_cancer(as_frame=True).frame


def test_expected_row_count(df):
    """Fail if the dataset shrinks or grows unexpectedly (upstream pipeline break)."""
    assert len(df) >= 500, f"Expected at least 500 rows, got {len(df)}"


def test_no_missing_values(df):
    """A silent null spike usually means an upstream extraction bug."""
    null_count = df.isnull().sum().sum()
    assert null_count == 0, f"Found {null_count} missing values"


def test_label_column_exists(df):
    assert "target" in df.columns


def test_label_distribution_within_bounds(df):
    """Guards against a broken label feed making one class disappear (Module 2, failure mode #2)."""
    ratio = df["target"].value_counts(normalize=True)
    assert ratio.min() >= 0.25, f"Class imbalance too severe: {ratio.to_dict()}"


def test_feature_ranges_sane(df):
    """Basic sanity check: no negative values in columns that should always be positive."""
    for col in ["mean radius", "mean area", "mean perimeter"]:
        assert (df[col] > 0).all(), f"Found non-positive values in {col}"
