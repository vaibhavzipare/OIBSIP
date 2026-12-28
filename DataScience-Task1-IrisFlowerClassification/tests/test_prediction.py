"""Tests for the Iris project.  Run the notebook first, then:  pytest -v"""
import math
import sys
from pathlib import Path

import pytest
from sklearn.datasets import load_iris

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app  # noqa: E402

# One typical flower of each species (values taken from the dataset).
SAMPLES = {
    "setosa": (5.1, 3.5, 1.4, 0.2),
    "versicolor": (5.9, 2.8, 4.3, 1.3),
    "virginica": (6.7, 3.0, 5.8, 2.2),
}


@pytest.fixture(scope="module")
def model():
    return app.load_model()


def test_dataset_loading():
    data = app.load_data()
    assert data.shape == (150, 5)
    assert data["species"].value_counts().to_dict() == {s: 50 for s in app.SPECIES}


def test_expected_feature_count():
    assert load_iris().data.shape[1] == len(app.FEATURES) == 4


def test_model_loading(model):
    assert hasattr(model, "predict")
    assert list(model.feature_names_in_) == app.FEATURES


@pytest.mark.parametrize("species,measurements", SAMPLES.items())
def test_predicts_each_species(model, species, measurements):
    assert app.predict_species(model, *measurements)[0] == species


@pytest.mark.parametrize(
    "bad",
    [
        (None, 3.5, 1.4, 0.2),
        ("5.1", 3.5, 1.4, 0.2),
        (True, 3.5, 1.4, 0.2),
        (-1.0, 3.5, 1.4, 0.2),
        (5.1, 0, 1.4, 0.2),
        (5.1, 3.5, math.nan, 0.2),
        (5.1, 3.5, math.inf, 0.2),
        (5.1, 3.5, 1.4, 1000),
    ],
)
def test_invalid_input(model, bad):
    with pytest.raises(ValueError):
        app.predict_species(model, *bad)


def test_wrong_number_of_values():
    with pytest.raises(ValueError):
        app.validate_measurements([5.1, 3.5, 1.4])


@pytest.mark.parametrize("measurements", SAMPLES.values())
def test_probability_output(model, measurements):
    species, probabilities = app.predict_species(model, *measurements)
    assert set(probabilities) == set(app.SPECIES)
    assert all(0 <= p <= 1 for p in probabilities.values())
    assert sum(probabilities.values()) == pytest.approx(1.0)


def test_missing_model(tmp_path):
    with pytest.raises(FileNotFoundError, match="Run VaibhavZipare_Task1.ipynb"):
        app.load_model(tmp_path / "missing.joblib")
