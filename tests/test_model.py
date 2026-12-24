from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from model import complexity_curve, evaluate, load_data, prediction_trials, split, train

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def data():
    return load_data()


def test_dataset(data):
    features, prices = data
    assert features.shape == (489, 3)
    assert not features.isna().any().any()
    assert prices.min() > 0


def test_model_on_unseen_homes(data):
    x_train, x_test, y_train, y_test = split(*data)
    model = train(x_train, y_train)
    assert model.max_depth == 4
    assert evaluate(model, x_test, y_test)["r2"] > 0.7


def test_deep_trees_overfit(data):
    curve = complexity_curve(*data)
    gap = curve["Training"] - curve["Validation"]
    assert gap[10] > gap[3]
    assert curve["Validation"].idxmax() < 10


def test_better_home_costs_more(data):
    model = train(*data)
    small, large = data[0].median().to_frame().T, data[0].median().to_frame().T
    small[["RM", "LSTAT"]] = [5, 25]
    large[["RM", "LSTAT"]] = [8, 3]
    assert model.predict(large)[0] > model.predict(small)[0]


def test_trials_are_repeatable(data):
    home = data[0].head(1)
    first = prediction_trials(*data, home, depth=4)
    assert len(first) == 10
    assert (first == prediction_trials(*data, home, depth=4)).all()


def test_app_runs_and_reacts():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not app.exception
    before = app.metric[0].value
    app.sidebar.slider[0].set_value(8.0).run()
    assert not app.exception
    assert app.metric[0].value != before
