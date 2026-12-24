"""Train and check the house price model: python model.py"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, ShuffleSplit, train_test_split, validation_curve
from sklearn.tree import DecisionTreeRegressor

DATA_PATH = Path(__file__).resolve().parent / "data" / "housing.csv"
DEPTHS = list(range(1, 11))
CV = ShuffleSplit(n_splits=10, test_size=0.2, random_state=0)


def load_data(path=DATA_PATH):
    data = pd.read_csv(path)
    return data.drop(columns="MEDV"), data["MEDV"]


def split(features, prices, seed=42):
    return train_test_split(features, prices, test_size=0.2, random_state=seed)


def train(features, prices):
    """Choose the tree depth by cross-validation."""
    search = GridSearchCV(DecisionTreeRegressor(random_state=0), {"max_depth": DEPTHS}, scoring="r2", cv=CV)
    return search.fit(features, prices).best_estimator_


def evaluate(model, features, prices):
    predicted = model.predict(features)
    return {"r2": r2_score(prices, predicted), "mae": mean_absolute_error(prices, predicted)}


def complexity_curve(features, prices):
    """Average R2 on training and validation data for each depth."""
    train_scores, valid_scores = validation_curve(
        DecisionTreeRegressor(random_state=0), features, prices,
        param_name="max_depth", param_range=DEPTHS, cv=CV, scoring="r2")
    return pd.DataFrame({"Training": train_scores.mean(axis=1), "Validation": valid_scores.mean(axis=1)},
                        index=pd.Index(DEPTHS, name="Tree depth"))


def repeated_scores(features, prices, repeats=20):
    """Test scores over many random splits, because one split of 489 homes can be lucky."""
    rows = []
    for seed in range(repeats):
        x_train, x_test, y_train, y_test = split(features, prices, seed)
        rows.append(evaluate(train(x_train, y_train), x_test, y_test))
    return pd.DataFrame(rows)


def prediction_trials(features, prices, home, depth, trials=10):
    """Predict one home with models trained on different random splits."""
    results = []
    for seed in range(trials):
        x_train, _, y_train, _ = split(features, prices, seed)
        tree = DecisionTreeRegressor(max_depth=depth, random_state=0).fit(x_train, y_train)
        results.append(tree.predict(home)[0])
    return np.array(results)


if __name__ == "__main__":
    homes, values = load_data()
    x_train, x_test, y_train, y_test = split(homes, values)
    best = train(x_train, y_train)
    scores = evaluate(best, x_test, y_test)
    print(f"Best depth: {best.max_depth}")
    print(f"One held-out split: R2 {scores['r2']:.3f}, average error ${scores['mae']:,.0f}")
    many = repeated_scores(homes, values)
    print(f"20 random splits:   R2 {many['r2'].mean():.3f} (from {many['r2'].min():.3f} to {many['r2'].max():.3f}), "
          f"average error ${many['mae'].mean():,.0f}")
