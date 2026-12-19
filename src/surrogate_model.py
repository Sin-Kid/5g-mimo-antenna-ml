"""Reference implementation of the surrogate-model procedure.
Input file: s_parameters.csv with the columns
    L_mm, f_GHz, S11, S22, S21, S12      (S-parameters in dB)
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (mean_absolute_error,
                             mean_squared_error, r2_score)

INPUTS = ["L_mm", "f_GHz"]
OUTPUTS = ["S11", "S22", "S21", "S12"]
TEST_LENGTHS = [18.50, 20.50, 21.00, 21.25]    # held out completely


def load_data(path):
    data = pd.read_csv(path).dropna()
    if data.duplicated(INPUTS).any():
        raise ValueError("duplicate (length, frequency) pairs")
    return data


def make_model():
    return RandomForestRegressor(n_estimators=300, max_depth=12,
                                 min_samples_split=2,
                                 random_state=42, n_jobs=-1)


def evaluate(data):
    is_test = np.isclose(data["L_mm"].to_numpy()[:, None],
                         TEST_LENGTHS).any(axis=1)
    train, test = data[~is_test], data[is_test]
    model = make_model().fit(train[INPUTS], train[OUTPUTS])
    pred = model.predict(test[INPUTS])
    for i, name in enumerate(OUTPUTS):
        y, p = test[name], pred[:, i]
        mae = mean_absolute_error(y, p)
        rmse = np.sqrt(mean_squared_error(y, p))
        print(f"{name}: MAE={mae:.4f} RMSE={rmse:.4f} "
              f"R2={r2_score(y, p):.4f}")


def screen(data, freq=3.5, lo=18.5, hi=20.5, step=0.05):
    model = make_model().fit(data[INPUTS], data[OUTPUTS])
    n = int(round((hi - lo) / step)) + 1
    grid = pd.DataFrame({"L_mm": np.linspace(lo, hi, n),
                         "f_GHz": freq})
    grid[OUTPUTS] = model.predict(grid[INPUTS])
    ok = grid[(grid["S11"] <= -10) & (grid["S22"] <= -10)]
    return ok.sort_values("S11")


if __name__ == "__main__":
    records = load_data("s_parameters.csv")
    evaluate(records)
    print(screen(records).head(10).to_string(index=False))
