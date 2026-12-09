"""Phase 3-4: регресія."""
import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from handlers.preprocessing_handler import make_preprocessor


BASELINE = "Baseline (минулий тиждень)"


def run(data):
    X_train, X_test, y_train, y_test = data
    models = {
        "Linear": [("model", LinearRegression())],
        "Polynomial (2)": [("model", LinearRegression())],
        "Ridge": [("model", Ridge(alpha=1.0))],
        "Lasso": [("model", Lasso(alpha=0.1, max_iter=50_000))],
    }
    rows, fitted = [], {}
    for name, steps in models.items():
        model = Pipeline([("prep", make_preprocessor(2 if "Poly" in name else 1))] + steps).fit(X_train, y_train)
        pred = model.predict(X_test)
        mse = mean_squared_error(y_test, pred)
        rows.append({"Model": name, "MSE": mse, "RMSE": np.sqrt(mse),
                     "MAE": mean_absolute_error(y_test, pred), "R2": r2_score(y_test, pred)})
        fitted[name] = model
    # орієнтир без навчання: "буде стільки ж, як минулого тижня"
    naive = X_test["new_cases_lag1"]
    mse = mean_squared_error(y_test, naive)
    rows.append({"Model": BASELINE, "MSE": mse, "RMSE": np.sqrt(mse),
                 "MAE": mean_absolute_error(y_test, naive), "R2": r2_score(y_test, naive)})
    table = pd.DataFrame(rows).sort_values("RMSE")
    print("\nРегресія:\n", table.to_string(index=False))
    best = table[table["Model"] != BASELINE].iloc[0]["Model"]
    return table, best, fitted[best]
