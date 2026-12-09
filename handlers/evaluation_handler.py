"""Phase 4: фінальні прогнози та аналіз помилок."""
import matplotlib.pyplot as plt
import seaborn as sns
import config
from handlers.plot_utils import save


def error_analysis(df, model, data, show=False):
    _, X_test, _, y_test = data
    pred = model.predict(X_test)

    plt.figure(figsize=(7, 6))
    plt.scatter(y_test, pred, alpha=0.3, s=10)
    limits = [0, max(y_test.max(), pred.max())]
    plt.plot(limits, limits, "r--")
    plt.xlabel("Actual")
    plt.ylabel("Predicted")
    save("10_predicted_vs_actual", show)

    plt.figure(figsize=(9, 5))
    sns.histplot(y_test - pred, bins=80, color="steelblue")
    plt.yscale("log")
    plt.xlabel("Residual = actual - predicted")
    save("11_residuals", show)

    errors = df.loc[X_test.index, ["location", "date", "population", "new_cases"]].copy()
    errors["predicted"] = pred
    errors["abs_error"] = (errors["new_cases"] - pred).abs()
    top = errors.nlargest(10, "abs_error")
    top.to_csv(config.OUT / "top_10_errors.csv", index=False)
    print("\nТоп-10 помилок:\n", top.to_string(index=False))
    return pred
